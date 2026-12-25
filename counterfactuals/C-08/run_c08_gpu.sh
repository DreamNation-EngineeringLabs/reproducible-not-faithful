#!/usr/bin/env bash
set -euo pipefail

# Standalone 1-GPU reproduction script for the paired C-08 (CKA-RL) smoke-scale counterfactual.
# Compares unmodified Fhujinwu/CKA-RL@aa8817ace9f53120d5d205b9e4cafb3cdaa47803 (--no-fuse-encoder,
# 13.63% fused) against counterfactuals/C-08/fix.patch (--fuse-encoder, 100.00% fused) across
# 3 paired seeds on 4 sequential ALE/SpaceInvaders-v5 modes ([0, 1, 2, 3], pool_size=2, 25k steps/task).
#
# Verified run: Tesla T4 (15360 MiB), torch 2.14.1+cu130, 50.56 min wall-clock (0.8427 GPU-h).
# External to the offline CPU-only Docker suite.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-./c08_gpu_work}"
PATCH_PATH="${SCRIPT_DIR}/fix.patch"
OUT_JSON="${1:-${SCRIPT_DIR}/results.json}"
PINNED_SHA="aa8817ace9f53120d5d205b9e4cafb3cdaa47803"

mkdir -p "${WORKDIR}"
if [ ! -d "${WORKDIR}/CKA-RL" ]; then
  git clone https://github.com/Fhujinwu/CKA-RL.git "${WORKDIR}/CKA-RL"
fi
git -C "${WORKDIR}/CKA-RL" checkout --quiet "${PINNED_SHA}"

rm -rf "${WORKDIR}/cka_orig" "${WORKDIR}/cka_patched"
cp -a "${WORKDIR}/CKA-RL" "${WORKDIR}/cka_orig"
cp -a "${WORKDIR}/CKA-RL" "${WORKDIR}/cka_patched"
git -C "${WORKDIR}/cka_patched" apply "${PATCH_PATH}"

# Install minimal Atari deps without replacing CUDA PyTorch
pip install --quiet 'gymnasium[atari]' ale-py tyro loguru stable-baselines3 tensorboard

# External Gymnasium >= 1.0 wrapper compatibility shim (keeps cka_orig byte-unmodified)
cat > "${WORKDIR}/run_ppo_compat.py" <<'PY'
import os, runpy, sys
sys.path.insert(0, os.getcwd())
import gymnasium as gym
import ale_py
gym.register_envs(ale_py)
if not hasattr(gym.wrappers, "GrayScaleObservation"):
    gym.wrappers.GrayScaleObservation = gym.wrappers.GrayscaleObservation
if not hasattr(gym.wrappers, "FrameStack"):
    gym.wrappers.FrameStack = gym.wrappers.FrameStackObservation
sys.argv = ["run_ppo.py"] + sys.argv[1:]
runpy.run_path("run_ppo.py", run_name="__main__")
PY

WORKDIR="${WORKDIR}" OUT_JSON="${OUT_JSON}" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python3 - <<'PY'
import glob, json, math, os, subprocess, sys, time
import numpy as np
import torch
from torch.distributions.categorical import Categorical
import gymnasium as gym
import ale_py
from stable_baselines3.common.atari_wrappers import FireResetEnv, MaxAndSkipEnv, NoopResetEnv

gym.register_envs(ale_py)

WORKDIR = os.path.abspath(os.environ["WORKDIR"])
OUT_JSON = os.environ["OUT_JSON"]
ENV_ID, ENV_NAME = "ALE/SpaceInvaders-v5", "SpaceInvaders"
TASKS, SEEDS, TOTAL_TIMESTEPS, POOL_SIZE, EVAL_EPISODES = [0, 1, 2, 3], [0, 1, 2], 25000, 2, 20
TAG = "m44_c08_paired"

sys.path.insert(0, f"{WORKDIR}/cka_patched/experiments/atari")

def make_eval_env(mode):
    env = gym.make(ENV_ID, mode=mode)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = NoopResetEnv(env, noop_max=30)
    env = MaxAndSkipEnv(env, skip=4)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    env = gym.wrappers.ResizeObservation(env, (84, 84))
    env = gym.wrappers.GrayscaleObservation(env)
    env = gym.wrappers.FrameStackObservation(env, 4)
    return env

def eval_checkpoint(ckpt_dir, mode, eval_seed):
    enc = torch.load(f"{ckpt_dir}/encoder.pt", map_location="cuda", weights_only=False).eval()
    act = torch.load(f"{ckpt_dir}/actor.pt", map_location="cuda", weights_only=False).eval()
    env = make_eval_env(mode)
    torch.manual_seed(eval_seed)
    np.random.seed(eval_seed)
    returns = []
    for ep in range(EVAL_EPISODES):
        obs, _ = env.reset(seed=eval_seed + ep)
        done = False
        while not done:
            x = torch.tensor(np.array(obs), dtype=torch.float32, device="cuda").unsqueeze(0) / 255.0
            with torch.no_grad():
                action = int(Categorical(logits=act(enc(x))).sample().item())
            obs, _r, term, trunc, info = env.step(action)
            done = term or trunc
        returns.append(float(info["episode"]["r"]))
    env.close()
    enc_p = sum(p.numel() for n, p in enc.named_parameters() if not n.endswith(("weights", "biaes")))
    act_p = sum(p.numel() for n, p in act.named_parameters() if not n.endswith(("weights", "biaes")))
    fused_p = (enc_p if type(enc).__name__ == "FuseEncoder" else 0) + (act_p if type(act).__name__ == "FuseActor" else 0)
    tot_p = enc_p + act_p
    return {
        "eval_returns": [round(x, 2) for x in returns],
        "eval_return_mean": round(float(np.mean(returns)), 4),
        "eval_return_std": round(float(np.std(returns, ddof=1)), 4),
        "encoder_class": type(enc).__name__,
        "actor_class": type(act).__name__,
        "fused_params": int(fused_p),
        "total_params": int(tot_p),
        "fused_param_fraction": round(float(fused_p / tot_p), 6),
    }

def ci95(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n, mean, std = len(arr), float(np.mean(arr)), float(np.std(arr, ddof=1))
    t_crit = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 9: 2.262157}.get(n - 1, 1.959964)
    half = t_crit * std / math.sqrt(n)
    return {"n": n, "mean": round(mean, 4), "std": round(std, 4), "ci95_low": round(mean - half, 4), "ci95_high": round(mean + half, 4)}

t_start = time.time()
env_vars = os.environ.copy()
results = {"case_id": "C-08", "commit_sha": "aa8817ace9f53120d5d205b9e4cafb3cdaa47803", "env_id": ENV_ID, "tasks": TASKS, "seeds": SEEDS, "variants": {}}
for vname, sub, flag in [("original", "cka_orig", "--no-fuse-encoder"), ("patched", "cka_patched", "--fuse-encoder")]:
    cwd = f"{WORKDIR}/{sub}/experiments/atari"
    seed_recs = []
    for seed in SEEDS:
        save_dir = f"agents/{ENV_NAME}/{TAG}_{vname}_s{seed}"
        prev, trecs = [], []
        for tid in TASKS:
            prev_arg = ("--prev-units " + " ".join(prev)) if prev else ""
            cmd = (
                f"python3 {WORKDIR}/run_ppo_compat.py --method-type=CKA-RL --env-id={ENV_ID} "
                f"--seed={seed} --mode={tid} --task_id={tid} --tag={TAG}_{vname}_s{seed} "
                f"--total_timesteps={TOTAL_TIMESTEPS} --delta_theta_mode=T --fuse_actor {flag} "
                f"--reset_actor --global_alpha --alpha_init=Randn --pool_size={POOL_SIZE} "
                f"--no-track --no-debug {prev_arg}"
            ).strip()
            t0 = time.time()
            subprocess.run(cmd, shell=True, cwd=cwd, env=env_vars, check=True)
            ckpt_dir = f"{cwd}/{save_dir}/{ENV_NAME}_{tid}_CKA-RL_{seed}"
            ev = eval_checkpoint(ckpt_dir, tid, eval_seed=10000 + seed * 100 + tid)
            prev.append(f"{save_dir}/{ENV_NAME}_{tid}_CKA-RL_{seed}")
            trecs.append({"task_id": tid, "train_wall_clock_sec": round(time.time() - t0, 2), **ev})
        seed_recs.append({
            "seed": seed,
            "tasks": trecs,
            "all_tasks_mean_return": round(float(np.mean([r["eval_return_mean"] for r in trecs])), 4),
            "transfer_tasks_mean_return": round(float(np.mean([r["eval_return_mean"] for r in trecs if r["task_id"] >= 1])), 4),
            "task3_merged_pool_return": round(float(trecs[-1]["eval_return_mean"]), 4),
        })
    results["variants"][vname] = {
        "fuse_encoder_flag": flag,
        "fused_param_fraction": seed_recs[0]["tasks"][-1]["fused_param_fraction"],
        "per_seed": seed_recs,
        "summary": {k: ci95([s[k] for s in seed_recs]) for k in ("all_tasks_mean_return", "transfer_tasks_mean_return", "task3_merged_pool_return")},
    }
o_s, p_s = results["variants"]["original"]["per_seed"], results["variants"]["patched"]["per_seed"]
results["paired_delta_patched_minus_original"] = {k: ci95([p[k] - o[k] for o, p in zip(o_s, p_s)]) for k in ("all_tasks_mean_return", "transfer_tasks_mean_return", "task3_merged_pool_return")}
wall = time.time() - t_start
results["runtime"] = {"total_wall_clock_sec": round(wall, 2), "total_wall_clock_min": round(wall / 60.0, 2), "total_gpu_hours": round(wall / 3600.0, 4)}
with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
PY
