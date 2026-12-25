"""Modal launcher for seed1_same_init.py: one A100 container per arm, run in parallel.

Smoke test (one epoch):
  modal run counterfactuals/C-14/seed1_same_init_modal.py --epochs 1 --tag smoke --out out/smoke.json

The six runs in seed1_same_init.json came from four launches:
  modal run counterfactuals/C-14/seed1_same_init_modal.py --tag full --out out/full.json
  modal run counterfactuals/C-14/seed1_same_init_modal.py --arms f32_control --tag a100_rep2 --out out/a100_rep2.json
  modal run counterfactuals/C-14/seed1_same_init_modal.py --arms f32_control --gpu L4 --tag l4 --out out/l4.json
  modal run counterfactuals/C-14/seed1_same_init_modal.py --arms f64_native --tag native --out out/native.json
Each launch writes its per-arm JSON to out/<tag>_arms/. The record was then merged on a CPU:
  python counterfactuals/C-14/seed1_same_init.py --conditioning --repo /path/to/echo_learning --out out/conditioning.json
  python counterfactuals/C-14/seed1_same_init.py --combine out/*_arms/*.json \
      --conditioning-json out/conditioning.json --out counterfactuals/C-14/seed1_same_init.json

The image pins the versions of the earlier seed-1 runs (seed1_diag.json): JAX
0.6.2, Equinox 0.13.8, Optax 0.2.9. Each arm runs seed1_same_init.py in a fresh
process against a clone of the pinned commit. Per-arm JSON, logs, checkpoints,
and the float32 initial parameters are also kept on a Modal volume.
"""

import json
import pathlib
import sys

import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO_URL = "https://github.com/asedauphin/echo_learning.git"
PINNED_SHA = "0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2"
DEFAULT_ARMS = "f32_control,f64_same_init,f64_same_draws"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1")
    # common/data/hd.py imports these at module import; the Copy-Paste task never calls them.
    .pip_install(
        "torch==2.8.0+cpu",
        "torchaudio==2.8.0+cpu",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "jax[cuda12]==0.6.2",
        "equinox==0.13.8",
        "optax==0.2.9",
        "numpy==1.26.4",
        "librosa==0.11.0",
        "soundfile==0.13.1",
        "pyyaml==6.0.2",
        "tqdm==4.67.1",
    )
    .run_commands(
        f"git clone {REPO_URL} /opt/echo_learning",
        f"cd /opt/echo_learning && git checkout --detach {PINNED_SHA}",
    )
)
if modal.is_local():
    image = image.add_local_file(HERE / "seed1_same_init.py", "/opt/seed1_same_init.py")

app = modal.App("echo-seed1-same-init", image=image)
volume = modal.Volume.from_name("echo-seed1-same-init", create_if_missing=True)


@app.function(gpu="A100-40GB", timeout=2 * 60 * 60, volumes={"/results": volume})
def run_arm(arm: str, seed: int, epochs: int, tag: str) -> dict:
    import os
    import subprocess

    out_dir = f"/results/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    out_json = f"{out_dir}/{arm}.json"
    if os.path.exists(out_json):
        os.remove(out_json)
    cmd = [
        sys.executable, "-u", "/opt/seed1_same_init.py",
        "--arm", arm,
        "--repo", "/opt/echo_learning",
        "--seed", str(seed),
        "--out", out_json,
        "--work", f"{out_dir}/{arm}_work",
    ]
    if epochs:
        cmd += ["--epochs", str(epochs)]
    # TQDM_DISABLE only silences the per-step progress bars.
    env = dict(os.environ, TQDM_DISABLE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    with open(f"{out_dir}/{arm}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            print(f"[{arm}] {line}", end="", flush=True)
            log.write(line)
            log.flush()
        returncode = proc.wait()
    result = {"arm": arm}
    if os.path.exists(out_json):
        with open(out_json, encoding="utf-8") as handle:
            result = json.load(handle)
    result["returncode"] = returncode
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main(arms: str = DEFAULT_ARMS, seed: int = 1, epochs: int = 0, tag: str = "full", out: str = "", gpu: str = ""):
    sys.path.insert(0, str(HERE))
    import seed1_same_init

    arm_list = [a for a in arms.split(",") if a]
    fn = run_arm.with_options(gpu=gpu) if gpu else run_arm
    results = list(fn.starmap([(a, seed, epochs, tag) for a in arm_list], return_exceptions=True))
    out_path = pathlib.Path(out or f"seed1_same_init_{tag}.json").resolve()
    arm_dir = out_path.parent / f"{out_path.stem}_arms"
    arm_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for arm, result in zip(arm_list, results):
        if isinstance(result, Exception) or result.get("returncode") != 0 or "final_test_metric" not in result:
            print(f"{arm}: FAILED: {result!r}"[:2000])
            continue
        result["run_tag"] = tag
        path = arm_dir / f"{arm}.json"
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        paths.append(str(path))
    if paths:
        seed1_same_init.combine(paths, str(out_path))
        print(f"wrote {out_path}")
    if len(paths) != len(arm_list):
        raise SystemExit(1)
