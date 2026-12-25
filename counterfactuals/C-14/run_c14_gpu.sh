#!/usr/bin/env bash
# Standalone 1-GPU reproduction script for the 5-seed paired 2x2 factorial counterfactual on
# C-14 (Echo Learning, Table 1 Copy-Paste benchmark: configs/fig1/hel-RNN-copy.yaml, 50 epochs).
#
# Verified run: NVIDIA L4 (23034 MiB), JAX 0.6.2, 20 runs total (7.9790 GPU-hours, 0 NaNs).
# External to the offline CPU-only Docker suite.
#
# Usage:
#   bash counterfactuals/C-14/run_c14_gpu.sh [WORKDIR] [OUT_JSON]
set -euo pipefail

WORKDIR="${1:-./c14_gpu_work}"
OUT_JSON="${2:-$(pwd)/counterfactuals/C-14/results_repro.json}"
REPO_URL="https://github.com/asedauphin/echo_learning.git"
PINNED_SHA="0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2"
SEEDS=(0 1 2 3 4)
VARIANTS=(original beta_frozen eig_init both_fixed)

mkdir -p "$WORKDIR"
if [ ! -d "$WORKDIR/echo_learning" ]; then
  git clone "$REPO_URL" "$WORKDIR/echo_learning"
fi
cd "$WORKDIR/echo_learning"
git checkout --detach "$PINNED_SHA"
git clean -fd

PY="${PYTHON:-python3}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

apply_variant() {
  local variant="$1"
  git checkout -- hel/train.py hel/models/utils.py
  "$PY" - "$variant" <<'PY'
import sys
from pathlib import Path

variant = sys.argv[1]
if variant in {"beta_frozen", "both_fixed"}:
    p = Path("hel/train.py")
    src = p.read_text(encoding="utf-8")
    src = src.replace(
        "    filter_spec = jax.tree_util.tree_map(lambda _: True, model)",
        "    filter_spec = jax.tree_util.tree_map(eqx.is_array, model)\n"
        "    filter_spec = eqx.tree_at(lambda m: m.rnn.beta, filter_spec, False)",
        1,
    )
    src = src.replace(
        "    opt_state = opt.init(eqx.filter(model, eqx.is_array))",
        "    opt_state = opt.init(eqx.filter(model, filter_spec))",
        1,
    )
    p.write_text(src, encoding="utf-8")

if variant in {"eig_init", "both_fixed"}:
    p = Path("hel/models/utils.py")
    src = p.read_text(encoding="utf-8")
    src = src.replace(
        "        W_temp = jr.uniform(key, shape, dtype=dtype, minval=w_init_min, maxval=w_init_max)\n"
        "        return W_temp.T @ W_temp",
        "        k_q, k_l = jr.split(key)\n"
        "        Q, _ = jnp.linalg.qr(jr.normal(k_q, shape, dtype=dtype))\n"
        "        eigs = jr.uniform(k_l, (shape[0],), dtype=dtype, minval=w_init_min, maxval=w_init_max)\n"
        "        W = (Q * eigs) @ Q.T\n"
        "        return 0.5 * (W + W.T)",
        1,
    )
    p.write_text(src, encoding="utf-8")
PY
}

RESULTS_ROOT="$(pwd)/cf_runs"
mkdir -p "$RESULTS_ROOT"
T0=$(date +%s)
for VARIANT in "${VARIANTS[@]}"; do
  apply_variant "$VARIANT"
  for SEED in "${SEEDS[@]}"; do
    OUT_DIR="$RESULTS_ROOT/$VARIANT/seed${SEED}"
    mkdir -p "$OUT_DIR"
    RESULTS_DIR="$OUT_DIR" "$PY" -u -m hel.train \
      --dataset copy \
      --algorithm hel \
      --seed "$SEED" \
      > "$OUT_DIR/train.log" 2>&1
  done
done
T1=$(date +%s)
git checkout -- hel/train.py hel/models/utils.py

"$PY" - "$RESULTS_ROOT" "$OUT_JSON" "$((T1 - T0))" <<'PY'
import json, math, re, statistics, sys
from pathlib import Path
import numpy as np

root, out_path, total_s = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
variants = ["original", "beta_frozen", "eig_init", "both_fixed"]
seeds = [0, 1, 2, 3, 4]
T4 = 2.7764451051977987

by_v = {}
for v in variants:
    per_seed = []
    for s in seeds:
        d = root / v / f"seed{s}"
        mfile = sorted(d.rglob("test_metrics.npy"))[0]
        acc = float(np.load(mfile)[0])
        log = (d / "train.log").read_text(encoding="utf-8", errors="replace")
        bm = re.search(r"Final beta value:\s*\[?\s*([0-9eE.+-]+)", log)
        per_seed.append({"seed": s, "final_test_metric": round(acc, 6), "final_beta": float(bm.group(1)) if bm else None})
    vals = [p["final_test_metric"] for p in per_seed]
    by_v[v] = {"mean": round(statistics.mean(vals), 6), "sd": round(statistics.stdev(vals), 6), "per_seed": per_seed}

def contrast(a, b):
    am = {p["seed"]: p["final_test_metric"] for p in by_v[a]["per_seed"]}
    bm = {p["seed"]: p["final_test_metric"] for p in by_v[b]["per_seed"]}
    diffs = [am[s] - bm[s] for s in seeds]
    m, sd = statistics.mean(diffs), statistics.stdev(diffs)
    h = T4 * sd / math.sqrt(5)
    return {"mean_delta": round(m, 6), "sd_delta": round(sd, 6), "t_stat_df4": round(m / (sd / math.sqrt(5)), 4),
            "ci95_paired_t": [round(m - h, 6), round(m + h, 6)], "wins_out_of_5": sum(1 for x in diffs if x > 0),
            "excludes_zero": bool((m - h) > 0.0 or (m + h) < 0.0)}

out_path.write_text(json.dumps({
    "case_id": "C-14", "commit_sha": "0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2",
    "total_gpu_hours": round(total_s / 3600.0, 4), "variants": by_v,
    "paired_contrasts": {
        "eig_init_minus_both_fixed": contrast("eig_init", "both_fixed"),
        "both_fixed_minus_eig_init": contrast("both_fixed", "eig_init"),
        "eig_init_minus_original": contrast("eig_init", "original"),
        "beta_frozen_minus_original": contrast("beta_frozen", "original"),
        "both_fixed_minus_original": contrast("both_fixed", "original"),
        "both_fixed_minus_beta_frozen": contrast("both_fixed", "beta_frozen"),
    },
}, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {out_path}")
PY
