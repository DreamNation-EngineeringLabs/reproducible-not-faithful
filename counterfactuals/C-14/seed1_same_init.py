#!/usr/bin/env python3
"""Seed-1 precision diagnostic for C-14 (Echo Learning) from identical initial weights.

At the pinned commit the float32 and float64 code paths draw different initial
weights from the same PRNG key, because ``jax.random.uniform`` returns different
numbers for the two dtypes. A float32 run and an unmodified ``--precision
float64`` run therefore differ in two things at once: the initial weights and
the arithmetic precision. This script separates the two.

Every arm runs the unmodified pinned commit through its own argument parser and
``run_one_experiment``. No source file is edited. The model constructor is
wrapped, and it changes the model only in the two ``f64_same_*`` arms. The
other wrappers only read values.

Arms
  f32_control     float32 arithmetic, unmodified initialization (control).
  f64_same_init   float64 arithmetic. Every parameter starts at the value the
                  float32 run starts from, cast to float64 without change.
  f64_same_draws  float64 arithmetic. The float32 draws are cast to float64 and
                  W = W_temp.T @ W_temp is recomputed in float64, which removes
                  the float32 rounding of that product at initialization.
  f64_native      unmodified ``--precision float64`` (different draws).

Usage
  python seed1_same_init.py --arm f64_same_init --repo /path/to/echo_learning \
      --out out/f64_same_init.json [--work DIR] [--seed 1] [--epochs N]
  python seed1_same_init.py --conditioning --repo /path/to/echo_learning \
      --out out/conditioning.json [--seeds 0 1 2 3 4]
  python seed1_same_init.py --combine out/*.json --out seed1_same_init.json \
      [--conditioning-json out/conditioning.json]

``--conditioning`` trains nothing. For each seed it builds the float32 model
through the same code path, stops, and reports the condition number of the
initial recurrent matrix. It runs on a CPU in about a minute.

The repository must be a checkout of asedauphin/echo_learning at
0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2 with its dependencies installed.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

PINNED_SHA = "0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2"
ARMS = ("f32_control", "f64_same_init", "f64_same_draws", "f64_native")
SAME_WEIGHT_ARMS = ("f64_same_init", "f64_same_draws")

# Every array leaf of hel.models.hopfield.RNN, by attribute path.
PARAMS = {
    "rnn.linear_encoder.weight": lambda m: m.rnn.linear_encoder.weight,
    "rnn.linear_encoder.bias": lambda m: m.rnn.linear_encoder.bias,
    "rnn.W": lambda m: m.rnn.W,
    "rnn.b": lambda m: m.rnn.b,
    "rnn.alpha": lambda m: m.rnn.alpha,
    "rnn.beta": lambda m: m.rnn.beta,
    "linear_layer.weight": lambda m: m.linear_layer.weight,
    "linear_layer.bias": lambda m: m.linear_layer.bias,
}


def _sha(array):
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _spectrum(w):
    """Eigenvalues of the symmetric part of ``w``, computed in float64 on the host."""
    import numpy as np

    w = np.asarray(w, dtype=np.float64)
    eig = np.linalg.eigvalsh((w + w.T) / 2.0)
    return {
        "lambda_min": float(eig[0]),
        "lambda_max": float(eig[-1]),
        "n_negative_eigenvalues": int((eig < 0).sum()),
        "max_abs_asymmetry": float(np.abs(w - w.T).max()),
    }


def _git(repo, *args):
    try:
        out = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def _gpu_info():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip().splitlines()[0]
    except Exception:
        return None


class _InitOnly(Exception):
    """Raised by the wrapped constructor to stop a run once the model is built."""


def run_arm(arm, repo, out_path, work_dir, seed, epochs, init_only=False):
    repo = os.path.abspath(repo)
    out_path = os.path.abspath(out_path)
    work_dir = os.path.abspath(work_dir)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["RESULTS_DIR"] = work_dir
    os.chdir(repo)
    sys.path.insert(0, repo)

    import numpy as np
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import equinox as eqx
    import optax

    import hel.models.hopfield as hopfield
    import hel.train as train

    precision = "float32" if arm == "f32_control" else "float64"
    record = {
        "arm": arm,
        "seed": seed,
        "precision": precision,
        "commit_sha": _git(repo, "rev-parse", "HEAD"),
        "tracked_files_modified": _git(repo, "status", "--porcelain", "--untracked-files=no"),
        "gpu_info": _gpu_info(),
        "jax_backend": jax.default_backend(),
        "versions": {
            "python": sys.version.split()[0],
            "jax": jax.__version__,
            "equinox": eqx.__version__,
            "optax": optax.__version__,
            "numpy": np.__version__,
        },
    }
    state = {}
    captured = {}
    evals = []
    t0 = time.time()

    # Read-only: record the uniform draws behind W = W_temp.T @ W_temp.
    orig_psd_init = hopfield.positive_semidefinite_init

    def psd_init_recording(w_init_min, w_init_max):
        inner = orig_psd_init(w_init_min, w_init_max)

        def init(key, shape, dtype=jnp.float32):
            draws = jr.uniform(key, shape, dtype=dtype, minval=w_init_min, maxval=w_init_max)
            captured["W_temp"] = np.asarray(draws)
            return inner(key, shape, dtype)

        return init

    hopfield.positive_semidefinite_init = psd_init_recording

    # Read-only: record the data set, the batch order, and the resolved configuration.
    orig_setup = train.setup_experiment

    def setup_recording(*args, **kwargs):
        out = orig_setup(*args, **kwargs)
        cfg, data_cfg, train_dl, val_dl, test_dl = out[:5]
        state["loaders"] = {id(train_dl): "train", id(val_dl): "val", id(test_dl): "test"}
        state["num_epochs"] = int(cfg.training.num_epochs)
        probe = np.random.default_rng()
        probe.bit_generator.state = train_dl.rng.bit_generator.state
        first_order = np.arange(len(train_dl.dataset))
        probe.shuffle(first_order)
        data = {}
        for name, loader in (("train", train_dl), ("val", val_dl), ("test", test_dl)):
            ds = loader.dataset
            data[name] = {
                "shape": list(ds.inputs.shape),
                "dtype": str(ds.inputs.dtype),
                "inputs_sha256": _sha(ds.inputs),
                "targets_sha256": _sha(ds.targets),
                "masks_sha256": _sha(ds.masks),
            }
        record["data"] = {
            "x64_enabled_during_generation": bool(jax.config.jax_enable_x64),
            "splits": data,
            "first_epoch_batch_order_sha256": _sha(first_order),
        }
        record["config"] = {
            "seed": int(cfg.seed),
            "precision": cfg.model.precision,
            "hidden_dim": int(cfg.model.hidden_dim),
            "dt": float(cfg.model.dt),
            "beta_value": float(cfg.model.beta_value),
            "algorithm": cfg.training.algorithm,
            "num_epochs": int(cfg.training.num_epochs),
            "lr": float(cfg.training.lr),
            "epsilon": float(cfg.training.epsilon),
        }
        return out

    train.setup_experiment = setup_recording

    # The only wrapper that changes the run, and only in the f64_same_* arms.
    orig_rnn = train.RNN

    def params_of(model):
        return {name: get(model) for name, get in PARAMS.items()}

    def describe(model):
        values = {name: np.asarray(value) for name, value in params_of(model).items()}
        return {
            "x64_enabled": bool(jax.config.jax_enable_x64),
            "param_dtype": {name: str(value.dtype) for name, value in values.items()},
            "param_sha256": {name: _sha(value) for name, value in values.items()},
            "dt": {"dtype": str(model.rnn.dt.dtype), "repr": repr(float(np.asarray(model.rnn.dt)[0]))},
            "beta": repr(float(values["rnn.beta"][0])),
            "W_spectrum": _spectrum(values["rnn.W"]),
        }

    def describe_draws(draws):
        draws64 = np.asarray(draws, dtype=np.float64)
        singular = np.linalg.svd(draws64, compute_uv=False)
        return {
            "dtype": str(np.asarray(draws).dtype),
            "sha256": _sha(draws),
            "condition_number": float(singular[0] / singular[-1]),
            "exact_product_spectrum": _spectrum(draws64.T @ draws64),
        }

    def rnn_wrapped(*args, **kwargs):
        if arm not in SAME_WEIGHT_ARMS:
            model = orig_rnn(*args, **kwargs)
            n_arrays = len(jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
            assert n_arrays == len(PARAMS), f"expected {len(PARAMS)} array leaves, found {n_arrays}"
            record["init"] = {
                "source": "unmodified constructor",
                "model": describe(model),
                "W_temp": describe_draws(captured["W_temp"]),
            }
            if arm == "f32_control":
                np.savez(
                    os.path.join(work_dir, "init_float32.npz"),
                    W_temp=captured["W_temp"],
                    **{name: np.asarray(value) for name, value in params_of(model).items()},
                )
            if init_only:
                raise _InitOnly()
            return model

        # run_one_experiment has already enabled x64 for precision == "float64".
        assert kwargs["precision"] == "float64" and jax.config.jax_enable_x64

        # 1. Build the model exactly as the float32 run builds it.
        jax.config.update("jax_enable_x64", False)
        model32 = orig_rnn(*args, **dict(kwargs, precision="float32"))
        float32_model = describe(model32)
        values32 = {name: np.asarray(value) for name, value in params_of(model32).items()}
        draws32 = np.array(captured["W_temp"])
        assert draws32.dtype == np.float32
        assert all(value.dtype == np.float32 for value in values32.values())
        np.savez(os.path.join(work_dir, "init_float32.npz"), W_temp=draws32, **values32)

        # 2. Build the float64 model as the float64 path does, then overwrite every parameter.
        jax.config.update("jax_enable_x64", True)
        model64 = orig_rnn(*args, **kwargs)
        native_draws64 = np.array(captured["W_temp"])
        n_arrays = len(jax.tree_util.tree_leaves(eqx.filter(model64, eqx.is_array)))
        assert n_arrays == len(PARAMS), f"expected {len(PARAMS)} array leaves, found {n_arrays}"
        new = {name: jnp.asarray(value.astype(np.float64)) for name, value in values32.items()}
        if arm == "f64_same_draws":
            draws = jnp.asarray(draws32.astype(np.float64))
            new["rnn.W"] = draws.T @ draws
        names = list(PARAMS)
        model = eqx.tree_at(
            lambda m: tuple(PARAMS[name](m) for name in names),
            model64,
            replace=tuple(new[name] for name in names),
        )

        values = {name: np.asarray(value) for name, value in params_of(model).items()}
        assert all(value.dtype == np.float64 for value in values.values())
        w_diff = np.abs(values["rnn.W"] - values32["rnn.W"].astype(np.float64))
        record["init"] = {
            "source": (
                "float32 initial parameters cast to float64"
                if arm == "f64_same_init"
                else "float32 initial parameters cast to float64, with W recomputed in float64 from the float32 draws"
            ),
            "model": describe(model),
            "float32_model": float32_model,
            "W_temp": describe_draws(draws32),
            "param_equals_float32_value": {
                name: bool(np.array_equal(values[name], values32[name].astype(np.float64))) for name in names
            },
            "W_minus_float32_W": {
                "max_abs": float(w_diff.max()),
                "max_abs_over_lambda_max": float(w_diff.max() / _spectrum(values32["rnn.W"])["lambda_max"]),
            },
            "native_float64_draws_minus_float32_draws_max_abs": float(
                np.abs(native_draws64 - draws32.astype(np.float64)).max()
            ),
        }
        if init_only:
            raise _InitOnly()
        return model

    train.RNN = rnn_wrapped

    # Read-only: record every evaluation the training script performs.
    orig_evaluate = train.evaluate_dataset

    def evaluate_recording(model, dataloader, dataset_name):
        metric, loss = orig_evaluate(model, dataloader, dataset_name)
        evals.append(
            {
                "split": state["loaders"].get(id(dataloader), "unknown"),
                "metric": float(metric),
                "loss": float(loss),
                "beta": float(np.asarray(model.rnn.beta)[0]),
                "elapsed_sec": round(time.time() - t0, 1),
            }
        )
        state["last_model"] = model
        return metric, loss

    train.evaluate_dataset = evaluate_recording

    # Same command line as `python -m hel.train --dataset copy --algorithm hel --seed S`.
    argv = ["hel.train", "--dataset", "copy", "--algorithm", "hel", "--seed", str(seed)]
    if precision == "float64":
        argv += ["--precision", "float64"]
    if epochs:
        argv += ["--epochs", str(epochs)]
    record["command_line"] = " ".join(argv[1:])
    sys.argv = argv
    config_path, overrides, _, dataset_name = train.parse_arguments()
    experiment_id = str(time.time_ns())
    try:
        train.run_one_experiment(
            id=experiment_id,
            dataset_name=dataset_name,
            config_path=config_path,
            overrides=overrides,
            save=True,
        )
    except _InitOnly:
        record["init_only"] = True
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
        return
    wall = time.time() - t0

    run_dirs = [d for d in os.listdir(work_dir) if d.endswith(experiment_id)]
    losses = np.load(os.path.join(work_dir, run_dirs[0], "training_losses.npy")).tolist()
    saved_test = float(np.load(os.path.join(work_dir, run_dirs[0], "test_metrics.npy"))[0])
    final = {e["split"]: e for e in evals[-3:]}
    per_epoch_val = evals[:-3]
    model = state["last_model"]
    final_values = {name: np.asarray(value) for name, value in params_of(model).items()}
    record.update(
        {
            "wall_clock_sec": round(wall, 2),
            "num_epochs_recorded": len(losses),
            "nan_encountered": bool(len(losses) < state["num_epochs"] or not np.all(np.isfinite(losses))),
            "final_test_metric": final["test"]["metric"],
            "final_test_metric_saved_npy": saved_test,
            "final_test_loss": final["test"]["loss"],
            "final_val_metric": final["val"]["metric"],
            "final_train_metric": final["train"]["metric"],
            "final_train_eval_loss": final["train"]["loss"],
            "final_train_loss": float(losses[-1]) if losses else None,
            "final_beta": float(final_values["rnn.beta"][0]),
            "final_param_dtype": sorted({str(value.dtype) for value in final_values.values()}),
            "final_W_spectrum": _spectrum(final_values["rnn.W"]),
            "training_losses": [float(x) for x in losses],
            "val_metric_per_epoch": [e["metric"] for e in per_epoch_val],
            "val_loss_per_epoch": [e["loss"] for e in per_epoch_val],
            "beta_per_epoch": [e["beta"] for e in per_epoch_val],
        }
    )
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    print(
        f"[{arm}] test metric {record['final_test_metric']:.6f}, final beta {record['final_beta']:.8f}, "
        f"{record['wall_clock_sec']:.0f} s"
    )


def conditioning(repo, out_path, seeds):
    """Condition number of the initial recurrent matrix for each seed (no training)."""
    out_path = os.path.abspath(out_path)
    tmp_dir = os.path.splitext(out_path)[0] + "_work"
    os.makedirs(tmp_dir, exist_ok=True)
    rows = []
    meta = {}
    for seed in seeds:
        arm_json = os.path.join(tmp_dir, f"init_seed{seed}.json")
        subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--arm",
                "f32_control",
                "--init-only",
                "--seed",
                str(seed),
                "--repo",
                repo,
                "--out",
                arm_json,
                "--work",
                os.path.join(tmp_dir, f"seed{seed}"),
            ],
            check=True,
        )
        with open(arm_json, encoding="utf-8") as handle:
            rec = json.load(handle)
        draws = rec["init"]["W_temp"]
        exact = draws["exact_product_spectrum"]
        shipped = rec["init"]["model"]["W_spectrum"]
        rows.append(
            {
                "seed": seed,
                "W_temp_sha256": draws["sha256"],
                "W_temp_condition_number": draws["condition_number"],
                "exact_product": {
                    "lambda_min": exact["lambda_min"],
                    "lambda_max": exact["lambda_max"],
                    "condition_number": draws["condition_number"] ** 2,
                },
                "float32_product_on_this_device": {
                    "lambda_min": shipped["lambda_min"],
                    "lambda_max": shipped["lambda_max"],
                    "n_negative_eigenvalues": shipped["n_negative_eigenvalues"],
                    "sha256": rec["init"]["model"]["param_sha256"]["rnn.W"],
                },
            }
        )
        meta = {
            "commit_sha": rec["commit_sha"],
            "tracked_files_modified": rec["tracked_files_modified"],
            "jax_backend": rec["jax_backend"],
            "gpu_info": rec["gpu_info"],
            "versions": rec["versions"],
        }
    table = {
        "note": (
            "W_temp holds the float32 uniform draws; the shipped code sets W = W_temp.T @ W_temp in float32. "
            "exact_product is that product computed in float64 from the same draws, and its condition number "
            "is the squared condition number of W_temp. The float32 product is rounded on the device that "
            "runs the code, so its smallest eigenvalue differs between devices."
        ),
        **meta,
        "rows": rows,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(table, handle, indent=2)
        handle.write("\n")
    for row in rows:
        print(
            f"seed {row['seed']}: condition number of exact product {row['exact_product']['condition_number']:.4e}, "
            f"lambda_min {row['exact_product']['lambda_min']:.4e}, lambda_max {row['exact_product']['lambda_max']:.4f}"
        )


def combine(paths, out_path, conditioning_path=None):
    arms = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            arms.append(json.load(handle))
    order = {name: i for i, name in enumerate(ARMS)}
    arms.sort(key=lambda a: (order.get(a["arm"], len(order)), a.get("gpu_info") or "", a.get("run_tag") or ""))
    controls = [a for a in arms if a["arm"] == "f32_control"]
    checks = {}
    for arm in arms:
        if arm["arm"] not in SAME_WEIGHT_ARMS:
            continue
        # Compare against the float32 control launched with this arm, or else one from the
        # same GPU type: the float32 product W = W_temp.T @ W_temp is rounded on the device.
        same_gpu = [c for c in controls if c.get("gpu_info") == arm.get("gpu_info")]
        control = next((c for c in same_gpu if c.get("run_tag") == arm.get("run_tag")), None)
        if control is None:
            control = next(iter(same_gpu), None)
        if control is None:
            continue
        source = arm["init"]["float32_model"]["param_sha256"]
        checks[arm["arm"]] = {
            "control_run_tag": control.get("run_tag"),
            "float32_source_parameters_identical_to_control": {
                key: source[key] == control["init"]["model"]["param_sha256"][key] for key in source
            },
            "float32_draws_identical_to_control": arm["init"]["W_temp"]["sha256"]
            == control["init"]["W_temp"]["sha256"],
            "data_identical_to_control": arm["data"]["splits"] == control["data"]["splits"],
            "first_epoch_batch_order_identical_to_control": arm["data"]["first_epoch_batch_order_sha256"]
            == control["data"]["first_epoch_batch_order_sha256"],
        }
    if len(controls) > 1:
        first = controls[0]
        checks["f32_control_repeats"] = {
            "run_tags": [c.get("run_tag") for c in controls],
            "gpu_info": [c.get("gpu_info") for c in controls],
            "initial_parameters_identical": all(
                c["init"]["model"]["param_sha256"] == first["init"]["model"]["param_sha256"] for c in controls
            ),
            "data_identical": all(c["data"]["splits"] == first["data"]["splits"] for c in controls),
            "first_epoch_batch_order_identical": all(
                c["data"]["first_epoch_batch_order_sha256"] == first["data"]["first_epoch_batch_order_sha256"]
                for c in controls
            ),
            "first_epoch_training_loss": [c["training_losses"][0] for c in controls],
            "second_epoch_training_loss": [c["training_losses"][1] for c in controls],
        }
    for arm in arms:
        if arm["arm"] != "f64_native" or not controls:
            continue
        checks["f64_native"] = {
            "draws_identical_to_float32_draws": arm["init"]["W_temp"]["sha256"] == controls[0]["init"]["W_temp"]["sha256"],
            "data_identical_to_control": arm["data"]["splits"] == controls[0]["data"]["splits"],
            "first_epoch_batch_order_identical_to_control": arm["data"]["first_epoch_batch_order_sha256"]
            == controls[0]["data"]["first_epoch_batch_order_sha256"],
        }
    summary = [
        {
            "arm": a["arm"],
            "run_tag": a.get("run_tag"),
            "gpu_info": a.get("gpu_info"),
            "precision": a["precision"],
            "final_test_metric": a["final_test_metric"],
            "final_train_loss": a["final_train_loss"],
            "final_beta": a["final_beta"],
            "initial_W_sha256": a["init"]["model"]["param_sha256"]["rnn.W"],
        }
        for a in arms
    ]
    combined = {
        "case_id": "C-14",
        "github_repo": "asedauphin/echo_learning",
        "commit_sha": PINNED_SHA,
        "benchmark": "Table 1 Copy-Paste (configs/fig1/hel-RNN-copy.yaml, HEL, 50 epochs, seed 1, unmodified code)",
        "script": "counterfactuals/C-14/seed1_same_init.py",
        "see_also": "counterfactuals/C-14/seed1_diag.json (four earlier runs of the same command line without this script)",
        "question": (
            "Does the seed-1 collapse of the float32 run follow the arithmetic precision or the initial "
            "weights? The unmodified float64 path draws different initial weights from the same key, so "
            "the f64_same_* arms rerun float64 arithmetic from the float32 run's initial weights."
        ),
        "total_gpu_hours": round(sum(a.get("wall_clock_sec", 0.0) for a in arms) / 3600.0, 4),
        "summary": summary,
        "cross_arm_checks": checks,
    }
    if conditioning_path:
        with open(conditioning_path, encoding="utf-8") as handle:
            combined["initial_conditioning_by_seed"] = json.load(handle)
    combined["arms"] = arms
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2)
        handle.write("\n")
    for row in summary:
        print(
            f"{row['arm']:>15} {str(row['run_tag']):>10} {str(row['gpu_info'])[:24]:>24}: "
            f"test metric {row['final_test_metric']:.6f}, final beta {row['final_beta']:.8f}"
        )
    print(json.dumps(checks, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--repo", help="checkout of asedauphin/echo_learning at the pinned commit")
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--work", help="directory for checkpoints and loss curves (default: next to --out)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=0, help="override the 50 configured epochs (smoke tests only)")
    parser.add_argument("--init-only", action="store_true", help="build the model, record it, and stop before training")
    parser.add_argument("--combine", nargs="+", metavar="ARM_JSON", help="merge per-arm outputs into one file")
    parser.add_argument("--conditioning", action="store_true", help="report initial conditioning per seed (no training)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="seeds for --conditioning")
    parser.add_argument("--conditioning-json", help="with --combine: embed this --conditioning output")
    args = parser.parse_args()
    if args.combine:
        combine(args.combine, args.out, args.conditioning_json)
        return
    if args.conditioning:
        if not args.repo:
            parser.error("--repo is required with --conditioning")
        conditioning(os.path.abspath(args.repo), args.out, args.seeds)
        return
    if not args.arm or not args.repo:
        parser.error("--arm and --repo are required unless --combine or --conditioning is given")
    work = args.work or os.path.splitext(os.path.abspath(args.out))[0] + "_work"
    run_arm(args.arm, args.repo, args.out, work, args.seed, args.epochs, init_only=args.init_only)


if __name__ == "__main__":
    main()
