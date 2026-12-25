"""Deterministic CPU witness test for C-14 (Echo Learning)."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, temporary_sys_state, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def _load_hel_models() -> tuple[ModuleType, ModuleType, ModuleType, ModuleType]:
    hel_pkg = ModuleType("hel")
    hel_pkg.__path__ = [str(FIXTURES / "hel")]
    models_pkg = ModuleType("hel.models")
    models_pkg.__path__ = [str(FIXTURES / "hel/models")]
    hel_pkg.models = models_pkg

    stubs: dict[str, ModuleType] = {"hel": hel_pkg, "hel.models": models_pkg}
    loaded: dict[str, ModuleType] = {}
    for mod_name in ["hamiltonians", "utils", "leapfrog_dynamics", "hopfield"]:
        full_name = f"hel.models.{mod_name}"
        file_path = FIXTURES / "hel/models" / f"{mod_name}.py"
        with temporary_sys_state(stubs=stubs):
            spec = importlib.util.spec_from_file_location(full_name, str(file_path))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            stubs[full_name] = mod
            sys.modules[full_name] = mod
            spec.loader.exec_module(mod)
            loaded[mod_name] = mod
    for full_name in list(loaded):
        sys.modules.pop(f"hel.models.{full_name}", None)
    return loaded["hamiltonians"], loaded["utils"], loaded["leapfrog_dynamics"], loaded["hopfield"]


def test_c14_echo_learning_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

    _ham, utils_mod, leapfrog_mod, hopfield_mod = _load_hel_models()

    # F1: hel/train.py sets filter_spec = tree_map(lambda _: True, model), optimizing global scalar self.beta
    train_src = (FIXTURES / "hel/train.py").read_text(encoding="utf-8")
    all_true_filter = "filter_spec = jax.tree_util.tree_map(lambda _: True, model)" in train_src
    assert all_true_filter

    model = hopfield_mod.RNN(
        N_input=8,
        hidden_size=16,
        output_dim=4,
        classification=True,
        output_step=1,
        beta_value=1.0,
        precision="float32",
        dt=0.05,
        epsilon=0.01,
        training_algo="HEL",
        truncated_len=4,
        w_init_type="positive_semi-definite",
        key=jr.PRNGKey(0),
    )
    filter_spec = jax.tree_util.tree_map(lambda _: True, model)
    beta_init = float(model.rnn.beta[0])

    x = jr.normal(jr.PRNGKey(1), (6, 8))
    y_target = jnp.zeros((4,), dtype=jnp.float32).at[0].set(1.0)

    def _loss(m, x_in, target):
        logits = m(x_in)
        return jnp.sum((logits - target) ** 2)

    grad_fn = eqx.filter_jit(eqx.filter_grad(_loss))
    grads = grad_fn(model, x, y_target)
    beta_grad_norm = float(jnp.linalg.norm(grads.rnn.beta))
    # Use shipped warmup-cosine schedule matching common/schedule.py + hel/train.py:137-143 + configs/fig1/hel-RNN-hd-mel.yaml
    # (max_lr=0.1, warmup_fraction=0.1, min_lr_coeff=0.02, b2=0.99; HD: 32 steps/epoch * 50 epochs -> total_steps=1600, warmup_steps=160, decay_steps=1440).
    max_lr = 0.1
    warmup_steps = 160
    decay_steps = 1440
    scheduler = optax.join_schedules(
        schedules=[
            optax.linear_schedule(init_value=0.0, end_value=max_lr, transition_steps=warmup_steps),
            optax.cosine_decay_schedule(init_value=max_lr, decay_steps=decay_steps, alpha=0.02),
        ],
        boundaries=[warmup_steps],
    )
    opt = optax.adam(learning_rate=scheduler, b2=0.99)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))
    # Step 1 (step_idx=0, lr=0.0 per shipped linear warmup): grad is nonzero, beta does not move yet.
    updates1, opt_state = opt.update(grads, opt_state, eqx.filter(model, filter_spec))
    model_step1 = eqx.apply_updates(model, updates1)
    beta_after_step1 = float(model_step1.rnn.beta[0])
    assert beta_grad_norm > 0.0 and beta_after_step1 == beta_init
    # Step 2 (step_idx=1, lr=0.000625 per shipped linear warmup): global scalar beta moves.
    grads2 = grad_fn(model_step1, x, y_target)
    updates2, opt_state = opt.update(grads2, opt_state, eqx.filter(model_step1, filter_spec))
    model_step2 = eqx.apply_updates(model_step1, updates2)
    beta_after_step2 = float(model_step2.rnn.beta[0])
    assert beta_after_step2 != beta_init

    # F2: common/data/hd.py wraps the same test_ds for both val_dl and test_dl
    hd_src = (FIXTURES / "common/data/hd.py").read_text(encoding="utf-8")
    hd_tree = ast.parse(hd_src)
    dl_pairs: set[tuple[str, str]] = set()
    for node in ast.walk(hd_tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"val_dl", "test_dl"}
            and isinstance(node.value, ast.Call)
            and node.value.args
            and isinstance(node.value.args[0], ast.Name)
        ):
            dl_pairs.add((node.targets[0].id, node.value.args[0].id))
    val_aliases_test_ds = ("val_dl", "test_ds") in dl_pairs and ("test_dl", "test_ds") in dl_pairs
    assert val_aliases_test_ds

    # F3a: positive_semidefinite_init(0.5, 1.0) forms W_temp.T @ W_temp, inflating lambda_max far above [0.5, 1.0]
    w64 = np.asarray(utils_mod.positive_semidefinite_init(0.5, 1.0)(jr.PRNGKey(0), (64, 64), jnp.float32))
    lambda_max_64 = float(np.max(np.linalg.eigvalsh(w64)))
    w128 = np.asarray(utils_mod.positive_semidefinite_init(0.5, 1.0)(jr.PRNGKey(0), (128, 128), jnp.float32))
    lambda_max_128 = float(np.max(np.linalg.eigvalsh(w128)))
    assert lambda_max_64 > 2000.0 and lambda_max_128 > 8000.0

    # F3b: apply_rnn_leapfrog_eprop reproduces BPTT recurrent weight gradients (~0.99999 cosine)
    k1, k2 = jr.PRNGKey(2), jr.PRNGKey(3)
    w_in_u = jr.normal(k1, (10, 16))
    W = np.asarray(w64[:16, :16], dtype=np.float32) * 0.01
    b = jnp.zeros((16,), dtype=jnp.float32)
    alpha = jr.uniform(k2, (16,), minval=0.0, maxval=1.0)
    beta = jnp.array([1.0], dtype=jnp.float32)
    dt = jnp.array([0.05], dtype=jnp.float32)

    def _eprop_loss(W_param):
        phi = leapfrog_mod.apply_rnn_leapfrog_eprop((w_in_u, W_param, b, alpha, beta, dt, 0.01))
        return jnp.sum(phi[-1] ** 2)

    def _bptt_loss(W_param):
        phi = leapfrog_mod.apply_rnn_leapfrog_bptt((w_in_u, W_param, b, alpha, beta, dt, 0.01))
        return jnp.sum(phi[-1] ** 2)

    g_eprop = np.asarray(jax.grad(_eprop_loss)(jnp.asarray(W))).ravel()
    g_bptt = np.asarray(jax.grad(_bptt_loss)(jnp.asarray(W))).ravel()
    eprop_bptt_cos = float(
        np.dot(g_eprop, g_bptt) / (np.linalg.norm(g_eprop) * np.linalg.norm(g_bptt) + 1e-12)
    )
    assert eprop_bptt_cos > 0.999

    observed = {
        "all_true_filter_spec_in_train": all_true_filter,
        "beta_init": round(beta_init, 6),
        "beta_after_step1_warmup0": round(beta_after_step1, 6),
        "beta_after_step2": round(beta_after_step2, 6),
        "beta_grad_norm": round(beta_grad_norm, 6),
        "val_dl_aliases_test_ds": val_aliases_test_ds,
        "init_lambda_max_n64": round(lambda_max_64, 2),
        "init_lambda_max_n128": round(lambda_max_128, 2),
        "eprop_bptt_grad_cosine": round(eprop_bptt_cos, 6),
    }
    assert_witness_output(CASE_DIR, observed)
