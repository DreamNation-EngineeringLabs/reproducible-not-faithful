"""Deterministic CPU witness test for C-05 (PhysioWave)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def _make_c05_stubs() -> dict[str, ModuleType]:
    stubs: dict[str, ModuleType] = {}
    for mod_name in ["wavelet_modules", "transformer_modules", "head_modules", "dataset", "tqdm"]:
        stubs[mod_name] = ModuleType(mod_name)
    for attr in ["ScaleFold", "SoftGateWaveletDecomp", "PatchEmbed", "PositionEmbedding", "TransformerEncoder"]:
        target = stubs["wavelet_modules"] if "Wave" in attr or "Fold" in attr else stubs["transformer_modules"]
        setattr(target, attr, nn.Identity)
    for attr in ["ClassificationHead", "ReconstructionHead", "RegressionHead", "LinearHead"]:
        setattr(stubs["head_modules"], attr, nn.Identity)
    stubs["dataset"].create_dataloaders = lambda *a, **k: None
    stubs["dataset"].parse_file_paths = lambda *a, **k: []
    stubs["tqdm"].tqdm = lambda x, **k: x
    return stubs


def test_c05_physiowave_witness(tmp_path: Path, monkeypatch) -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    stubs = _make_c05_stubs()
    model_mod = import_fixture_module(FIXTURES / "model.py", "c05_model", stubs=stubs)

    # F1: BERTWaveletTransformer.frequency_guided_masking takes rfft along token axis dim=2 and interpolates bins -> L
    dummy_self = type(
        "DummyBERT",
        (),
        {
            "_mask_budget": staticmethod(model_mod.BERTWaveletTransformer._mask_budget),
        },
    )()
    # Place a zero-DC Nyquist alternating signal strictly on the LEFT (positions 0..7) and zeros on 8..31.
    # Because rfft runs along the token axis (dim=2) and F.interpolate stretches bins [0..L//2] onto [0..L-1],
    # Nyquist energy maps to the RIGHT side (high token indices where the input signal is identically zero).
    tokens = torch.zeros((1, 32, 8), dtype=torch.float32)
    tokens[0, :8, :] = torch.tensor([(-1.0) ** i for i in range(8)]).unsqueeze(1)
    assert float(tokens[0, 8:, :].abs().max().item()) == 0.0
    mask_high_imp = model_mod.BERTWaveletTransformer.frequency_guided_masking(
        dummy_self,
        tokens,
        mask_ratio=0.25,
        importance_ratio=1.0,
        generator=torch.Generator().manual_seed(0),
    )
    masked_positions = torch.nonzero(mask_high_imp[0], as_tuple=False).flatten().tolist()
    masked_in_zero_right_region = [p for p in masked_positions if p >= 8]
    assert len(masked_positions) == 8
    assert len(masked_in_zero_right_region) == 8

    # Confirm source calls torch.fft.rfft(..., dim=2) and F.interpolate(..., size=L) directly in model.py
    model_src = (FIXTURES / "model.py").read_text(encoding="utf-8")
    has_token_axis_rfft = "torch.fft.rfft(tokens_reshaped, dim=2)" in model_src and "F.interpolate(" in model_src
    assert has_token_axis_rfft

    # F2: Execute unmodified EMG/epn_finetune.py::process_testing_json (original Sept 29, 2025 NeurIPS 2025 commit
    # 0f8520bbff7b, unchanged at pinned commit 3c8711fc422e) on 4 synthetic testingJSON users, proving each testing
    # user routes its first 10 trainingSamples per gesture to train and remaining samples to test.
    # (EMG/emg_downstream_prep.py was added Nov 6, 2026 for TPAMI follow-up PhysioWave-T and mirrors the same split;
    # we keep it on disk only for MANIFEST.json integrity and anchor executable evidence on Sept 2025 epn_finetune.py.)
    h5py_stub = ModuleType("h5py")
    h5py_stub.File = lambda *a, **k: None
    tqdm_pkg = ModuleType("tqdm")
    tqdm_auto = ModuleType("tqdm.auto")
    tqdm_auto.tqdm = lambda it, *a, **k: it
    tqdm_pkg.auto = tqdm_auto
    epn_mod = import_fixture_module(
        FIXTURES / "EMG/epn_finetune.py",
        "c05_epn_finetune",
        stubs={"h5py": h5py_stub, "tqdm": tqdm_pkg, "tqdm.auto": tqdm_auto},
    )
    n_sim_test_users = 4
    leaked_subjects: list[str] = []
    train_rows = 0
    test_rows = 0
    emg_stub = {f"ch{c}": [1.0] * 1000 for c in range(1, 9)}
    samples = {f"idx_{j}": {"gestureName": "fist", "emg": emg_stub} for j in range(15)}
    for uid in range(n_sim_test_users):
        user_root = tmp_path / f"testingJSON_user{uid}"
        user_dir = user_root / f"user{uid}"
        user_dir.mkdir(parents=True, exist_ok=True)
        user_file = user_dir / f"user{uid}.json"
        user_file.write_text(json.dumps({"trainingSamples": samples, "testingSamples": {}}), encoding="utf-8")
        u_train_d: list = []
        u_train_l: list = []
        u_test_d: list = []
        u_test_l: list = []
        epn_mod.process_testing_json(str(user_root), 1024, u_train_d, u_train_l, u_test_d, u_test_l)
        train_rows += len(u_train_d)
        test_rows += len(u_test_d)
        if len(u_train_d) == 10 and len(u_test_d) == 5:
            leaked_subjects.append(f"user{uid}")
    assert len(leaked_subjects) == n_sim_test_users
    assert train_rows == n_sim_test_users * 10 and test_rows == n_sim_test_users * 5

    epn_finetune_src = (FIXTURES / "EMG/epn_finetune.py").read_text(encoding="utf-8")
    finetune_leaks_te_users = (
        "train_data.append" in epn_finetune_src
        and "if i < 10:" in epn_finetune_src
        and "process_testing_json" in epn_finetune_src
    )
    assert finetune_leaks_te_users

    # F3: pretrain.py computes F.mse_loss (not F.smooth_l1_loss), and model.py creates MLP ReconstructionHead
    import_fixture_module(
        FIXTURES / "pretrain.py",
        "c05_pretrain",
        stubs={**stubs, "model": model_mod},
    )
    loss_src = (FIXTURES / "pretrain.py").read_text(encoding="utf-8")
    uses_mse_loss = "F.mse_loss(masked_pred, masked_target)" in loss_src
    uses_smooth_l1 = "smooth_l1_loss" in loss_src
    assert uses_mse_loss and not uses_smooth_l1
    uses_mlp_recon_head = "ReconstructionHead(" in model_src and "hidden_dims=[embed_dim]" in model_src
    assert uses_mlp_recon_head

    # Compare F.mse_loss vs F.smooth_l1_loss on a residual outlier vector
    pred = torch.zeros(10)
    target = torch.tensor([3.0] * 10)
    mse_val = float(torch.nn.functional.mse_loss(pred, target).item())
    smooth_l1_val = float(torch.nn.functional.smooth_l1_loss(pred, target).item())
    assert mse_val == 9.0 and smooth_l1_val == 2.5

    observed = {
        "has_token_axis_rfft_and_interpolate": has_token_axis_rfft,
        "left_signal_masked_positions": masked_positions,
        "left_signal_masked_in_zero_right_count": len(masked_in_zero_right_region),
        "epn_finetune_simulated_test_users_leaked": len(leaked_subjects),
        "epn_finetune_simulated_train_test_rows": [train_rows, test_rows],
        "epn_finetune_leaks_test_users": finetune_leaks_te_users,
        "uses_mse_loss": uses_mse_loss,
        "uses_smooth_l1_loss": uses_smooth_l1,
        "uses_mlp_reconstruction_head": uses_mlp_recon_head,
        "mse_vs_smooth_l1_on_residual_3": [round(mse_val, 4), round(smooth_l1_val, 4)],
    }
    assert_witness_output(CASE_DIR, observed)
