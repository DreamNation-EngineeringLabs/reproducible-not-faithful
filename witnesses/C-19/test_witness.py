"""Deterministic CPU witness test for C-19 (SharpZO)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def _make_stubs() -> dict[str, ModuleType]:
    tqdm_mod = ModuleType("tqdm")
    tqdm_mod.tqdm = lambda it, *args, **kwargs: it  # type: ignore[attr-defined]

    tv_mod = ModuleType("torchvision")
    transforms_mod = ModuleType("torchvision.transforms")
    transforms_mod.Compose = lambda *a, **k: None  # type: ignore[attr-defined]
    transforms_mod.RandomResizedCrop = lambda *a, **k: None  # type: ignore[attr-defined]
    transforms_mod.RandomHorizontalFlip = lambda *a, **k: None  # type: ignore[attr-defined]
    transforms_mod.ToTensor = lambda *a, **k: None  # type: ignore[attr-defined]
    transforms_mod.Normalize = lambda *a, **k: None  # type: ignore[attr-defined]
    transforms_mod.InterpolationMode = SimpleNamespace(BICUBIC=3)  # type: ignore[attr-defined]
    tv_mod.transforms = transforms_mod  # type: ignore[attr-defined]

    ds_mod = ModuleType("datasets")
    ds_mod.build_dataset = lambda *a, **k: None  # type: ignore[attr-defined]
    ds_utils = ModuleType("datasets.utils")
    ds_utils.build_data_loader = lambda *a, **k: None  # type: ignore[attr-defined]
    ds_img = ModuleType("datasets.imagenet")
    ds_img.ImageNet = object  # type: ignore[attr-defined]
    ds_mod.utils = ds_utils  # type: ignore[attr-defined]
    ds_mod.imagenet = ds_img  # type: ignore[attr-defined]

    clip_mod = ModuleType("clip")
    clip_mod.tokenize = lambda *a, **k: None  # type: ignore[attr-defined]
    clip_mod.load = lambda *a, **k: None  # type: ignore[attr-defined]
    clip_tok = ModuleType("clip.simple_tokenizer")
    clip_tok.SimpleTokenizer = lambda: None  # type: ignore[attr-defined]
    clip_mod.simple_tokenizer = clip_tok  # type: ignore[attr-defined]

    cma_mod = ModuleType("cma")
    wandb_mod = ModuleType("wandb")
    ft_mod = ModuleType("functorch")
    ft_mod.vmap = None  # type: ignore[attr-defined]
    ft_mod.jvp = None  # type: ignore[attr-defined]
    ft_mod.jacrev = None  # type: ignore[attr-defined]
    ft_mod.make_functional_with_buffers = None  # type: ignore[attr-defined]

    return {
        "tqdm": tqdm_mod,
        "torchvision": tv_mod,
        "torchvision.transforms": transforms_mod,
        "datasets": ds_mod,
        "datasets.utils": ds_utils,
        "datasets.imagenet": ds_img,
        "clip": clip_mod,
        "clip.simple_tokenizer": clip_tok,
        "cma": cma_mod,
        "wandb": wandb_mod,
        "functorch": ft_mod,
    }


class _QuadraticModel:
    """Deterministic quadratic loss L(w) = 0.5 * sum((w_mean - target)^2)."""

    def __init__(self, target: torch.Tensor) -> None:
        self.target = target

    def eval(self) -> None:
        return None

    def __call__(self, prompts, tokenized_prompts=None, input=None, target=None, train_features=None, train_labels=None):
        w = prompts.mean(dim=0) if prompts.ndim == 2 else prompts
        loss = 0.5 * ((w - self.target) ** 2).sum()
        return loss, w


class _DummyPromptLearner:
    def __init__(self, param: torch.Tensor, intrinsic_dim: int) -> None:
        self.input_param = torch.nn.Parameter(param.clone(), requires_grad=True)
        self.train_features = torch.zeros(1)
        self.train_labels = torch.zeros(1, dtype=torch.long)
        self.intrinsic_dim = intrinsic_dim

    def named_parameters(self):
        return [("input_param", self.input_param)]

    def __call__(self, trainer=None):
        return self.input_param, None


def test_c19_sharpzo_witness() -> None:
    import numpy as np

    np.random.seed(42)
    torch.manual_seed(42)
    verify_fixture_manifest(CASE_DIR)

    base_stubs = _make_stubs()
    utils_mod = import_fixture_module(FIXTURES / "utils.py", "utils", stubs=base_stubs)
    sharp_mod = import_fixture_module(
        FIXTURES / "main_sharpzo.py",
        "c19_main_sharpzo",
        stubs={**base_stubs, "utils": utils_mod},
    )

    launcher_src = (FIXTURES / "run_all_final_exps.sh").read_text(encoding="utf-8")
    launcher_disables_pruning = any(
        "--prompt_trainer zo " in ln and not ln.lstrip().startswith("#")
        for ln in launcher_src.splitlines()
    )
    assert launcher_disables_pruning

    eurosat_cfg = yaml.safe_load((FIXTURES / "dataset_configs/eurosat.yaml").read_text(encoding="utf-8"))
    popsize = int(eurosat_cfg["popsize"])
    assert popsize == 40

    # --- F1: Inverted Sparse ZO mask (ascending sort keeps bottom 10%) & z(|G|) negative scores ---
    d_stage2 = 20
    w_init = torch.linspace(0.2, 2.0, d_stage2, dtype=torch.float32)
    target2 = torch.zeros(d_stage2, dtype=torch.float32)
    # Give large weights a mix of small and large gradient magnitudes so |W|^2 * z(|G|) goes negative.
    grad_vec = torch.linspace(0.01, 2.0, d_stage2, dtype=torch.float32)
    # Place large weights at both small-grad and large-grad indices.
    w_f1 = torch.ones(d_stage2, dtype=torch.float32)
    w_f1[:4] = 3.0
    w_f1[-4:] = 3.0

    args_f1 = SimpleNamespace(
        zo_eps_cge=1e-4,
        zo_eps_rge=1e-3,
        zo_lr=0.1,
        num_pertub=1,
        prompt_trainer="zo-pruned",
        prune_ratio=0.1,
        prune_interval=200,
        change_point=100,
        intrinsic_dim=d_stage2,
        rho=0.1,
        smoothness_estimator="zo",
    )
    pl_f1 = _DummyPromptLearner(w_f1.clone(), d_stage2)
    trainer_f1 = sharp_mod.ZOTrainer(args=args_f1, model=_QuadraticModel(target2), prompt_learner=pl_f1)
    scores = trainer_f1._pruner_zero_score(w_f1, grad_vec)
    has_negative_scores = bool((scores < 0).any().item())
    assert has_negative_scores

    trainer_f1.named_parameters_to_optim = [("input_param", pl_f1.input_param)]
    trainer_f1.pruning_score = {"input_param": scores}
    trainer_f1.grad_tmp = {"input_param": torch.ones(d_stage2, dtype=torch.float32)}
    before_update = pl_f1.input_param.clone()
    trainer_f1.zo_update()
    updated_mask = (pl_f1.input_param - before_update).abs() > 1e-12
    updated_indices = sorted(torch.where(updated_mask)[0].tolist())
    top2_indices = sorted(torch.topk(scores, k=2, largest=True).indices.tolist())
    bottom2_indices = sorted(torch.topk(scores, k=2, largest=False).indices.tolist())
    assert updated_indices == bottom2_indices
    top2_overlap = len(set(updated_indices) & set(top2_indices))
    assert top2_overlap == 0

    # --- F2: Unzeroed infinite gradient accumulation in ZOTrainer.zo_step ---
    args_f2 = SimpleNamespace(
        zo_eps_cge=1e-4,
        zo_eps_rge=1e-3,
        zo_lr=1e-2,
        num_pertub=1,
        prompt_trainer="zo",
        prune_ratio=0.1,
        prune_interval=200,
        change_point=100,
        intrinsic_dim=d_stage2,
        rho=0.1,
        smoothness_estimator="zo",
    )
    pl_f2 = _DummyPromptLearner(w_init.clone(), d_stage2)
    trainer_f2 = sharp_mod.ZOTrainer(args=args_f2, model=_QuadraticModel(target2), prompt_learner=pl_f2)

    trainer_f2.zo_step(steps=101)
    grad_step1 = trainer_f2.grad_tmp["input_param"].clone()
    g1_norm = float(grad_step1.norm().item())
    assert g1_norm > 0.0

    # Capture what fresh step-2 estimate alone would be by running an isolated trainer from identical RNG & parameter state
    w_after_step1 = pl_f2.input_param.detach().clone()
    rng_state = torch.random.get_rng_state()
    import numpy as np

    np_state = np.random.get_state()
    trainer_f2.zo_step(steps=102)
    grad_tmp_after_step2 = trainer_f2.grad_tmp["input_param"].clone()

    torch.random.set_rng_state(rng_state)
    np.random.set_state(np_state)
    pl_fresh = _DummyPromptLearner(w_after_step1, d_stage2)
    trainer_fresh = sharp_mod.ZOTrainer(args=args_f2, model=_QuadraticModel(target2), prompt_learner=pl_fresh)
    trainer_fresh.zo_step(steps=102)
    grad_fresh_step2 = trainer_fresh.grad_tmp["input_param"].clone()

    residual_norm = float((grad_tmp_after_step2 - grad_fresh_step2).norm().item())
    exact_cum_err = float((grad_tmp_after_step2 - (grad_step1 + grad_fresh_step2)).abs().max().item())
    assert exact_cum_err < 1e-6
    assert abs(residual_norm - g1_norm) < 1e-5

    # --- F3: Stage-1 compute_eps norm shrunk by 1 / sqrt(40) ---
    d_stage1 = 8
    w_s1 = torch.arange(1, d_stage1 + 1, dtype=torch.float32).repeat(popsize, 1) * 0.25
    target1 = torch.zeros(d_stage1, dtype=torch.float32)
    args_f3 = SimpleNamespace(
        zo_eps_cge=1e-3,
        zo_eps_rge=1e-3,
        zo_lr=1e-2,
        num_pertub=1,
        prompt_trainer="zo",
        prune_ratio=0.1,
        prune_interval=200,
        change_point=100,
        intrinsic_dim=d_stage1,
        rho=0.1,
        smoothness_estimator="zo",
    )
    pl_f3 = _DummyPromptLearner(w_s1, d_stage1)
    model_f3 = _QuadraticModel(target1)
    trainer_f3 = sharp_mod.ZOTrainer(args=args_f3, model=model_f3, prompt_learner=pl_f3)
    eps_mat = utils_mod.compute_eps(args_f3, model_f3, pl_f3, trainer_f3)
    eps_vec = eps_mat.mean(dim=0)  # matches main_sharpzo.py:475
    eps_ratio = float(eps_vec.norm(p=2).item() / args_f3.rho)
    expected_ratio = 1.0 / math.sqrt(popsize)
    assert abs(eps_ratio - expected_ratio) < 1e-4

    # --- F4: Unused val_loader & in-loop test_features polling (main_sharpzo.py:410, 504) ---
    main_src = (FIXTURES / "main_sharpzo.py").read_text(encoding="utf-8")
    val_split_never_preloaded = 'pre_load_features(cfg, "val"' not in main_src
    test_preloaded = 'pre_load_features(cfg, "test"' in main_src
    test_split_polled_in_train_loop = (
        "evaluate_model(args, bb_clip, prompt_learner, test_features, test_labels)" in main_src
    )
    assert val_split_never_preloaded and test_preloaded and test_split_polled_in_train_loop

    observed = {
        "launcher_disables_sparse_zo": launcher_disables_pruning,
        "z_pruning_has_negative_scores": has_negative_scores,
        "zo_pruned_updated_indices": updated_indices,
        "zo_pruned_top2_indices": top2_indices,
        "zo_pruned_top2_overlap": top2_overlap,
        "grad_step1_norm": round(g1_norm, 6),
        "grad_tmp_residual_vs_fresh_step2": round(residual_norm, 6),
        "grad_tmp_exact_accumulation_err": round(exact_cum_err, 8),
        "stage1_eps_norm_over_rho": round(eps_ratio, 6),
        "stage1_expected_1_over_sqrt_40": round(expected_ratio, 6),
        "stage1_eps_norm_shrinkage_pct": round((1.0 - eps_ratio) * 100.0, 4),
        "val_split_never_preloaded": val_split_never_preloaded,
        "test_split_polled_in_train_loop": test_split_polled_in_train_loop,
    }
    assert_witness_output(CASE_DIR, observed)
