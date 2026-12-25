"""Section 4.1 (Shared wiring): Cross-model edge agreement, containment, and path overlap.

Reproduces:
- Main Table `tab:edge-path-agreement` (edge Jaccard vs. rewired control, path Jaccard
  vs. rewired control, sign agreement vs. marginal chance, attribution weight Pearson r)
- Appendix Table `tab:appendix:edge-containment` (edge counts, paths found in partner,
  attribution mass on shared edges, Jaccard ceiling)
- Appendix Figure `fig:appendix:edge-attribution` (decile-stratified edge sharing)

Usage:
    python -m experiments.edge_and_path_agreement --mode edges --circuit-root ... --output-dir ...
    python -m experiments.edge_and_path_agreement --mode containment --circuit-root ... --output-dir ...
    python -m experiments.edge_and_path_agreement --mode paths --circuit-root ... --edge-root ... --output-dir ...
    python -m experiments.edge_and_path_agreement --mode extract-per-image-edges --circuit-dir ... --output-dir ...
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from uc.circuits.class_circuits import build_class_circuit, load_merged_circuit
from uc.circuits.graph import AttributionGraphBuilder
from uc.clt.adapter import SingleCLTAdapter
from uc.clt.training import load_universal_clt
from torch.utils.data import DataLoader, Subset
from uc.data.datasets import (
    class_names_from_metadata,
    dataset_name_from_metadata,
    load_dataset,
)
from uc.paths import circuit_root as default_circuit_root, data_root, results_root
from uc.registry import PAIR_ORDER, PAIR_REGISTRY, canonical_run_tag

N_NULL_EDGES = 100
N_BINS = 10
N_NULL_PATHS = 5
N_NULL_WEIGHT_R = 20

DATASET_SETTINGS = [
    ("stl10", "STL10"),
    ("imagenet100", "ImageNet-100"),
]


def _short_ds_key(dataset: str) -> str:
    return "in100" if dataset == "imagenet100" else dataset


def shared_node_rewire(edges, srcs_by_layer, tgts_by_layer, rng):
    """Randomly rewire edges among shared nodes, preserving per-(src_layer, tgt_layer) counts."""
    strata = defaultdict(int)
    for edge in edges:
        strata[(edge[0], edge[2])] += 1
    rewired = set()
    for (src_layer, tgt_layer), count in strata.items():
        sources, targets = srcs_by_layer.get(src_layer), tgts_by_layer.get(tgt_layer)
        if not sources or not targets:
            continue
        rewired.update(
            (src_layer, int(src_feat), tgt_layer, int(tgt_feat))
            for src_feat, tgt_feat in zip(rng.choice(sources, count), rng.choice(targets, count))
        )
    return rewired


def degree_rewire(edges, rng):
    """Degree-preserving configuration-model rewire within each (src_layer, tgt_layer) stratum."""
    strata = defaultdict(list)
    for edge in edges:
        strata[(edge[0], edge[2])].append(edge)
    rewired = set()
    for (src_layer, tgt_layer), group in strata.items():
        targets = np.array([edge[3] for edge in group])
        rng.shuffle(targets)
        rewired.update(
            (src_layer, edge[1], tgt_layer, int(tgt_feat))
            for edge, tgt_feat in zip(group, targets)
        )
    return rewired


def _jaccard(set_a: set, set_b: set) -> float:
    return len(set_a & set_b) / len(set_a | set_b) if (set_a or set_b) else float("nan")


def analyse_shared_node_edges(circ_dir: Path, pair: str, n_null: int = N_NULL_EDGES):
    """Compute shared-node edge Jaccard, rewired/degree nulls, sign agreement, and decile curves."""
    meta = torch.load(circ_dir / "universal_metadata.pt", weights_only=False)
    universal_dim, model_names = meta["universal_dim"], meta["model_names"]
    rng = np.random.default_rng(0)
    rows, curves, signs = [], [], []

    for path_a in sorted((circ_dir / model_names[0]).glob("class_*.pt")):
        if path_a.name.endswith("_per_image.pt"):
            continue
        path_b = circ_dir / model_names[1] / path_a.name
        if not path_b.exists():
            continue
        merged_a = load_merged_circuit(str(path_a))[0]
        merged_b = load_merged_circuit(str(path_b))[0]
        shared_nodes = (
            {
                (layer, feat)
                for layer, feats in merged_a.circuit.features.items()
                for feat in feats
                if feat < universal_dim
            }
            & {
                (layer, feat)
                for layer, feats in merged_b.circuit.features.items()
                for feat in feats
                if feat < universal_dim
            }
        )
        if len(shared_nodes) < 20:
            continue

        def restrict_edges(merged):
            return {
                edge: merged.edge_sums[edge] / max(merged.edge_counts[edge], 1)
                for edge in merged.edge_sums
                if (edge[0], edge[1]) in shared_nodes and (edge[2], edge[3]) in shared_nodes
            }

        weights_a, weights_b = restrict_edges(merged_a), restrict_edges(merged_b)
        edges_a, edges_b = set(weights_a), set(weights_b)
        if len(edges_a) < 50 or len(edges_b) < 50:
            continue

        by_layer = defaultdict(list)
        for layer, feat in shared_nodes:
            by_layer[layer].append(feat)
        rewired_nulls = [
            shared_node_rewire(list(edges_b), by_layer, by_layer, rng)
            for _ in range(n_null)
        ]
        observed = _jaccard(edges_a, edges_b)
        rows.append(
            {
                "obs": observed,
                "null": float(np.mean([_jaccard(edges_a, null_edges) for null_edges in rewired_nulls])),
                "deg": float(
                    np.mean(
                        [_jaccard(edges_a, degree_rewire(list(edges_b), rng)) for _ in range(20)]
                    )
                ),
            }
        )

        shared_nonzero = [
            edge for edge in edges_a & edges_b if weights_a[edge] != 0 and weights_b[edge] != 0
        ]
        if len(shared_nonzero) >= 50:
            agree = float(
                np.mean(
                    np.sign([weights_a[edge] for edge in shared_nonzero])
                    == np.sign([weights_b[edge] for edge in shared_nonzero])
                )
            )
            pos_rate_a = float(np.mean(np.array(list(weights_a.values())) > 0))
            pos_rate_b = float(np.mean(np.array(list(weights_b.values())) > 0))
            signs.append((agree, pos_rate_a * pos_rate_b + (1 - pos_rate_a) * (1 - pos_rate_b)))

        larger_weights, smaller_edges = (
            (weights_a, edges_b) if len(weights_a) >= len(weights_b) else (weights_b, edges_a)
        )
        smaller_nulls = (
            rewired_nulls
            if smaller_edges is edges_b
            else [shared_node_rewire(list(edges_a), by_layer, by_layer, rng) for _ in range(10)]
        )
        ranked_items = sorted(larger_weights.items(), key=lambda kv: abs(kv[1]))
        obs_curve, null_curve = [], []
        for bin_indices in np.array_split(np.arange(len(ranked_items)), N_BINS):
            bin_keys = [ranked_items[idx][0] for idx in bin_indices]
            obs_curve.append(np.mean([key in smaller_edges for key in bin_keys]))
            null_curve.append(
                np.mean([[key in null_set for key in bin_keys] for null_set in smaller_nulls[:10]])
            )
        curves.append((obs_curve, null_curve))

    return rows, curves, signs


def compute_edge_agreement_all(circ_root: Path, output_dir: Path) -> Tuple[dict, dict]:
    """Run shared-node edge agreement + decile curves across all paper pairs and datasets."""
    agreement_json: Dict[str, dict] = {}
    decile_json: Dict[str, dict] = {}

    for ds, ds_label in DATASET_SETTINGS:
        ds_short = _short_ds_key(ds)
        for pair in PAIR_ORDER:
            circ_dir = circ_root / canonical_run_tag(pair, ds)
            if not circ_dir.exists():
                print(f"  [missing] {circ_dir}")
                continue
            rows, curves, signs = analyse_shared_node_edges(circ_dir, pair)
            m = lambda k: float(np.mean([r[k] for r in rows]))
            sa = float(np.mean([x[0] for x in signs])) if signs else float("nan")
            sc = float(np.mean([x[1] for x in signs])) if signs else float("nan")
            pair_label = PAIR_REGISTRY[pair]["label"]
            agreement_json[f"{ds_label}|{pair_label}"] = {
                "observed": m("obs"),
                "rewired_null": m("null"),
                "degree_preserving_null": m("deg"),
                "ratio": m("obs") / m("null"),
                "sign_observed": sa,
                "sign_chance": sc,
            }
            decile_json[f"{ds_short}|{pair}"] = {
                "obs": list(map(float, np.mean([c[0] for c in curves], axis=0))),
                "null": list(map(float, np.mean([c[1] for c in curves], axis=0))),
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "shared_node_agreement.json").write_text(
        json.dumps(agreement_json, indent=2)
    )
    (output_dir / "attribution_sharing.json").write_text(
        json.dumps(decile_json, indent=2)
    )
    return agreement_json, decile_json


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compute_edge_weight_null_all(
    circ_root: Path, output_dir: Path, n_null: int = N_NULL_WEIGHT_R
) -> dict:
    """Compute signed attribution-weight Pearson r on shared universal edges and its rewired null."""
    out: Dict[str, dict] = {}
    for ds, _ in DATASET_SETTINGS:
        ds_short = _short_ds_key(ds)
        for pair in PAIR_ORDER:
            suffix = PAIR_REGISTRY[pair]["dir_suffix"]
            circ_dir = circ_root / canonical_run_tag(pair, ds)
            if not circ_dir.exists():
                continue
            meta = torch.load(circ_dir / "universal_metadata.pt", weights_only=False)
            U, names = meta["universal_dim"], meta["model_names"]
            rng = np.random.default_rng(0)
            obs_rs, null_rs = [], []

            for fa in sorted((circ_dir / names[0]).glob("class_*.pt")):
                if fa.name.endswith("_per_image.pt"):
                    continue
                fb = circ_dir / names[1] / fa.name
                if not fb.exists():
                    continue
                ma = load_merged_circuit(str(fa))[0]
                mb = load_merged_circuit(str(fb))[0]
                wa = {
                    k: ma.edge_sums[k] / max(ma.edge_counts[k], 1)
                    for k in ma.edge_sums
                    if k[1] < U and k[3] < U
                }
                wb = {
                    k: mb.edge_sums[k] / max(mb.edge_counts[k], 1)
                    for k in mb.edge_sums
                    if k[1] < U and k[3] < U
                }
                sh = sorted(set(wa) & set(wb))
                if len(sh) >= 3:
                    na = np.linalg.norm(np.fromiter(wa.values(), float)) or 1.0
                    nb = np.linalg.norm(np.fromiter(wb.values(), float)) or 1.0
                    xs = np.array([wa[k] / na for k in sh])
                    ys = np.array([wb[k] / nb for k in sh])
                    r_obs = _pearson_r(xs, ys)
                    if not np.isnan(r_obs):
                        obs_rs.append(r_obs)

                S = (
                    {(l, f) for l, ff in ma.circuit.features.items() for f in ff if f < U}
                    & {(l, f) for l, ff in mb.circuit.features.items() for f in ff if f < U}
                )
                by_layer = defaultdict(list)
                for (l, f) in S:
                    by_layer[l].append(f)
                strata = defaultdict(list)
                for e, w in wb.items():
                    if (e[0], e[1]) in S and (e[2], e[3]) in S:
                        strata[(e[0], e[2])].append(w)
                for _ in range(n_null):
                    rewired_w = {}
                    for (sl, tl), ws in strata.items():
                        src, tgt = by_layer.get(sl), by_layer.get(tl)
                        if not src or not tgt:
                            continue
                        for a, b, w in zip(
                            rng.choice(src, len(ws)), rng.choice(tgt, len(ws)), ws
                        ):
                            rewired_w[(sl, int(a), tl, int(b))] = w
                    sh_n = [k for k in wa if k in rewired_w]
                    if len(sh_n) >= 3:
                        rn = _pearson_r(
                            np.array([wa[k] for k in sh_n]),
                            np.array([rewired_w[k] for k in sh_n]),
                        )
                        if not np.isnan(rn):
                            null_rs.append(rn)

            out[f"{ds_short}|{suffix}"] = {
                "observed_r_mean": float(np.mean(obs_rs)) if obs_rs else float("nan"),
                "null_r_mean": float(np.mean(null_rs)) if null_rs else float("nan"),
                "null_r_abs_max": float(np.max(np.abs(null_rs))) if null_rs else float("nan"),
                "n_classes": len(obs_rs),
                "n_null_samples": len(null_rs),
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "weight_null_100c.json").write_text(json.dumps(out, indent=2))
    return out


def compute_edge_containment_all(circ_root: Path, output_dir: Path) -> dict:
    """Compute Jaccard ceiling, edge counts, and shared-edge attribution mass share."""
    out: Dict[str, dict] = {}
    for ds, _ in DATASET_SETTINGS:
        ds_short = _short_ds_key(ds)
        for pair in PAIR_ORDER:
            suffix = PAIR_REGISTRY[pair]["dir_suffix"]
            cd = circ_root / canonical_run_tag(pair, ds)
            if not cd.exists():
                continue
            meta = torch.load(cd / "universal_metadata.pt", weights_only=False)
            U, names = meta["universal_dim"], meta["model_names"]
            rows = []
            for fa in sorted((cd / names[0]).glob("class_*.pt")):
                if fa.name.endswith("_per_image.pt"):
                    continue
                fb = cd / names[1] / fa.name
                if not fb.exists():
                    continue
                ma = load_merged_circuit(str(fa))[0]
                mb = load_merged_circuit(str(fb))[0]
                S = (
                    {(l, f) for l, ff in ma.circuit.features.items() for f in ff if f < U}
                    & {(l, f) for l, ff in mb.circuit.features.items() for f in ff if f < U}
                )
                if len(S) < 20:
                    continue

                def restrict(m):
                    return {
                        k: m.edge_sums[k] / max(m.edge_counts[k], 1)
                        for k in m.edge_sums
                        if (k[0], k[1]) in S and (k[2], k[3]) in S
                    }

                wa, wb = restrict(ma), restrict(mb)
                ea, eb = set(wa), set(wb)
                if len(ea) < 50 or len(eb) < 50:
                    continue
                sh = ea & eb
                rows.append(
                    dict(
                        n_a=len(ea),
                        n_b=len(eb),
                        n_shared=len(sh),
                        ceiling=min(len(ea), len(eb)) / max(len(ea), len(eb)),
                        jaccard=len(sh) / len(ea | eb),
                        containment=len(sh) / min(len(ea), len(eb)),
                        mass_a=sum(abs(wa[k]) for k in sh) / sum(abs(v) for v in wa.values()),
                        mass_b=sum(abs(wb[k]) for k in sh) / sum(abs(v) for v in wb.values()),
                    )
                )
            m = lambda k: float(np.mean([r[k] for r in rows]))
            out[f"{ds_short}|{suffix}"] = {
                "model_names": names,
                "n_classes": len(rows),
                "mean_edges_a": m("n_a"),
                "mean_edges_b": m("n_b"),
                "mean_shared_edges": m("n_shared"),
                "jaccard_ceiling": m("ceiling"),
                "jaccard": m("jaccard"),
                "containment": m("containment"),
                "mass_share_a": m("mass_a"),
                "mass_share_b": m("mass_b"),
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "containment.json").write_text(json.dumps(out, indent=2))
    return out


# ============================================================================
# Per-image path overlap
# ============================================================================


def _restrict_per_image(rec, S):
    edges = {
        (k[0], k[1], k[2], k[3])
        for k in rec["feature_edges"]
        if (k[0], k[1]) in S and (k[2], k[3]) in S
    }
    assert all(k[2] > k[0] for k in edges), "same/backward-layer edge breaks DP order"
    logit = {(k[0], k[1]) for k in rec["logit_edges"] if (k[0], k[1]) in S}
    return edges, logit


def _count_paths(nodes, edges, logit_srcs, starts):
    out = defaultdict(list)
    for (sl, sf, tl, tf) in edges:
        out[(sl, sf)].append((tl, tf))
    paths = defaultdict(int)
    for s in starts:
        paths[s] += 1
    for v in sorted(nodes):
        if paths[v] == 0:
            continue
        for w in out[v]:
            paths[w] += paths[v]
    return sum(paths[v] for v in logit_srcs if paths[v] > 0)


def _frac(num, den):
    return float(num / den) if den > 0 else float("nan")


def _image_path_stats(ea, la, eb, lb, S, rng=None, n_null: int = N_NULL_PATHS):
    union_edges = ea | eb
    starts = S - {(tl, tf) for (_, _, tl, tf) in union_edges}
    common_e, common_l = ea & eb, la & lb
    pa = _count_paths(S, ea, la, starts)
    pb = _count_paths(S, eb, lb, starts)
    pc = _count_paths(S, common_e, common_l, starts)
    row = {"paths_a": pa, "paths_b": pb, "common": pc}
    if rng is not None and pa > 0 and pb > 0:
        nulls = []
        by_layer = defaultdict(list)
        for (l, f) in S:
            by_layer[l].append(f)
        strata = defaultdict(int)
        for (sl, _, tl, _) in eb:
            strata[(sl, tl)] += 1
        for _ in range(n_null):
            reb = set()
            for (sl, tl), n in strata.items():
                src, tgt = by_layer.get(sl), by_layer.get(tl)
                if not src or not tgt:
                    continue
                reb.update(
                    (sl, int(a), tl, int(b))
                    for a, b in zip(rng.choice(src, n), rng.choice(tgt, n))
                )
            pcn = _count_paths(S, ea & reb, common_l, starts)
            pbn = _count_paths(S, reb, lb, starts)
            nulls.append(_frac(pcn, pa + pbn - pcn))
        row["null_jaccard"] = float(np.mean(nulls)) if nulls else float("nan")
    return row


def _shared_nodes_per_image(rec_a, rec_b, U):
    sa = {(l, f) for l, ff in rec_a["features"].items() for f in ff if f < U}
    sb = {(l, f) for l, ff in rec_b["features"].items() for f in ff if f < U}
    return sa & sb


def _summarize_path_rows(rows):
    j = [_frac(r["common"], r["paths_a"] + r["paths_b"] - r["common"]) for r in rows]
    ra = [_frac(r["common"], r["paths_a"]) for r in rows]
    rb = [_frac(r["common"], r["paths_b"]) for r in rows]
    ok = [x for x in j if not np.isnan(x)]
    return {
        "n": len(rows),
        "n_valid": len(ok),
        "path_jaccard": float(np.mean(ok)) if ok else float("nan"),
        "recall_a_in_b": float(np.nanmean(ra)) if rows else float("nan"),
        "recall_b_in_a": float(np.nanmean(rb)) if rows else float("nan"),
    }


def analyse_path_overlap(circ_dir: Path, edge_dir: Path) -> dict:
    """Compute exact source-to-logit path overlap for one pair from saved per-image edge files."""
    meta = torch.load(circ_dir / "universal_metadata.pt", weights_only=False)
    U, names = meta["universal_dim"], meta["model_names"]
    rng = np.random.default_rng(0)
    cross_cls, within_cls, null_cls = [], [], []

    for fa in sorted((edge_dir / names[0]).glob("class_*_edges.pt")):
        fb = edge_dir / names[1] / fa.name
        if not fb.exists():
            continue
        da = torch.load(fa, weights_only=False)
        db = torch.load(fb, weights_only=False)
        assert da["image_indices"] == db["image_indices"], f"unmatched images: {fa.name}"
        cross, within, nulls = [], [], []
        A, B = da["per_image"], db["per_image"]
        for ra, rb in zip(A, B):
            S = _shared_nodes_per_image(ra, rb, U)
            if len(S) < 5:
                continue
            ea, la = _restrict_per_image(ra, S)
            eb, lb = _restrict_per_image(rb, S)
            if not (la and lb):
                continue
            row = _image_path_stats(ea, la, eb, lb, S, rng=rng)
            cross.append(row)
            if "null_jaccard" in row:
                nulls.append(row["null_jaccard"])
        for recs in (A, B):
            for r1, r2 in zip(recs, recs[1:]):
                S = _shared_nodes_per_image(r1, r2, U)
                if len(S) < 5:
                    continue
                e1, l1 = _restrict_per_image(r1, S)
                e2, l2 = _restrict_per_image(r2, S)
                if l1 and l2:
                    within.append(_image_path_stats(e1, l1, e2, l2, S))
        if cross:
            cross_cls.append(_summarize_path_rows(cross))
            null_cls.append(float(np.nanmean(nulls)) if nulls else float("nan"))
        if within:
            within_cls.append(_summarize_path_rows(within))

    agg = lambda rows, k: float(np.nanmean([r[k] for r in rows])) if rows else float("nan")
    return {
        "n_classes": len(cross_cls),
        "cross_model": {
            k: agg(cross_cls, k) for k in ("path_jaccard", "recall_a_in_b", "recall_b_in_a")
        },
        "within_model_ceiling": {
            k: agg(within_cls, k) for k in ("path_jaccard", "recall_a_in_b", "recall_b_in_a")
        },
        "rewired_null_jaccard": float(np.nanmean(null_cls)) if null_cls else float("nan"),
        "model_names": names,
    }


def compute_path_overlap_all(circ_root: Path, edge_root: Path, output_dir: Path) -> dict:
    """Compute path overlap JSON across all paper pairs and datasets."""
    out: Dict[str, dict] = {}
    for ds, _ in DATASET_SETTINGS:
        ds_short = _short_ds_key(ds)
        for pair in PAIR_ORDER:
            suffix = PAIR_REGISTRY[pair]["dir_suffix"]
            circ_name = canonical_run_tag(pair, ds)
            if not (edge_root / circ_name).exists():
                print(f"  [missing] {edge_root / circ_name}")
                continue
            out[f"{ds_short}|{suffix}"] = analyse_path_overlap(
                circ_root / circ_name, edge_root / circ_name
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "path_overlap.json").write_text(json.dumps(out, indent=2))
    return out


# ============================================================================
# Stage-1 GPU extraction of per-image edge files (for path overlap)
# ============================================================================


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def extract_per_image_edges(
    circuit_dir: Path,
    output_dir: Path,
    n_images: int = 20,
    build_split: Optional[str] = None,
    classes: Optional[List[int]] = None,
    node_threshold: float = 0.8,
    edge_threshold: float = 0.98,
    device: str = "cuda",
    dataset_path: Optional[str] = None,
    skip_existing: bool = False,
    batch_size: int = 8,
    graph_batch_size: int = 32,
) -> None:
    """Extract and save pruned per-image feature and logit edges for matched build images."""
    meta = torch.load(circuit_dir / "universal_metadata.pt", weights_only=False)
    model_names = meta["model_names"]
    dataset_name = dataset_name_from_metadata(meta)
    class_names = class_names_from_metadata(meta)
    resolved_split = build_split or meta.get("build_split", "train")
    n_build = meta.get("n_build_images", n_images)
    merge_threshold = meta.get("threshold", 0.0)
    target_classes = classes if classes is not None else list(range(len(class_names)))

    universal_clt, _ = load_universal_clt(
        meta["checkpoint_path"], meta["model_configs"], device=device
    )
    universal_clt.remove_hooks()

    ds_root = dataset_path or str(data_root())
    out_root = output_dir / circuit_dir.name
    out_root.mkdir(parents=True, exist_ok=True)

    for model_name in model_names:
        model_dir = out_root / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        preprocess = universal_clt.preprocess_transforms[model_name]
        dataset = load_dataset(
            dataset_name, root=ds_root, split=resolved_split, download=False, transform=preprocess
        )
        adapter = SingleCLTAdapter(universal_clt, model_name)
        adapter.eval()
        builder = AttributionGraphBuilder(adapter.vision_model, adapter)

        labels = getattr(dataset, "targets", None)
        if labels is None:
            labels = getattr(dataset, "labels", None)
        if labels is None:
            labels = [label for _, label in dataset]

        for cls_idx in target_classes:
            cls_name = class_names[cls_idx]
            out_path = model_dir / f"class_{cls_idx}_{cls_name}_edges.pt"
            if skip_existing and out_path.exists():
                continue

            class_indices = [idx for idx, label in enumerate(labels) if int(label) == cls_idx]
            build_indices = class_indices[:n_build][:n_images]
            loader = DataLoader(Subset(dataset, build_indices), batch_size=batch_size, shuffle=False)

            _, results = build_class_circuit(
                builder=builder,
                dataloader=loader,
                target_class=cls_idx,
                node_threshold=node_threshold,
                edge_threshold=edge_threshold,
                merge_threshold=merge_threshold,
                device=device,
                verbose=False,
                keep_all_graphs=False,
                max_feature_nodes=500,
                batch_size=graph_batch_size,
                extract_edges=True,
            )
            assert len(results) == len(build_indices), (
                f"Expected {len(build_indices)} circuits, got {len(results)}"
            )
            per_image = [
                {
                    "dataset_index": int(build_indices[res.image_idx]),
                    "features": {
                        int(layer): sorted(int(feat) for feat in feats)
                        for layer, feats in res.circuit.features.items()
                    },
                    "feature_edges": dict(res.edges.feature_edges) if res.edges else {},
                    "logit_edges": dict(res.edges.logit_edges) if res.edges else {},
                }
                for res in results
            ]
            _atomic_torch_save(
                {"image_indices": [int(idx) for idx in build_indices], "per_image": per_image},
                out_path,
            )
        adapter.remove_hooks()
        del adapter, builder, dataset
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 4.1 edge and path agreement analysis.")
    parser.add_argument(
        "--mode",
        choices=["edges", "weight-null", "containment", "paths", "extract-per-image-edges"],
        default="edges",
    )
    parser.add_argument("--circuit-root", type=str, default=str(default_circuit_root()))
    parser.add_argument("--circuit-dir", type=str, default=None)
    parser.add_argument(
        "--edge-root",
        type=str,
        default=str(results_root() / "edge_and_path" / "per_image_edges"),
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--n-images", type=int, default=20)
    parser.add_argument("--build-split", type=str, default=None)
    parser.add_argument("--classes", type=int, nargs="+", default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    default_out = (
        results_root() / "edge_and_path" / "per_image_edges"
        if args.mode == "extract-per-image-edges"
        else results_root() / "edge_and_path"
    )
    out_dir = Path(args.output_dir) if args.output_dir else default_out
    if args.mode == "edges":
        compute_edge_agreement_all(Path(args.circuit_root), out_dir)
    elif args.mode == "weight-null":
        compute_edge_weight_null_all(Path(args.circuit_root), out_dir)
    elif args.mode == "containment":
        compute_edge_containment_all(Path(args.circuit_root), out_dir)
    elif args.mode == "paths":
        compute_path_overlap_all(Path(args.circuit_root), Path(args.edge_root), out_dir)
    elif args.mode == "extract-per-image-edges":
        if not args.circuit_dir:
            parser.error("--circuit-dir is required for --mode extract-per-image-edges")
        extract_per_image_edges(
            circuit_dir=Path(args.circuit_dir),
            output_dir=out_dir,
            n_images=args.n_images,
            build_split=args.build_split,
            classes=args.classes,
            device=args.device,
            dataset_path=args.dataset_path,
            skip_existing=args.skip_existing,
        )


if __name__ == "__main__":
    main()
