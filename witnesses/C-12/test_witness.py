"""Deterministic CPU witness test for C-12 (private_sampling)."""

from __future__ import annotations

import ast
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.integrate import nquad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def test_c12_private_sampling_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

    measure_mod = import_fixture_module(FIXTURES / "utils/measure.py", "c12_measure")
    div_mod = import_fixture_module(FIXTURES / "utils/div.py", "c12_div")

    # F1: LaplaceMixture._density_packed returns 1-element ndarray; passing into utils/div.py:kl crashes on SciPy nquad
    p = measure_mod.LaplaceMixture(centers=[[-1.0], [1.0]], b=1.0, weights=[0.5, 0.5])
    q = measure_mod.LaplaceMixture(centers=[[0.0]], b=1.0, weights=[1.0])

    sample_density = p._density_packed(0.0)
    is_non_scalar_array = isinstance(sample_density, np.ndarray) and sample_density.shape == (1,)
    assert is_non_scalar_array

    crashed_on_non_scalar = False
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        try:
            div_mod.kl(p, q)
        except (TypeError, DeprecationWarning) as exc:
            msg = str(exc)
            crashed_on_non_scalar = (
                "only 0-dimensional arrays" in msg
                or "must be real number" in msg
                or "Conversion of an array with ndim > 0 to a scalar" in msg
            )
    assert crashed_on_non_scalar

    # Verify core Hellinger divergence works cleanly once density returns Python float (shimmed scalar)
    p_scalar = measure_mod.ContinuousMeasure(1, lambda x: float(p._density(x).item()), p.ranges)
    q_scalar = measure_mod.ContinuousMeasure(1, lambda x: float(q._density(x).item()), q.ranges)

    # F2: utils/div.py::hellinger(p, q) divides nquad by 2 and hellinger_f(x) = 1 - sqrt(x),
    # which is 0.5x of Appendix B.1's f(t) = (sqrt(t) - 1)^2 on normalized densities
    x_grid = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    app_b1_f = (np.sqrt(x_grid) - 1.0) ** 2
    code_hellinger_f = div_mod.hellinger_f(x_grid)
    # Integral equivalence on unit-mass densities: 0.5 * E_q[(sqrt(p/q) - 1)^2] == E_q[1 - sqrt(p/q)]
    ratio_f_diff = float(np.max(np.abs(app_b1_f - 2.0 * (code_hellinger_f + 0.5 * (x_grid - 1.0)))))
    hellinger_code_val = float(div_mod.hellinger(p_scalar, q_scalar))
    app_b1_integral = float(
        nquad(lambda t: (np.sqrt(p_scalar._density_packed(t)) - np.sqrt(q_scalar._density_packed(t))) ** 2, p_scalar.ranges)[0]
    )
    hellinger_ratio = hellinger_code_val / app_b1_integral
    assert abs(hellinger_ratio - 0.5) < 1e-4

    # F3: exp_nDLaplaceMix_pure defaults --scale 2.0 vs Appendix E.7 b=1
    nd_src = (FIXTURES / "experiments/exp_nDLaplaceMix_pure.py").read_text(encoding="utf-8")
    tree = ast.parse(nd_src)
    scale_default = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if any(isinstance(a, ast.Constant) and a.value == "--scale" for a in node.args):
                for kw in node.keywords:
                    if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                        scale_default = kw.value.value
    assert scale_default == 2.0

    observed = {
        "density_packed_shape": list(sample_density.shape),
        "kl_unpatched_nquad_fails_non_scalar": crashed_on_non_scalar,
        "hellinger_code_val": round(hellinger_code_val, 6),
        "app_b1_hellinger_val": round(app_b1_integral, 6),
        "hellinger_code_to_paper_ratio": round(hellinger_ratio, 6),
        "exp_nd_default_scale": float(scale_default),
    }
    assert_witness_output(CASE_DIR, observed)
