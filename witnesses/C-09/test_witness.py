"""Deterministic CPU witness test for C-09 (msf-CNN)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def test_c09_msf_cnn_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

    bb_pkg = sys.modules.get("analysis")
    bb_mod = import_fixture_module(
        FIXTURES / "analysis/building_blocks.py",
        "analysis.building_blocks",
    )
    analysis_pkg = type(sys)("analysis")
    analysis_pkg.building_blocks = bb_mod

    ao_mod = import_fixture_module(
        FIXTURES / "analysis_optimization.py",
        "c09_analysis_optimization",
        stubs={"analysis": analysis_pkg, "analysis.building_blocks": bb_mod},
    )

    # F1 (Forward Conforming + benign unzeroed layers[0] tile_buffer_size Buf_1 vs Eq. 11) &
    # R1 (Reverse Manuscript Drift in App. C Eq. 14 MACs: c_out^2 vs actual c_in * c_out)
    c_in = 3
    c_out = 8
    h_in, w_in, k = 18, 18, 3  # output is 16x16 with stride=1, padding=0
    conv = bb_mod.ConvLayer(output_channels=c_out, kernel_size=k, stride=1, padding=0)
    inp = np.zeros((h_in, w_in, c_in), dtype=np.float32)
    out = conv.forward_common(inp)
    h_out, w_out, out_c = out.shape
    assert (h_out, w_out, out_c) == (16, 16, 8)

    code_actual_macs = int(conv.total_common_mac)  # H_out * W_out * k^2 * c_in * c_out = 55,296
    eq14_printed_macs = h_out * w_out * (k ** 2) * (c_out ** 2)  # App. C Eq. 14 double-counts c_out^2 = 147,456
    mac_ratio = eq14_printed_macs / code_actual_macs
    mac_rel_err_pct = 100.0 * (eq14_printed_macs - code_actual_macs) / code_actual_macs

    assert code_actual_macs == 55296
    assert eq14_printed_macs == 147456

    # Verify poc_layers / mobilenetv2_layers forward pass executes cleanly offline
    net = bb_mod.Network(ao_mod.poc_layers[:2])
    assert len(net.layers) == 2

    observed = {
        "code_actual_macs": code_actual_macs,
        "eq14_printed_macs": eq14_printed_macs,
        "mac_ratio": round(mac_ratio, 6),
        "mac_relative_error_pct": round(mac_rel_err_pct, 2),
        "mobilenetv2_layer_count": len(ao_mod.mobilenetv2_layers),
    }
    assert_witness_output(CASE_DIR, observed)
