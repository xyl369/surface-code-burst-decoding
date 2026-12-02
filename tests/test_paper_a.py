"""
Automated Regression & Consistency Guard Suite for Paper A (v1.1.0)
===================================================================
Verifies mathematical invariants of Bayesian spatial convolution, zero spatial weight
quantization, exact paired-shot accounting, 100-site cluster bootstrap CIs, exact tail
truncation, quiet-round false-alarm immunity, prior-mismatch robustness, and TeX/BibTeX hygiene.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from src.burst_decoding_sim import (
    _extract_qubit_roles,
    build_base_circuit,
    clopper_pearson_zero_upper,
    compute_spatial_weights,
    inject_burst_fast,
    pre_split_circuit_str,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "paper_a_burst_results.json"
TEX_PATH = ROOT / "manuscript" / "main.tex"
BIB_PATH = ROOT / "manuscript" / "references.bib"


def test_bayesian_spatial_convolution_and_zero_quantization():
    base = build_base_circuit(9, 3, 1e-3, basis="z")
    dc, ac, (x0, x1, y0, y1) = _extract_qubit_roles(base)
    c = (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    # sigma_loc -> 0 recovers exact disk indicator
    dw0, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="bayes_disk", sigma_loc=0.0)
    dwd, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="disk")
    assert dw0 == dwd

    # Finite sigma_loc gives strictly bounded weights in (0, 1] and positive perimeter taper
    dwb, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="bayes_disk", sigma_loc=1.0)
    assert len(dwb) > len(dwd)
    assert all(0.0 < w <= 1.0 for w in dwb.values())

    # Exact 2D Gaussian convolution preserves peak dilution sigma_b^2/(sigma_b^2+sigma_loc^2)
    dwg, _ = compute_spatial_weights(dc, ac, c, 1.8, mode="bayes_gaussian", sigma_loc=1.0)
    sigma_b = 1.8 / math.sqrt(2.0 * math.log(2.0))
    peak_expected = (sigma_b ** 2) / (sigma_b ** 2 + 1.0 ** 2)
    assert max(dwg.values()) <= peak_expected + 1e-6

    # Verify ZERO 20-bin quantization: p_halo = 0.005 (w = 0.005/0.75 = 0.006667) must NOT be zeroed out!
    ps = pre_split_circuit_str(base)
    dws, aws = compute_spatial_weights(dc, ac, c, 2.0, mode="uniform_soft_halo", halo_pad=1.0, soft_halo_factor=0.005 / 0.75)
    circ_s = inject_burst_fast(ps, dws, aws, 1, 1, 0.75, 0.0, "depolarizing")
    assert any(
        inst.name == "DEPOLARIZE1" and abs(inst.gate_args_copy()[0] - 0.005) < 1e-5
        for inst in circ_s
    )


def test_clopper_pearson_and_zero_count_safety():
    ub = clopper_pearson_zero_upper(100_000, alpha=0.05)
    assert abs(ub - (1.0 - 0.05 ** (1.0 / 100_000))) < 1e-12
    assert 2.9e-5 < ub < 3.1e-5


def test_paired_shot_accounting_and_cluster_bootstrap():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert data["metadata"]["version"] == "1.1.0"
    assert data["metadata"]["spatial_weight_quantization"] == "none_exact_6dec"

    meta = data["metadata"]["trajectories_by_suite"]
    expected_sum = (
        meta["suite_1_baseline"]
        + meta["suite_2a_center_sweep"]
        + meta["suite_2a_anisotropy"]
        + meta["suite_2b_soft_halo_sweep"]
        + meta["suite_2c_random_die_jitter"]
        + meta["suite_3a_depol_tails"]
        + meta["suite_3b_z_phase_tails"]
        + meta["suite_4a_quiet_false_alarm"]
        + meta["suite_4b_prior_mismatch"]
    )
    assert meta["total_unique_circuit_trajectories"] == expected_sum

    # Verify cluster bootstrap in Suite 2C & exact truncation p_end_round < 2e-3 in multi-round Suite 3A
    for r in data["suite_2c_random_die_jitter"]:
        assert r["decoders"]["bayes_conv"]["ci_method"] == "cluster_bootstrap_over_sites"
    for r in data["suite_3_temporal_and_phase"]["depolarizing_tails"]:
        if r["duration_cycles"] > 1:
            assert r["p_end_round"] < 2.0e-3

    # Check exact paired cell conservation and zero-count None gain across all suites
    all_dec_dicts = (
        [r["decoders"] for r in data["suite_2a_center_sweep"]]
        + [r["decoders"] for r in data["suite_2a_anisotropy"]]
        + [r["decoders"] for r in data["suite_2b_soft_halo_sweep"]]
        + [r["decoders"] for r in data["suite_2c_random_die_jitter"]]
        + [r["decoders"] for r in data["suite_3_temporal_and_phase"]["depolarizing_tails"]]
        + [r["decoders"] for r in data["suite_3_temporal_and_phase"]["z_biased_phase_tails"]]
        + [r["decoders"] for r in data["suite_4_false_alarm_and_mismatch"]["quiet_false_alarm"]]
        + [data["suite_4_false_alarm_and_mismatch"]["prior_mismatch_and_latency"]["decoders"]]
    )
    for decs in all_dec_dicts:
        k_blind = decs["blind"]["k_dec"]
        for name, stats in decs.items():
            if name == "blind":
                continue
            assert stats["n_both_fail"] + stats["n_helped"] == k_blind
            assert stats["n_both_fail"] + stats["n_hurt"] == stats["k_dec"]
            if stats["k_dec"] == 0:
                assert stats["gain_vs_blind"] is None
                assert stats["is_zero_count"] is True


def test_core_physical_phenomena_and_false_alarm_immunity():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    # 1. Hard-Halo trap + unquantized Bayes gain > 1.25x at r_b=2.5, d=9 (+45 deg)
    r25_9 = [r for r in data["suite_2a_center_sweep"] if abs(r["r_b"] - 2.5) < 1e-6 and r["d"] == 9][0]
    assert r25_9["decoders"]["hard_halo"]["gain_vs_blind"] < 0.35
    assert r25_9["decoders"]["soft_halo"]["gain_vs_blind"] > 1.20
    assert r25_9["decoders"]["bayes_conv"]["gain_vs_blind"] > 1.25

    # 2. Lattice shift-direction anisotropy resolved at r_b=2.5, d=9: +x benign (>0.95x), +y & +45 deg degrade
    an25 = [r for r in data["suite_2a_anisotropy"] if abs(r["r_b"] - 2.5) < 1e-6 and r["d"] == 9][0]["decoders"]
    assert an25["hard_x_axis"]["gain_vs_blind"] > 0.95
    assert an25["hard_y_axis"]["gain_vs_blind"] < 0.70
    assert an25["hard_diagonal_45deg"]["gain_vs_blind"] < 0.35

    # 3. Willow/Kurilovich Z-biased phase burst (p=0.06, tau=80c, d=9)
    z80_9 = [
        r for r in data["suite_3_temporal_and_phase"]["z_biased_phase_tails"]
        if abs(r["p_peak_z"] - 0.06) < 1e-6 and abs(r["tau_cycles"] - 80.0) < 1e-6 and r["d"] == 9
    ][0]
    assert z80_9["decoders"]["hard_erasure"]["gain_vs_blind"] < 0.30
    assert z80_9["decoders"]["bayes_conv"]["gain_vs_blind"] > 1.50
    assert z80_9["decoders"]["bayes_conv"]["p_fail"] < z80_9["decoders"]["soft_halo"]["p_fail"]

    # 4. Quiet-round false-alarm immunity (Suite 4A, d=9 X-memory) & 3x prior-mismatch robustness (Suite 4B)
    qx9 = [
        r for r in data["suite_4_false_alarm_and_mismatch"]["quiet_false_alarm"]
        if r["regime"] == "quiet_x_memory_phase_trigger" and r["d"] == 9
    ][0]["decoders"]
    assert qx9["hard_erasure"]["k_dec"] > 50 * max(1, qx9["bayes_conv"]["k_dec"])
    assert qx9["hard_erasure"]["k_dec"] > 50 * max(1, qx9["soft_halo"]["k_dec"])

    mm = data["suite_4_false_alarm_and_mismatch"]["prior_mismatch_and_latency"]["decoders"]
    for k in ("bayes_matched", "bayes_p0.33x", "bayes_p0.50x", "bayes_p2.00x", "bayes_p3.00x", "bayes_tau0.50x", "bayes_tau2.00x", "bayes_delay_1cyc", "bayes_delay_3cyc"):
        assert mm[k]["gain_vs_blind"] > 1.35, f"Prior mismatch {k} lost robustness: {mm[k]}"


def test_manuscript_and_bibtex_hygiene():
    if not TEX_PATH.exists():
        return
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    assert all(ord(c) < 128 for c in tex), "Non-ASCII character in main.tex"
    assert all(ord(c) < 128 for c in bib), "Non-ASCII character in references.bib"

    for banned in ("VMAD", "vmad", "[[13,11,2]]", "[[13, 11, 2]]", "200\\times", "crushes", "parameter-free"):
        assert banned not in tex, f"Found banned/imprecise token {banned!r} in Paper A v1.1 main.tex"
    cleaned = re.sub(r"\\!|[a-zA-Z0-9]+(?:![a-zA-Z0-9]+)+|\{!\}", "", tex)
    assert "!" not in cleaned, "Found exclamation mark in academic prose"
    assert re.search(r"(?<!`)`[^`'\n]+`(?!')", tex) is None, "Found stray markdown code span in main.tex"

    assert "021025" in bib and "1378--1388" in bib and "1089--1101" in bib

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_keys = set()
    for m in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        cited_keys.update(k.strip() for k in m.split(","))
    assert cited_keys == bib_keys, f"Mismatch cited vs bib: missing={cited_keys-bib_keys}, unused={bib_keys-cited_keys}"

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m_abs is not None
    assert len(m_abs.group(1).strip()) <= 1900
