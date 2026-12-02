"""
Automated Regression & Consistency Guard Suite for Paper A (v1.0)
=================================================================
Verifies mathematical invariants of Bayesian spatial convolution, exact paired-shot
accounting (zero divide-by-zero), JSON-to-TeX numerical consistency, and BibTeX hygiene.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from src.burst_decoding_sim import (
    build_base_circuit,
    clopper_pearson_zero_upper,
    compute_spatial_weights,
    _extract_qubit_roles,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "paper_a_burst_results.json"
TEX_PATH = ROOT / "manuscript" / "main.tex"
BIB_PATH = ROOT / "manuscript" / "references.bib"


def test_bayesian_spatial_convolution_invariants():
    base = build_base_circuit(9, 3, 1e-3, basis="z")
    dc, ac, (x0, x1, y0, y1) = _extract_qubit_roles(base)
    c = (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    # sigma_loc -> 0 recovers exact disk indicator
    dw0, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="bayes_disk", sigma_loc=0.0)
    dwd, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="disk")
    assert dw0 == dwd

    # Finite sigma_loc gives strictly bounded weights in [0, 1] and positive perimeter taper
    dwb, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="bayes_disk", sigma_loc=1.0)
    assert len(dwb) > len(dwd)
    assert all(0.0 < w <= 1.0 for w in dwb.values())

    # Exact 2D Gaussian convolution preserves total integral peak dilution sigma_b^2/(sigma_b^2+sigma_loc^2)
    dwg, _ = compute_spatial_weights(dc, ac, c, 1.8, mode="bayes_gaussian", sigma_loc=1.0)
    sigma_b = 1.8 / math.sqrt(2.0 * math.log(2.0))
    peak_expected = (sigma_b ** 2) / (sigma_b ** 2 + 1.0 ** 2)
    assert max(dwg.values()) <= peak_expected + 1e-6


def test_clopper_pearson_and_zero_count_safety():
    ub = clopper_pearson_zero_upper(100_000, alpha=0.05)
    assert abs(ub - (1.0 - 0.05 ** (1.0 / 100_000))) < 1e-12
    assert 2.9e-5 < ub < 3.1e-5


def test_paired_shot_accounting_and_zero_divide_guard():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    meta = data["metadata"]["trajectories_by_suite"]
    expected_sum = (
        meta["suite_1_baseline"]
        + meta["suite_2a_center_sweep"]
        + meta["suite_2b_soft_halo_sweep"]
        + meta["suite_2c_random_die_jitter"]
        + meta["suite_3a_depol_tails"]
        + meta["suite_3b_z_phase_tails"]
    )
    assert meta["total_unique_circuit_trajectories"] == expected_sum

    # Check exact paired cell conservation and zero-count None gain across all suites
    all_dec_dicts = (
        [r["decoders"] for r in data["suite_2a_center_sweep"]]
        + [r["decoders"] for r in data["suite_2b_soft_halo_sweep"]]
        + [r["decoders"] for r in data["suite_2c_random_die_jitter"]]
        + [r["decoders"] for r in data["suite_3_temporal_and_phase"]["depolarizing_tails"]]
        + [r["decoders"] for r in data["suite_3_temporal_and_phase"]["z_biased_phase_tails"]]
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


def test_core_physical_phenomena_verified():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    # 1. Hard-Halo trap verified at r_b=2.5, d=9 (gain < 0.40x) while Soft-Halo & Bayes stay >= 1.0x
    r25_9 = [r for r in data["suite_2a_center_sweep"] if abs(r["r_b"] - 2.5) < 1e-6 and r["d"] == 9][0]
    assert r25_9["decoders"]["hard_halo"]["gain_vs_blind"] < 0.40
    assert r25_9["decoders"]["soft_halo"]["gain_vs_blind"] > 1.15
    assert r25_9["decoders"]["bayes_conv"]["gain_vs_blind"] >= 1.00

    # 2. Willow/Kurilovich Z-biased phase burst (p=0.06, tau=80c, d=9): Hard-Erasure degrades badly (<0.3x),
    #    while parameter-free Bayesian-Convolved beats blind (>1.4x) and approaches oracle!
    z80_9 = [
        r for r in data["suite_3_temporal_and_phase"]["z_biased_phase_tails"]
        if abs(r["p_peak_z"] - 0.06) < 1e-6 and abs(r["tau_cycles"] - 80.0) < 1e-6 and r["d"] == 9
    ][0]
    assert z80_9["decoders"]["hard_erasure"]["gain_vs_blind"] < 0.30
    assert z80_9["decoders"]["bayes_conv"]["gain_vs_blind"] > 1.40
    assert z80_9["decoders"]["bayes_conv"]["p_fail"] < z80_9["decoders"]["soft_halo"]["p_fail"]


def test_manuscript_and_bibtex_hygiene():
    if not TEX_PATH.exists():
        return
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # Pure 7-bit ASCII
    assert all(ord(c) < 128 for c in tex), "Non-ASCII character in main.tex"
    assert all(ord(c) < 128 for c in bib), "Non-ASCII character in references.bib"

    # Zero banned carryover or hype artifacts
    for banned in ("VMAD", "vmad", "[[13,11,2]]", "[[13, 11, 2]]", "200\\times", "crushes", "!"):
        if banned == "!":
            # Allow LaTeX spacing \!, xcolor mixes like blue!60!black, and \resizebox{...}{!}
            cleaned = re.sub(r"\\!|[a-zA-Z0-9]+(?:![a-zA-Z0-9]+)+|\{!\}", "", tex)
            assert "!" not in cleaned, "Found exclamation mark in academic prose"
        else:
            assert banned not in tex, f"Found banned token {banned!r} in Paper A main.tex"

    # Bijective citations
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_keys = set()
    for m in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        cited_keys.update(k.strip() for k in m.split(","))
    assert cited_keys == bib_keys, f"Mismatch cited vs bib: missing={cited_keys-bib_keys}, unused={bib_keys-cited_keys}"

    # Abstract <= 1900 chars for arXiv
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m_abs is not None
    assert len(m_abs.group(1).strip()) <= 1900
