"""
Automated Regression & Consistency Guard Suite for Paper A (v1.3.0)
===================================================================
Verifies mathematical invariants of Bayesian spatial convolution, zero spatial weight
quantization, exact paired-shot accounting, cluster bootstrap CIs, exact tail truncation,
quiet-round false-alarm immunity, prior-mismatch robustness, blind end-to-end two-pass
MAP localization (Suite 4C), Suite 5 streaming/correlated controls, repository metadata,
and clean Physical Review prose / BibTeX hygiene.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from src.burst_decoding_sim import (
    _extract_qubit_roles,
    build_base_circuit,
    clopper_pearson_upper,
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

    dw0, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="bayes_disk", sigma_loc=0.0)
    dwd, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="disk")
    assert dw0 == dwd

    dwb, _ = compute_spatial_weights(dc, ac, c, 2.0, mode="bayes_disk", sigma_loc=1.0)
    assert len(dwb) > len(dwd)
    assert all(0.0 < w <= 1.0 for w in dwb.values())

    dwg, _ = compute_spatial_weights(dc, ac, c, 1.8, mode="bayes_gaussian", sigma_loc=1.0)
    sigma_b = 1.8 / math.sqrt(2.0 * math.log(2.0))
    peak_expected = (sigma_b ** 2) / (sigma_b ** 2 + 1.0 ** 2)
    assert max(dwg.values()) <= peak_expected + 1e-6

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
    assert abs(clopper_pearson_upper(0, 40_000, alpha=0.05) - clopper_pearson_zero_upper(40_000, alpha=0.05)) < 1e-12
    assert 1.54e-4 < clopper_pearson_upper(3, 50_000, alpha=0.05) < 1.56e-4


def test_paired_shot_accounting_and_cluster_bootstrap():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert data["metadata"]["version"] == "1.3.0"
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
        + meta["suite_4c_blind_end_to_end"]
        + meta["suite_5_verification_controls"]
    )
    assert meta["total_unique_circuit_trajectories"] == expected_sum

    dec_meta = data["metadata"]["decoder_evaluations_by_suite"]
    expected_dec = sum(v for k, v in dec_meta.items() if k != "total_decoder_evaluations")
    assert dec_meta["total_decoder_evaluations"] == expected_dec == meta["total_decoder_evaluations"]

    # Verify Suite 2C shares exact same 100 random sites & blind/oracle counts across sigma_loc at r_b = 3.0
    for d in (7, 9, 11):
        sub = [r for r in data["suite_2c_random_die_jitter"] if abs(r["r_b"] - 3.0) < 1e-6 and r["d"] == d]
        assert len(sub) == 3
        assert len({r["decoders"]["blind"]["k_dec"] for r in sub}) == 1
        assert len({r["decoders"]["oracle"]["k_dec"] for r in sub}) == 1

    # Verify Suite 4B uses matched R = 128 rounds
    assert data["suite_4_false_alarm_and_mismatch"]["prior_mismatch_and_latency"]["rounds"] == 128

    for r in data["suite_2c_random_die_jitter"]:
        assert r["decoders"]["bayes_conv"]["ci_method"] == "cluster_bootstrap_over_sites"
    for r in data["suite_3_temporal_and_phase"]["depolarizing_tails"]:
        if r["duration_cycles"] > 1:
            assert r["p_end_round"] < 2.0e-3

    s5 = data["suite_5_verification_controls"]
    all_dec_dicts = (
        [r["decoders"] for r in data["suite_2a_center_sweep"]]
        + [r["decoders"] for r in data["suite_2a_anisotropy"]]
        + [r["decoders"] for r in data["suite_2b_soft_halo_sweep"]]
        + [r["decoders"] for r in data["suite_2c_random_die_jitter"]]
        + [r["decoders"] for r in data["suite_3_temporal_and_phase"]["depolarizing_tails"]]
        + [r["decoders"] for r in data["suite_3_temporal_and_phase"]["z_biased_phase_tails"]]
        + [r["decoders"] for r in data["suite_4_false_alarm_and_mismatch"]["quiet_false_alarm"]]
        + [data["suite_4_false_alarm_and_mismatch"]["prior_mismatch_and_latency"]["decoders"]]
        + [
            data["suite_4c_end_to_end"]["z_disk_end_to_end"]["decoders"],
            data["suite_4c_end_to_end"]["x_phase_end_to_end"]["decoders"],
            s5["class1_correlated_and_jensen"]["decoders"],
            s5["class3_jensen_edge_marginal"]["decoders"],
            s5["class3_full_tail_truncation"]["decoders"],
            s5["sliding_window_streaming"]["decoders"],
        ]
    )
    for decs in all_dec_dicts:
        k_blind = decs["blind"]["k_dec"]
        for name, stats in decs.items():
            assert "cp_ub95" in stats
            if name == "blind":
                continue
            assert stats["n_both_fail"] + stats["n_helped"] == k_blind
            assert stats["n_both_fail"] + stats["n_hurt"] == stats["k_dec"]
            if stats["k_dec"] == 0:
                assert stats["gain_vs_blind"] is None
                assert stats["is_zero_count"] is True


def test_core_physical_phenomena_and_end_to_end_localization():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    r25_9 = [r for r in data["suite_2a_center_sweep"] if abs(r["r_b"] - 2.5) < 1e-6 and r["d"] == 9][0]
    assert r25_9["decoders"]["hard_halo"]["gain_vs_blind"] < 0.35
    assert r25_9["decoders"]["soft_halo"]["gain_vs_blind"] > 1.20
    assert r25_9["decoders"]["bayes_conv"]["gain_vs_blind"] > 1.25

    # Verify +y < +x strictly across all 3 Suite 2A-Aniso rows
    for row in data["suite_2a_anisotropy"]:
        decs = row["decoders"]
        assert decs["hard_y_axis"]["gain_vs_blind"] < decs["hard_x_axis"]["gain_vs_blind"]

    # Suite 4C: Blind end-to-end trigger + quiet-FA selection bias + high-specificity & capped MAP
    s4c_z = data["suite_4c_end_to_end"]["z_disk_end_to_end"]
    assert s4c_z["quiet_calibration_shots"] == 500_000
    assert s4c_z["quiet_fa_rate"] < 2e-3
    assert s4c_z["high_specificity_quiet_fa_ub95"] < 1.0e-5
    assert s4c_z["quiet_fa_decoder_failures"]["e2e_twopass_map"] == 0
    assert s4c_z["quiet_fa_decoder_failures"]["e2e_twopass_map_capped"] == 0
    assert s4c_z["quiet_fa_decoder_failures"]["e2e_hard"] > 5
    assert s4c_z["empirical_sigma_map_aq"] < s4c_z["empirical_sigma_centroid_aq"]
    assert s4c_z["decoders"]["e2e_twopass_map"]["gain_vs_blind"] > s4c_z["decoders"]["e2e_centroid_bayes"]["gain_vs_blind"] > 1.15
    assert s4c_z["decoders"]["e2e_twopass_map_hith"]["gain_vs_blind"] > 1.80
    assert s4c_z["decoders"]["e2e_hard"]["gain_vs_blind"] < 0.50

    s4c_x = data["suite_4c_end_to_end"]["x_phase_end_to_end"]
    assert s4c_x["quiet_calibration_shots"] == 100_000
    assert s4c_x["quiet_fa_rate"] < 2e-3
    assert s4c_x["quiet_fa_decoder_failures"]["e2e_twopass_map"] == 0
    assert s4c_x["decoders"]["e2e_twopass_map"]["gain_vs_blind"] > 1.25
    assert s4c_x["decoders"]["e2e_twopass_map_hith"]["gain_vs_blind"] > 1.20
    assert s4c_x["decoders"]["e2e_hard"]["gain_vs_blind"] < 0.50

    # Suite 5: Streaming sliding-window & correlated-matching controls
    s5 = data["suite_5_verification_controls"]
    assert s5["class1_correlated_and_jensen"]["bayes_corr_vs_blind_corr"]["gain_vs_blind"] > 1.20
    assert s5["sliding_window_streaming"]["sliding_bayes_vs_sliding_blind"]["gain_vs_blind"] > 1.60


def test_manuscript_and_bibtex_hygiene():
    if not TEX_PATH.exists():
        return
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    assert all(ord(c) < 128 for c in tex), "Non-ASCII character in main.tex"
    assert all(ord(c) < 128 for c in bib), "Non-ASCII character in references.bib"

    # Ban deprecated tokens, statistical overclaims, and AI-style rhetorical crutches
    for banned in (
        "VMAD", "vmad", "[[13,11,2]]", "[[13, 11, 2]]", "200\\times", "crushes",
        "parameter-free", "tuning-free", "hyperparameter-free", "1{,}831\\times",
        "Crucially", "Worse still", "Notice that", "stark contrast", "forensic", "crisp",
        "six-decimal", "zero coarse", "same directional ordering",
    ):
        assert banned not in tex, f"Found banned/imprecise token {banned!r} in Paper A main.tex"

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
    abs_txt = m_abs.group(1).strip()
    assert len(abs_txt) <= 1920
    assert "horizontally ($x_{\\min}$ to $x_{\\max}$)" in tex
    assert "Data and Code Availability" in tex
    assert "https://github.com/xyl369/surface-code-burst-decoding" in tex
    assert "10.5281/zenodo.24884881" in tex


def test_repository_metadata_and_release_integrity():
    zenodo_meta = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert zenodo_meta["version"] == "1.3.0"
    assert zenodo_meta["license"] == "MIT"

    cff_txt = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'version: "1.3.0"' in cff_txt
    assert 'doi: "10.5281/zenodo.24884881"' in cff_txt
    assert "https://github.com/xyl369/surface-code-burst-decoding" in cff_txt

    # Ensure zero machine-specific hardcoded paths in src/ (cross-machine reproducibility)
    for py_file in sorted((ROOT / "src").glob("*.py")):
        src_txt = py_file.read_text(encoding="utf-8")
        assert "/Users/" not in src_txt and "/home/" not in src_txt, f"Hardcoded local path in {py_file.name}"

    sums_path = ROOT / "dist" / "SHA256SUMS.txt"
    if sums_path.exists():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected_hash, filename = line.split(None, 1)
            target = ROOT / "dist" / filename.strip()
            assert target.exists(), f"Missing release artifact: {filename}"
            actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual_hash == expected_hash, f"SHA-256 mismatch for {filename}"
