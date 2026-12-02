"""
Paired-Shot Stim + PyMatching Simulator for Spatiotemporally Correlated Error Bursts
under Imperfect Localization in Rotated Surface Codes (Paper A, v1.1.0)
====================================================================================

Strict design principles (APS Phys. Rev. A / IEEE QCE referee standard):
  1. STRICT PAIRED SHOTS & CLUSTER BOOTSTRAP: Every parameter point samples ONE batch of
     syndrome/observable realizations from the true circuit and decodes those EXACT SAME
     shots across all candidate decoders simultaneously. Random-site sweeps (Suite 2C)
     additionally compute 100-site cluster bootstrap confidence intervals to capture
     spatial site-to-site variance across the rotated surface-code patch.
  2. ZERO SPATIAL WEIGHT QUANTIZATION & ZERO DIVIDE-BY-ZERO: Qubit burst weights are
     injected at full 6-decimal continuous precision (eliminating coarse bin rounding).
     Whenever k = 0 failures occur in N shots, point gain is reported as None alongside
     the exact one-sided 95% Clopper-Pearson upper bound p_hi = 1 - 0.05^(1/N).
  3. FULL 2025-2026 FRONTIER BURST PHYSICS + FALSE-ALARM & MISMATCH ROBUSTNESS:
     - Suite 1: Baseline uncorrelated calibration (both Z-memory and X-memory).
     - Suite 2A (+ Anisotropy): Single-round maximal depolarizing disks (p_core = 0.75)
       under exact |delta_r| = 1.0 a_q shift (+45 deg diagonal vs. +x and +y lattice axes),
       resolving rotated-surface-code boundary percolation anisotropy.
     - Suite 2B: Continuous Soft-Halo LLR weight optimality sweep (U-curve).
     - Suite 2C: 100 random 2D die impacts + isotropic Gaussian localization jitter.
     - Suite 3A: Multi-round Ta/Al depolarizing tails (1.1-33 us, Li et al. 2025) with
       exact truncation p_dep(t) < 2e-3.
     - Suite 3B: Post-gap-engineering Willow/Kurilovich-2026 localized (~25-30 qubit)
       Z-biased phase bursts (rotated_memory_x, tau = 33-396 us, p_peak = 0.04-0.09).
     - Suite 4A & 4B: Quiet-round false-alarm immunity (answering Kim 2026, arXiv:2611.14583)
       and robustness to 0.33x-3.0x prior amplitude/decay miscalibration & 1-3 cycle
       onset detection latency.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymatching
import stim
from scipy.stats import ncx2


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Exact Wilson score 95% CI: returns (p_hat, ci_lo, ci_hi)."""
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return p, max(0.0, center - half), min(1.0, center + half)


def clopper_pearson_zero_upper(n: int, alpha: float = 0.05) -> float:
    """Exact one-sided 95% CL upper bound when k = 0 failures in n shots: 1 - alpha^(1/n)."""
    return float(1.0 - (alpha ** (1.0 / n))) if n > 0 else 1.0


def paired_gain_stats(
    fail_blind: np.ndarray,
    fail_dec: np.ndarray,
    n_boot: int = 2000,
    seed: int = 12345,
) -> Dict:
    """Exact paired statistics comparing Burst-Blind vs. candidate decoder on identical shots."""
    n = int(len(fail_blind))
    k_b = int(np.sum(fail_blind))
    k_d = int(np.sum(fail_dec))
    n_helped = int(np.sum(fail_blind & (~fail_dec)))
    n_hurt = int(np.sum((~fail_blind) & fail_dec))
    n_both = int(np.sum(fail_blind & fail_dec))

    p_b, p_b_lo, p_b_hi = wilson_ci(k_b, n)
    p_d, p_d_lo, p_d_hi = wilson_ci(k_d, n)
    cp_hi_d = clopper_pearson_zero_upper(n) if k_d == 0 else p_d_hi

    if k_d == 0:
        gain_pt = None
        gain_lo = float(p_b_lo / cp_hi_d) if (k_b > 0 and cp_hi_d > 0) else 0.0
        gain_hi = None
    elif k_b == 0:
        gain_pt = 0.0
        gain_lo = 0.0
        gain_hi = float(clopper_pearson_zero_upper(n) / max(p_d_lo, 1e-12))
    else:
        gain_pt = float(k_b / k_d)
        if k_d >= 5 and k_b >= 5:
            rng = np.random.default_rng(seed)
            n_none = n - n_both - n_helped - n_hurt
            probs = np.array([n_both, n_helped, n_hurt, n_none], dtype=float) / n
            draws = rng.multinomial(n, probs, size=n_boot)
            kb_s = draws[:, 0] + draws[:, 1]
            kd_s = draws[:, 0] + draws[:, 2]
            valid = kd_s > 0
            if np.sum(valid) >= int(0.95 * n_boot):
                ratios = kb_s[valid] / kd_s[valid]
                gain_lo = float(np.percentile(ratios, 2.5))
                gain_hi = float(np.percentile(ratios, 97.5))
            else:
                gain_lo = float(p_b_lo / max(p_d_hi, 1e-12))
                gain_hi = float(p_b_hi / max(p_d_lo, 1e-12))
        else:
            gain_lo = float(p_b_lo / max(p_d_hi, 1e-12))
            gain_hi = float(p_b_hi / max(p_d_lo, 1e-12)) if p_d_lo > 0 else None

    return {
        "shots": n,
        "k_dec": k_d,
        "p_fail": p_d,
        "p_fail_lo": p_d_lo,
        "p_fail_hi": cp_hi_d if k_d == 0 else p_d_hi,
        "is_zero_count": (k_d == 0),
        "n_helped": n_helped,
        "n_hurt": n_hurt,
        "n_both_fail": n_both,
        "gain_vs_blind": gain_pt,
        "gain_ci_lo": gain_lo,
        "gain_ci_hi": gain_hi,
    }


def cluster_paired_gain_stats(
    site_blind_masks: List[np.ndarray],
    site_dec_masks: List[np.ndarray],
    n_boot: int = 4000,
    seed: int = 24680,
) -> Dict:
    """
    Site-level cluster bootstrap + exact shot-level discordance accounting for Suite 2C
    (resamples M = len(site_blind_masks) 2D impact sites with replacement).
    """
    full_b = np.concatenate(site_blind_masks)
    full_d = np.concatenate(site_dec_masks)
    base = paired_gain_stats(full_b, full_d, n_boot=2000, seed=seed)
    shot_ci = [base["gain_ci_lo"], base["gain_ci_hi"]]

    m_sites = len(site_blind_masks)
    kb_sites = np.array([int(np.sum(x)) for x in site_blind_masks], dtype=float)
    kd_sites = np.array([int(np.sum(x)) for x in site_dec_masks], dtype=float)
    k_b_tot = int(np.sum(kb_sites))
    k_d_tot = int(np.sum(kd_sites))

    if k_d_tot >= 5 and k_b_tot >= 5 and m_sites >= 10:
        rng = np.random.default_rng(seed + 77)
        idx = rng.integers(0, m_sites, size=(n_boot, m_sites))
        kb_draw = np.sum(kb_sites[idx], axis=1)
        kd_draw = np.sum(kd_sites[idx], axis=1)
        valid = kd_draw > 0
        if np.sum(valid) >= int(0.95 * n_boot):
            ratios = kb_draw[valid] / kd_draw[valid]
            base["gain_ci_lo"] = float(np.percentile(ratios, 2.5))
            base["gain_ci_hi"] = float(np.percentile(ratios, 97.5))
    base["shot_bootstrap_ci"] = shot_ci
    base["ci_method"] = "cluster_bootstrap_over_sites"
    return base


# ---------------------------------------------------------------------------
# Fast O(R) Circuit Construction & Exact-Weight Spatiotemporal Burst Injection
# ---------------------------------------------------------------------------

def _extract_qubit_roles(
    circuit: stim.Circuit,
) -> Tuple[Dict[int, Tuple[float, float]], Dict[int, Tuple[float, float]], Tuple[float, float, float, float]]:
    coords = circuit.get_final_qubit_coordinates()
    data_set = set()
    for inst in reversed(list(circuit)):
        if inst.name in ("M", "MZ", "MX"):
            data_set = {t.value for t in inst.targets_copy() if t.is_qubit_target}
            break
    anc_set = set()
    for inst in circuit:
        if inst.name in ("MR", "MRZ", "MRX"):
            anc_set.update(t.value for t in inst.targets_copy() if t.is_qubit_target)

    data_coords = {q: (float(coords[q][0]), float(coords[q][1])) for q in sorted(data_set) if q in coords}
    anc_coords = {q: (float(coords[q][0]), float(coords[q][1])) for q in sorted(anc_set) if q in coords}
    xs = [xy[0] for xy in data_coords.values()]
    ys = [xy[1] for xy in data_coords.values()]
    return data_coords, anc_coords, (min(xs), max(xs), min(ys), max(ys))


def build_base_circuit(distance: int, rounds: int, p_phys: float, basis: str = "z") -> stim.Circuit:
    task = "surface_code:rotated_memory_z" if basis == "z" else "surface_code:rotated_memory_x"
    return stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p_phys,
        after_reset_flip_probability=p_phys,
        before_measure_flip_probability=p_phys,
        before_round_data_depolarization=p_phys,
    ).flattened()


def pre_split_circuit_str(base_circuit: stim.Circuit) -> Tuple[List[str], List[str], str]:
    """O(R) pre-split of unrolled Stim circuit into string blocks between MR instructions."""
    chunks: List[str] = []
    mrs: List[str] = []
    cur: List[str] = []
    for inst in base_circuit:
        if inst.name in ("MR", "MRZ", "MRX"):
            chunks.append("\n".join(cur))
            mrs.append(str(inst))
            cur = []
        else:
            cur.append(str(inst))
    return chunks, mrs, "\n".join(cur)


def compute_spatial_weights(
    data_coords: Dict[int, Tuple[float, float]],
    anc_coords: Dict[int, Tuple[float, float]],
    center_xy: Tuple[float, float],
    r_b: float,
    mode: str = "disk",
    sigma_loc: float = 0.0,
    halo_pad: float = 0.0,
    soft_halo_factor: Optional[float] = None,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Per-qubit spatial burst amplitude weights w_q in [0, 1] (a_q = 2.0 Stim units)."""
    cx, cy = center_xy
    sigma_b = r_b / math.sqrt(2.0 * math.log(2.0)) if r_b > 0 else 0.5

    def _eval(coords: Dict[int, Tuple[float, float]]) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for q, (x, y) in coords.items():
            dist_aq = math.hypot(x - cx, y - cy) / 2.0
            if mode == "disk":
                w = 1.0 if dist_aq <= r_b + 1e-9 else 0.0
            elif mode == "gaussian":
                w = math.exp(-0.5 * (dist_aq / sigma_b) ** 2) if dist_aq <= 3.5 * sigma_b else 0.0
            elif mode == "hard_halo":
                w = 1.0 if dist_aq <= (r_b + halo_pad) + 1e-9 else 0.0
            elif mode == "uniform_soft_halo":
                w = float(soft_halo_factor if soft_halo_factor is not None else 0.15) if dist_aq <= (r_b + halo_pad) + 1e-9 else 0.0
            elif mode == "bayes_disk":
                if sigma_loc <= 1e-9:
                    w = 1.0 if dist_aq <= r_b + 1e-9 else 0.0
                elif dist_aq <= r_b + 4.0 * sigma_loc:
                    w = float(ncx2.cdf((r_b / sigma_loc) ** 2, df=2.0, nc=(dist_aq / sigma_loc) ** 2))
                else:
                    w = 0.0
            elif mode == "bayes_gaussian":
                s2 = sigma_b ** 2 + sigma_loc ** 2
                if dist_aq <= 4.0 * math.sqrt(s2):
                    w = float((sigma_b ** 2 / s2) * math.exp(-0.5 * (dist_aq ** 2) / s2))
                else:
                    w = 0.0
            else:
                raise ValueError(f"Unknown spatial mode: {mode}")
            if w >= 1e-4:
                out[q] = min(1.0, max(0.0, w))
        return out

    return _eval(data_coords), _eval(anc_coords)


def inject_burst_fast(
    pre_str: Tuple[List[str], List[str], str],
    data_weights: Dict[int, float],
    anc_weights: Dict[int, float],
    burst_start_round: int,
    burst_duration_rounds: int,
    p_peak: float,
    tau_rounds: float = 0.0,
    noise_type: str = "depolarizing",
    z_bias_x_frac: float = 0.05,
) -> stim.Circuit:
    """
    Fast O(R) string-assembled burst injection into pre-split Stim circuits at full
    6-decimal spatial weight precision (ZERO coarse bin quantization).
    """
    def _grp(wmap: Dict[int, float]) -> List[Tuple[float, str]]:
        exact_groups: Dict[float, List[int]] = {}
        for q, w in wmap.items():
            wk = round(float(w), 6)
            if wk >= 1e-4:
                exact_groups.setdefault(wk, []).append(q)
        return [(wk, " ".join(str(q) for q in sorted(qs))) for wk, qs in sorted(exact_groups.items())]

    dg = _grp(data_weights)
    ag = _grp(anc_weights)
    chunks, mrs, tail = pre_str
    parts: List[str] = []
    for mr_round, (ch, mr) in enumerate(zip(chunks, mrs)):
        if ch:
            parts.append(ch)
        if burst_start_round <= mr_round < burst_start_round + burst_duration_rounds:
            k = mr_round - burst_start_round
            decay = 1.0 if tau_rounds <= 0.0 else math.exp(-k / tau_rounds)
            p_round = p_peak * decay

            anc_scale = (2.0 / 3.0) if noise_type == "depolarizing" else 0.35
            for w, qstr in ag:
                p_m = min(0.4999, anc_scale * p_round * w)
                if p_m > 1e-6:
                    parts.append(f"X_ERROR({p_m:.6f}) {qstr}")
            parts.append(mr)
            for w, qstr in dg:
                if noise_type == "depolarizing":
                    p_d = min(0.7499, p_round * w)
                    if p_d > 1e-6:
                        parts.append(f"DEPOLARIZE1({p_d:.6f}) {qstr}")
                else:
                    p_z = min(0.4999, p_round * w)
                    p_x = min(0.4999, z_bias_x_frac * p_round * w)
                    if p_z > 1e-6:
                        parts.append(f"Z_ERROR({p_z:.6f}) {qstr}")
                    if p_x > 1e-6:
                        parts.append(f"X_ERROR({p_x:.6f}) {qstr}")
            for w, qstr in ag:
                p_m = min(0.4999, anc_scale * p_round * w)
                if p_m > 1e-6:
                    parts.append(f"X_ERROR({p_m:.6f}) {qstr}")
        else:
            parts.append(mr)
    if tail:
        parts.append(tail)
    return stim.Circuit("\n".join(parts))


def make_matcher(circuit: stim.Circuit) -> pymatching.Matching:
    dem = circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


def eval_paired_decoders(
    true_circuit: stim.Circuit,
    decoders: Dict[str, pymatching.Matching],
    shots: int,
    seed: int,
) -> Dict[str, Dict]:
    sampler = true_circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    obs_flat = obs[:, 0]

    fail_masks: Dict[str, np.ndarray] = {}
    for name, matcher in decoders.items():
        preds = matcher.decode_batch(dets)[:, 0]
        fail_masks[name] = (preds != obs_flat)

    blind_mask = fail_masks["blind"]
    k_b = int(np.sum(blind_mask))
    p_b, p_b_lo, p_b_hi = wilson_ci(k_b, shots)
    results: Dict[str, Dict] = {
        "blind": {
            "shots": shots,
            "k_dec": k_b,
            "p_fail": p_b,
            "p_fail_lo": p_b_lo,
            "p_fail_hi": clopper_pearson_zero_upper(shots) if k_b == 0 else p_b_hi,
            "is_zero_count": (k_b == 0),
            "gain_vs_blind": 1.0,
            "gain_ci_lo": 1.0,
            "gain_ci_hi": 1.0,
        }
    }
    for name, mask in fail_masks.items():
        if name == "blind":
            continue
        results[name] = paired_gain_stats(blind_mask, mask, seed=seed + 997)
    return results


# ---------------------------------------------------------------------------
# Suite 1: Baseline Calibration (Z-Memory & X-Memory)
# ---------------------------------------------------------------------------

def run_suite_1_baseline() -> Dict:
    print("[Suite 1] Baseline uncorrelated calibration (Z-memory & X-memory)...", flush=True)
    records = []
    fits = {}
    for basis in ("z", "x"):
        p_grid = [1.0e-3, 2.0e-3, 3.0e-3, 5.0e-3] if basis == "z" else [1.0e-3, 5.0e-3]
        for p_phys in p_grid:
            fit_ds, fit_y, fit_w = [], [], []
            for d in [3, 5, 7, 9]:
                shots = 600_000 if (p_phys == 1.0e-3 and d == 7 and basis == "z") else (
                    300_000 if (p_phys == 1.0e-3 and d in (7, 9)) else 80_000
                )
                circ = build_base_circuit(d, d, p_phys, basis=basis)
                m = make_matcher(circ)
                seed = 10000 + (0 if basis == "z" else 5000) + int(p_phys * 1e6) * 31 + d
                dets, obs = circ.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
                errs = int(np.sum(m.decode_batch(dets)[:, 0] != obs[:, 0]))
                p_tot, p_lo, p_hi = wilson_ci(errs, shots)
                p_hi_use = clopper_pearson_zero_upper(shots) if errs == 0 else p_hi
                eps = 0.5 * (1.0 - (1.0 - 2.0 * min(p_tot, 0.4999)) ** (1.0 / d))
                eps_lo = 0.5 * (1.0 - (1.0 - 2.0 * min(p_lo, 0.4999)) ** (1.0 / d))
                eps_hi = 0.5 * (1.0 - (1.0 - 2.0 * min(p_hi_use, 0.4999)) ** (1.0 / d))
                records.append({
                    "basis": basis, "p_phys": p_phys, "d": d, "rounds": d,
                    "shots": shots, "errors": errs, "is_upper_bound": errs < 5,
                    "eps_per_round": eps, "eps_ci_lo": eps_lo, "eps_ci_hi": eps_hi,
                })
                if errs >= 10:
                    fit_ds.append(d)
                    fit_y.append(math.log(eps))
                    fit_w.append(float(errs))
            if len(fit_ds) >= 2:
                x = np.array(fit_ds, dtype=float)
                y = np.array(fit_y, dtype=float)
                w = np.array(fit_w, dtype=float)
                W = np.sum(w)
                xbar = np.sum(w * x) / W
                ybar = np.sum(w * y) / W
                sxx = np.sum(w * (x - xbar) ** 2)
                slope = float(np.sum(w * (x - xbar) * (y - ybar)) / sxx)
                intercept = float(ybar - slope * xbar)
                lam = math.exp(-2.0 * slope)
                lam_se = 2.0 * lam * math.sqrt(1.0 / sxx)
                a0 = math.exp(intercept - slope)
                fits[f"{basis}_{p_phys:.1e}"] = {
                    "basis": basis, "p_phys": p_phys,
                    "Lambda": lam, "Lambda_se": lam_se, "A0": a0, "n_fit_pts": len(fit_ds),
                }
                print(f"  basis={basis} p={p_phys:.1e}: Lambda={lam:.2f} +/- {lam_se:.2f}", flush=True)
    return {"records": records, "fits": fits}


# ---------------------------------------------------------------------------
# Suite 2A: Single-Round Maximal Depolarizing Bursts (Exact +45 deg 1.0 a_q + Anisotropy)
# ---------------------------------------------------------------------------

def run_suite_2a_center_sweep() -> Tuple[List[Dict], List[Dict]]:
    print("[Suite 2A] Paired single-round spatial sweep (5 decoders, exact |dr|=1.0 a_q +45 deg)...", flush=True)
    p_phys = 1.0e-3
    p_core = 0.75
    diag_step = math.sqrt(2.0)  # Stim units: hypot(sqrt(2), sqrt(2)) / 2 = 1.000000 a_q exact
    shift_stim = (diag_step, diag_step)
    sigma_loc = 1.0
    rows = []

    for r_b in [1.5, 2.0, 2.5, 3.0]:
        for d in [5, 7, 9, 11, 13, 15]:
            if r_b == 1.5 and d > 11:
                continue
            if r_b == 2.0 and d > 13:
                continue
            shots = 100_000 if d >= 11 else 60_000
            base = build_base_circuit(d, d, p_phys, basis="z")
            ps = pre_split_circuit_str(base)
            data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
            c_true = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
            c_est = (c_true[0] + shift_stim[0], c_true[1] + shift_stim[1])
            r0 = d // 2

            dw_t, aw_t = compute_spatial_weights(data_c, anc_c, c_true, r_b, mode="disk")
            true_c = inject_burst_fast(ps, dw_t, aw_t, r0, 1, p_core, 0.0, "depolarizing")
            dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="hard_halo", halo_pad=1.0)
            dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="uniform_soft_halo", halo_pad=1.0, soft_halo_factor=0.12)
            dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_disk", sigma_loc=sigma_loc)

            decs = {
                "blind": make_matcher(base),
                "oracle": make_matcher(true_c),
                "hard_halo": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, 1, p_core, 0.0, "depolarizing")),
                "soft_halo": make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, 1, p_core, 0.0, "depolarizing")),
                "bayes_conv": make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, 1, p_core, 0.0, "depolarizing")),
            }
            res = eval_paired_decoders(true_c, decs, shots=shots, seed=20000 + int(r_b * 100) * 100 + d)
            rows.append({
                "r_b": r_b, "d": d, "rounds": d, "p_phys": p_phys, "p_core": p_core,
                "shift_direction": "diagonal_45deg",
                "shift_vec_aq": [round(1.0 / math.sqrt(2.0), 6), round(1.0 / math.sqrt(2.0), 6)],
                "shift_aq": 1.0,
                "sigma_loc_aq": sigma_loc,
                "n_hit_data": len(dw_t), "n_hit_anc": len(aw_t),
                "decoders": res,
            })
            def _fg(rec):
                return f"{rec['gain_vs_blind']:.2f}x" if rec["gain_vs_blind"] is not None else f">{rec['gain_ci_lo']:.1f}x"
            print(f"  r_b={r_b:.1f}, d={d:2d}: blind={res['blind']['k_dec']:5d}, "
                  f"hard={res['hard_halo']['k_dec']:5d} ({_fg(res['hard_halo'])}) | "
                  f"soft={res['soft_halo']['k_dec']:5d} ({_fg(res['soft_halo'])}) | "
                  f"bayes={res['bayes_conv']['k_dec']:5d} ({_fg(res['bayes_conv'])}) | "
                  f"oracle={res['oracle']['k_dec']:5d} ({_fg(res['oracle'])})", flush=True)

    print("[Suite 2A-Anisotropy] Lattice shift-direction comparison (+x vs +y vs +45 deg, |dr|=1.0 a_q)...", flush=True)
    aniso_rows = []
    directions = [
        ("x_axis", (2.0, 0.0)),
        ("y_axis", (0.0, 2.0)),
        ("diagonal_45deg", (diag_step, diag_step)),
    ]
    for r_b, d in [(1.5, 7), (2.0, 9), (2.5, 9)]:
        shots = 80_000
        base = build_base_circuit(d, d, p_phys, basis="z")
        ps = pre_split_circuit_str(base)
        data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
        c_true = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
        r0 = d // 2
        dw_t, aw_t = compute_spatial_weights(data_c, anc_c, c_true, r_b, mode="disk")
        true_c = inject_burst_fast(ps, dw_t, aw_t, r0, 1, p_core, 0.0, "depolarizing")
        decs = {"blind": make_matcher(base), "oracle": make_matcher(true_c)}
        dir_meta = {}
        for dname, (sx, sy) in directions:
            c_est = (c_true[0] + sx, c_true[1] + sy)
            dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="hard_halo", halo_pad=1.0)
            dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="uniform_soft_halo", halo_pad=1.0, soft_halo_factor=0.12)
            dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_disk", sigma_loc=1.0)
            decs[f"hard_{dname}"] = make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, 1, p_core, 0.0, "depolarizing"))
            decs[f"soft_{dname}"] = make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, 1, p_core, 0.0, "depolarizing"))
            decs[f"bayes_{dname}"] = make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, 1, p_core, 0.0, "depolarizing"))
            dir_meta[dname] = {"n_halo_data": len(dw_h), "n_halo_anc": len(aw_h)}
        res = eval_paired_decoders(true_c, decs, shots=shots, seed=28000 + int(r_b * 10) * 100 + d)
        aniso_rows.append({
            "r_b": r_b, "d": d, "shots": shots, "shift_aq": 1.0,
            "direction_halo_footprints": dir_meta, "decoders": res,
        })
        print(f"  Aniso r_b={r_b:.1f}, d={d}: blind={res['blind']['k_dec']} | "
              f"hard(+x)={res['hard_x_axis']['k_dec']} ({res['hard_x_axis']['gain_vs_blind']:.2f}x), "
              f"hard(+y)={res['hard_y_axis']['k_dec']} ({res['hard_y_axis']['gain_vs_blind']:.2f}x), "
              f"hard(+45)={res['hard_diagonal_45deg']['k_dec']} ({res['hard_diagonal_45deg']['gain_vs_blind']:.2f}x) | "
              f"bayes(+x/+y/+45)={res['bayes_x_axis']['gain_vs_blind']:.2f}x/"
              f"{res['bayes_y_axis']['gain_vs_blind']:.2f}x/{res['bayes_diagonal_45deg']['gain_vs_blind']:.2f}x", flush=True)
    return rows, aniso_rows


# ---------------------------------------------------------------------------
# Suite 2B: Soft-Halo LLR Weight Optimality Sweep (Exact Continuous Weights)
# ---------------------------------------------------------------------------

def run_suite_2b_soft_halo_sweep() -> List[Dict]:
    print("[Suite 2B] Soft-Halo prior weight p_halo optimality sweep (unquantized)...", flush=True)
    p_phys = 1.0e-3
    p_core = 0.75
    p_dep_grid = [0.005, 0.015, 0.03, 0.06, 0.10, 0.15, 0.25, 0.40, 0.55, 0.75]
    configs = [
        {"label": "r_b=2.0, d=9, |dr|=1.0", "r_b": 2.0, "d": 9, "shift_aq": 1.0, "shots": 80_000},
        {"label": "r_b=2.5, d=9, |dr|=1.0", "r_b": 2.5, "d": 9, "shift_aq": 1.0, "shots": 80_000},
        {"label": "r_b=3.0, d=11, |dr|=1.0", "r_b": 3.0, "d": 11, "shift_aq": 1.0, "shots": 80_000},
        {"label": "r_b=2.5, d=9, |dr|=1.5", "r_b": 2.5, "d": 9, "shift_aq": 1.5, "shots": 80_000},
    ]
    out = []
    for idx, cfg in enumerate(configs):
        r_b, d, shift_aq, shots = cfg["r_b"], cfg["d"], cfg["shift_aq"], cfg["shots"]
        base = build_base_circuit(d, d, p_phys, basis="z")
        ps = pre_split_circuit_str(base)
        data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
        c_true = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
        step = shift_aq * math.sqrt(2.0)  # Exact |dr| = shift_aq along +45 deg
        c_est = (c_true[0] + step, c_true[1] + step)
        r0 = d // 2

        dw_t, aw_t = compute_spatial_weights(data_c, anc_c, c_true, r_b, mode="disk")
        true_c = inject_burst_fast(ps, dw_t, aw_t, r0, 1, p_core, 0.0, "depolarizing")
        decs = {"blind": make_matcher(base), "oracle": make_matcher(true_c)}
        dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_disk", sigma_loc=shift_aq)
        decs["bayes_conv"] = make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, 1, p_core, 0.0, "depolarizing"))
        for p_h in p_dep_grid:
            dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="uniform_soft_halo", halo_pad=shift_aq, soft_halo_factor=p_h / p_core)
            decs[f"soft_p{p_h:.3f}"] = make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, 1, p_core, 0.0, "depolarizing"))

        res = eval_paired_decoders(true_c, decs, shots=shots, seed=30000 + idx * 101)
        out.append({**cfg, "p_dep_grid": p_dep_grid, "decoders": res})
        best_p = min(p_dep_grid, key=lambda ph: res[f"soft_p{ph:.3f}"]["p_fail"])
        print(f"  {cfg['label']}: blind={res['blind']['k_dec']}, hard(0.75)={res['soft_p0.750']['k_dec']} "
              f"({res['soft_p0.750']['gain_vs_blind']:.2f}x), best_soft({best_p:.3f})={res[f'soft_p{best_p:.3f}']['k_dec']} "
              f"({res[f'soft_p{best_p:.3f}']['gain_vs_blind']:.2f}x), bayes={res['bayes_conv']['k_dec']} "
              f"({res['bayes_conv']['gain_vs_blind']:.2f}x), oracle={res['oracle']['k_dec']}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Suite 2C: Random 2D Die Impacts + Isotropic Gaussian Jitter (100-Site Cluster Bootstrap)
# ---------------------------------------------------------------------------

def run_suite_2c_random_die_jitter() -> List[Dict]:
    print("[Suite 2C] Random 2D die impacts + isotropic Gaussian jitter (100-site cluster bootstrap)...", flush=True)
    p_phys = 1.0e-3
    p_core = 0.75
    n_sites = 100
    shots_per_site = 600
    rows = []

    for r_b in [2.0, 3.0]:
        for d in [7, 9, 11]:
            for sigma_loc in [0.5, 1.0, 1.5]:
                if r_b == 2.0 and sigma_loc != 1.0:
                    continue
                base = build_base_circuit(d, d, p_phys, basis="z")
                ps = pre_split_circuit_str(base)
                data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
                m_blind = make_matcher(base)
                r0 = d // 2
                rng = np.random.default_rng(40000 + int(r_b * 100) * 100 + d * 10 + int(sigma_loc * 10))

                agg_masks = {k: [] for k in ("blind", "oracle", "hard_halo", "soft_halo", "bayes_conv")}
                for _ in range(n_sites):
                    cx = float(rng.uniform(xmin, xmax))
                    cy = float(rng.uniform(ymin, ymax))
                    dx = float(rng.normal(0.0, sigma_loc * 2.0))
                    dy = float(rng.normal(0.0, sigma_loc * 2.0))
                    c_true = (cx, cy)
                    c_est = (cx + dx, cy + dy)

                    dw_t, aw_t = compute_spatial_weights(data_c, anc_c, c_true, r_b, mode="disk")
                    true_c = inject_burst_fast(ps, dw_t, aw_t, r0, 1, p_core, 0.0, "depolarizing")
                    dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="hard_halo", halo_pad=sigma_loc)
                    dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="uniform_soft_halo", halo_pad=sigma_loc, soft_halo_factor=0.12)
                    dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_disk", sigma_loc=sigma_loc)

                    decs = {
                        "blind": m_blind,
                        "oracle": make_matcher(true_c),
                        "hard_halo": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, 1, p_core, 0.0, "depolarizing")),
                        "soft_halo": make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, 1, p_core, 0.0, "depolarizing")),
                        "bayes_conv": make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, 1, p_core, 0.0, "depolarizing")),
                    }
                    dets, obs = true_c.compile_detector_sampler(seed=int(rng.integers(1, 2**31 - 1))).sample(
                        shots_per_site, separate_observables=True
                    )
                    obs_f = obs[:, 0]
                    for k, m in decs.items():
                        agg_masks[k].append(m.decode_batch(dets)[:, 0] != obs_f)

                full_b = np.concatenate(agg_masks["blind"])
                n_tot = len(full_b)
                k_b = int(np.sum(full_b))
                p_b, p_b_lo, p_b_hi = wilson_ci(k_b, n_tot)
                dec_summary = {
                    "blind": {
                        "shots": n_tot, "k_dec": k_b, "p_fail": p_b,
                        "p_fail_lo": p_b_lo, "p_fail_hi": p_b_hi,
                        "gain_vs_blind": 1.0, "gain_ci_lo": 1.0, "gain_ci_hi": 1.0,
                    }
                }
                for k in ("oracle", "hard_halo", "soft_halo", "bayes_conv"):
                    dec_summary[k] = cluster_paired_gain_stats(
                        agg_masks["blind"], agg_masks[k], seed=45000 + d * 10 + int(sigma_loc * 10)
                    )
                rows.append({
                    "r_b": r_b, "d": d, "sigma_loc_aq": sigma_loc,
                    "n_sites": n_sites, "shots_per_site": shots_per_site, "total_shots": n_tot,
                    "decoders": dec_summary,
                })
                print(f"  r_b={r_b:.1f}, d={d:2d}, sig={sigma_loc:.1f}: blind={k_b:4d}, "
                      f"hard={dec_summary['hard_halo']['k_dec']:4d} ({dec_summary['hard_halo']['gain_vs_blind'] or 0:.2f}x), "
                      f"soft={dec_summary['soft_halo']['k_dec']:4d} ({dec_summary['soft_halo']['gain_vs_blind'] or 0:.2f}x), "
                      f"bayes={dec_summary['bayes_conv']['k_dec']:4d} ({dec_summary['bayes_conv']['gain_vs_blind'] or 0:.2f}x), "
                      f"oracle={dec_summary['oracle']['k_dec']:4d}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Suite 3A & 3B: Multi-Round Depolarizing Tails vs. Willow/Kurilovich Z-Biased Phase Tails
# ---------------------------------------------------------------------------

def run_suite_3_temporal_and_phase_bursts() -> Dict:
    p_phys = 1.0e-3
    diag_step = math.sqrt(2.0)  # Exact |dr| = 1.000000 a_q along +45 deg
    shift_stim = (diag_step, diag_step)
    sigma_loc = 1.0

    print("[Suite 3A] Depolarizing Ta/Al multi-round QP tails (exact p_dep < 2e-3 truncation)...", flush=True)
    depol_rows = []
    # Exact truncation: tau=1c is 1-round delta reference; tau in {5, 18, 30}c truncated where 0.5*exp(-(dur-1)/tau) < 2e-3
    for tau_c, dur in [(1.0, 1), (5.0, 29), (18.0, 101), (30.0, 167)]:
        for d in [5, 7, 9, 11]:
            rounds = max(2 * d + 4, dur + 8)
            r0 = 3
            shots = 40_000 if dur <= 105 else 30_000
            r_b = 1.5
            p_peak = 0.50
            base = build_base_circuit(d, rounds, p_phys, basis="z")
            ps = pre_split_circuit_str(base)
            data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
            c_true = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
            c_est = (c_true[0] + shift_stim[0], c_true[1] + shift_stim[1])

            dw_t, aw_t = compute_spatial_weights(data_c, anc_c, c_true, r_b, mode="disk")
            true_c = inject_burst_fast(ps, dw_t, aw_t, r0, dur, p_peak, tau_c if dur > 1 else 0.0, "depolarizing")
            dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="hard_halo", halo_pad=1.0)
            dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="uniform_soft_halo", halo_pad=1.0, soft_halo_factor=0.18)
            dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_disk", sigma_loc=sigma_loc)

            tau_use = tau_c if dur > 1 else 0.0
            decs = {
                "blind": make_matcher(base),
                "oracle": make_matcher(true_c),
                "hard_halo": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, dur, p_peak, tau_use, "depolarizing")),
                "soft_halo": make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, dur, p_peak, tau_use, "depolarizing")),
                "bayes_conv": make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, dur, p_peak, tau_use, "depolarizing")),
            }
            res = eval_paired_decoders(true_c, decs, shots=shots, seed=50000 + int(tau_c) * 100 + d)
            p_end = p_peak * (1.0 if dur == 1 else math.exp(-(dur - 1) / tau_c))
            depol_rows.append({
                "noise_type": "depolarizing", "basis": "z", "r_b": r_b, "p_peak": p_peak,
                "tau_cycles": tau_c, "tau_us": round(tau_c * 1.1, 1), "duration_cycles": dur,
                "p_end_round": round(p_end, 6),
                "d": d, "rounds": rounds, "n_hit_data": len(dw_t), "n_hit_anc": len(aw_t),
                "decoders": res,
            })
            print(f"  [Depol] tau={tau_c:4.1f}c ({tau_c*1.1:4.1f}us, dur={dur:3d}) d={d:2d}: "
                  f"blind={res['blind']['k_dec']:4d}, hard={res['hard_halo']['k_dec']:4d}, "
                  f"soft={res['soft_halo']['k_dec']:4d}, bayes={res['bayes_conv']['k_dec']:4d}, oracle={res['oracle']['k_dec']:4d}", flush=True)

    print("[Suite 3B] Willow/Kurilovich-2026 Z-biased long-tail phase bursts (memory_x, up to 396 us)...", flush=True)
    phase_rows = []
    phase_configs = [
        # (p_peak, tau_c, dur, d_list, shots)
        (0.06, 30.0, 50, [7, 9, 11], 25_000),
        (0.06, 80.0, 120, [7, 9, 11, 13], 20_000),
        (0.06, 180.0, 220, [7, 9, 11, 13], 15_000),
        (0.06, 360.0, 360, [7, 9, 11], 10_000),
        (0.09, 80.0, 120, [7, 9, 11, 13], 15_000),
        (0.04, 180.0, 220, [7, 9, 11], 20_000),
    ]
    for p_peak, tau_c, dur, d_list, shots in phase_configs:
        for d in d_list:
            rounds = dur + 8
            r0 = 4
            r_b = 1.8
            base = build_base_circuit(d, rounds, p_phys, basis="x")
            ps = pre_split_circuit_str(base)
            data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
            c_true = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
            c_est = (c_true[0] + shift_stim[0], c_true[1] + shift_stim[1])

            dw_t, aw_t = compute_spatial_weights(data_c, anc_c, c_true, r_b, mode="gaussian")
            true_c = inject_burst_fast(ps, dw_t, aw_t, r0, dur, p_peak, tau_c, "z_biased_phase", z_bias_x_frac=0.05)

            dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="hard_halo", halo_pad=1.0)
            dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="uniform_soft_halo", halo_pad=1.0, soft_halo_factor=0.35)
            dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_gaussian", sigma_loc=sigma_loc)

            decs = {
                "blind": make_matcher(base),
                "oracle": make_matcher(true_c),
                "hard_erasure": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, dur, 0.48, tau_c, "z_biased_phase", z_bias_x_frac=0.05)),
                "hard_matched_p": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, dur, p_peak, tau_c, "z_biased_phase", z_bias_x_frac=0.05)),
                "soft_halo": make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, dur, p_peak, tau_c, "z_biased_phase", z_bias_x_frac=0.05)),
                "bayes_conv": make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, dur, p_peak, tau_c, "z_biased_phase", z_bias_x_frac=0.05)),
            }
            seed = 60000 + int(p_peak * 1000) * 1000 + int(tau_c) * 10 + d
            res = eval_paired_decoders(true_c, decs, shots=shots, seed=seed)
            n_fwhm = sum(1 for w in dw_t.values() if w >= 0.5) + sum(1 for w in aw_t.values() if w >= 0.5)
            n_10pct = sum(1 for w in dw_t.values() if w >= 0.1) + sum(1 for w in aw_t.values() if w >= 0.1)
            phase_rows.append({
                "noise_type": "z_biased_phase_gaussian", "basis": "x",
                "r_b_fwhm": r_b, "p_peak_z": p_peak, "z_bias_x_frac": 0.05,
                "tau_cycles": tau_c, "tau_us": round(tau_c * 1.1, 1), "duration_cycles": dur,
                "d": d, "rounds": rounds, "n_fwhm_qubits": n_fwhm, "n_10pct_qubits": n_10pct,
                "decoders": res,
            })
            def _fg(rec):
                return f"{rec['gain_vs_blind']:.2f}x" if rec["gain_vs_blind"] is not None else f">{rec['gain_ci_lo']:.1f}x"
            print(f"  [Z-Phase] p={p_peak:.2f} tau={tau_c:5.1f}c ({tau_c*1.1:5.1f}us) d={d:2d} (~{n_fwhm}/{n_10pct}q): "
                  f"blind={res['blind']['k_dec']:4d} | hard_er={res['hard_erasure']['k_dec']:4d} ({_fg(res['hard_erasure'])}) | "
                  f"soft={res['soft_halo']['k_dec']:4d} ({_fg(res['soft_halo'])}) | "
                  f"bayes={res['bayes_conv']['k_dec']:4d} ({_fg(res['bayes_conv'])}) | "
                  f"oracle={res['oracle']['k_dec']:4d} ({_fg(res['oracle'])})", flush=True)

    return {"depolarizing_tails": depol_rows, "z_biased_phase_tails": phase_rows}


# ---------------------------------------------------------------------------
# Suite 4: Quiet-Round False-Alarm Immunity & Prior-Mismatch / Latency Robustness
# ---------------------------------------------------------------------------

def run_suite_4_false_alarm_and_mismatch() -> Dict:
    p_phys = 1.0e-3
    diag_step = math.sqrt(2.0)

    print("[Suite 4A] Quiet-round false-alarm immunity (no physical burst, Kim 2026 criterion)...", flush=True)
    fa_rows = []
    # 1. Quiet Z-memory under false single-round r_b = 2.5 a_q disk trigger
    for d, shots in [(7, 150_000), (9, 200_000), (11, 150_000)]:
        base = build_base_circuit(d, d, p_phys, basis="z")
        ps = pre_split_circuit_str(base)
        data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
        c_est = (0.5 * (xmin + xmax) + diag_step, 0.5 * (ymin + ymax) + diag_step)
        r0 = d // 2
        dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, 2.5, mode="hard_halo", halo_pad=1.0)
        dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, 2.5, mode="uniform_soft_halo", halo_pad=1.0, soft_halo_factor=0.12)
        dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, 2.5, mode="bayes_disk", sigma_loc=1.0)
        decs = {
            "blind": make_matcher(base),
            "hard_halo": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, 1, 0.75, 0.0, "depolarizing")),
            "soft_halo": make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, 1, 0.75, 0.0, "depolarizing")),
            "bayes_conv": make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, 1, 0.75, 0.0, "depolarizing")),
        }
        res = eval_paired_decoders(base, decs, shots=shots, seed=71000 + d)
        fa_rows.append({
            "regime": "quiet_z_memory_disk_trigger", "basis": "z", "d": d, "rounds": d,
            "r_b_assumed": 2.5, "p_assumed": 0.75, "shots": shots, "decoders": res,
        })
        print(f"  [Quiet-Z] d={d:2d} ({shots:,} shots): blind={res['blind']['k_dec']:3d}, "
              f"hard={res['hard_halo']['k_dec']:5d}, bayes_disk={res['bayes_conv']['k_dec']:4d}, "
              f"soft={res['soft_halo']['k_dec']:3d}", flush=True)

    # 2. Quiet X-memory under false Willow/Kurilovich 88 us Z-phase burst trigger (dur=120, R=128)
    for d, shots in [(7, 40_000), (9, 50_000), (11, 40_000)]:
        dur = 120
        rounds = dur + 8
        r0 = 4
        r_b = 1.8
        p_assumed = 0.06
        tau_c = 80.0
        base = build_base_circuit(d, rounds, p_phys, basis="x")
        ps = pre_split_circuit_str(base)
        data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
        c_est = (0.5 * (xmin + xmax) + diag_step, 0.5 * (ymin + ymax) + diag_step)
        dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="hard_halo", halo_pad=1.0)
        dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="uniform_soft_halo", halo_pad=1.0, soft_halo_factor=0.35)
        dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_gaussian", sigma_loc=1.0)
        decs = {
            "blind": make_matcher(base),
            "hard_erasure": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, dur, 0.48, tau_c, "z_biased_phase", 0.05)),
            "hard_matched_p": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, dur, p_assumed, tau_c, "z_biased_phase", 0.05)),
            "soft_halo": make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, dur, p_assumed, tau_c, "z_biased_phase", 0.05)),
            "bayes_conv": make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, dur, p_assumed, tau_c, "z_biased_phase", 0.05)),
        }
        res = eval_paired_decoders(base, decs, shots=shots, seed=72000 + d)
        fa_rows.append({
            "regime": "quiet_x_memory_phase_trigger", "basis": "x", "d": d, "rounds": rounds,
            "r_b_assumed": r_b, "p_assumed": p_assumed, "tau_cycles": tau_c, "shots": shots, "decoders": res,
        })
        print(f"  [Quiet-X] d={d:2d} ({shots:,} shots, R={rounds}): blind={res['blind']['k_dec']:3d}, "
              f"hard_er={res['hard_erasure']['k_dec']:5d}, matched_p={res['hard_matched_p']['k_dec']:3d}, "
              f"soft={res['soft_halo']['k_dec']:3d}, bayes={res['bayes_conv']['k_dec']:3d}", flush=True)

    print("[Suite 4B] Prior amplitude/tau miscalibration & onset detection latency robustness...", flush=True)
    d = 9
    p_true = 0.06
    tau_true = 80.0
    dur_true = 120
    rounds = 136
    r0_true = 4
    r_b = 1.8
    shots_mm = 30_000
    base = build_base_circuit(d, rounds, p_phys, basis="x")
    ps = pre_split_circuit_str(base)
    data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
    c_true = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
    c_est = (c_true[0] + diag_step, c_true[1] + diag_step)
    dw_t, aw_t = compute_spatial_weights(data_c, anc_c, c_true, r_b, mode="gaussian")
    true_c = inject_burst_fast(ps, dw_t, aw_t, r0_true, dur_true, p_true, tau_true, "z_biased_phase", 0.05)

    dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="hard_halo", halo_pad=1.0)
    dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_gaussian", sigma_loc=1.0)

    mm_specs = [
        ("bayes_matched", 0.06, 80.0, 0),
        ("bayes_p0.33x", 0.02, 80.0, 0),
        ("bayes_p0.50x", 0.03, 80.0, 0),
        ("bayes_p2.00x", 0.12, 80.0, 0),
        ("bayes_p3.00x", 0.18, 80.0, 0),
        ("bayes_tau0.50x", 0.06, 40.0, 0),
        ("bayes_tau2.00x", 0.06, 160.0, 0),
        ("bayes_delay_1cyc", 0.06, 80.0, 1),
        ("bayes_delay_3cyc", 0.06, 80.0, 3),
    ]
    decs_mm = {
        "blind": make_matcher(base),
        "oracle": make_matcher(true_c),
        "hard_erasure": make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0_true, dur_true, 0.48, tau_true, "z_biased_phase", 0.05)),
    }
    for key, p_hat, tau_hat, dt0 in mm_specs:
        decs_mm[key] = make_matcher(
            inject_burst_fast(ps, dw_b, aw_b, r0_true + dt0, dur_true, p_hat, tau_hat, "z_biased_phase", 0.05)
        )
    res_mm = eval_paired_decoders(true_c, decs_mm, shots=shots_mm, seed=75009)
    for key, p_hat, tau_hat, dt0 in mm_specs:
        rec = res_mm[key]
        print(f"  [Mismatch] {key:18s} (p_hat={p_hat:.2f}, tau_hat={tau_hat:5.1f}c, dt0=+{dt0}c): "
              f"k={rec['k_dec']:4d} | gain={rec['gain_vs_blind']:.2f}x [{rec['gain_ci_lo']:.2f}, {rec['gain_ci_hi']:.2f}]", flush=True)

    return {
        "quiet_false_alarm": fa_rows,
        "prior_mismatch_and_latency": {
            "d": d, "rounds": rounds, "p_true": p_true, "tau_true_cycles": tau_true,
            "shots": shots_mm, "specs": [{"key": k, "p_hat": p, "tau_hat": t, "delay_cycles": dt} for k, p, t, dt in mm_specs],
            "decoders": res_mm,
        },
    }


def main() -> None:
    t0 = time.time()
    out_path = Path(__file__).resolve().parent.parent / "data" / "paper_a_burst_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s1 = run_suite_1_baseline()
    s2a, s2a_aniso = run_suite_2a_center_sweep()
    s2b = run_suite_2b_soft_halo_sweep()
    s2c = run_suite_2c_random_die_jitter()
    s3 = run_suite_3_temporal_and_phase_bursts()
    s4 = run_suite_4_false_alarm_and_mismatch()

    traj_s1 = sum(r["shots"] for r in s1["records"])
    traj_s2a = sum(r["decoders"]["blind"]["shots"] for r in s2a)
    traj_s2a_aniso = sum(r["shots"] for r in s2a_aniso)
    traj_s2b = sum(r["shots"] for r in s2b)
    traj_s2c = sum(r["total_shots"] for r in s2c)
    traj_s3a = sum(r["decoders"]["blind"]["shots"] for r in s3["depolarizing_tails"])
    traj_s3b = sum(r["decoders"]["blind"]["shots"] for r in s3["z_biased_phase_tails"])
    traj_s4a = sum(r["shots"] for r in s4["quiet_false_alarm"])
    traj_s4b = s4["prior_mismatch_and_latency"]["shots"]
    total_traj = (
        traj_s1 + traj_s2a + traj_s2a_aniso + traj_s2b + traj_s2c
        + traj_s3a + traj_s3b + traj_s4a + traj_s4b
    )

    dec_evals = (
        traj_s1
        + 5 * traj_s2a
        + sum(len(r["decoders"]) * r["shots"] for r in s2a_aniso)
        + sum(len(r["decoders"]) * r["shots"] for r in s2b)
        + 5 * traj_s2c
        + 5 * traj_s3a
        + 6 * traj_s3b
        + sum(len(r["decoders"]) * r["shots"] for r in s4["quiet_false_alarm"])
        + len(s4["prior_mismatch_and_latency"]["decoders"]) * traj_s4b
    )

    payload = {
        "metadata": {
            "paper": "Paper A — Soft-Halo & Bayesian-Convolved Surface-Code Burst Decoding",
            "version": "1.1.0",
            "stim_version": stim.__version__,
            "pymatching_version": pymatching.__version__,
            "paired_shots": True,
            "spatial_weight_quantization": "none_exact_6dec",
            "elapsed_seconds": round(time.time() - t0, 2),
            "trajectories_by_suite": {
                "suite_1_baseline": traj_s1,
                "suite_2a_center_sweep": traj_s2a,
                "suite_2a_anisotropy": traj_s2a_aniso,
                "suite_2b_soft_halo_sweep": traj_s2b,
                "suite_2c_random_die_jitter": traj_s2c,
                "suite_3a_depol_tails": traj_s3a,
                "suite_3b_z_phase_tails": traj_s3b,
                "suite_4a_quiet_false_alarm": traj_s4a,
                "suite_4b_prior_mismatch": traj_s4b,
                "total_unique_circuit_trajectories": total_traj,
                "total_decoder_evaluations": dec_evals,
            },
        },
        "suite_1_baseline": s1,
        "suite_2a_center_sweep": s2a,
        "suite_2a_anisotropy": s2a_aniso,
        "suite_2b_soft_halo_sweep": s2b,
        "suite_2c_random_die_jitter": s2c,
        "suite_3_temporal_and_phase": s3,
        "suite_4_false_alarm_and_mismatch": s4,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.time() - t0:.1f}s! Unique trajectories: {total_traj:,} | Decoder evals: {dec_evals:,}", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
