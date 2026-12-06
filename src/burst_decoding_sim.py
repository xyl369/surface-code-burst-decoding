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
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymatching
import stim
from scipy.stats import beta as scipy_beta, ncx2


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


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper bound for any 0 <= k <= n."""
    if n <= 0 or k >= n:
        return 1.0
    if k <= 0:
        return clopper_pearson_zero_upper(n, alpha=alpha)
    return float(scipy_beta.ppf(1.0 - alpha, k + 1, n - k))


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
        "cp_ub95": clopper_pearson_upper(k_d, n, alpha=0.05),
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
    print("[Suite 2C] Random 2D die impacts + paired isotropic Gaussian jitter (shared 100 sites & shots per (r_b,d))...", flush=True)
    p_phys = 1.0e-3
    p_core = 0.75
    n_sites = 100
    shots_per_site = 600
    rows = []

    for r_b in [2.0, 3.0]:
        sig_list = [1.0] if r_b == 2.0 else [0.5, 1.0, 1.5]
        for d in [7, 9, 11]:
            base = build_base_circuit(d, d, p_phys, basis="z")
            ps = pre_split_circuit_str(base)
            data_c, anc_c, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base)
            m_blind = make_matcher(base)
            r0 = d // 2
            site_rng = np.random.default_rng(40000 + int(r_b * 100) * 100 + d * 10)

            # Sample 100 random 2D sites and burst trajectories ONCE per (r_b, d), shared across all sigma_loc
            site_data = []
            agg_blind = []
            agg_oracle = []
            for _ in range(n_sites):
                cx = float(site_rng.uniform(xmin, xmax))
                cy = float(site_rng.uniform(ymin, ymax))
                c_true = (cx, cy)
                dw_t, aw_t = compute_spatial_weights(data_c, anc_c, c_true, r_b, mode="disk")
                true_c = inject_burst_fast(ps, dw_t, aw_t, r0, 1, p_core, 0.0, "depolarizing")
                m_or = make_matcher(true_c)
                shot_seed = int(site_rng.integers(1, 2**31 - 1))
                dets, obs = true_c.compile_detector_sampler(seed=shot_seed).sample(
                    shots_per_site, separate_observables=True
                )
                obs_f = obs[:, 0]
                agg_blind.append(m_blind.decode_batch(dets)[:, 0] != obs_f)
                agg_oracle.append(m_or.decode_batch(dets)[:, 0] != obs_f)
                site_data.append((cx, cy, dets, obs_f))

            full_b = np.concatenate(agg_blind)
            n_tot = len(full_b)
            k_b = int(np.sum(full_b))
            p_b, p_b_lo, p_b_hi = wilson_ci(k_b, n_tot)

            for sigma_loc in sig_list:
                jitter_rng = np.random.default_rng(49000 + int(r_b * 100) * 100 + d * 10 + int(sigma_loc * 10))
                agg_masks = {
                    "blind": agg_blind,
                    "oracle": agg_oracle,
                    "hard_halo": [],
                    "soft_halo": [],
                    "bayes_conv": [],
                }
                for cx, cy, dets, obs_f in site_data:
                    dx = float(jitter_rng.normal(0.0, sigma_loc * 2.0))
                    dy = float(jitter_rng.normal(0.0, sigma_loc * 2.0))
                    c_est = (cx + dx, cy + dy)
                    dw_h, aw_h = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="hard_halo", halo_pad=sigma_loc)
                    dw_s, aw_s = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="uniform_soft_halo", halo_pad=sigma_loc, soft_halo_factor=0.12)
                    dw_b, aw_b = compute_spatial_weights(data_c, anc_c, c_est, r_b, mode="bayes_disk", sigma_loc=sigma_loc)
                    mh = make_matcher(inject_burst_fast(ps, dw_h, aw_h, r0, 1, p_core, 0.0, "depolarizing"))
                    ms = make_matcher(inject_burst_fast(ps, dw_s, aw_s, r0, 1, p_core, 0.0, "depolarizing"))
                    mb = make_matcher(inject_burst_fast(ps, dw_b, aw_b, r0, 1, p_core, 0.0, "depolarizing"))
                    agg_masks["hard_halo"].append(mh.decode_batch(dets)[:, 0] != obs_f)
                    agg_masks["soft_halo"].append(ms.decode_batch(dets)[:, 0] != obs_f)
                    agg_masks["bayes_conv"].append(mb.decode_batch(dets)[:, 0] != obs_f)

                dec_summary = {
                    "blind": {
                        "shots": n_tot, "k_dec": k_b, "p_fail": p_b,
                        "p_fail_lo": p_b_lo, "p_fail_hi": p_b_hi,
                        "cp_ub95": clopper_pearson_upper(k_b, n_tot, alpha=0.05),
                        "gain_vs_blind": 1.0, "gain_ci_lo": 1.0, "gain_ci_hi": 1.0,
                    }
                }
                for k in ("oracle", "hard_halo", "soft_halo", "bayes_conv"):
                    dec_summary[k] = cluster_paired_gain_stats(
                        agg_masks["blind"], agg_masks[k], seed=45000 + d * 10 + (0 if k == "oracle" else int(sigma_loc * 10))
                    )
                rows.append({
                    "r_b": r_b, "d": d, "sigma_loc_aq": sigma_loc,
                    "shared_sites_across_sigma": True,
                    "n_sites": n_sites, "shots_per_site": shots_per_site,
                    "total_shots": n_tot,
                    "unique_new_shots": n_tot if sigma_loc == sig_list[0] else 0,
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

    print("[Suite 4B] Prior amplitude/tau miscalibration & onset detection latency robustness (R=128 matched)...", flush=True)
    mm_block = run_suite_4b_prior_mismatch_only()
    return {
        "quiet_false_alarm": fa_rows,
        "prior_mismatch_and_latency": mm_block,
    }


def run_suite_4b_prior_mismatch_only() -> Dict:
    p_phys = 1.0e-3
    diag_step = math.sqrt(2.0)
    d = 9
    p_true = 0.06
    tau_true = 80.0
    dur_true = 120
    rounds = dur_true + 8  # Exact match to Suite 3B (R = 128)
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
        print(f"  [Mismatch R={rounds}] {key:18s} (p_hat={p_hat:.2f}, tau_hat={tau_hat:5.1f}c, dt0=+{dt0}c): "
              f"k={rec['k_dec']:4d} | gain={rec['gain_vs_blind']:.2f}x [{rec['gain_ci_lo']:.2f}, {rec['gain_ci_hi']:.2f}]", flush=True)

    return {
        "d": d, "rounds": rounds, "p_true": p_true, "tau_true_cycles": tau_true,
        "shots": shots_mm, "specs": [{"key": k, "p_hat": p, "tau_hat": t, "delay_cycles": dt} for k, p, t, dt in mm_specs],
        "decoders": res_mm,
    }


# ---------------------------------------------------------------------------
# Suite 4C: End-to-End Syndrome-Only Trigger, Centroid vs. Two-Pass MAP Localization
# ---------------------------------------------------------------------------

def run_suite_4c_end_to_end_syndrome_localization() -> Dict:
    """
    End-to-end evaluation without external sensors or injected localization offsets:
      Pass 1: Detect burst onset t0_hat and estimate epicenter from raw detector syndromes
              using either (a) unweighted detector centroid or (b) spatial log-likelihood
              MAP estimation (two-pass latent-center baseline).
      Pass 2: Decode triggered trajectories, explicitly tracking:
              - Selection-biased logical failures on all quiet false-alarm trajectories;
              - Posterior-capped MAP priors (p_max = 0.15 on Class I disks);
              - High-specificity zero-FA thresholds calibrated on 500k (Z) and 100k (X) quiet shots.
    """
    p_phys = 1.0e-3
    d = 9
    rng = np.random.default_rng(20261204)

    # --- Part 1: Single-round depolarizing disk (Z-memory, d=9, R=9, r_b=2.5 a_q) ---
    print("[Suite 4C-1] Blind end-to-end syndrome trigger & two-pass MAP on Z-disks (500k quiet calibration)...", flush=True)
    base_z = build_base_circuit(d, d, p_phys, basis="z")
    ps_z = pre_split_circuit_str(base_z)
    data_z, anc_z, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base_z)
    m_blind_z = make_matcher(base_z)
    dc_z = base_z.get_detector_coordinates()
    xy_z = np.array([[dc_z[i][0], dc_z[i][1]] for i in range(len(dc_z))])
    t_z = np.array([int(round(dc_z[i][2])) for i in range(len(dc_z))])

    # Calibrate 2-round detector-sum thresholds on 500,000 quiet trajectories
    n_quiet_z = 500_000
    qz, qz_obs = base_z.compile_detector_sampler(seed=81001).sample(n_quiet_z, separate_observables=True)
    qz_obs_f = qz_obs[:, 0]
    rc_qz = np.stack([qz[:, t_z == r].sum(axis=1) for r in range(d)], axis=1)
    rc2_qz = rc_qz[:, :-1] + rc_qz[:, 1:]
    max2_qz = rc2_qz.max(axis=1)

    th_z = 18       # Moderate threshold (p_FA ~ 3.7e-4)
    th_z_hi = 24    # High-specificity threshold (0 / 500,000 quiet FAs, UB95 = 6.0e-6)
    quiet_fa_mask_z = max2_qz >= th_z
    quiet_fa_count_z = int(quiet_fa_mask_z.sum())
    quiet_fa_hi_count_z = int((max2_qz >= th_z_hi).sum())
    quiet_max_2rd_z = int(max2_qz.max())
    quiet_blind_fail_z = int((m_blind_z.decode_batch(qz)[:, 0] != qz_obs_f).sum())

    gx_z = np.arange(xmin, xmax + 0.01, 1.0)  # 0.5 a_q grid spacing
    gy_z = np.arange(ymin, ymax + 0.01, 1.0)
    map_grid_z = np.array([(x, y) for x in gx_z for y in gy_z])
    lut_z: Dict[Tuple[int, int, int], Tuple[pymatching.Matching, pymatching.Matching, pymatching.Matching, pymatching.Matching]] = {}

    def _get_z_lut(ix: int, iy: int, rh: int):
        key = (ix, iy, rh)
        if key not in lut_z:
            c_est = (float(gx_z[ix]), float(gy_z[iy]))
            dw_h, aw_h = compute_spatial_weights(data_z, anc_z, c_est, 2.5, mode="hard_halo", halo_pad=1.0)
            dw_b, aw_b = compute_spatial_weights(data_z, anc_z, c_est, 2.5, mode="bayes_disk", sigma_loc=0.50)
            dw_m, aw_m = compute_spatial_weights(data_z, anc_z, c_est, 2.5, mode="bayes_disk", sigma_loc=0.40)
            lut_z[key] = (
                make_matcher(inject_burst_fast(ps_z, dw_h, aw_h, rh, 1, 0.75, 0.0, "depolarizing")),
                make_matcher(inject_burst_fast(ps_z, dw_b, aw_b, rh, 1, 0.75, 0.0, "depolarizing")),
                make_matcher(inject_burst_fast(ps_z, dw_m, aw_m, rh, 1, 0.75, 0.0, "depolarizing")),
                make_matcher(inject_burst_fast(ps_z, dw_m, aw_m, rh, 1, 0.15, 0.0, "depolarizing")),
            )
        return lut_z[key]

    # Decode ALL quiet false-alarm trajectories at th_z = 18 to measure exact selection-biased P(fail | FA)
    q_fa_idxs_z = np.where(quiet_fa_mask_z)[0]
    q_fa_fail_z = {
        "blind": 0, "e2e_hard": 0, "e2e_centroid_bayes": 0,
        "e2e_twopass_map": 0, "e2e_twopass_map_capped": 0,
    }
    for s_idx in q_fa_idxs_z:
        rh = int(np.argmax(rc2_qz[s_idx]))
        mask = (t_z == rh) | (t_z == rh + 1)
        s_vec = qz[s_idx, mask].astype(float)
        act = xy_z[mask & qz[s_idx]]
        cent = act.mean(axis=0)
        ix_c = int(np.argmin(np.abs(gx_z - cent[0])))
        iy_c = int(np.argmin(np.abs(gy_z - cent[1])))
        d2 = (map_grid_z[:, None, 0] - xy_z[mask][None, :, 0]) ** 2 + (map_grid_z[:, None, 1] - xy_z[mask][None, :, 1]) ** 2
        in_d = (d2 <= 5.5 ** 2).astype(float)
        ll = in_d @ (s_vec * math.log(0.42 / 0.008) + (1.0 - s_vec) * math.log(0.58 / 0.992))
        mx, my = map_grid_z[int(np.argmax(ll))]
        ix_m = int(np.argmin(np.abs(gx_z - mx)))
        iy_m = int(np.argmin(np.abs(gy_z - my)))

        syn = qz[s_idx:s_idx + 1]
        obs_t = bool(qz_obs_f[s_idx])
        if bool(m_blind_z.decode_batch(syn)[0, 0]) != obs_t:
            q_fa_fail_z["blind"] += 1
        mh, mb, _, _ = _get_z_lut(ix_c, iy_c, rh)
        _, _, mm, mm_cap = _get_z_lut(ix_m, iy_m, rh)
        if bool(mh.decode_batch(syn)[0, 0]) != obs_t:
            q_fa_fail_z["e2e_hard"] += 1
        if bool(mb.decode_batch(syn)[0, 0]) != obs_t:
            q_fa_fail_z["e2e_centroid_bayes"] += 1
        if bool(mm.decode_batch(syn)[0, 0]) != obs_t:
            q_fa_fail_z["e2e_twopass_map"] += 1
        if bool(mm_cap.decode_batch(syn)[0, 0]) != obs_t:
            q_fa_fail_z["e2e_twopass_map_capped"] += 1

    n_sites_z, shots_per_site_z = 50, 600
    dec_keys_z = (
        "blind", "e2e_hard", "e2e_centroid_bayes", "e2e_twopass_map",
        "e2e_twopass_map_capped", "e2e_twopass_map_hith", "oracle",
    )
    agg_z = {k: [] for k in dec_keys_z}
    sq_cent_z, sq_map_z = [], []
    n_trig_z = 0
    n_trig_hi_z = 0
    t_map_pass1_z = 0.0
    for site in range(n_sites_z):
        cx = float(rng.uniform(xmin + 1.5, xmax - 1.5))
        cy = float(rng.uniform(ymin + 1.5, ymax - 1.5))
        dw_t, aw_t = compute_spatial_weights(data_z, anc_z, (cx, cy), 2.5, mode="disk")
        tc = inject_burst_fast(ps_z, dw_t, aw_t, d // 2, 1, 0.75, 0.0, "depolarizing")
        m_or = make_matcher(tc)
        bd, obs = tc.compile_detector_sampler(seed=82000 + site).sample(shots_per_site_z, separate_observables=True)
        obs_f = obs[:, 0]
        blind_err = m_blind_z.decode_batch(bd)[:, 0] != obs_f
        or_err = m_or.decode_batch(bd)[:, 0] != obs_f
        agg_z["blind"].append(blind_err)
        agg_z["oracle"].append(or_err)

        hard_err = blind_err.copy()
        cent_err = blind_err.copy()
        map_err = blind_err.copy()
        map_cap_err = blind_err.copy()
        map_hi_err = blind_err.copy()

        rc = np.stack([bd[:, t_z == r].sum(axis=1) for r in range(d)], axis=1)
        rc2 = rc[:, :-1] + rc[:, 1:]
        mx2 = rc2.max(axis=1)
        rh_arr = np.argmax(rc2, axis=1)
        fired = mx2 >= th_z
        fired_hi = mx2 >= th_z_hi
        n_trig_z += int(fired.sum())
        n_trig_hi_z += int(fired_hi.sum())

        b_cent: Dict[Tuple[int, int, int], List[int]] = {}
        b_map: Dict[Tuple[int, int, int], List[int]] = {}
        b_map_hi: Dict[Tuple[int, int, int], List[int]] = {}
        t0_p1 = time.perf_counter()
        for s_idx in np.where(fired)[0]:
            rh = int(rh_arr[s_idx])
            mask = (t_z == rh) | (t_z == rh + 1)
            s_vec = bd[s_idx, mask].astype(float)
            act = xy_z[mask & bd[s_idx]]
            cent = act.mean(axis=0)
            sq_cent_z.append(((cent[0] - cx) ** 2 + (cent[1] - cy) ** 2) / 4.0)
            ix_c = int(np.argmin(np.abs(gx_z - cent[0])))
            iy_c = int(np.argmin(np.abs(gy_z - cent[1])))
            b_cent.setdefault((ix_c, iy_c, rh), []).append(int(s_idx))

            d2 = (map_grid_z[:, None, 0] - xy_z[mask][None, :, 0]) ** 2 + (map_grid_z[:, None, 1] - xy_z[mask][None, :, 1]) ** 2
            in_d = (d2 <= 5.5 ** 2).astype(float)
            ll = in_d @ (s_vec * math.log(0.42 / 0.008) + (1.0 - s_vec) * math.log(0.58 / 0.992))
            mx, my = map_grid_z[int(np.argmax(ll))]
            sq_map_z.append(((mx - cx) ** 2 + (my - cy) ** 2) / 4.0)
            ix_m = int(np.argmin(np.abs(gx_z - mx)))
            iy_m = int(np.argmin(np.abs(gy_z - my)))
            b_map.setdefault((ix_m, iy_m, rh), []).append(int(s_idx))
            if fired_hi[s_idx]:
                b_map_hi.setdefault((ix_m, iy_m, rh), []).append(int(s_idx))
        t_map_pass1_z += time.perf_counter() - t0_p1

        for key_lut, idxs in b_cent.items():
            mh, mb, _, _ = _get_z_lut(*key_lut)
            sub = bd[idxs]
            hard_err[idxs] = mh.decode_batch(sub)[:, 0] != obs_f[idxs]
            cent_err[idxs] = mb.decode_batch(sub)[:, 0] != obs_f[idxs]
        for key_lut, idxs in b_map.items():
            _, _, mm, mm_cap = _get_z_lut(*key_lut)
            sub = bd[idxs]
            map_err[idxs] = mm.decode_batch(sub)[:, 0] != obs_f[idxs]
            map_cap_err[idxs] = mm_cap.decode_batch(sub)[:, 0] != obs_f[idxs]
        for key_lut, idxs in b_map_hi.items():
            _, _, mm, _ = _get_z_lut(*key_lut)
            sub = bd[idxs]
            map_hi_err[idxs] = mm.decode_batch(sub)[:, 0] != obs_f[idxs]

        agg_z["e2e_hard"].append(hard_err)
        agg_z["e2e_centroid_bayes"].append(cent_err)
        agg_z["e2e_twopass_map"].append(map_err)
        agg_z["e2e_twopass_map_capped"].append(map_cap_err)
        agg_z["e2e_twopass_map_hith"].append(map_hi_err)

    tot_z = n_sites_z * shots_per_site_z
    kb_z = int(np.sum(np.concatenate(agg_z["blind"])))
    pb_z, pblo_z, pbhi_z = wilson_ci(kb_z, tot_z)
    dec_z = {
        "blind": {
            "shots": tot_z, "k_dec": kb_z, "p_fail": pb_z,
            "p_fail_lo": pblo_z, "p_fail_hi": pbhi_z,
            "cp_ub95": clopper_pearson_upper(kb_z, tot_z, alpha=0.05),
            "gain_vs_blind": 1.0, "gain_ci_lo": 1.0, "gain_ci_hi": 1.0,
        }
    }
    for k in ("e2e_hard", "e2e_centroid_bayes", "e2e_twopass_map", "e2e_twopass_map_capped", "e2e_twopass_map_hith", "oracle"):
        dec_z[k] = cluster_paired_gain_stats(agg_z["blind"], agg_z[k], seed=83000 + len(k))
    sigma_cent_z = math.sqrt(float(np.mean(sq_cent_z)) / 2.0)
    sigma_map_z = math.sqrt(float(np.mean(sq_map_z)) / 2.0)
    map_us_z = 1.0e6 * t_map_pass1_z / max(1, n_trig_z)
    print(f"  [4C-Z] shots={tot_z:,}, quiet_FA(th=18)={quiet_fa_count_z}/{n_quiet_z} ({quiet_fa_count_z/n_quiet_z:.5f}), "
          f"quiet_FA_fails={q_fa_fail_z}, quiet_FA(th=24)={quiet_fa_hi_count_z}/{n_quiet_z} | "
          f"TPR(18/24)={n_trig_z/tot_z:.4f}/{n_trig_hi_z/tot_z:.4f} | "
          f"blind={kb_z}, map={dec_z['e2e_twopass_map']['k_dec']} ({dec_z['e2e_twopass_map']['gain_vs_blind']:.2f}x), "
          f"map_cap15={dec_z['e2e_twopass_map_capped']['k_dec']} ({dec_z['e2e_twopass_map_capped']['gain_vs_blind']:.2f}x), "
          f"map_th24={dec_z['e2e_twopass_map_hith']['k_dec']} ({dec_z['e2e_twopass_map_hith']['gain_vs_blind']:.2f}x)", flush=True)

    # --- Part 2: Post-gap Z-biased phase burst (X-memory, d=9, R=96, p_peak=0.06, tau=80c) ---
    print("[Suite 4C-2] Blind spatial matched-filter trigger & two-pass MAP on X-memory phase tails (100k quiet calibration)...", flush=True)
    R_x = 96
    dur_x = 84
    r0_true_x = 6
    base_x = build_base_circuit(d, R_x, p_phys, basis="x")
    ps_x = pre_split_circuit_str(base_x)
    data_x, anc_x, (xmin_x, xmax_x, ymin_x, ymax_x) = _extract_qubit_roles(base_x)
    m_blind_x = make_matcher(base_x)
    dc_x = base_x.get_detector_coordinates()
    xy_x = np.array([[dc_x[i][0], dc_x[i][1]] for i in range(len(dc_x))])
    t_x = np.array([int(round(dc_x[i][2])) for i in range(len(dc_x))])
    mid_mask = (t_x >= 1) & (t_x < R_x)
    xy_r1 = xy_x[t_x == 1]

    # Calibrate empirical quiet detector firing rate & 12-round matched-filter thresholds on 100,000 quiet shots
    n_quiet_x = 100_000
    qx, qx_obs = base_x.compile_detector_sampler(seed=84001).sample(n_quiet_x, separate_observables=True)
    qx_obs_f = qx_obs[:, 0]
    q_3d = qx[:, mid_mask].reshape(n_quiet_x, R_x - 1, -1).astype(np.float32)
    p_bg_emp = float(np.clip(q_3d[:20_000].mean(), 1e-4, 0.25))

    gx_x = np.arange(xmin_x, xmax_x + 0.01, 2.0)  # 1.0 a_q LUT grid (9x9 = 81 centers)
    gy_x = np.arange(ymin_x, ymax_x + 0.01, 2.0)
    lut_grid_x = np.array([(x, y) for x in gx_x for y in gy_x])
    d2_r1 = ((lut_grid_x[:, None, 0] - xy_r1[None, :, 0]) ** 2 + (lut_grid_x[:, None, 1] - xy_r1[None, :, 1]) ** 2) / 4.0
    p_sig_x = np.clip(p_bg_emp + 0.085 * np.exp(-d2_r1 / (2.0 * 1.53 ** 2)), 1e-4, 0.49)
    w_diff_x = (np.log(p_sig_x / p_bg_emp) - np.log((1.0 - p_sig_x) / (1.0 - p_bg_emp))).T.astype(np.float32)
    win_x = 12
    bias_x = (win_x * np.log((1.0 - p_sig_x) / (1.0 - p_bg_emp)).sum(axis=1)).astype(np.float32)

    max_q = np.empty(n_quiet_x, dtype=np.float32)
    for ch0 in range(0, n_quiet_x, 20_000):
        ch1 = min(n_quiet_x, ch0 + 20_000)
        qw = np.lib.stride_tricks.sliding_window_view(q_3d[ch0:ch1], win_x, axis=1).sum(axis=-1)
        sc = np.tensordot(qw, w_diff_x, axes=([2], [0])) + bias_x[None, None, :]
        max_q[ch0:ch1] = sc.max(axis=(1, 2))

    th_mf_x = float(np.quantile(max_q[:20_000], 0.999) + 0.5)  # Moderate threshold (~27.95)
    th_mf_x_hi = 36.0                                           # High-specificity threshold (0 / 100,000 quiet FAs)
    quiet_fa_mask_x = max_q >= th_mf_x
    quiet_fa_count_x = int(quiet_fa_mask_x.sum())
    quiet_fa_hi_count_x = int((max_q >= th_mf_x_hi).sum())
    quiet_max_mf_x = float(max_q.max())
    quiet_blind_fail_x = int((m_blind_x.decode_batch(qx)[:, 0] != qx_obs_f).sum())

    lut_x: Dict[Tuple[int, int, int], Tuple[pymatching.Matching, pymatching.Matching, pymatching.Matching]] = {}

    def _get_x_lut(ix: int, iy: int, t_bin: int):
        r_start = max(1, min(R_x - 20, t_bin * 4 + 2))
        dur_use = min(dur_x, R_x - r_start - 4)
        key = (ix, iy, r_start)
        if key not in lut_x:
            c_est = (float(gx_x[ix]), float(gy_x[iy]))
            dw_h, aw_h = compute_spatial_weights(data_x, anc_x, c_est, 1.8, mode="hard_halo", halo_pad=1.0)
            dw_b, aw_b = compute_spatial_weights(data_x, anc_x, c_est, 1.8, mode="bayes_gaussian", sigma_loc=1.05)
            dw_m, aw_m = compute_spatial_weights(data_x, anc_x, c_est, 1.8, mode="bayes_gaussian", sigma_loc=0.70)
            lut_x[key] = (
                make_matcher(inject_burst_fast(ps_x, dw_h, aw_h, r_start, dur_use, 0.48, 80.0, "z_biased_phase", 0.05)),
                make_matcher(inject_burst_fast(ps_x, dw_b, aw_b, r_start, dur_use, 0.06, 80.0, "z_biased_phase", 0.05)),
                make_matcher(inject_burst_fast(ps_x, dw_m, aw_m, r_start, dur_use, 0.06, 80.0, "z_biased_phase", 0.05)),
            )
        return lut_x[key]

    # Decode ALL quiet false-alarm trajectories at th_mf_x to measure exact selection-biased P(fail | FA)
    q_fa_idxs_x = np.where(quiet_fa_mask_x)[0]
    q_fa_fail_x = {"blind": 0, "e2e_hard": 0, "e2e_centroid_bayes": 0, "e2e_twopass_map": 0}
    if len(q_fa_idxs_x) > 0:
        q_fa_3d = q_3d[q_fa_idxs_x]
        q_fa_win = np.lib.stride_tricks.sliding_window_view(q_fa_3d, win_x, axis=1).sum(axis=-1)
        sc_fa = np.tensordot(q_fa_win, w_diff_x, axes=([2], [0])) + bias_x[None, None, :]
        over_fa = sc_fa.max(axis=2) >= th_mf_x
        for loc_i, s_idx in enumerate(q_fa_idxs_x):
            w_idx = int(np.argmax(over_fa[loc_i]))
            t0_hat = w_idx + 1
            t_bin = t0_hat // 4
            w_use = min(R_x - 1, w_idx + 16)
            cnt_vec = q_fa_3d[loc_i, w_idx:w_use].sum(axis=0)
            excess = np.maximum(0.0, cnt_vec - (w_use - w_idx) * p_bg_emp)
            if excess.sum() > 0:
                cent = (excess[:, None] * xy_r1).sum(axis=0) / excess.sum()
            else:
                cent = (cnt_vec[:, None] * xy_r1).sum(axis=0) / max(1.0, cnt_vec.sum())
            ix_c = int(np.argmin(np.abs(gx_x - cent[0])))
            iy_c = int(np.argmin(np.abs(gy_x - cent[1])))
            ll_vec = cnt_vec @ w_diff_x + ((w_use - w_idx) / win_x) * bias_x
            best_c = lut_grid_x[int(np.argmax(ll_vec))]
            ix_m = int(np.argmin(np.abs(gx_x - best_c[0])))
            iy_m = int(np.argmin(np.abs(gy_x - best_c[1])))

            syn = qx[s_idx:s_idx + 1]
            obs_t = bool(qx_obs_f[s_idx])
            if bool(m_blind_x.decode_batch(syn)[0, 0]) != obs_t:
                q_fa_fail_x["blind"] += 1
            mh, mb, _ = _get_x_lut(ix_c, iy_c, t_bin)
            _, _, mm = _get_x_lut(ix_m, iy_m, t_bin)
            if bool(mh.decode_batch(syn)[0, 0]) != obs_t:
                q_fa_fail_x["e2e_hard"] += 1
            if bool(mb.decode_batch(syn)[0, 0]) != obs_t:
                q_fa_fail_x["e2e_centroid_bayes"] += 1
            if bool(mm.decode_batch(syn)[0, 0]) != obs_t:
                q_fa_fail_x["e2e_twopass_map"] += 1

    n_sites_x, shots_per_site_x = 30, 500
    dec_keys_x = ("blind", "e2e_hard", "e2e_centroid_bayes", "e2e_twopass_map", "e2e_twopass_map_hith", "oracle")
    agg_x = {k: [] for k in dec_keys_x}
    sq_cent_x, sq_map_x, dt_errs_x = [], [], []
    n_trig_x = 0
    n_trig_hi_x = 0
    t_map_pass1_x = 0.0
    for site in range(n_sites_x):
        cx = float(rng.uniform(xmin_x + 2.0, xmax_x - 2.0))
        cy = float(rng.uniform(ymin_x + 2.0, ymax_x - 2.0))
        dw_t, aw_t = compute_spatial_weights(data_x, anc_x, (cx, cy), 1.8, mode="gaussian")
        tc_x = inject_burst_fast(ps_x, dw_t, aw_t, r0_true_x, dur_x, 0.06, 80.0, "z_biased_phase", 0.05)
        m_or_x = make_matcher(tc_x)
        bx, obs = tc_x.compile_detector_sampler(seed=85000 + site).sample(shots_per_site_x, separate_observables=True)
        obs_f = obs[:, 0]
        blind_err = m_blind_x.decode_batch(bx)[:, 0] != obs_f
        or_err = m_or_x.decode_batch(bx)[:, 0] != obs_f
        agg_x["blind"].append(blind_err)
        agg_x["oracle"].append(or_err)

        hard_err = blind_err.copy()
        cent_err = blind_err.copy()
        map_err = blind_err.copy()
        map_hi_err = blind_err.copy()

        b_3d = bx[:, mid_mask].reshape(shots_per_site_x, R_x - 1, -1).astype(np.float32)
        b_win = np.lib.stride_tricks.sliding_window_view(b_3d, win_x, axis=1).sum(axis=-1)
        sc_b = np.tensordot(b_win, w_diff_x, axes=([2], [0])) + bias_x[None, None, :]
        mx_sc = sc_b.max(axis=2)
        over = mx_sc >= th_mf_x
        over_hi = mx_sc >= th_mf_x_hi
        fired = over.any(axis=1)
        fired_hi = over_hi.any(axis=1)
        n_trig_x += int(fired.sum())
        n_trig_hi_x += int(fired_hi.sum())

        bc_x: Dict[Tuple[int, int, int], List[int]] = {}
        bm_x: Dict[Tuple[int, int, int], List[int]] = {}
        bm_hi_x: Dict[Tuple[int, int, int], List[int]] = {}
        t0_p1x = time.perf_counter()
        for s_idx in np.where(fired)[0]:
            w_idx = int(np.argmax(over[s_idx]))
            t0_hat = w_idx + 1
            dt_errs_x.append(t0_hat - r0_true_x)
            t_bin = t0_hat // 4
            w_use = min(R_x - 1, w_idx + 16)
            cnt_vec = b_3d[s_idx, w_idx:w_use].sum(axis=0)
            excess = np.maximum(0.0, cnt_vec - (w_use - w_idx) * p_bg_emp)
            if excess.sum() > 0:
                cent = (excess[:, None] * xy_r1).sum(axis=0) / excess.sum()
            else:
                cent = (cnt_vec[:, None] * xy_r1).sum(axis=0) / max(1.0, cnt_vec.sum())
            sq_cent_x.append(((cent[0] - cx) ** 2 + (cent[1] - cy) ** 2) / 4.0)
            ix_c = int(np.argmin(np.abs(gx_x - cent[0])))
            iy_c = int(np.argmin(np.abs(gy_x - cent[1])))
            bc_x.setdefault((ix_c, iy_c, t_bin), []).append(int(s_idx))

            ll_vec = cnt_vec @ w_diff_x + ((w_use - w_idx) / win_x) * bias_x
            best_c = lut_grid_x[int(np.argmax(ll_vec))]
            sq_map_x.append(((best_c[0] - cx) ** 2 + (best_c[1] - cy) ** 2) / 4.0)
            ix_m = int(np.argmin(np.abs(gx_x - best_c[0])))
            iy_m = int(np.argmin(np.abs(gy_x - best_c[1])))
            bm_x.setdefault((ix_m, iy_m, t_bin), []).append(int(s_idx))

        for s_idx in np.where(fired_hi)[0]:
            w_idx_h = int(np.argmax(over_hi[s_idx]))
            t0_hat_h = w_idx_h + 1
            t_bin_h = t0_hat_h // 4
            w_use_h = min(R_x - 1, w_idx_h + 16)
            cnt_vec_h = b_3d[s_idx, w_idx_h:w_use_h].sum(axis=0)
            ll_vec_h = cnt_vec_h @ w_diff_x + ((w_use_h - w_idx_h) / win_x) * bias_x
            best_c_h = lut_grid_x[int(np.argmax(ll_vec_h))]
            ix_mh = int(np.argmin(np.abs(gx_x - best_c_h[0])))
            iy_mh = int(np.argmin(np.abs(gy_x - best_c_h[1])))
            bm_hi_x.setdefault((ix_mh, iy_mh, t_bin_h), []).append(int(s_idx))
        t_map_pass1_x += time.perf_counter() - t0_p1x

        for key_lut, idxs in bc_x.items():
            mh, mb, _ = _get_x_lut(*key_lut)
            sub = bx[idxs]
            hard_err[idxs] = mh.decode_batch(sub)[:, 0] != obs_f[idxs]
            cent_err[idxs] = mb.decode_batch(sub)[:, 0] != obs_f[idxs]
        for key_lut, idxs in bm_x.items():
            _, _, mm = _get_x_lut(*key_lut)
            sub = bx[idxs]
            map_err[idxs] = mm.decode_batch(sub)[:, 0] != obs_f[idxs]
        for key_lut, idxs in bm_hi_x.items():
            _, _, mm = _get_x_lut(*key_lut)
            sub = bx[idxs]
            map_hi_err[idxs] = mm.decode_batch(sub)[:, 0] != obs_f[idxs]

        agg_x["e2e_hard"].append(hard_err)
        agg_x["e2e_centroid_bayes"].append(cent_err)
        agg_x["e2e_twopass_map"].append(map_err)
        agg_x["e2e_twopass_map_hith"].append(map_hi_err)

    tot_x = n_sites_x * shots_per_site_x
    kb_x = int(np.sum(np.concatenate(agg_x["blind"])))
    pb_x, pblo_x, pbhi_x = wilson_ci(kb_x, tot_x)
    dec_x = {
        "blind": {
            "shots": tot_x, "k_dec": kb_x, "p_fail": pb_x,
            "p_fail_lo": pblo_x, "p_fail_hi": pbhi_x,
            "cp_ub95": clopper_pearson_upper(kb_x, tot_x, alpha=0.05),
            "gain_vs_blind": 1.0, "gain_ci_lo": 1.0, "gain_ci_hi": 1.0,
        }
    }
    for k in ("e2e_hard", "e2e_centroid_bayes", "e2e_twopass_map", "e2e_twopass_map_hith", "oracle"):
        dec_x[k] = cluster_paired_gain_stats(agg_x["blind"], agg_x[k], seed=86000 + len(k))
    sigma_cent_x = math.sqrt(float(np.mean(sq_cent_x)) / 2.0) if sq_cent_x else 0.0
    sigma_map_x = math.sqrt(float(np.mean(sq_map_x)) / 2.0) if sq_map_x else 0.0
    map_us_x = 1.0e6 * t_map_pass1_x / max(1, n_trig_x)
    print(f"  [4C-X] shots={tot_x:,}, quiet_FA(th={th_mf_x:.2f})={quiet_fa_count_x}/{n_quiet_x} ({quiet_fa_count_x/n_quiet_x:.5f}), "
          f"quiet_FA_fails={q_fa_fail_x}, quiet_FA(th=36)={quiet_fa_hi_count_x}/{n_quiet_x} | "
          f"TPR(mod/hi)={n_trig_x/tot_x:.4f}/{n_trig_hi_x/tot_x:.4f} | "
          f"blind={kb_x}, map={dec_x['e2e_twopass_map']['k_dec']} ({dec_x['e2e_twopass_map']['gain_vs_blind']:.2f}x), "
          f"map_th36={dec_x['e2e_twopass_map_hith']['k_dec']} ({dec_x['e2e_twopass_map_hith']['gain_vs_blind']:.2f}x)", flush=True)

    return {
        "z_disk_end_to_end": {
            "d": d, "rounds": d, "r_b": 2.5, "p_core": 0.75, "p_core_capped": 0.15,
            "n_sites": n_sites_z, "shots_per_site": shots_per_site_z, "burst_shots": tot_z,
            "quiet_calibration_shots": n_quiet_z,
            "quiet_max_2rd_observed": quiet_max_2rd_z,
            "quiet_fa_count": quiet_fa_count_z,
            "quiet_fa_rate": quiet_fa_count_z / n_quiet_z,
            "quiet_fa_decoder_failures": q_fa_fail_z,
            "quiet_blind_failures": quiet_blind_fail_z,
            "trigger_threshold_2rd": th_z,
            "tpr": n_trig_z / tot_z,
            "high_specificity_threshold_2rd": th_z_hi,
            "high_specificity_quiet_fa_count": quiet_fa_hi_count_z,
            "high_specificity_quiet_fa_ub95": clopper_pearson_upper(quiet_fa_hi_count_z, n_quiet_z, alpha=0.05),
            "high_specificity_tpr": n_trig_hi_z / tot_z,
            "empirical_sigma_centroid_aq": round(sigma_cent_z, 4),
            "empirical_sigma_map_aq": round(sigma_map_z, 4),
            "map_pass1_us_per_trigger": round(map_us_z, 2),
            "lut_entries_built": len(lut_z),
            "decoders": dec_z,
        },
        "x_phase_end_to_end": {
            "d": d, "rounds": R_x, "r_b_fwhm": 1.8, "p_peak_z": 0.06, "tau_cycles": 80.0,
            "n_sites": n_sites_x, "shots_per_site": shots_per_site_x, "burst_shots": tot_x,
            "quiet_calibration_shots": n_quiet_x,
            "quiet_max_mf_observed": round(quiet_max_mf_x, 3),
            "quiet_fa_count": quiet_fa_count_x,
            "quiet_fa_rate": quiet_fa_count_x / n_quiet_x,
            "quiet_fa_decoder_failures": q_fa_fail_x,
            "quiet_blind_failures": quiet_blind_fail_x,
            "matched_filter_window": win_x,
            "matched_filter_threshold": round(th_mf_x, 3),
            "tpr": n_trig_x / tot_x,
            "high_specificity_threshold": th_mf_x_hi,
            "high_specificity_quiet_fa_count": quiet_fa_hi_count_x,
            "high_specificity_quiet_fa_ub95": clopper_pearson_upper(quiet_fa_hi_count_x, n_quiet_x, alpha=0.05),
            "high_specificity_tpr": n_trig_hi_x / tot_x,
            "median_onset_error_cycles": float(np.median(dt_errs_x)) if dt_errs_x else 0.0,
            "empirical_sigma_centroid_aq": round(sigma_cent_x, 4),
            "empirical_sigma_map_aq": round(sigma_map_x, 4),
            "map_pass1_us_per_trigger": round(map_us_x, 2),
            "lut_entries_built": len(lut_x),
            "decoders": dec_x,
        },
    }


# ---------------------------------------------------------------------------
# Suite 5: Methodological & Streaming Verification Controls
# ---------------------------------------------------------------------------

def _build_exact_edge_marginal_matcher(
    ps: Tuple[List[str], List[str], str],
    data_c: Dict[int, Tuple[float, float]],
    anc_c: Dict[int, Tuple[float, float]],
    c_est: Tuple[float, float],
    r_b: float,
    sigma_loc: float,
    r0: int,
    dur: int,
    p_peak: float,
    tau_c: float,
    btype: str,
    eta_inv: float = 0.05,
    n_gh: int = 7,
) -> pymatching.Matching:
    """2D Gauss-Hermite quadrature directly over decomposed PyMatching edge probabilities."""
    pts_1d, wts_1d = np.polynomial.hermite.hermgauss(n_gh)
    scale_stim = math.sqrt(2.0) * (2.0 * sigma_loc)
    w_1d = wts_1d / math.sqrt(math.pi)
    edge_prob_acc: Dict[Tuple[int, int], float] = {}
    edge_meta: Dict[Tuple[int, int], set] = {}
    mode = "disk" if btype == "depolarizing" else "gaussian"
    for ix, px in enumerate(pts_1d):
        for iy, py in enumerate(pts_1d):
            w2 = float(w_1d[ix] * w_1d[iy])
            cand = (c_est[0] + scale_stim * float(px), c_est[1] + scale_stim * float(py))
            dw, aw = compute_spatial_weights(data_c, anc_c, cand, r_b, mode=mode)
            for q in data_c:
                dw.setdefault(q, 1e-6)
            for q in anc_c:
                aw.setdefault(q, 1e-6)
            mc = make_matcher(inject_burst_fast(ps, dw, aw, r0, dur, p_peak, tau_c, btype, eta_inv))
            for u, v, attr in mc.edges():
                key = (int(u), int(v) if v is not None else -1)
                if key[1] != -1 and key[0] > key[1]:
                    key = (key[1], key[0])
                edge_prob_acc[key] = edge_prob_acc.get(key, 0.0) + w2 * float(attr["error_probability"])
                if key not in edge_meta:
                    edge_meta[key] = set(attr["fault_ids"])
    m_out = pymatching.Matching()
    for (u, v), p_bar in edge_prob_acc.items():
        p_c = min(0.499999, max(1e-12, p_bar))
        w_e = math.log((1.0 - p_c) / p_c)
        if v == -1:
            m_out.add_boundary_edge(u, fault_ids=edge_meta[(u, v)], weight=w_e, error_probability=p_c, merge_strategy="smallest-weight")
        else:
            m_out.add_edge(u, v, fault_ids=edge_meta[(u, v)], weight=w_e, error_probability=p_c, merge_strategy="smallest-weight")
    return m_out


def _sliding_window_decode_batch(circ: stim.Circuit, dets: np.ndarray, w_rounds: int = 24, s_commit: int = 12) -> np.ndarray:
    """Bounded (W, S) sliding-window MWPM with open future temporal boundary and online edge weights."""
    dc = circ.get_detector_coordinates()
    t_det = np.array([int(round(dc[i][2])) for i in range(circ.num_detectors)])
    max_t = int(t_det.max())
    all_edges = make_matcher(circ).edges()
    rem_dets = dets.copy()
    obs_pred = np.zeros(dets.shape[0], dtype=np.uint8)
    t_start = 0
    while t_start <= max_t:
        t_end = min(max_t, t_start + w_rounds - 1)
        is_last = (t_end >= max_t)
        t_commit = max_t if is_last else (t_start + s_commit - 1)
        win_nodes = np.where((t_det >= t_start) & (t_det <= t_end))[0]
        local_id = {int(u): idx for idx, u in enumerate(win_nodes)}
        mw = pymatching.Matching()
        commit_edge_info = []
        fid = 0
        for u, v, attr in all_edges:
            u_in = int(u) in local_id
            v_in = (v is not None) and (int(v) in local_id)
            if not u_in and not v_in:
                continue
            p_e, w_e = float(attr["error_probability"]), float(attr["weight"])
            obs_flip = 1 if (0 in attr["fault_ids"]) else 0
            if v is None:
                commit_this = (t_det[int(u)] <= t_commit)
                fset = {fid} if commit_this else set()
                mw.add_boundary_edge(local_id[int(u)], fault_ids=fset, weight=w_e, error_probability=p_e, merge_strategy="smallest-weight")
                if commit_this:
                    commit_edge_info.append((int(u), -1, obs_flip))
                    fid += 1
            elif u_in and v_in:
                commit_this = (t_det[int(u)] <= t_commit) or (t_det[int(v)] <= t_commit)
                fset = {fid} if commit_this else set()
                mw.add_edge(local_id[int(u)], local_id[int(v)], fault_ids=fset, weight=w_e, error_probability=p_e, merge_strategy="smallest-weight")
                if commit_this:
                    commit_edge_info.append((int(u), int(v), obs_flip))
                    fid += 1
            else:
                inside_node = int(u) if u_in else int(v)
                outside_node = int(v) if u_in else int(u)
                if t_det[outside_node] > t_end:
                    mw.add_boundary_edge(local_id[inside_node], fault_ids=set(), weight=w_e, error_probability=p_e, merge_strategy="smallest-weight")
        corr = mw.decode_batch(rem_dets[:, win_nodes])
        for j, (ou, ov, oflip) in enumerate(commit_edge_info):
            used = corr[:, j].astype(bool)
            if not np.any(used):
                continue
            rem_dets[used, ou] ^= True
            if ov != -1:
                rem_dets[used, ov] ^= True
            if oflip:
                obs_pred[used] ^= 1
        if is_last:
            break
        t_start += s_commit
    return obs_pred


def run_suite_5_verification_controls() -> Dict:
    """
    Reproducible verification controls on independent seeds (95,000 fresh trajectories):
      1. Correlated MWPM (`enable_correlations=True`) + exact DEM edge marginalization on Class I (60k shots).
      2. Exact DEM edge marginalization vs. circuit plug-in on Class III (20k shots).
      3. Full-tail Class III decay until p_Z(t) < 2e-3 (L_act = 1,226, R = 1,234 rounds, 5k shots).
      4. Streaming (W=24, S=12) sliding-window online weight update vs. monolithic R=128 (10k shots).
    """
    print("[Suite 5] Running methodological & streaming verification controls (95,000 fresh trajectories)...", flush=True)
    p_phys = 1.0e-3
    diag_step = math.sqrt(2.0)

    # 1. Class I (r_b=2.5, d=9, +45 deg, 60k shots): Correlated matching + Exact DEM edge marginalization
    d = 9
    shots_c1 = 60_000
    base_z = build_base_circuit(d, d, p_phys, basis="z")
    ps_z = pre_split_circuit_str(base_z)
    data_z, anc_z, (xmin, xmax, ymin, ymax) = _extract_qubit_roles(base_z)
    c_true_z = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
    c_est_z = (c_true_z[0] + diag_step, c_true_z[1] + diag_step)
    dw_tz, aw_tz = compute_spatial_weights(data_z, anc_z, c_true_z, 2.5, mode="disk")
    true_z = inject_burst_fast(ps_z, dw_tz, aw_tz, 4, 1, 0.75, 0.0, "depolarizing")
    dw_bz, aw_bz = compute_spatial_weights(data_z, anc_z, c_est_z, 2.5, mode="bayes_disk", sigma_loc=1.0)
    plug_z = inject_burst_fast(ps_z, dw_bz, aw_bz, 4, 1, 0.75, 0.0, "depolarizing")
    m_exact_z = _build_exact_edge_marginal_matcher(ps_z, data_z, anc_z, c_est_z, 2.5, 1.0, 4, 1, 0.75, 0.0, "depolarizing", n_gh=9)
    m_blind_corr = pymatching.Matching.from_detector_error_model(base_z.detector_error_model(decompose_errors=True), enable_correlations=True)
    m_bayes_corr = pymatching.Matching.from_detector_error_model(plug_z.detector_error_model(decompose_errors=True), enable_correlations=True)

    dets_c1, obs_c1 = true_z.compile_detector_sampler(seed=91001).sample(shots_c1, separate_observables=True)
    obs_c1f = obs_c1[:, 0]
    fb_c1 = make_matcher(base_z).decode_batch(dets_c1)[:, 0] != obs_c1f
    fbc_c1 = m_blind_corr.decode_batch(dets_c1, enable_correlations=True)[:, 0] != obs_c1f
    fp_c1 = make_matcher(plug_z).decode_batch(dets_c1)[:, 0] != obs_c1f
    fe_c1 = m_exact_z.decode_batch(dets_c1)[:, 0] != obs_c1f
    fbyc_c1 = m_bayes_corr.decode_batch(dets_c1, enable_correlations=True)[:, 0] != obs_c1f
    kb_c1 = int(fb_c1.sum())
    pb_c1, pblo_c1, pbhi_c1 = wilson_ci(kb_c1, shots_c1)
    ctrl_c1 = {
        "shots": shots_c1,
        "decoders": {
            "blind": {"shots": shots_c1, "k_dec": kb_c1, "p_fail": pb_c1, "p_fail_lo": pblo_c1, "p_fail_hi": pbhi_c1, "cp_ub95": clopper_pearson_upper(kb_c1, shots_c1), "gain_vs_blind": 1.0, "gain_ci_lo": 1.0, "gain_ci_hi": 1.0},
            "blind_correlated": paired_gain_stats(fb_c1, fbc_c1, seed=92001),
            "bayes_plugin": paired_gain_stats(fb_c1, fp_c1, seed=92002),
            "bayes_exact_edge_marginal": paired_gain_stats(fb_c1, fe_c1, seed=92003),
            "bayes_correlated": paired_gain_stats(fb_c1, fbyc_c1, seed=92004),
        },
        "bayes_corr_vs_blind_corr": paired_gain_stats(fbc_c1, fbyc_c1, seed=92005),
    }
    print(f"  [Ctrl-1 Class I 60k] blind={kb_c1}, blind_corr={int(fbc_c1.sum())}, bayes_plugin={int(fp_c1.sum())}, "
          f"bayes_exact_dem={int(fe_c1.sum())}, bayes_corr={int(fbyc_c1.sum())} "
          f"(vs blind_corr: {ctrl_c1['bayes_corr_vs_blind_corr']['gain_vs_blind']:.2f}x)", flush=True)

    # 2. Class III (p=0.06, tau=80, d=9, R=128, 20k shots): Exact DEM edge marginalization vs plug-in
    shots_c2 = 20_000
    base_x = build_base_circuit(9, 128, p_phys, basis="x")
    ps_x = pre_split_circuit_str(base_x)
    dx_c, ax_c, (x0, x1, y0, y1) = _extract_qubit_roles(base_x)
    ct_x = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
    ce_x = (ct_x[0] + diag_step, ct_x[1] + diag_step)
    dwt_x, awt_x = compute_spatial_weights(dx_c, ax_c, ct_x, 1.8, mode="gaussian")
    true_x = inject_burst_fast(ps_x, dwt_x, awt_x, 4, 120, 0.06, 80.0, "z_biased_phase", 0.05)
    dwb_x, awb_x = compute_spatial_weights(dx_c, ax_c, ce_x, 1.8, mode="bayes_gaussian", sigma_loc=1.0)
    plug_x = inject_burst_fast(ps_x, dwb_x, awb_x, 4, 120, 0.06, 80.0, "z_biased_phase", 0.05)
    m_exact_x = _build_exact_edge_marginal_matcher(ps_x, dx_c, ax_c, ce_x, 1.8, 1.0, 4, 120, 0.06, 80.0, "z_biased_phase", 0.05, n_gh=5)
    ctrl_c2 = eval_paired_decoders(true_x, {
        "blind": make_matcher(base_x),
        "bayes_plugin": make_matcher(plug_x),
        "bayes_exact_edge_marginal": m_exact_x,
    }, shots=shots_c2, seed=91002)
    print(f"  [Ctrl-2 Class III Jensen 20k] blind={ctrl_c2['blind']['k_dec']}, "
          f"plugin={ctrl_c2['bayes_plugin']['k_dec']} ({ctrl_c2['bayes_plugin']['gain_vs_blind']:.3f}x), "
          f"exact_edge={ctrl_c2['bayes_exact_edge_marginal']['k_dec']} ({ctrl_c2['bayes_exact_edge_marginal']['gain_vs_blind']:.3f}x)", flush=True)

    # 3. Class III Full-Tail Truncation Control (tau=360c, p_end < 2e-3 => L_act=1226, R=1234, 5k shots)
    shots_c3 = 5_000
    tau_ft = 360.0
    l_full = int(math.ceil(-tau_ft * math.log(2.0e-3 / 0.06))) + 1  # 1,226 cycles so last round < 2e-3
    r_full = l_full + 8
    base_ft = build_base_circuit(9, r_full, p_phys, basis="x")
    ps_ft = pre_split_circuit_str(base_ft)
    dx_ft, ax_ft, (xf0, xf1, yf0, yf1) = _extract_qubit_roles(base_ft)
    ct_ft = (0.5 * (xf0 + xf1), 0.5 * (yf0 + yf1))
    ce_ft = (ct_ft[0] + diag_step, ct_ft[1] + diag_step)
    dwt_ft, awt_ft = compute_spatial_weights(dx_ft, ax_ft, ct_ft, 1.8, mode="gaussian")
    dwh_ft, awh_ft = compute_spatial_weights(dx_ft, ax_ft, ce_ft, 1.8, mode="hard_halo", halo_pad=1.0)
    dwb_ft, awb_ft = compute_spatial_weights(dx_ft, ax_ft, ce_ft, 1.8, mode="bayes_gaussian", sigma_loc=1.0)
    true_ft = inject_burst_fast(ps_ft, dwt_ft, awt_ft, 4, l_full, 0.06, tau_ft, "z_biased_phase", 0.05)
    ctrl_c3 = eval_paired_decoders(true_ft, {
        "blind": make_matcher(base_ft),
        "hard_erasure": make_matcher(inject_burst_fast(ps_ft, dwh_ft, awh_ft, 4, l_full, 0.48, tau_ft, "z_biased_phase", 0.05)),
        "bayes_conv": make_matcher(inject_burst_fast(ps_ft, dwb_ft, awb_ft, 4, l_full, 0.06, tau_ft, "z_biased_phase", 0.05)),
        "oracle": make_matcher(true_ft),
    }, shots=shots_c3, seed=91003)
    print(f"  [Ctrl-3 Full-Tail R={r_full} 5k] blind={ctrl_c3['blind']['k_dec']}, "
          f"hard={ctrl_c3['hard_erasure']['k_dec']} ({ctrl_c3['hard_erasure']['gain_vs_blind']:.2f}x), "
          f"bayes={ctrl_c3['bayes_conv']['k_dec']} ({ctrl_c3['bayes_conv']['gain_vs_blind']:.2f}x), "
          f"oracle={ctrl_c3['oracle']['k_dec']} ({ctrl_c3['oracle']['gain_vs_blind']:.2f}x)", flush=True)

    # 4. Streaming (W=24, S=12) sliding-window online weight update vs. monolithic R=128 (10k shots)
    shots_c4 = 10_000
    dets_sw, obs_sw = true_x.compile_detector_sampler(seed=91004).sample(shots_c4, separate_observables=True)
    obs_swf = obs_sw[:, 0]
    m_mono_b = make_matcher(base_x)
    m_mono_by = make_matcher(plug_x)
    t_m0 = time.perf_counter()
    fb_mono = m_mono_b.decode_batch(dets_sw)[:, 0] != obs_swf
    fby_mono = m_mono_by.decode_batch(dets_sw)[:, 0] != obs_swf
    us_per_round_mono = 1.0e6 * (time.perf_counter() - t_m0) / (2.0 * shots_c4 * 128.0)
    fb_sw = _sliding_window_decode_batch(base_x, dets_sw, w_rounds=24, s_commit=12) != obs_swf
    fby_sw = _sliding_window_decode_batch(plug_x, dets_sw, w_rounds=24, s_commit=12) != obs_swf
    kb_sw0 = int(fb_mono.sum())
    pb_sw0, pblo_sw0, pbhi_sw0 = wilson_ci(kb_sw0, shots_c4)
    edges_per_round = round(m_mono_by.num_edges / 128.0, 2)
    ctrl_c4 = {
        "shots": shots_c4,
        "window_rounds": 24,
        "commit_rounds": 12,
        "rounds_total": 128,
        "pymatching_nodes": m_mono_by.num_nodes,
        "pymatching_edges": m_mono_by.num_edges,
        "edges_per_round": edges_per_round,
        "inplace_weight_update_kb_per_round": round(edges_per_round * 8.0 / 1024.0, 2),
        "batch_decode_us_per_round": round(us_per_round_mono, 3),
        "decoders": {
            "blind": {"shots": shots_c4, "k_dec": kb_sw0, "p_fail": pb_sw0, "p_fail_lo": pblo_sw0, "p_fail_hi": pbhi_sw0, "cp_ub95": clopper_pearson_upper(kb_sw0, shots_c4), "gain_vs_blind": 1.0, "gain_ci_lo": 1.0, "gain_ci_hi": 1.0},
            "monolithic_bayes": paired_gain_stats(fb_mono, fby_mono, seed=92011),
            "sliding_window_blind": paired_gain_stats(fb_mono, fb_sw, seed=92012),
            "sliding_window_bayes": paired_gain_stats(fb_mono, fby_sw, seed=92013),
        },
        "sliding_bayes_vs_sliding_blind": paired_gain_stats(fb_sw, fby_sw, seed=92014),
    }
    print(f"  [Ctrl-4 Sliding Window W=24,S=12 10k] mono_blind={kb_sw0}, mono_bayes={int(fby_mono.sum())} | "
          f"sw_blind={int(fb_sw.sum())}, sw_bayes={int(fby_sw.sum())} ({edges_per_round} edges/rd, "
          f"{ctrl_c4['inplace_weight_update_kb_per_round']} KB/rd, {us_per_round_mono:.3f} us/rd)", flush=True)

    return {
        "class1_correlated_and_jensen": ctrl_c1,
        "class3_jensen_edge_marginal": {"shots": shots_c2, "decoders": ctrl_c2},
        "class3_full_tail_truncation": {"shots": shots_c3, "duration_cycles": l_full, "rounds": r_full, "decoders": ctrl_c3},
        "sliding_window_streaming": ctrl_c4,
    }


def _enrich_cp_ub95(obj) -> None:
    """Ensure every decoder dict (including cached suites) carries uniform one-sided 95% CP upper bound."""
    if isinstance(obj, dict):
        if "shots" in obj and "k_dec" in obj and "cp_ub95" not in obj:
            obj["cp_ub95"] = clopper_pearson_upper(int(obj["k_dec"]), int(obj["shots"]), alpha=0.05)
        for v in obj.values():
            _enrich_cp_ub95(v)
    elif isinstance(obj, list):
        for item in obj:
            _enrich_cp_ub95(item)


def main() -> None:
    t0 = time.time()
    out_path = Path(__file__).resolve().parent.parent / "data" / "paper_a_burst_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if "--refresh-v13" in sys.argv and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        s1 = existing["suite_1_baseline"]
        s2a = existing["suite_2a_center_sweep"]
        s2a_aniso = existing["suite_2a_anisotropy"]
        s2b = existing["suite_2b_soft_halo_sweep"]
        s2c = run_suite_2c_random_die_jitter()
        s3 = existing["suite_3_temporal_and_phase"]
        s4 = {
            "quiet_false_alarm": existing["suite_4_false_alarm_and_mismatch"]["quiet_false_alarm"],
            "prior_mismatch_and_latency": run_suite_4b_prior_mismatch_only(),
        }
        s4c = run_suite_4c_end_to_end_syndrome_localization()
        s5 = run_suite_5_verification_controls()
        prev_elapsed = float(existing.get("metadata", {}).get("elapsed_seconds", 0.0))
    elif "--only-suite-4c" in sys.argv and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        s1 = existing["suite_1_baseline"]
        s2a = existing["suite_2a_center_sweep"]
        s2a_aniso = existing["suite_2a_anisotropy"]
        s2b = existing["suite_2b_soft_halo_sweep"]
        s2c = existing["suite_2c_random_die_jitter"]
        s3 = existing["suite_3_temporal_and_phase"]
        s4 = existing["suite_4_false_alarm_and_mismatch"]
        s4c = run_suite_4c_end_to_end_syndrome_localization()
        s5 = existing.get("suite_5_verification_controls") or run_suite_5_verification_controls()
        prev_elapsed = float(existing.get("metadata", {}).get("elapsed_seconds", 0.0))
    else:
        s1 = run_suite_1_baseline()
        s2a, s2a_aniso = run_suite_2a_center_sweep()
        s2b = run_suite_2b_soft_halo_sweep()
        s2c = run_suite_2c_random_die_jitter()
        s3 = run_suite_3_temporal_and_phase_bursts()
        s4 = run_suite_4_false_alarm_and_mismatch()
        s4c = run_suite_4c_end_to_end_syndrome_localization()
        s5 = run_suite_5_verification_controls()
        prev_elapsed = 0.0

    for block in (s2a, s2a_aniso, s2b, s2c, s3, s4, s4c, s5):
        _enrich_cp_ub95(block)

    traj_s1 = sum(r["shots"] for r in s1["records"])
    traj_s2a = sum(r["decoders"]["blind"]["shots"] for r in s2a)
    traj_s2a_aniso = sum(r["shots"] for r in s2a_aniso)
    traj_s2b = sum(r["shots"] for r in s2b)
    traj_s2c = sum(r.get("unique_new_shots", r["total_shots"]) for r in s2c)
    traj_s3a = sum(r["decoders"]["blind"]["shots"] for r in s3["depolarizing_tails"])
    traj_s3b = sum(r["decoders"]["blind"]["shots"] for r in s3["z_biased_phase_tails"])
    traj_s4a = sum(r["shots"] for r in s4["quiet_false_alarm"])
    traj_s4b = s4["prior_mismatch_and_latency"]["shots"]
    traj_s4c = (
        s4c["z_disk_end_to_end"]["burst_shots"]
        + s4c["z_disk_end_to_end"]["quiet_calibration_shots"]
        + s4c["x_phase_end_to_end"]["burst_shots"]
        + s4c["x_phase_end_to_end"]["quiet_calibration_shots"]
    )
    traj_s5 = (
        s5["class1_correlated_and_jensen"]["shots"]
        + s5["class3_jensen_edge_marginal"]["shots"]
        + s5["class3_full_tail_truncation"]["shots"]
        + s5["sliding_window_streaming"]["shots"]
    )
    total_traj = (
        traj_s1 + traj_s2a + traj_s2a_aniso + traj_s2b + traj_s2c
        + traj_s3a + traj_s3b + traj_s4a + traj_s4b + traj_s4c + traj_s5
    )

    dec_s2c = sum(
        (5 if r["r_b"] == 2.0 else (5 if r["sigma_loc_aq"] == 0.5 else 3)) * r["total_shots"]
        for r in s2c
    )
    dec_s4c = (
        len(s4c["z_disk_end_to_end"]["decoders"]) * s4c["z_disk_end_to_end"]["burst_shots"]
        + s4c["z_disk_end_to_end"]["quiet_calibration_shots"]
        + 4 * s4c["z_disk_end_to_end"]["quiet_fa_count"]
        + len(s4c["x_phase_end_to_end"]["decoders"]) * s4c["x_phase_end_to_end"]["burst_shots"]
        + s4c["x_phase_end_to_end"]["quiet_calibration_shots"]
        + 3 * s4c["x_phase_end_to_end"]["quiet_fa_count"]
    )
    dec_s5 = (
        len(s5["class1_correlated_and_jensen"]["decoders"]) * s5["class1_correlated_and_jensen"]["shots"]
        + len(s5["class3_jensen_edge_marginal"]["decoders"]) * s5["class3_jensen_edge_marginal"]["shots"]
        + len(s5["class3_full_tail_truncation"]["decoders"]) * s5["class3_full_tail_truncation"]["shots"]
        + len(s5["sliding_window_streaming"]["decoders"]) * s5["sliding_window_streaming"]["shots"]
    )
    dec_evals = (
        traj_s1
        + 5 * traj_s2a
        + sum(len(r["decoders"]) * r["shots"] for r in s2a_aniso)
        + sum(len(r["decoders"]) * r["shots"] for r in s2b)
        + dec_s2c
        + 5 * traj_s3a
        + 6 * traj_s3b
        + sum(len(r["decoders"]) * r["shots"] for r in s4["quiet_false_alarm"])
        + len(s4["prior_mismatch_and_latency"]["decoders"]) * traj_s4b
        + dec_s4c
        + dec_s5
    )

    payload = {
        "metadata": {
            "paper": "Paper A — Soft-Halo & Bayesian-Convolved Surface-Code Burst Decoding",
            "version": "1.3.0",
            "stim_version": stim.__version__,
            "pymatching_version": pymatching.__version__,
            "paired_shots": True,
            "spatial_weight_quantization": "none_exact_6dec",
            "elapsed_seconds": round(prev_elapsed + (time.time() - t0), 2),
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
                "suite_4c_blind_end_to_end": traj_s4c,
                "suite_5_verification_controls": traj_s5,
                "total_unique_circuit_trajectories": total_traj,
                "total_decoder_evaluations": dec_evals,
            },
            "decoder_evaluations_by_suite": {
                "suite_1_baseline": traj_s1,
                "suite_2a_center_sweep": 5 * traj_s2a,
                "suite_2a_anisotropy": sum(len(r["decoders"]) * r["shots"] for r in s2a_aniso),
                "suite_2b_soft_halo_sweep": sum(len(r["decoders"]) * r["shots"] for r in s2b),
                "suite_2c_random_die_jitter": dec_s2c,
                "suite_3a_depol_tails": 5 * traj_s3a,
                "suite_3b_z_phase_tails": 6 * traj_s3b,
                "suite_4a_quiet_false_alarm": sum(len(r["decoders"]) * r["shots"] for r in s4["quiet_false_alarm"]),
                "suite_4b_prior_mismatch": len(s4["prior_mismatch_and_latency"]["decoders"]) * traj_s4b,
                "suite_4c_blind_end_to_end": dec_s4c,
                "suite_5_verification_controls": dec_s5,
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
        "suite_4c_end_to_end": s4c,
        "suite_5_verification_controls": s5,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.time() - t0:.1f}s! Unique trajectories: {total_traj:,} | Decoder evals: {dec_evals:,}", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
