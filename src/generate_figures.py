"""
Publication-Grade APS Vector Figure Generator for Paper A (v1.3.0)
==================================================================
Reads `data/paper_a_burst_results.json` and deterministically produces 5 publication-grade
vector PDF + 300-DPI PNG figures in `figures/`:
  1. fig1_hard_halo_trap_vs_bayes.{pdf,png}
  2. fig2_soft_halo_llr_ucurve.{pdf,png}
  3. fig3_depolarizing_qp_tails.{pdf,png}
  4. fig4_kurilovich_willow_phase_bursts.{pdf,png}
  5. fig5_false_alarm_and_mismatch.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.6,
    "lines.markersize": 5.2,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

COLORS = {
    "blind": "#333333",
    "hard_halo": "#c0392b",
    "hard_erasure": "#c0392b",
    "hard_matched_p": "#e67e22",
    "soft_halo": "#2980b9",
    "bayes_conv": "#1e8449",
    "oracle": "#7d3c98",
}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_fig1(data: dict, out_dir: Path) -> None:
    rows = data["suite_2a_center_sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Logical failure rate vs d at r_b = 2.5 a_q (+45 deg 1.0 a_q shift)
    ax = axes[0]
    sub = [r for r in rows if abs(r["r_b"] - 2.5) < 1e-6 and r["d"] <= 13]
    for key, label, ls, mk in [
        ("blind", "Burst-Blind MWPM", "--", "o"),
        ("hard_halo", r"Hard-Halo ($+1\,a_q$, $p=0.75$)", "-.", "s"),
        ("soft_halo", r"Soft-Halo ($+1\,a_q$, $p=0.09$)", "-", "^"),
        ("bayes_conv", r"Bayesian-Convolved ($\sigma_{\mathrm{loc}}=1\,a_q$)", "-", "D"),
        ("oracle", "Oracle-Exact Erasure", ":", "v"),
    ]:
        ds_pos, ys, lo, hi = [], [], [], []
        for r in sub:
            rec = r["decoders"][key]
            if rec["is_zero_count"]:
                ax.plot(r["d"], rec["p_fail_hi"], marker="v", markersize=6.5,
                        markerfacecolor="none", markeredgecolor=COLORS[key], linestyle="none")
                ax.annotate("95% UB", xy=(r["d"], rec["p_fail_hi"]),
                            xytext=(r["d"] - 0.95, rec["p_fail_hi"] * 0.45),
                            fontsize=7.2, color=COLORS[key],
                            arrowprops=dict(arrowstyle="->", color=COLORS[key], lw=0.8))
                continue
            ds_pos.append(r["d"])
            ys.append(rec["p_fail"])
            lo.append(max(0.0, rec["p_fail"] - rec["p_fail_lo"]))
            hi.append(max(0.0, rec["p_fail_hi"] - rec["p_fail"]))
        ax.errorbar(ds_pos, ys, yerr=[lo, hi], color=COLORS[key], linestyle=ls, marker=mk, capsize=2.5, label=label)
    ax.set_yscale("log")
    ax.set_ylim(5e-6, 1.1)
    ax.set_xlabel(r"Surface-code distance $d$")
    ax.set_ylabel(r"Conditional burst failure $P_{\mathrm{fail}\mid\mathrm{burst}}$")
    ax.set_title(r"(a) Spatial burst ($r_b=2.5\,a_q$, $|\delta\mathbf{r}|=1\,a_q$ at $+45^\circ$)")
    ax.set_xticks([r["d"] for r in sub])
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left")

    # Panel (b): Paired gain ratio G = P_blind / P_dec across (r_b, d) where blind has >= 30 errors
    ax = axes[1]
    selected = [
        (1.5, 5), (1.5, 7), (2.0, 7), (2.0, 9), (2.5, 7), (2.5, 9), (2.5, 11), (3.0, 9), (3.0, 11)
    ]
    pts = []
    for rb, d in selected:
        m = [r for r in rows if abs(r["r_b"] - rb) < 1e-6 and r["d"] == d]
        if m and m[0]["decoders"]["blind"]["k_dec"] >= 30:
            pts.append(m[0])
    x = np.arange(len(pts))
    w = 0.25
    for offset, key, label in [
        (-w, "hard_halo", r"Hard-Halo ($+1\,a_q$)"),
        (0.0, "soft_halo", r"Soft-Halo ($p=0.09$)"),
        (w, "bayes_conv", r"Bayesian-Convolved"),
    ]:
        gs = [r["decoders"][key]["gain_vs_blind"] or 0.0 for r in pts]
        ylo = [max(0.0, (r["decoders"][key]["gain_vs_blind"] or 0.0) - (r["decoders"][key]["gain_ci_lo"] or 0.0)) for r in pts]
        yhi = [max(0.0, (r["decoders"][key]["gain_ci_hi"] or (r["decoders"][key]["gain_vs_blind"] or 0.0)) - (r["decoders"][key]["gain_vs_blind"] or 0.0)) for r in pts]
        ax.bar(x + offset, gs, width=w, color=COLORS[key], alpha=0.88, label=label, yerr=[ylo, yhi], capsize=2.0, error_kw={"lw": 0.9})
    ax.axhline(1.0, color="#111111", linestyle="--", linewidth=1.0, label=r"Break-even ($G=1$)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$r_b$={r['r_b']:.1f}\n$d$={r['d']}" for r in pts], fontsize=7.6)
    ax.set_ylabel(r"Paired gain vs. Blind ($P_{\mathrm{blind}} / P_{\mathrm{dec}}$)")
    ax.set_title(r"(b) Paired gain across $(r_b, d)$ under $1\,a_q$ diagonal shift")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=7.6)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig1_hard_halo_trap_vs_bayes")


def plot_fig2(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Unquantized continuous Soft-Halo optimality curve across p_halo
    ax = axes[0]
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    nice_labels = [
        r"$r_b=2.0,\ d=9,\ |\delta\mathbf{r}|=1.0\,a_q$",
        r"$r_b=2.5,\ d=9,\ |\delta\mathbf{r}|=1.0\,a_q$",
        r"$r_b=3.0,\ d=11,\ |\delta\mathbf{r}|=1.0\,a_q$",
        r"$r_b=2.5,\ d=9,\ |\delta\mathbf{r}|=1.5\,a_q$",
    ]
    for idx, cfg in enumerate(data["suite_2b_soft_halo_sweep"]):
        ps = cfg["p_dep_grid"]
        decs = cfg["decoders"]
        gs = [decs[f"soft_p{p:.3f}"]["gain_vs_blind"] or 0.0 for p in ps]
        lbl = nice_labels[idx] if idx < len(nice_labels) else cfg["label"]
        ax.plot(ps, gs, marker="o", color=palette[idx % len(palette)], label=lbl)
        gb = decs["bayes_conv"]["gain_vs_blind"]
        if gb:
            ax.axhline(gb, color=palette[idx % len(palette)], linestyle=":", linewidth=1.1, alpha=0.75)
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Uniform halo depolarizing prior $p_{\mathrm{halo}}$ (hard erasure $=0.75$)")
    ax.set_ylabel(r"Paired gain vs. Burst-Blind ($G$)")
    ax.set_title(r"(a) Continuous Soft-Halo LLR optimality (dotted: Bayes)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.4)

    # Panel (b): 2D Stochastic random die impacts + isotropic Gaussian localization jitter (cluster bootstrap CIs)
    ax = axes[1]
    s2c = [r for r in data["suite_2c_random_die_jitter"] if abs(r["r_b"] - 3.0) < 1e-6 and r["d"] == 9]
    sigs = [r["sigma_loc_aq"] for r in s2c]
    for key, label, ls, mk in [
        ("hard_halo", r"Hard-Halo ($+\sigma_{\mathrm{loc}}$)", "-.", "s"),
        ("soft_halo", r"Soft-Halo ($p=0.09$)", "-", "^"),
        ("bayes_conv", r"Bayesian-Convolved (exact $\chi'^2_2$)", "-", "D"),
        ("oracle", "Oracle-Exact", ":", "v"),
    ]:
        gs = [r["decoders"][key]["gain_vs_blind"] or 0.0 for r in s2c]
        lo = [max(0.0, (r["decoders"][key]["gain_vs_blind"] or 0.0) - (r["decoders"][key]["gain_ci_lo"] or 0.0)) for r in s2c]
        hi = [max(0.0, (r["decoders"][key]["gain_ci_hi"] or (r["decoders"][key]["gain_vs_blind"] or 0.0)) - (r["decoders"][key]["gain_vs_blind"] or 0.0)) for r in s2c]
        ax.errorbar(sigs, gs, yerr=[lo, hi], color=COLORS[key], linestyle=ls, marker=mk, capsize=3.0, label=label)
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_ylim(0.11, 22.0)
    ax.set_xticks(sigs)
    ax.set_xlabel(r"Localization uncertainty $\sigma_{\mathrm{loc}}$ [$a_q$]")
    ax.set_ylabel(r"Paired gain vs. Blind (100-site cluster CI, $d=9$)")
    ax.set_title(r"(b) Random 2D die hits ($r_b=3.0\,a_q$, $60\mathrm{k}$ shots/pt)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.5)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig2_soft_halo_llr_ucurve")


def plot_fig3(data: dict, out_dir: Path) -> None:
    rows = data["suite_3_temporal_and_phase"]["depolarizing_tails"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

    # Panel (a): Failure vs tau_qp at d = 9
    ax = axes[0]
    sub = [r for r in rows if r["d"] == 9]
    taus = [r["tau_us"] for r in sub]
    for key, label, ls, mk in [
        ("blind", "Burst-Blind MWPM", "--", "o"),
        ("hard_halo", r"Hard-Halo ($+1\,a_q$)", "-.", "s"),
        ("soft_halo", r"Soft-Halo ($+1\,a_q$)", "-", "^"),
        ("bayes_conv", r"Bayesian-Convolved", "-", "D"),
        ("oracle", "Oracle-Exact", ":", "v"),
    ]:
        ys = [max(r["decoders"][key]["p_fail"], 1e-5) for r in sub]
        lo = [max(0.0, r["decoders"][key]["p_fail"] - r["decoders"][key]["p_fail_lo"]) for r in sub]
        hi = [max(0.0, r["decoders"][key]["p_fail_hi"] - r["decoders"][key]["p_fail"]) for r in sub]
        ax.errorbar(taus, ys, yerr=[lo, hi], color=COLORS[key], linestyle=ls, marker=mk, capsize=2.5, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Quasiparticle decay constant $\tau_{\mathrm{qp}}$ [$\mu\mathrm{s}$]")
    ax.set_ylabel(r"Conditional burst failure $P_{\mathrm{fail}\mid\mathrm{burst}}$ ($d=9$)")
    ax.set_title(r"(a) Ta/Al depolarizing tails ($r_b=1.5\,a_q$, $p_{\mathrm{peak}}=0.50$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.6)

    # Panel (b): Scaling with d at measured Li et al. (2025) 33 us tail (tau=30 cycles, dur=167)
    ax = axes[1]
    sub2 = [r for r in rows if abs(r["tau_cycles"] - 30.0) < 1e-6]
    ds = [r["d"] for r in sub2]
    for key, label, ls, mk in [
        ("blind", "Burst-Blind", "--", "o"),
        ("hard_halo", "Hard-Halo", "-.", "s"),
        ("soft_halo", "Soft-Halo", "-", "^"),
        ("bayes_conv", "Bayesian-Convolved", "-", "D"),
        ("oracle", "Oracle-Exact", ":", "v"),
    ]:
        ys = [max(r["decoders"][key]["p_fail"], 1e-5) for r in sub2]
        lo = [max(0.0, r["decoders"][key]["p_fail"] - r["decoders"][key]["p_fail_lo"]) for r in sub2]
        hi = [max(0.0, r["decoders"][key]["p_fail_hi"] - r["decoders"][key]["p_fail"]) for r in sub2]
        ax.errorbar(ds, ys, yerr=[lo, hi], color=COLORS[key], linestyle=ls, marker=mk, capsize=2.5, label=label)
    ax.set_yscale("log")
    ax.set_xticks(ds)
    ax.set_xlabel(r"Surface-code distance $d$")
    ax.set_ylabel(r"Conditional burst failure $P_{\mathrm{fail}\mid\mathrm{burst}}$")
    ax.set_title(r"(b) Distance scaling at $\tau_{\mathrm{qp}}=33\,\mu\mathrm{s}$ (Ta/Al regime)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.6)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig3_depolarizing_qp_tails")


def plot_fig4(data: dict, out_dir: Path) -> None:
    rows = data["suite_3_temporal_and_phase"]["z_biased_phase_tails"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Willow/Kurilovich Z-biased phase burst failure vs tau_phi (33 - 396 us) at d = 9, p_peak = 0.06
    ax = axes[0]
    sub = sorted([r for r in rows if abs(r["p_peak_z"] - 0.06) < 1e-6 and r["d"] == 9], key=lambda r: r["tau_us"])
    taus = [r["tau_us"] for r in sub]
    for key, label, ls, mk in [
        ("hard_erasure", r"Hard-Erasure Halo ($p_{\mathrm{dec}}=0.48$)", "-.", "s"),
        ("blind", "Burst-Blind MWPM", "--", "o"),
        ("hard_matched_p", r"Matched-Peak Hard Disk ($+1\,a_q$)", "--", "P"),
        ("soft_halo", r"Soft-Halo ($0.35\,p_{\mathrm{peak}}$)", "-", "^"),
        ("bayes_conv", r"Bayesian-Convolved (2D Gauss.)", "-", "D"),
        ("oracle", "Oracle-Exact", ":", "v"),
    ]:
        ys = [max(r["decoders"][key]["p_fail"], 1e-5) for r in sub]
        lo = [max(0.0, r["decoders"][key]["p_fail"] - r["decoders"][key]["p_fail_lo"]) for r in sub]
        hi = [max(0.0, r["decoders"][key]["p_fail_hi"] - r["decoders"][key]["p_fail"]) for r in sub]
        ax.errorbar(taus, ys, yerr=[lo, hi], color=COLORS[key], linestyle=ls, marker=mk, capsize=2.5, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Phase-burst decay constant $\tau_\phi$ [$\mu\mathrm{s}$] (burst decay $\sim 400\,\mu\mathrm{s}$)")
    ax.set_ylabel(r"Conditional $X$-memory failure $P_{\mathrm{fail}\mid\mathrm{burst}}$ ($d=9$)")
    ax.set_title("(a) Gap-engineered $Z$-phase tails ($p_{\\mathrm{peak}}=0.06$, ~25-30 qubits)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right", fontsize=7.2)

    # Panel (b): Distance scaling at tau_phi = 198 us (180 cycles), p_peak = 0.06 (d = 7, 9, 11, 13)
    ax = axes[1]
    sub2 = sorted([r for r in rows if abs(r["p_peak_z"] - 0.06) < 1e-6 and abs(r["tau_cycles"] - 180.0) < 1e-6], key=lambda r: r["d"])
    ds = [r["d"] for r in sub2]
    for key, label, ls, mk in [
        ("hard_erasure", "Hard-Erasure Halo", "-.", "s"),
        ("blind", "Burst-Blind", "--", "o"),
        ("hard_matched_p", "Matched-Peak Disk", "--", "P"),
        ("soft_halo", "Soft-Halo", "-", "^"),
        ("bayes_conv", "Bayesian-Convolved", "-", "D"),
        ("oracle", "Oracle-Exact", ":", "v"),
    ]:
        ds_pos, ys, lo, hi = [], [], [], []
        for r in sub2:
            rec = r["decoders"][key]
            if rec["is_zero_count"]:
                ax.plot(r["d"], rec["p_fail_hi"], marker="v", markersize=6.2,
                        markerfacecolor="none", markeredgecolor=COLORS[key], linestyle="none")
                ax.annotate("95% UB", xy=(r["d"], rec["p_fail_hi"]),
                            xytext=(r["d"] - 1.25, rec["p_fail_hi"] * 0.45),
                            fontsize=7.0, color=COLORS[key],
                            arrowprops=dict(arrowstyle="->", color=COLORS[key], lw=0.8))
                continue
            ds_pos.append(r["d"])
            ys.append(rec["p_fail"])
            lo.append(max(0.0, rec["p_fail"] - rec["p_fail_lo"]))
            hi.append(max(0.0, rec["p_fail_hi"] - rec["p_fail"]))
        ax.errorbar(ds_pos, ys, yerr=[lo, hi], color=COLORS[key], linestyle=ls, marker=mk, capsize=2.5, label=label)
    ax.set_yscale("log")
    ax.set_ylim(2e-5, 0.85)
    ax.set_xticks(ds)
    ax.set_xlabel(r"Surface-code distance $d$")
    ax.set_ylabel(r"Conditional $X$-memory failure $P_{\mathrm{fail}\mid\mathrm{burst}}$")
    ax.set_title(r"(b) Distance scaling at $\tau_\phi = 198\,\mu\mathrm{s}$ ($p_{\mathrm{peak}}=0.06$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.3)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig4_kurilovich_willow_phase_bursts")


def plot_fig5(data: dict, out_dir: Path) -> None:
    s4 = data["suite_4_false_alarm_and_mismatch"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Quiet-round false-alarm failure probability P_fail|FA vs d (Quiet X-memory, R=128 rounds)
    ax = axes[0]
    qx = sorted([r for r in s4["quiet_false_alarm"] if r["regime"] == "quiet_x_memory_phase_trigger"], key=lambda r: r["d"])
    ds = [r["d"] for r in qx]
    for key, label, ls, mk in [
        ("hard_erasure", r"False-Alarm Hard-Erasure ($p_{\mathrm{dec}}=0.48$)", "-.", "s"),
        ("hard_matched_p", r"False-Alarm Matched-Peak Disk ($p=0.06$)", "--", "P"),
        ("bayes_conv", r"False-Alarm Bayes-Conv. (2D Gauss.)", "-", "D"),
        ("soft_halo", r"False-Alarm Soft-Halo ($0.35\,p_{\mathrm{peak}}$)", "-", "^"),
        ("blind", "Quiet Burst-Blind Baseline", ":", "o"),
    ]:
        ys, lo, hi = [], [], []
        for r in qx:
            rec = r["decoders"][key]
            if rec["is_zero_count"]:
                ax.plot(r["d"], rec["p_fail_hi"], marker="v", markersize=6.0,
                        markerfacecolor="none", markeredgecolor=COLORS[key], linestyle="none")
                ys.append(np.nan)
                lo.append(0.0)
                hi.append(0.0)
            else:
                ys.append(rec["p_fail"])
                lo.append(max(0.0, rec["p_fail"] - rec["p_fail_lo"]))
                hi.append(max(0.0, rec["p_fail_hi"] - rec["p_fail"]))
        ds_ok = [d for d, y in zip(ds, ys) if not np.isnan(y)]
        ys_ok = [y for y in ys if not np.isnan(y)]
        lo_ok = [l for y, l in zip(ys, lo) if not np.isnan(y)]
        hi_ok = [h for y, h in zip(ys, hi) if not np.isnan(y)]
        if ds_ok:
            ax.errorbar(ds_ok, ys_ok, yerr=[lo_ok, hi_ok], color=COLORS[key], linestyle=ls, marker=mk, capsize=2.5, label=label)
    ax.set_yscale("log")
    ax.set_xticks(ds)
    ax.set_ylim(3e-7, 0.48)
    ax.set_xlabel(r"Surface-code distance $d$ ($R=128$ quiet rounds)")
    ax.set_ylabel(r"Quiet false-alarm failure $P_{\mathrm{fail}\mid\mathrm{FA}}$")
    ax.set_title(r"(a) Quiet-round false-alarm immunity ($X$-memory, no burst)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=6.9)

    # Panel (b): Prior miscalibration & onset latency robustness (Suite 4B, d=9, p_true=0.06, tau=80c)
    ax = axes[1]
    mm = s4["prior_mismatch_and_latency"]["decoders"]
    bars = [
        ("bayes_matched", "Matched\nPrior"),
        ("bayes_p0.33x", r"$\hat{p}=0.33p$"),
        ("bayes_p0.50x", r"$\hat{p}=0.5p$"),
        ("bayes_p2.00x", r"$\hat{p}=2.0p$"),
        ("bayes_p3.00x", r"$\hat{p}=3.0p$"),
        ("bayes_tau0.50x", r"$\hat{\tau}=0.5\tau$"),
        ("bayes_tau2.00x", r"$\hat{\tau}=2.0\tau$"),
        ("bayes_delay_1cyc", r"$\Delta t_0=+1\mathrm{c}$"),
        ("bayes_delay_3cyc", r"$\Delta t_0=+3\mathrm{c}$"),
    ]
    x = np.arange(len(bars))
    gs = [mm[k]["gain_vs_blind"] for k, _ in bars]
    ylo = [max(0.0, mm[k]["gain_vs_blind"] - mm[k]["gain_ci_lo"]) for k, _ in bars]
    yhi = [max(0.0, mm[k]["gain_ci_hi"] - mm[k]["gain_vs_blind"]) for k, _ in bars]
    cols = ["#1e8449"] + ["#27ae60"] * 6 + ["#2980b9"] * 2
    ax.bar(x, gs, width=0.62, color=cols, alpha=0.88, yerr=[ylo, yhi], capsize=2.5, error_kw={"lw": 0.9})
    ax.axhline(mm["oracle"]["gain_vs_blind"], color="#7d3c98", linestyle=":", lw=1.4, label=f"Oracle-Exact ({mm['oracle']['gain_vs_blind']:.2f}x)")
    ax.axhline(1.0, color="#222222", linestyle="--", lw=1.0, label="Burst-Blind (1.00x)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bars], fontsize=7.2, rotation=22)
    ax.set_ylim(0.0, max(mm["oracle"]["gain_vs_blind"] * 1.18, 2.7))
    ax.set_ylabel(r"Paired gain vs. Blind ($G$, $30\mathrm{k}$ shots)")
    ax.set_title(r"(b) Robustness to $3\times$ prior mismatch & trigger delay ($d=9$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=7.5)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig5_false_alarm_and_mismatch")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "data" / "paper_a_burst_results.json").read_text(encoding="utf-8"))
    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1(data, out_dir)
    plot_fig2(data, out_dir)
    plot_fig3(data, out_dir)
    plot_fig4(data, out_dir)
    plot_fig5(data, out_dir)
    print(f"Generated all 5 Paper A v1.3.0 vector figures in {out_dir}")


if __name__ == "__main__":
    main()
