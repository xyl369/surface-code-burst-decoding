# Soft-Halo and Bayesian-Marginalized Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes

**Author:** Xiaoyi Li (Independent Researcher, ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))  
**Version:** `1.2.0` (2026-12-02)  
**License:** MIT

## Overview

Reproducible Stim + PyMatching simulation code, paired-shot statistics, vector figures, regression tests, and LaTeX manuscript for the preprint *Soft-Halo and Bayesian-Marginalized Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes*.

Across **7,740,000 unique circuit-level Stim trajectories** (**30,095,000 paired PyMatching evaluations**) on rotated planar surface codes ($d = 5$--$15$), this repository evaluates one-shot and two-pass MWPM edge-weight updates across single-round depolarizing disks, multi-round quasiparticle relaxation tails, and post-gap-engineering $Z$-biased phase bursts:

- **Single-round depolarizing disks and shift geometry (Suites 2A, 2A-Aniso, 2B):** Quantifies how hard-erasure halo padding depends on boundary clearance (`+y < +x` across all configurations) and discrete lattice-shell alignment (`0.28x` at $r_b = 2.5\,a_q, d = 9$), while soft-halo regularization and closed-form noncentral-$\chi^2_2$ spatial marginalization avoid degradation across all $(r_b, d)$ points.
- **Random 2D impacts and factorization crossover (Suite 2C):** Site-level cluster-bootstrap evaluation across 100 random 2D impact centers per point, identifying the $\sigma_{\mathrm{loc}} \sim 1\,a_q$ crossover of one-shot factorized priors on maximal-amplitude disks.
- **Multi-round depolarizing and post-gap $Z$-biased phase tails (Suites 3A, 3B):** Evaluates Ta/Al quasiparticle tails ($\tau_{\mathrm{qp}} = 1.1$--$33\,\mu\mathrm{s}$, up to $8.68\times$ suppression at $d = 11$) and Willow/Kurilovich-calibrated $Z$-biased phase bursts ($\tau_\phi = 33$--$396\,\mu\mathrm{s}$, $p_{\mathrm{peak}} = 0.04$--$0.09$), where hard erasure ($\pdec = 0.48$) reduces fidelity to $0.06\times$--$0.38\times$ while 2D Gaussian marginalization recovers $87\%$--$96\%$ of oracle gain ($1.81\times$--$2.42\times$) at $396\,\mu\mathrm{s}$.
- **Quiet-round false alarms and parameter mismatch (Suites 4A, 4B):** Quantifies unconditional false-alarm tolerance ($P_{\mathrm{fail\mid FA}} \le 1.76\times 10^{-4}$ at $95\%$ confidence for $d = 9$ $X$-memory) and insensitivity to $0.33\times$--$3.0\times$ amplitude mismatch, $0.5\times$--$2.0\times$ decay mismatch, and $+1/+3$-cycle trigger latency.
- **Sensor-free end-to-end syndrome detection and two-pass MAP localization (Suite 4C):** Combines quiet-calibrated syndrome triggers ($p_{\mathrm{FA}} = 4.4\times 10^{-4}$--$7.0\times 10^{-4}$) with empirical centroid ($\hat{\sigma} = 0.60$--$0.88\,a_q$) and two-pass spatial log-likelihood MAP estimation ($\hat{\sigma} = 0.40$--$0.59\,a_q$), achieving $2.53\times$ (depolarizing disks) and $1.91\times$ ($Z$-phase tails) suppression without external sensors.

## Repository Layout

- `src/burst_decoding_sim.py` — Paired-shot Stim v1.16 + PyMatching v2.4 simulator (Suites 1, 2A, 2A-Aniso, 2B, 2C, 3A, 3B, 4A, 4B, 4C).
- `src/generate_figures.py` — Script generating all 5 vector PDF and 300-DPI PNG figures.
- `data/paper_a_burst_results.json` — Complete simulation outputs and confidence intervals.
- `figures/` — Figures `fig1`--`fig5`.
- `manuscript/` — LaTeX source (`main.tex`), bibliography (`references.bib`), and compiled 13-page `main.pdf`.
- `tests/test_paper_a.py` — Automated mathematical, statistical, and manuscript consistency tests.

## Reproducing Results

```bash
uv venv --python 3.12
uv pip install -r <(python3 -c 'import tomllib; print("\n".join(tomllib.load(open("pyproject.toml","rb"))["project"]["dependencies"]))')

.venv/bin/python src/burst_decoding_sim.py
.venv/bin/python src/generate_figures.py
.venv/bin/pytest -v
```
