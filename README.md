# Soft-Halo and Bayesian-Marginalized Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes

**Author:** Xiaoyi Li (Independent Researcher, ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))  
**Version:** `1.3.0` (2026-12-06)  
**Repository:** [https://github.com/xyl369/surface-code-burst-decoding](https://github.com/xyl369/surface-code-burst-decoding)  
**Zenodo DOI:** [10.5281/zenodo.24884881](https://doi.org/10.5281/zenodo.24884881)  
**License:** MIT

## Overview

Reproducible Stim + PyMatching simulation code, paired-shot statistics, vector figures, regression tests, and LaTeX manuscript for the preprint *Soft-Halo and Bayesian-Marginalized Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes*.

Across **8,005,000 unique circuit-level Stim trajectories** (**30,400,821 PyMatching evaluations**) on rotated planar surface codes ($d = 5$--$15$), this repository evaluates one-shot, two-pass, and sliding-window MWPM edge-weight updates across single-round depolarizing disks, multi-round quasiparticle relaxation tails, and post-gap-engineering $Z$-biased phase bursts:

- **Single-round depolarizing disks and shift geometry (Suites 2A, 2A-Aniso, 2B):** Quantifies how hard-erasure halo padding depends on $X$-boundary clearance (`+y < +x` across all configurations) and discrete lattice-shell alignment (`0.28x` at $r_b = 2.5\,a_q, d = 9$), while soft-halo regularization and closed-form noncentral-$\chi^2_2$ spatial marginalization avoid degradation across all $(r_b, d)$ points and compound cleanly with correlated matching (`enable_correlations=True`).
- **Random 2D impacts and factorization crossover (Suite 2C):** Site- and trajectory-paired cluster-bootstrap evaluation across 100 shared random 2D impact centers per $(r_b, d)$, showing Bayesian marginalization leading for $\sigma_{\mathrm{loc}} \le 1\,a_q$ and Soft-Halo outperforming one-shot factorized priors at $\sigma_{\mathrm{loc}} = 1.5\,a_q$.
- **Multi-round depolarizing and post-gap $Z$-biased phase tails (Suites 3A, 3B, 5):** Evaluates Ta/Al quasiparticle tails ($\tau_{\mathrm{qp}} = 1.1$--$33\,\mu\mathrm{s}$, up to $8.68\times$ suppression at $d = 11$) and Willow/Kurilovich-calibrated $Z$-biased phase bursts ($\tau_\phi = 33$--$396\,\mu\mathrm{s}$, $p_{\mathrm{peak}} = 0.04$--$0.09$, verified out to $R = 1{,}234$ full-tail rounds), where hard erasure ($p_{\mathrm{dec}} = 0.48$) reduces fidelity to $0.06\times$--$0.38\times$ while 2D Gaussian marginalization recovers $75\%$--$96\%$ of oracle gain ($1.81\times$--$2.42\times$ at $396\,\mu\mathrm{s}$) and retains $100\%$ accuracy under bounded $(W=24, S=12)$ sliding-window in-place edge updates ($3.24\,\mathrm{KB}$/round at $d=9$).
- **Quiet-round false alarms and parameter mismatch (Suites 4A, 4B):** Quantifies uniform one-sided $95\%$ Clopper-Pearson false-alarm upper bounds ($P_{\mathrm{UB},95} = 1.55\times 10^{-4}$ for $d = 9$ $X$-memory) and insensitivity to $0.33\times$--$3.0\times$ amplitude mismatch, $0.5\times$--$2.0\times$ decay mismatch, and $+1/+3$-cycle trigger latency.
- **Sensor-free end-to-end detection, selection bias, and rare-event break-even (Suite 4C):** Evaluates $500\mathrm{k}$ ($Z$) and $100\mathrm{k}$ ($X$) quiet calibrations, directly decoding all quiet false-alarm trajectories (`15/146` Hard-Halo and `4/146` Centroid-Bayes failures vs. `0/146` for Two-Pass MAP and Capped MAP), achieving $1.95\times$--$2.53\times$ ($1.31\times$--$2.09\times$ at $p_{\mathrm{FA}} = 0.2\text{--}1.0\times 10^{-5}$) conditional suppression while delineating the unconditional $\sim 1\,\mathrm{hr}^{-1}$ break-even threshold.

## Repository Layout

- `src/burst_decoding_sim.py` — Paired-shot Stim v1.16 + PyMatching v2.4 simulator (Suites 1, 2A, 2A-Aniso, 2B, 2C, 3A, 3B, 4A, 4B, 4C, 5).
- `src/generate_figures.py` — Script generating all 5 vector PDF and 300-DPI PNG figures.
- `data/paper_a_burst_results.json` — Complete simulation outputs and confidence intervals.
- `figures/` — Figures `fig1`--`fig5`.
- `manuscript/` — LaTeX source (`main.tex`), bibliography (`references.bib`), and compiled 15-page `main.pdf`.
- `tests/test_paper_a.py` — Automated mathematical, statistical, and manuscript consistency tests.

## Reproducing Results

```bash
uv venv --python 3.12
uv pip install -r <(python3 -c 'import tomllib; print("\n".join(tomllib.load(open("pyproject.toml","rb"))["project"]["dependencies"]))')

.venv/bin/python src/burst_decoding_sim.py
.venv/bin/python src/generate_figures.py
.venv/bin/pytest -v
```
