# Soft-Halo and Bayesian-Convolved Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes

**Author:** Xiaoyi Li (Independent Researcher, ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))  
**Version:** `v1.0.0` (2026-12-02)  
**License:** MIT

## Overview

This standalone reproducible research repository accompanies the `quant-ph` preprint *Soft-Halo and Bayesian-Convolved Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes*.

Using **6,765,000 paired circuit-level Stim trajectories** (**24,350,000 paired PyMatching evaluations**) across rotated planar surface codes ($d = 5$--$15$), we quantify two major degradation mechanisms of naive hard-erasure halo padding and derive closed-form parameter-free Bayesian spatial convolution updates (exact noncentral-$\chi^2_2$ for disk footprints; exact 2D Gaussian convolution for smooth profiles):

1. **Single-Round Hard-Halo Degradation Trap (Suites 2A/2B):** Under a $1\,a_q$ localization offset on maximal depolarizing disks ($p_{\mathrm{core}} = 0.75$), Hard-Halo ($+1\,a_q, p = 0.75$) spans from $5.33\times$ gain ($r_b = 1.5\,a_q, d = 5$) down to **$0.28\times$ net degradation** ($r_b = 2.5\,a_q, d = 9$), and drops to **$0.07\times$** under $\sigma_{\mathrm{loc}} = 1.5\,a_q$ isotropic jitter at $d = 11$. Conservative Soft-Halo ($p_{\mathrm{halo}} \in [0.03, 0.15]$) eliminates degradation across every tested center-shift regime.
2. **Latent-Center Independence Limit (Suite 2C):** Across 100 random 2D chip impact sites per point ($60{,}000$ paired shots/pt), exact noncentral-$\chi^2_2$ Bayesian convolution dominates at $\sigma_{\mathrm{loc}} = 0.5\,a_q$ (up to **$3.14\times$** at $d = 11$), stays beneficial at $\sigma_{\mathrm{loc}} = 1.0\,a_q$, and rigorously maps the $\sigma_{\mathrm{loc}} \lesssim 1.0\,a_q$ validity boundary of static factorized priors before iterative latent-variable inference is needed.
3. **Multi-Round Ta/Al Depolarizing Tails (Suite 3A):** Parameter-free Bayesian convolution reaches **$8.53\times$** $[7.34, 10.08]$ gain on $33\,\mu\mathrm{s}$ depolarizing tails at $d = 11$ ($157$ vs.\ $1{,}339$ blind errors).
4. **Post-Gap-Engineering $Z$-Biased Phase Bursts (Suite 3B):** On Willow/Kurilovich-regime long-tail $Z$-biased phase bursts ($\tau_\phi = 33$--$396\,\mu\mathrm{s}$, $\sim 25$--$30$ qubits, $X$-memory), Hard-Erasure Halo ($p_{\mathrm{dec}} = 0.48$) degrades logical fidelity to **$0.05\times$--$0.28\times$** of burst-blind MWPM, whereas parameter-free 2D Gaussian Bayesian convolution achieves **$1.77\times$--$2.47\times$** net suppression at $396\,\mu\mathrm{s}$ (capturing **$81\%$--$92\%$** of the Oracle-Exact ceiling with zero hyperparameter tuning).

## Repository Layout

- `src/burst_decoding_sim.py` — Full paired-shot Stim v1.16 + PyMatching v2.4 simulation engine (Suites 1, 2A, 2B, 2C, 3A, 3B).
- `src/generate_figures.py` — Deterministic generator for all 4 publication-grade vector PDF + 300-DPI PNG figures.
- `data/paper_a_burst_results.json` — Complete paired-shot counts, Wilson 95% CIs, paired bootstrap 95% CIs, and Clopper-Pearson zero-count upper bounds.
- `figures/` — Generated PDF and PNG figures (`fig1`--`fig4`).
- `manuscript/` — LaTeX source (`main.tex`), BibTeX (`references.bib`), compiled `main.pdf`.
- `tests/test_paper_a.py` — Automated mathematical invariant, paired-cell conservation, zero-divide guard, and manuscript/BibTeX hygiene test suite.
- `dist/` — Compile-verified arXiv submission tarball (`arxiv_paper_a_v1.0.0.tar.gz`), Zenodo archive (`zenodo_paper_a_v1.0.0.zip`), and `SHA256SUMS.txt`.

## Reproducing All Results

```bash
uv venv --python 3.12
uv pip install -r <(python3 -c 'import tomllib; print("\n".join(tomllib.load(open("pyproject.toml","rb"))["project"]["dependencies"]))')

# 1. Run full 6.765M-trajectory paired simulation (~27 min on Apple Silicon)
.venv/bin/python src/burst_decoding_sim.py

# 2. Regenerate all 4 vector figures
.venv/bin/python src/generate_figures.py

# 3. Verify all mathematical & manuscript consistency guards
.venv/bin/pytest -v
```
