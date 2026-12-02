# Soft-Halo and Bayesian-Convolved Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes (`v1.1.0`)

**Author:** Xiaoyi Li (Independent Researcher, ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))  
**Version:** `v1.1.0` (2026-12-02)  
**License:** MIT

## Overview

This standalone reproducible research repository accompanies the `quant-ph` preprint *Soft-Halo and Bayesian-Convolved Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes* (`v1.1.0`).

Using **7,625,000 paired circuit-level Stim trajectories** (**29,800,000 paired PyMatching evaluations**) injected at continuous six-decimal spatial-weight precision (zero weight binning) across rotated planar surface codes ($d = 5$--$15$), we quantify severe conditional and false-alarm degradation modes of hard-erasure halo padding and derive tuning-free closed-form Bayesian spatial convolution updates (exact noncentral-$\chi^2_2$ for disk footprints; exact 2D Gaussian convolution for smooth profiles):

1. **Anisotropic Single-Round Hard-Halo Trap (Suites 2A, 2A-Aniso, 2B):** Under an exact $|\delta\mathbf{r}| = 1.0\,a_q$ diagonal ($+45^\circ$) shift on maximal depolarizing disks ($p_{\mathrm{core}} = 0.75$), Hard-Halo ($+1\,a_q, p = 0.75$) swings from $5.33\times$ gain ($r_b = 1.5\,a_q, d = 5$) down to **$0.28\times$ net degradation** ($r_b = 2.5\,a_q, d = 9$), and drops to **$0.07\times$** under $\sigma_{\mathrm{loc}} = 1.5\,a_q$ random-site jitter at $d = 11$. On identical trajectories (`Suite 2A-Aniso`), the trap is governed by rotated-surface-code boundary anisotropy ($+x$: $1.08\times$ vs.\ $+y$: $0.56\times$ vs.\ $+45^\circ$: $0.23\times$ at $r_b = 2.5\,a_q, d = 9$). Continuous Soft-Halo ($p_{\mathrm{halo}} = 0.09$) and tuning-free Bayesian convolution (up to **$5.97\times$** at $r_b = 1.5, d = 5$ and **$1.44\times$** at $r_b = 2.5, d = 9$) eliminate degradation across all regimes.
2. **100-Site Cluster-Bootstrap Latent-Center Limit (Suite 2C):** Across 100 uniform 2D chip impact sites per point ($60{,}000$ paired shots/pt, 4,000-draw site-level cluster bootstrap CIs), exact noncentral-$\chi^2_2$ Bayesian convolution dominates at $\sigma_{\mathrm{loc}} = 0.5\,a_q$ (up to **$3.83\times$** $[2.52, 6.50]$ at $d = 11$), stays above break-even at $\sigma_{\mathrm{loc}} = 1.0\,a_q$, and maps the $\sigma_{\mathrm{loc}} \lesssim 1.0\,a_q$ validity boundary of static factorized priors before iterative latent-center inference is required.
3. **Exact-Truncation Ta/Al Depolarizing Tails (Suite 3A):** Strictly truncating multi-round tails at $p_{\mathrm{dep}} < 2\times 10^{-3}$ ($L_{\mathrm{act}} = 1, 29, 101, 167$ cycles), tuning-free Bayesian convolution reaches **$8.68\times$** $[7.32, 10.52]$ gain on $33\,\mu\mathrm{s}$ depolarizing tails at $d = 11$ ($125$ vs.\ $1{,}085$ blind errors).
4. **Post-Gap-Engineering $Z$-Biased Phase Bursts (Suite 3B):** On Willow/Kurilovich-class long-tail $Z$-biased phase bursts ($\tau_\phi = 33$--$396\,\mu\mathrm{s}$, $\sim 25$--$30$ qubits, $X$-memory), Hard-Erasure Halo ($p_{\mathrm{dec}} = 0.48$) degrades fidelity to **$0.06\times$--$0.38\times$** of burst-blind MWPM, whereas tuning-free 2D Gaussian Bayesian convolution achieves **$1.81\times$--$2.42\times$** gain at $396\,\mu\mathrm{s}$ (**$87\%$--$96\%$** of Oracle-Exact; up to **$2.50\times$** and $38.6\times$ fewer errors than Hard-Erasure at $198\,\mu\mathrm{s}, p = 0.04, d = 11$).
5. **Quiet-Round False-Alarm Immunity & Prior-Mismatch Robustness (Suites 4A, 4B):** Directly answering Kim (2026), on quiet burst-free $X$-memory ($R = 128$ rounds), a false-alarm Hard-Erasure trigger inflates logical failures by $1{,}831\times$ at $d = 9$ ($1 \to 1{,}831$ in $50\mathrm{k}$ shots) and $0 \to 101$ at $d = 11$, whereas Soft-Halo ($1$ and $0$ failures) and 2D Gaussian Bayesian convolution ($3$ and $0$ failures) cut quiet false-alarm risk by **$>600\times$** (tolerating $p_{\mathrm{FA}} < 294\,p_B$). Miscalibrating $\hat{p}_{\mathrm{peak}}$ across $0.33\times$--$3.0\times$, $\hat{\tau}_{\mathrm{cyc}}$ across $0.5\times$--$2.0\times$, or delaying trigger onset by $+1/+3$ QEC cycles preserves $1.67\times$--$1.88\times$ suppression.

## Repository Layout

- `src/burst_decoding_sim.py` — Full paired-shot Stim v1.16 + PyMatching v2.4 simulation engine (`v1.1.0`: Suites 1, 2A, 2A-Aniso, 2B, 2C, 3A, 3B, 4A, 4B).
- `src/generate_figures.py` — Deterministic generator for all 5 publication-grade vector PDF + 300-DPI PNG figures.
- `data/paper_a_burst_results.json` — Complete paired-shot counts, Wilson 95% CIs, paired & 100-site cluster bootstrap 95% CIs, and Clopper-Pearson zero-count upper bounds.
- `figures/` — Generated PDF and PNG figures (`fig1`--`fig5`).
- `manuscript/` — LaTeX source (`main.tex`), BibTeX (`references.bib`, 26 verified entries), compiled 13-page `main.pdf`.
- `tests/test_paper_a.py` — Automated mathematical invariant, zero-quantization, cluster-bootstrap, false-alarm, and manuscript/BibTeX hygiene test suite.
- `dist/` — Compile-verified arXiv submission tarball (`arxiv_paper_a_v1.1.0.tar.gz`), Zenodo archive (`zenodo_paper_a_v1.1.0.zip`), `SHA256SUMS.txt`, and `ARXIV_PAPER_A_SUBMISSION_AND_ENDORSER_KIT.md`.

## Reproducing All Results

```bash
uv venv --python 3.12
uv pip install -r <(python3 -c 'import tomllib; print("\n".join(tomllib.load(open("pyproject.toml","rb"))["project"]["dependencies"]))')

# 1. Run full 7.625M-trajectory paired simulation (~30 min on Apple Silicon)
.venv/bin/python src/burst_decoding_sim.py

# 2. Regenerate all 5 vector figures
.venv/bin/python src/generate_figures.py

# 3. Verify all 5 automated mathematical & manuscript consistency guards
.venv/bin/pytest -v
```
