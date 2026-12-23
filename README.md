# Surface-code decoding under imperfect burst localization

**Xiaoyi Li** · Independent researcher · [ORCID](https://orcid.org/0009-0000-0482-2376)

## Current preprint · v1.5.0 · 23 Dec 2026

**[When does averaging over possible burst locations help surface-code decoding?](https://doi.org/10.5281/zenodo.25559772)**

[Preprint PDF](https://zenodo.org/records/25559772/files/Paper-A-v1.5.0.pdf) · [Reproducibility package](https://zenodo.org/records/25559772/files/Reproducibility.zip) · [LaTeX source](https://zenodo.org/records/25559772/files/Manuscript-Source.zip) · [Zenodo 10.5281/zenodo.25559772](https://doi.org/10.5281/zenodo.25559772)

In a distance-9 surface-code simulation, the same 12,000 phase-burst records were decoded using ordinary matching. When the location estimate was correct, averaging over possible centers increased logical failures from 699 to 758 compared with direct placement. With the estimate shifted two lattice pitches along +x, averaging reduced failures from 1,187 to 1,102. With an equal shift along +y, direct placement gave 781 failures and averaging gave 802. The +y difference was inconclusive.

A separate disk experiment compared both updates with static matching. Both lost to static matching for vertical displacements in a Z memory and horizontal displacements in an X memory at distance 9. These simulations leave the net benefit at low burst rates unresolved.

The Zenodo reproducibility package includes simulation drivers, paired outcomes and statistical checks for v1.5.0. The code and data in this checkout reproduce the original v1.3.0 study.

**Author contribution and AI use.** Xiaoyi Li defined the research question, requested the comparisons and follow-up checks, and critically reviewed the results and their limitations. OpenAI Codex helped propose and run the experiments, derive the counterexample, analyze results, prepare figures and draft the text. Google Antigravity assisted with physical interpretations, cross-checks and revision. Both tools assisted with literature and reference checks. Li takes responsibility for the manuscript. [Full disclosure, p. 8](https://zenodo.org/records/25559772/files/Paper-A-v1.5.0.pdf#page=8)

## Earlier preprint · v1.4.0 · Archived 17 December 2026

**[When Spatial Reweighting Helps or Hurts Surface-Code Decoding under Error Bursts](https://doi.org/10.5281/zenodo.25320725)**

[Read the paper (PDF)](https://zenodo.org/records/25320725/files/Spatial_Reweighting_SurfaceCode_Bursts.pdf) · [Verification package (ZIP)](https://zenodo.org/records/25320725/files/Spatial_Reweighting_SurfaceCode_Bursts_verification.zip) · [DOI 10.5281/zenodo.25320725](https://doi.org/10.5281/zenodo.25320725)

In a distance-9 simulation with a single-round depolarizing burst, changing only the direction of a one-spacing offset reversed the effect of hard padding under ordinary matching. On the same 60,000 records, ordinary matching gave **446 logical failures for a +x shift and 857 for a +y shift**, compared with 582 for blind matching. With correlated matching, both counts exceeded their corresponding blind baseline.

The Zenodo ZIP includes the revised manuscript source, matched controls and verification scripts. Start with its `README.md` for Section 6 and `probes/README.md` for Appendix B. The package reuses the original simulator from [commit `6a73b8b`](https://github.com/xyl369/surface-code-burst-decoding/tree/6a73b8b561585914bdf69df1df485f10a5cd39ff).

## Repository contents · v1.3.0 · 6 December 2026

This checkout, its GitHub release and [citation metadata](CITATION.cff) cover the earlier version of the same study. The example below replays four original Table 2 settings. Use the Zenodo package for the version you want to reproduce.

[Earlier paper (PDF)](manuscript/main.pdf) · [Table 2](manuscript/main.tex#L176-L196) · [Simulation data](data/paper_a_burst_results.json) · [DOI 10.5281/zenodo.24884881](https://doi.org/10.5281/zenodo.24884881)

**When a burst is mislocated, does expanding the assumed damaged region help?** In these rotated surface-code simulations, the answer changes with the burst radius and the code distance. The comparison holds the sampled syndromes and logical observables fixed across minimum-weight perfect matching (MWPM) decoders at each point.

## Four comparisons from Table 2

Each row reports **logical failures in 60,000 paired shots**. Lower counts are better. In this Z-memory experiment, a central depolarizing disk acts for one known round with core probability 0.75 and background circuit error probability 0.001. The estimated center is shifted by one qubit spacing along the +45° diagonal. Radius is in qubit spacings.

| Distance | Radius | Burst-blind | Hard halo | Soft halo | Gaussian-marginalized |
|---:|---:|---:|---:|---:|---:|
| 9 | 2.5 | 578 | 2,037 | 438 | 401 |
| 7 | 2.5 | 9,275 | 3,471 | 4,684 | 2,570 |
| 9 | 2.0 | 278 | 222 | 131 | 147 |
| 7 | 2.0 | 5,044 | 2,857 | 3,073 | 1,732 |

At distance 9 and radius 2.5, the blind-to-marginalized failure ratio is **1.44** (95% paired bootstrap interval 1.30–1.61). Hard padding increases failures here but reduces them at distance 7. At distance 9 and radius 2.0, the soft halo has the lower observed count of the two soft methods. These counts alone do not establish a significant difference between them.

The two halo methods add one spacing to the disk, assigning the added region probability 0.75 or 0.09. The Gaussian model averages disk membership over uncertainty in the center (σ = 1 spacing) before matching. This is a factorized reweighting of the decoding graph. The [implementation](src/burst_decoding_sim.py#L440-L497) also evaluates an oracle supplied with the true disk.

## Reproduce the comparison

From a checkout of this repository, use Python 3.12 and [uv](https://docs.astral.sh/uv/). The [example](examples/replay_table_ii.py) runs four points with the original seeds, prints the five decoder counts alongside the archive, and leaves the data file unchanged. Different Stim versions or CPU architectures can produce different samples for the same seed.

```bash
uv sync --frozen
.venv/bin/python examples/replay_table_ii.py
.venv/bin/python -m pytest -q
```

To regenerate all five [figures](figures) from stored results, run `.venv/bin/python src/generate_figures.py`. To rerun the full simulation, run `.venv/bin/python src/burst_decoding_sim.py` in a separate checkout. This replaces the result file. The full dataset contains 8,005,000 sampled trajectories and 30,400,821 decoder evaluations.

![Paired logical failure rates and gain across distances and disk radii](figures/fig1_hard_halo_trap_vs_bayes.png)

## What can be inferred?

**Scope clarification for v1.3.0 · 14 December 2026.** Table 2 shows selected settings. Across the full [21-point disk sweep](data/paper_a_burst_results.json#L382-L2273), Soft-Halo recorded fewer failures than blind matching at 17 points and more at four. Gaussian marginalization recorded fewer at 17, more at three and tied at one. At every point with a higher count, the reported 95% gain interval includes 1. The data support neither a guarantee of improvement nor a conclusion of equivalence.

**Erratum for the archived v1.3.0 PDF · 15 December 2026.** The Hard-Erasure gain range of 0.06–0.38 reported for Z-biased phase tails (Table 4) applies to the 12 settings at distances 9 and 11. Across all 21 Suite 3B settings, including distances 7 and 13, the point estimates span approximately 0.065–0.899. Gain means the blind failure count divided by the candidate failure count on the same shots. The 2.9-fold and 37-fold comparisons on page 11 also change the timing and spatial priors, so they cannot isolate the effect of trigger selection. The windowed and monolithic decoders on page 12 each had 178 failures in 10,000 trials. Agreement on individual predictions was not tested. The [v1.3.0 Zenodo description](https://doi.org/10.5281/zenodo.24884881) includes this correction as of 17 December. The archived files are unchanged.

- **Unknown location.** Suite 2C varies the impact center and localization noise over 100 sites. Site variation and finite shot noise both enter the cluster bootstrap.
- **Extended bursts.** Suites 3A and 3B model depolarizing tails and localized Z-biased phase noise. The [v2.2.0 resource model](https://github.com/xyl369/embodied-ftqc-bounds#where-decoding-enters-the-model) uses the dual-basis baseline fits and selected 198 μs phase-tail curves from these simulations.
- **Unknown onset.** Suite 4C evaluates triggering and decoding together. At the high threshold, one false alarm occurred in 500,000 quiet Z-memory windows and one in 100,000 quiet X-memory windows. A false trigger need not cause a logical error. Establishing a net benefit at low event rates requires the signed difference in errors on all quiet windows as well as burst windows, with independent validation of trigger settings.

The paper complements work on [time-localized error bursts](https://arxiv.org/abs/2406.18897), [anomaly detection, code deformation, and regional matching weights in Q3DE](https://arxiv.org/abs/2501.00331), and [iterative inference under correlated noise](https://arxiv.org/abs/2603.18231). Table 2 compares the specified MWPM weighting rules within one simulation framework. It does not benchmark those external systems or measure hardware performance.

## Citation and disclosures

For v1.5.0 and its reproducibility package, cite Xiaoyi Li, *When does averaging over possible burst locations help surface-code decoding?* [Version DOI](https://doi.org/10.5281/zenodo.25559772)

For v1.4.0 and its verification package, cite Xiaoyi Li, *When Spatial Reweighting Helps or Hurts Surface-Code Decoding under Error Bursts*, v1.4.0. [Version DOI](https://doi.org/10.5281/zenodo.25320725)

For the original code and data in this repository, cite Xiaoyi Li, *Soft-Halo and Bayesian-Marginalized Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes*, v1.3.0. [Version DOI](https://doi.org/10.5281/zenodo.24884881) · [All versions](https://doi.org/10.5281/zenodo.24884880) · [BibTeX references](manuscript/references.bib) · [Citation metadata](CITATION.cff)

The author reports no external funding and no competing financial or non-financial interests. The repository is released under the [MIT License](LICENSE).
