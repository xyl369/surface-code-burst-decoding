"""Replay four selected Table II points using the v1.3.0 simulation functions.

From the repository root run .venv/bin/python examples/replay_table_ii.py.
No files are written. Counts can vary across Stim releases and CPU architectures.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import burst_decoding_sim as sim  # noqa: E402


def replay(d: int, radius: float) -> dict:
    base = sim.build_base_circuit(d, d, 1e-3, basis="z")
    parts = sim.pre_split_circuit_str(base)
    data, anc, (xmin, xmax, ymin, ymax) = sim._extract_qubit_roles(base)
    center = ((xmin + xmax) / 2, (ymin + ymax) / 2)
    # Two Stim coordinate units per qubit spacing.
    estimate = tuple(x + math.sqrt(2.0) for x in center)

    def circuit(at, mode, **kwargs):
        dw, aw = sim.compute_spatial_weights(data, anc, at, radius, mode=mode, **kwargs)
        return sim.inject_burst_fast(parts, dw, aw, d // 2, 1, 0.75, 0.0, "depolarizing")

    true = circuit(center, "disk")
    models = {
        "blind": base,
        "oracle": true,
        "hard_halo": circuit(estimate, "hard_halo", halo_pad=1.0),
        "soft_halo": circuit(estimate, "uniform_soft_halo", halo_pad=1.0, soft_halo_factor=0.12),
        "bayes_conv": circuit(estimate, "bayes_disk", sigma_loc=1.0),
    }
    matchers = {key: sim.make_matcher(model) for key, model in models.items()}
    seed = 20000 + int(radius * 100) * 100 + d
    return sim.eval_paired_decoders(true, matchers, shots=60_000, seed=seed)


def main():
    records = json.loads((ROOT / "data/paper_a_burst_results.json").read_text())
    rows = {(r["d"], r["r_b"]): r["decoders"] for r in records["suite_2a_center_sweep"]}
    mismatches = []
    for d, radius in [(9, 2.5), (7, 2.5), (9, 2.0), (7, 2.0)]:
        result = replay(d, radius)
        print(f"d={d}, r={radius} | simulated / archived failures")
        for method, obs in result.items():
            ref = rows[d, radius][method]
            print(f"  {method:12} {obs['k_dec']:6} / {ref['k_dec']:6}")
            if any(obs[k] != ref[k] for k in ("shots", "k_dec")):
                mismatches.append((d, radius, method))
    if mismatches:
        raise SystemExit(f"Counts differ at {mismatches}. Check the platform and dependency versions.")
    print("All selected failure counts match the archive.")


if __name__ == "__main__":
    main()
