"""Paired comparison of two eval reports (results/eval/*.json) — offline.

Matches per-question results by id between run A and run B, prints the mean
paired difference for recall@k and MRR (B - A) with a seeded bootstrap 95% CI,
and lists the questions whose outcome changed. Use it to tell a real gain from
noise: with ~50 questions only effects >= ~10 points are significant; grow the
question set (`just make-questions --n 180 --topics 30 --cutoff ...`) to
resolve ~5-point effects.

Example:
    uv run python scripts/compare_reports.py a.json b.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_BOOT = 10000
SEED = 0
METRICS = (("recall", "recall@k"), ("reciprocal_rank", "MRR"))


def load(path: Path) -> dict[str, dict]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {r["id"]: r for r in report["results"]}


def bootstrap_ci(
    diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boot = rng.choice(diffs, size=(n_boot, len(diffs)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", help="baseline report (retrieval.json)")
    parser.add_argument("b", help="candidate report (retrieval.json)")
    args = parser.parse_args()
    ra, rb = load(Path(args.a)), load(Path(args.b))
    ids = sorted(set(ra) & set(rb))
    if not ids:
        raise SystemExit("no common question ids")
    for key, label in METRICS:
        d = np.array([rb[i][key] - ra[i][key] for i in ids], dtype=float)
        lo, hi = bootstrap_ci(d)
        mean_a = np.mean([ra[i][key] for i in ids])
        mean_b = np.mean([rb[i][key] for i in ids])
        print(
            f"{label}: A={mean_a:.3f} B={mean_b:.3f} diff(B-A)={d.mean():+.3f} "
            f"95% CI [{lo:+.3f}, {hi:+.3f}] n={len(ids)}"
        )
    changed = [i for i in ids if any(ra[i][k] != rb[i][k] for k, _ in METRICS)]
    print(f"\nchanged questions: {len(changed)}")
    for i in changed:
        print(
            f"  {i}  recall {ra[i]['recall']:.2f}->{rb[i]['recall']:.2f}  "
            f"mrr {ra[i]['reciprocal_rank']:.2f}->{rb[i]['reciprocal_rank']:.2f}"
        )


if __name__ == "__main__":
    main()
