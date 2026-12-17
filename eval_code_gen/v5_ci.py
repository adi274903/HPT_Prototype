#!/usr/bin/env python3
"""Accuracy with confidence intervals for a v5 run, overall and per subtype.

Each case is scored with the runner's own rule (``eval_runner.answer_outcome``, correct
= "correct price" or "silent"), against the set's own codes and key rates. Three
intervals are reported:

  wilson      95% Wilson score interval: cases treated as independent
  exact       95% Clopper-Pearson interval (with no failures, the lower bound at n=150 is
              0.025**(1/150) = 97.6%; Wilson gives 97.5%)
  bootstrap   95% percentile interval from resampling whole codes (``cluster`` in meta:
              the pivot code, a withheld-service case's seed code, or D2's invented
              service), 10,000 replicates, seed 13. Cases that share a code are not
              independent; this interval says how much that matters.

    # a finished run: the runner's per-case records (jsonl) and the set they ran on
    python3 eval_code_gen/v5_ci.py --records results/v5_run.jsonl --set eval_dataset/v5
    # before any run: the intervals the design gives at an assumed accuracy
    python3 eval_code_gen/v5_ci.py --planned 0.975 --set eval_dataset/v5
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

Z = 1.959963984540054
SUBTYPES = ("A0", "A1", "A2", "B1", "B3", "B4", "D1", "D2")


def wilson(k: int, n: int, z: float = Z) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), in log space so n in the thousands is fine."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k + 1)]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact interval by bisection on the binomial CDF."""
    if n == 0:
        return (float("nan"), float("nan"))

    def solve(f, lo=0.0, hi=1.0):
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda p: 1 - _binom_cdf(k - 1, n, p) >= alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: _binom_cdf(k, n, p) <= alpha / 2)
    return (lower, upper)


def cluster_bootstrap(outcomes: Mapping[str, Sequence[bool]], reps: int = 10000,
                      seed: int = 13) -> Tuple[float, float]:
    """Percentile 95% interval of accuracy, resampling clusters with replacement."""
    clusters = [list(v) for _, v in sorted(outcomes.items())]
    if not clusters:
        return (float("nan"), float("nan"))
    sums = [(sum(c), len(c)) for c in clusters]
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        k = n = 0
        for _ in range(len(sums)):
            a, b = sums[rng.randrange(len(sums))]
            k += a
            n += b
        stats.append(k / n)
    stats.sort()
    return (stats[int(0.025 * reps)], stats[min(reps - 1, int(0.975 * reps))])


def load(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(records: Sequence[Mapping], set_dir: Path) -> Dict[str, Tuple[str, str, bool]]:
    """``{eval_id: (subtype, cluster, correct)}`` by the runner's answer_outcome."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pt_healthcare.eval_runner import CORRECT_OUTCOMES, answer_outcome

    cases = {c["eval_id"]: c for c in load(set_dir / "pt_eval_v5.jsonl")}
    meta = {m["eval_id"]: m for m in load(set_dir / "pt_eval_v5_meta.jsonl")}
    out = {}
    for record in records:
        eid = record["eval_id"]
        if eid not in cases:
            continue
        m = meta[eid]
        outcome = answer_outcome(record, cases[eid]["ground_truth_codes"], m.get("rate"))
        out[eid] = (m["subtype"], m.get("cluster") or m.get("pivot_code") or "NONE",
                    outcome in CORRECT_OUTCOMES)
    missing = sorted(set(cases) - set(out))
    if missing:
        print(f"warning: {len(missing)} cases have no record (first: {missing[:3]})", file=sys.stderr)
    return out


def table(scored: Mapping[str, Tuple[str, str, bool]], reps: int = 10000) -> str:
    groups: Dict[str, List[Tuple[str, bool]]] = defaultdict(list)
    for subtype, cluster, ok in scored.values():
        groups[subtype].append((cluster, ok))
        groups["total"].append((cluster, ok))
    pct = lambda lo_hi: f"{100 * lo_hi[0]:.1f}–{100 * lo_hi[1]:.1f}%"
    lines = ["| set | n | codes | correct | accuracy | Wilson 95% | exact 95% | code bootstrap 95% |",
             "|---|---|---|---|---|---|---|---|"]
    for name in [s for s in SUBTYPES if s in groups] + ["total"]:
        rows = groups[name]
        n, k = len(rows), sum(ok for _, ok in rows)
        by_cluster: Dict[str, List[bool]] = defaultdict(list)
        for cluster, ok in rows:
            by_cluster[cluster].append(ok)
        lines.append(f"| {name} | {n} | {len(by_cluster)} | {k} | {100 * k / n:.1f}% | {pct(wilson(k, n))} | "
                     f"{pct(clopper_pearson(k, n))} | {pct(cluster_bootstrap(by_cluster, reps))} |")
    return "\n".join(lines) + "\n"


def planned(p: float, sizes: Mapping[str, int]) -> str:
    """The Wilson interval each group would get at accuracy ``p``, and the lower bound
    when every case is correct."""
    lines = [f"| set | n | Wilson 95% at {100 * p:.1f}% | all correct: Wilson lower | all correct: exact lower |",
             "|---|---|---|---|---|"]
    for name, n in sizes.items():
        k = round(p * n)
        lo, hi = wilson(k, n)
        lines.append(f"| {name} | {n} | {100 * lo:.1f}–{100 * hi:.1f}% | {100 * wilson(n, n)[0]:.1f}% | "
                     f"{100 * clopper_pearson(n, n)[0]:.1f}% |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--records", type=Path, help="the runner's per-case records (jsonl)")
    ap.add_argument("--planned", type=float, help="print the intervals the design gives at this accuracy")
    ap.add_argument("--reps", type=int, default=10000)
    args = ap.parse_args()
    if args.planned is not None:
        meta = load(args.set / "pt_eval_v5_meta.jsonl")
        sizes = {s: sum(1 for m in meta if m["subtype"] == s) for s in SUBTYPES}
        sizes = {**{s: n for s, n in sizes.items() if n}, "total": len(meta)}
        print(planned(args.planned, sizes), end="")
        return 0
    if not args.records:
        ap.error("pass --records, or --planned")
    print(table(score(load(args.records), args.set), args.reps), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
