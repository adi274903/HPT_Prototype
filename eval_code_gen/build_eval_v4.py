"""pt_eval_v4 = pt_eval_v3 minus subtypes A3, B2, C1, C2.

Filter, don't regenerate: every kept record is the original v3 line, byte for byte, so a
v4 run stays directly comparable with a v3 run and the row ids keep their meaning. No
DuckDB, no seed, no MRF — this only splits an existing file.

    python3 eval_code_gen/build_eval_v4.py

Writes pt_eval_v4.jsonl, pt_eval_v4_meta.jsonl, pt_eval_v4_targets.jsonl,
eval_combined_v4.csv, v4_counts.txt into eval_dataset/.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval_dataset"

DROP = ("A3", "B2", "C1", "C2")   # A3 persona/plain-language, B2 colloquial, C1/C2 comparisons
KEEP_ORDER = ("A0", "A1", "A2", "B1", "B3", "B4", "D1", "D2")


def raw_lines(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as fh:
        return [l for l in fh.read().splitlines() if l.strip()]


def main() -> int:
    meta = {json.loads(l)["eval_id"]: json.loads(l) for l in raw_lines(DATA / "pt_eval_v3_meta.jsonl")}
    keep_ids = {eid for eid, m in meta.items() if m["subtype"] not in DROP}

    # sanity: the drop list exists in v3 and nothing else disappears
    present = {m["subtype"] for m in meta.values()}
    missing = [s for s in DROP if s not in present]
    if missing:
        sys.exit(f"drop list names subtypes that are not in v3: {missing}")

    written = {}
    for src, dst in (("pt_eval_v3.jsonl", "pt_eval_v4.jsonl"),
                     ("pt_eval_v3_meta.jsonl", "pt_eval_v4_meta.jsonl"),
                     ("pt_eval_v3_targets.jsonl", "pt_eval_v4_targets.jsonl")):
        kept, seen = [], 0
        for line in raw_lines(DATA / src):
            eid = json.loads(line)["eval_id"]
            seen += 1
            if eid in keep_ids:
                kept.append(line)
        (DATA / dst).write_text("\n".join(kept) + "\n", encoding="utf-8")
        written[dst] = (len(kept), seen)
        if len(kept) != len(keep_ids):
            sys.exit(f"{dst}: kept {len(kept)} of {len(keep_ids)} expected (saw {seen} lines in {src})")

    # flat CSV, same ten columns and column order as v3, cells copied verbatim
    with (DATA / "eval_combined_v3.csv").open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        out = [r for r in reader if r[0] in keep_ids]
    with (DATA / "eval_combined_v4.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(out)
    written["eval_combined_v4.csv"] = (len(out), len(out))

    # counts
    cases = {json.loads(l)["eval_id"]: json.loads(l) for l in raw_lines(DATA / "pt_eval_v4.jsonl")}
    tg = {json.loads(l)["eval_id"]: json.loads(l) for l in raw_lines(DATA / "pt_eval_v4_targets.jsonl")}
    by_sub = Counter(meta[e]["subtype"] for e in keep_ids)
    by_beh = Counter(tg[e].get("expected_behavior") for e in keep_ids)
    with_rows = sum(1 for e in keep_ids if cases[e].get("ground_truth_row_ids"))
    n_rows = sum(len(cases[e].get("ground_truth_row_ids") or []) for e in keep_ids)

    lines = ["pt_eval_v4 — filtered from pt_eval_v3", ""]
    lines += [f"{d:28} {n:4} records" for d, (n, _) in written.items()]
    lines += ["", f"cases {len(keep_ids)}   dropped ({', '.join(DROP)}) {len(meta) - len(keep_ids)}", ""]
    lines += [f"  {s:3} {by_sub[s]:3}  {', '.join(sorted({tg[e].get('expected_behavior') for e in keep_ids if meta[e]['subtype'] == s}))}"
              for s in KEEP_ORDER]
    lines += ["", "behaviour:  " + "  ".join(f"{b} {n}" for b, n in sorted(by_beh.items()))]
    lines += [f"row ids:    {with_rows} cases carry them, {n_rows} ids total "
              f"(nothing on the {len(keep_ids) - with_rows} clarify/abstain cases)"]
    text = "\n".join(lines) + "\n"
    (DATA / "v4_counts.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
