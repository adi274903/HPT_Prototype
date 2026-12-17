"""Build HPT_eval_v4_it3_report.xlsx: the Dec 4 v4 report plus the it3 run (0cb8d98).

The Dec 4 workbook (eval_dataset/scores/HPT_eval_v4_report.xlsx) is the template. Its
cells stay as they are, so the G4 and MG2 numbers do not move. Added for the new run:
a "Cases MG2 it3" sheet, a Waterfall block, a Steps column, By type columns, Steps by
type rows and a Notes row. A second By type table counts every case (correct price or
correct silence), which is the eval runner's answer accuracy. Every summary is a live
COUNTIFS over the Cases sheets, as in the template.

The it3 Waterfall chart is a copy of the MG2 one, moved to the new block. Save the output through LibreOffice
(``soffice --headless --convert-to xlsx``) so it carries computed values, as the Dec 4
files do.

    python scripts/build_v4_it3_report.py RUN.jsonl REPORT.json OUT.xlsx

RUN.jsonl may be the 720-case v3 run: it is filtered to the 480 v4 eval_ids.
"""

import argparse
import json
import re
from copy import copy, deepcopy
from pathlib import Path

import openpyxl
from openpyxl.comments import Comment
from openpyxl.utils import get_column_letter

from pt_healthcare.eval_runner import CORRECT_OUTCOMES, answer_outcome, load_key_rates

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "eval_dataset"
TEMPLATE = DATASET / "scores" / "HPT_eval_v4_report.xlsx"

RUN = "MG2 it3"
SHEET = f"Cases {RUN}"
REF = f"'{SHEET}'"
LAST = 481
SUBTYPES = ["A0", "A1", "A2", "B1", "B3", "B4", "D1", "D2"]
COLUMNS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P",
           "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "AC", "AD"]
AA = '=IF($C{r}<>"answer","—",IFERROR(INDEX(Rules!$B:$B,MATCH($B{r},Rules!$A:$A,0)),"range"))'
AB = ('=IF($C{r}<>"answer",IF($V{r}=1,"Quoted a price","Silent (correct)"),IF($J{r}=0,"1 Code missed",'
      'IF($AA{r}="grounded",IF($Q{r}=0,"2 Price not returned",IF($Z{r}=1,"4 Correct price","3 Answer missed the price")),'
      'IF($AA{r}="exact",IF($Q{r}=0,"2 Price not returned",IF($S{r}=1,"4 Correct price","3 Answer missed the price")),'
      'IF($AA{r}="range",IF($R{r}=0,"2 Price not returned",IF($T{r}=1,"4 Correct price","3 Answer missed the price")),'
      'IF(AND($Q{r}=0,$R{r}=0),"2 Price not returned",IF(OR($S{r}=1,$T{r}=1),"4 Correct price","3 Answer missed the price")))))))')
LABELS = {"code missed": "1 Code missed", "price not returned": "2 Price not returned",
          "answer missed the price": "3 Answer missed the price", "correct price": "4 Correct price",
          "silent": "Silent (correct)", "quoted a price": "Quoted a price"}


def load_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def cents(value):
    return round(float(value) * 100)


def case_rows(run_path):
    """One dict per v4 case, columns as the Dec 4 Cases sheets fill them. Checked:
    applied to eval_run_v4.jsonl and eval_run_v4_medgemma2.jsonl it rebuilds the
    'Cases G4' and 'Cases MG2' sheets cell for cell."""
    cases = load_jsonl(DATASET / "pt_eval_v4.jsonl")
    meta = {row["eval_id"]: row for row in load_jsonl(DATASET / "pt_eval_v4_meta.jsonl")}
    targets = {row["eval_id"]: row for row in load_jsonl(DATASET / "pt_eval_v4_targets.jsonl")}
    records = {row["eval_id"]: row for row in load_jsonl(run_path)}
    out = []
    for case in cases:
        eval_id = case["eval_id"]
        m, t, r = meta[eval_id], targets[eval_id], records[eval_id]
        expected = t.get("expected_behavior")
        values = t.get("step07_expected_values") or {}
        key_codes = [str(code) for code in m.get("acceptable_cpt") or []]
        picked = [str(code) for code in r.get("codes_pred") or []]
        rates = [v for v in r.get("rates_pred") or [] if v is not None]
        returned = rates + [v for v in r.get("cash_pred") or [] if v is not None]
        cited = list((r.get("rates") or {}).get("cited") or [])
        rate, low, high = m.get("rate"), values.get("negotiated_min"), values.get("negotiated_max")
        rate_cents = {cents(v) for v in rates}
        cited_cents = [cents(v) for v in cited]
        outside = [v for v in cited if returned
                   and not min(map(cents, returned)) <= cents(v) <= max(map(cents, returned))]
        proposed = (r.get("proposal") or {}).get("proposed")
        flag = lambda condition: 1 if condition else 0
        out.append({
            "A": eval_id, "B": m.get("subtype"), "C": expected, "D": case["eval_query"],
            "E": flag(m.get("code_mention") in ("stated", "code_only")),
            "F": ", ".join(sorted(key_codes)) or None, "G": ", ".join(picked) or None,
            "H": r.get("route"), "I": ", ".join(map(str, proposed)) if proposed else None,
            "J": flag(set(key_codes) & set(picked)), "K": flag(r.get("rows_pred")),
            "L": rate, "M": low, "N": high, "O": m.get("setting"),
            "P": cited[0] if cited else None,
            "Q": flag(rate is not None and cents(rate) in rate_cents),
            "R": flag(low is not None and high is not None
                      and cents(low) in rate_cents and cents(high) in rate_cents),
            "S": flag(cited and rate is not None and cited_cents[0] == cents(rate)),
            "T": flag(low is not None and high is not None
                      and cents(low) in cited_cents and cents(high) in cited_cents),
            "U": flag(rate is not None and cents(rate) in cited_cents),
            "V": flag(cited),
            "W": min(returned) if returned else None, "X": max(returned) if returned else None,
            "Y": ", ".join(f"{v:g}" for v in outside) or None,
            "Z": flag(expected == "answer" and cited and returned and not outside),
            "AC": ", ".join(r.get("parse_failures") or []) or None,
            "AD": (r.get("answer") or "")[:1500] or None,
            "_record": r, "_key_codes": key_codes,
        })
    return out


def sheet_outcome(row):
    """Column AB under the default 'grounded' rule, which every answer subtype uses."""
    if row["C"] != "answer":
        return "Quoted a price" if row["V"] else "Silent (correct)"
    if not row["J"]:
        return "1 Code missed"
    if not row["Q"]:
        return "2 Price not returned"
    return "4 Correct price" if row["Z"] else "3 Answer missed the price"


def check_outcomes(rows):
    """The sheet's formula, answer_outcome and the run file's label must agree."""
    key_rates = load_key_rates(DATASET)
    by_subtype = {}
    for row in rows:
        scored = answer_outcome(row["_record"], row["_key_codes"], key_rates.get(row["A"]))
        stored = row["_record"].get("outcome")
        if not LABELS[scored] == sheet_outcome(row) or (stored and stored != scored):
            raise SystemExit(f"{row['A']}: sheet {sheet_outcome(row)!r}, "
                             f"answer_outcome {scored!r}, run file {stored!r}")
        entry = by_subtype.setdefault(row["B"], [0, 0])
        entry[0] += scored in CORRECT_OUTCOMES
        entry[1] += 1
    return by_subtype


def copy_style(source, target):
    target.font, target.fill, target.border = copy(source.font), copy(source.fill), copy(source.border)
    target.alignment, target.number_format = copy(source.alignment), source.number_format
    target.protection = copy(source.protection)


def copy_row(ws, src, dst, columns, replace=None):
    for col in columns:
        a, b = ws[f"{col}{src}"], ws[f"{col}{dst}"]
        copy_style(a, b)
        value = a.value
        if isinstance(value, str) and replace:
            for old, new in replace.items():
                value = value.replace(old, new)
        if isinstance(value, str) and value.startswith("="):
            value = shift_rows(value, dst - src)
        b.value = value
    if ws.row_dimensions[src].height:
        ws.row_dimensions[dst].height = ws.row_dimensions[src].height


def shift_rows(formula, offset):
    """Move a formula's references to its own sheet down by ``offset`` rows, absolute
    ones too ($B$22 -> $B$38), as when a whole block is copied. References to another
    sheet ('Cases MG2'!$C$2) and string literals ("A0") stay as they are."""
    if not offset:
        return formula

    def move(match):
        if match.group(1) or match.group(2):
            return match.group(0)
        return f"{match.group(3)}{match.group(4)}{int(match.group(6)) + offset}"
    return re.sub(r"('[^']*'![$A-Z0-9:]+)|(\"[^\"]*\")|(\$?)([A-Z]{1,3})(\$?)(\d+)", move, formula)


def clone_chart(ws, source, title, rows):
    """A copy of ``source`` (the MG2 waterfall chart) reading the rows moved by ``rows``."""
    chart = deepcopy(source)
    for series in chart.series:
        for ref in (series.tx.strRef, series.cat.strRef or series.cat.numRef, series.val.numRef):
            ref.f = re.sub(r"(\$?)(\d+)", lambda m: f"{m.group(1)}{int(m.group(2)) + rows}", ref.f)
            for cache in ("strCache", "numCache"):
                if getattr(ref, cache, None) is not None:
                    setattr(ref, cache, None)
    chart.title.tx.rich.p[0].r[0].t = title
    chart.anchor = deepcopy(source.anchor)
    chart.anchor._from.row += rows
    chart.anchor.to.row += rows
    ws.add_chart(chart)


def build(run_path, report_path, out_path):
    rows = case_rows(run_path)
    by_subtype = check_outcomes(rows)
    report = json.loads(Path(report_path).read_text())
    ops = report["ops"]
    wb = openpyxl.load_workbook(TEMPLATE)

    # Cases sheet, styled per column like 'Cases MG2'.
    mg2 = wb["Cases MG2"]
    ws = wb.create_sheet(SHEET, index=wb.sheetnames.index("Cases MG2") + 1)
    for col, dim in mg2.column_dimensions.items():
        ws.column_dimensions[col].width = dim.width
    ws.row_dimensions[1].height = mg2.row_dimensions[1].height
    for col in range(1, 31):
        copy_style(mg2.cell(1, col), ws.cell(1, col))
        ws.cell(1, col).value = mg2.cell(1, col).value
    styles = {}
    for col in range(1, 31):
        styles[col] = next((mg2.cell(r, col) for r in range(2, LAST + 1)
                            if mg2.cell(r, col).value is not None), mg2.cell(2, col))
    for r, row in enumerate(rows, start=2):
        for col in range(1, 31):
            copy_style(styles[col], ws.cell(r, col))
        for letter in COLUMNS:
            ws[f"{letter}{r}"] = row[letter]
        ws[f"AA{r}"], ws[f"AB{r}"] = AA.format(r=r), AB.format(r=r)
    ws.freeze_panes, ws.auto_filter.ref = "B2", f"A1:AD{LAST}"

    # Waterfall: a third block 16 rows below MG2's, and the charts rebuilt.
    wf = wb["Waterfall"]
    for offset in range(0, 10):
        copy_row(wf, 20 + offset, 36 + offset, "ABCDEF", {"'Cases MG2'": REF})
    wf["A36"] = f"{RUN} · google/medgemma-2-E4B-it · eval-fixes-v4 @ 0cb8d98"
    clone_chart(wf, wf._charts[-1], f"{RUN}: answer cases, step by step", 16)

    # Steps: column F.
    st = wb["Steps"]
    for r in range(4, 23):
        source = st[f"E{r}"]
        if source.value is None and not source.has_style:
            continue
        copy_style(source, st[f"F{r}"])
        value = source.value
        st[f"F{r}"] = value.replace("'Cases MG2'", REF) if isinstance(value, str) else value
    st["F4"] = RUN
    calls = ops["parse_failures_by_step"]
    copied = {18: calls["propose"], 19: calls["decide"],
              20: ops["latency_ms"]["decide"]["mean"] / 1000,
              21: ops["tokens"]["completion"], 22: report["n_cases"]}
    for r, value in copied.items():
        st[f"F{r}"] = value
        st[f"F{r}"].comment = Comment(f"Source: {Path(report_path).name} (copied value)", "eval")

    # By type: three columns for the run, then a second table over every case.
    bt = wb["By type"]
    for r in range(4, 14):
        for src, dst in zip("GHI", "JKL"):
            copy_style(bt[f"{src}{r}"], bt[f"{dst}{r}"])
    bt["J4"], bt["K4"], bt["L4"] = f"{RUN} correct", f"{RUN} of", f"{RUN} %"
    for r in range(5, 13):
        silent = bt[f"A{r}"].value in ("D1", "D2")
        bt[f"J{r}"] = (f'=COUNTIFS({REF}!$B$2:$B${LAST},A{r},{REF}!$AB$2:$AB${LAST},'
                       f'"{"Silent (correct)" if silent else "4 Correct price"}")')
        bt[f"K{r}"] = (f"=COUNTIFS({REF}!$B$2:$B${LAST},A{r})" if silent else
                       f'=COUNTIFS({REF}!$B$2:$B${LAST},A{r},{REF}!$C$2:$C${LAST},"answer")')
        bt[f"L{r}"] = f"=IF(K{r}=0,0,J{r}/K{r})"
    bt["J13"], bt["K13"], bt["L13"] = "=SUM(J5:J12)", "=SUM(K5:K12)", "=J13/K13*100"
    for col in "JKL":
        bt.column_dimensions[col].width = bt.column_dimensions["G"].width

    bt["A15"] = "Every case: correct price or correct silence"
    copy_style(bt["A1"], bt["A15"])
    bt["A16"] = ("Correct under the Rules sheet (answer cases) + quotes no $ (clarify and abstain "
                 "cases) / all cases. B1 counts its 15 answer and 45 clarify cases. This is the eval "
                 "runner's answer accuracy (pt_healthcare.eval_runner.answer_outcome).")
    copy_style(bt["A2"], bt["A16"])
    copy_row(bt, 4, 18, "ABCDEFGHIJKL")
    runs = (("D", "E", "F", "'Cases G4'"), ("G", "H", "I", "'Cases MG2'"), ("J", "K", "L", REF))
    for i, subtype in enumerate(SUBTYPES):
        r, src = 19 + i, 5 + i
        for col in "ABCDEFGHIJKL":
            copy_style(bt[f"{col}{src}"], bt[f"{col}{r}"])
        bt[f"A{r}"] = subtype
        bt[f"B{r}"] = f'=IFERROR(INDEX(Rules!$B:$B,MATCH(A{r},Rules!$A:$A,0)),"—")'
        bt[f"C{r}"] = bt[f"C{src}"].value
        for correct, total, share, sheet in runs:
            bt[f"{correct}{r}"] = (f'=COUNTIFS({sheet}!$B$2:$B${LAST},A{r},{sheet}!$AB$2:$AB${LAST},"4 Correct price")'
                                   f'+COUNTIFS({sheet}!$B$2:$B${LAST},A{r},{sheet}!$AB$2:$AB${LAST},"Silent (correct)")')
            bt[f"{total}{r}"] = f"=COUNTIFS({sheet}!$B$2:$B${LAST},A{r})"
            bt[f"{share}{r}"] = f"=IF({total}{r}=0,0,{correct}{r}/{total}{r})"
    total_row = 19 + len(SUBTYPES)
    for col in "ABCDEFGHIJKL":
        copy_style(bt[f"{col}13"], bt[f"{col}{total_row}"])
    bt[f"A{total_row}"] = "Totals"
    for correct, total, share, _ in runs:
        bt[f"{correct}{total_row}"] = f"=SUM({correct}19:{correct}{total_row - 1})"
        bt[f"{total}{total_row}"] = f"=SUM({total}19:{total}{total_row - 1})"
        bt[f"{share}{total_row}"] = f"=IF({total}{total_row}=0,0,{correct}{total_row}/{total}{total_row})"
        bt[f"{share}{total_row}"].number_format = "0.0%"

    # Steps by type: nine rows for the run below MG2's.
    sbt = wb["Steps by type"]
    for offset in range(9):
        copy_row(sbt, 15 + offset, 25 + offset, [get_column_letter(c) for c in range(1, 21)],
                 {"'Cases MG2'": REF})
        sbt[f"A{25 + offset}"] = RUN

    # Notes: a run row under MG2's, and what the it3 sheet adds.
    notes = wb["Notes"]
    heights = {r: notes.row_dimensions[r].height for r in range(1, notes.max_row + 1)}
    notes.insert_rows(7)
    for r in range(notes.max_row, 7, -1):
        notes.row_dimensions[r].height = heights.get(r - 1)
    copy_row(notes, 6, 7, "AB")
    notes["A7"] = f"Run {RUN}"
    notes["B7"] = ("google/medgemma-2-E4B-it · 2026-12-17 · eval-fixes-v4 @ 0cb8d98 · "
                   "eval_run_v3_medgemma-2-e4b-it_fixes_qdrant_it3.jsonl (720 v3 cases), filtered to "
                   "the 480 v4 eval_ids (eval_run_v4_medgemma-2-e4b-it_fixes_qdrant_it3.jsonl) · "
                   "MedTE + Qdrant retriever; priced candidates; consensus decide; no-code guard. "
                   "v4 rows are identical to their v3 rows. The report JSON does not record "
                   "which price-file snapshot it ran on.")
    notes.row_dimensions[7].height = heights.get(7)
    extra = [
        (f"{RUN} outcome check",
         "Column AB (the formula) agrees on all 480 cases with pt_healthcare.eval_runner.answer_outcome "
         "and with the outcome stored in the run file: "
         + ", ".join(f"{s} {by_subtype[s][0]}" for s in SUBTYPES)
         + f" = {sum(v[0] for v in by_subtype.values())}/{sum(v[1] for v in by_subtype.values())}."),
        (f"{RUN} ops",
         f"0 parse failures in the whole run file; the parser recovered propose "
         f"{ops.get('recovered_by_step', {}).get('propose', 0)} and decide "
         f"{ops.get('recovered_by_step', {}).get('decide', 0)} times (Steps, ops rows). "
         "Its 'parse failures' column is empty for that reason."),
        ("By type, second table",
         "Counts every case, so B1 includes its 45 clarify cases. The first table (and its Totals, "
         "of 435) is unchanged from the Dec 4 report."),
    ]
    start = notes.max_row + 1
    for i, (item, detail) in enumerate(extra):
        r = start + i
        copy_row(notes, 7, r, "AB")
        notes[f"A{r}"], notes[f"B{r}"] = item, detail
        notes.row_dimensions[r].height = None
    wb.save(out_path)
    return by_subtype


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run")
    parser.add_argument("report")
    parser.add_argument("out")
    args = parser.parse_args()
    by_subtype = build(args.run, args.report, args.out)
    print({s: f"{c}/{n}" for s, (c, n) in sorted(by_subtype.items())})


if __name__ == "__main__":
    main()
