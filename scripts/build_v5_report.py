"""Build the v5 Excel report (HPT_eval_v5_<run>_report.xlsx) for one run.

Same sheets and live formulas as the v4 reports (eval_dataset/scores/HPT_eval_v4_report.xlsx
on eval-fixes-v4): Rules, Waterfall with its chart, Steps, By type, Steps by type, one
Cases sheet and Notes. v5 adds a CI sheet (Wilson and exact intervals as formulas, the
code-level bootstrap copied from eval_code_gen/v5_ci.py) and a By system / By state
sheet. The Cases sheet carries state, system and hospital_id after the v4 columns.

Every summary is a COUNTIFS over the Cases sheet, and the Cases outcome column is the
v4 formula over the Rules sheet. The build stops if that formula, the runner's
answer_outcome and the outcome stored in the run file disagree on any case.

openpyxl writes formulas without values: convert the output with
``soffice --headless --convert-to xlsx`` so it carries computed values, as the v4
reports do.

    python scripts/build_v5_report.py RUN.jsonl OUT.xlsx [--report REPORT.json]

A partial run file is fine: the Cases sheet holds the cases it has, and Notes says how
many of the set's cases that is.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval_code_gen"))

from pt_healthcare.eval_runner import CORRECT_OUTCOMES, answer_outcome  # noqa: E402
from v5_ci import Z, cluster_bootstrap  # noqa: E402

SET_DIR = ROOT / "eval_dataset" / "v5"
SUBTYPES = ["A0", "A1", "A2", "B1", "B3", "B4", "D1", "D2"]
WHAT = {
    "A0": "code only (CPT stated, hospital + plan named)",
    "A1": "plain wording + code",
    "A2": "persona / profile",
    "B1": "missing details (clarify or answer)",
    "B3": "aliases / misspellings",
    "B4": "wording variants",
    "D1": "code absent at the asked hospital (stay silent)",
    "D2": "made-up procedure (stay silent)",
}
NONE = "—"
RUN_NOTE = ("google/medgemma-2-E4B-it · 2026-12-17 · eval-v5 @ ba02149 · MedTE + Qdrant retriever · "
            "batch 128 · vLLM 0.35.0 (TRITON_ATTN) · 178-file price snapshot 96bd02ffb34e")

ARIAL = "Arial"
GREY = Side(style="thin", color="FFBFBFBF")
BOX = Border(left=GREY, right=GREY, top=GREY, bottom=GREY)
NAVY = PatternFill("solid", fgColor="FF1F3864")
YELLOW = PatternFill("solid", fgColor="FFFFFF00")
F_TITLE = Font(name=ARIAL, size=14, bold=True)
F_BLOCK = Font(name=ARIAL, size=12, bold=True)
F_CAPTION = Font(name=ARIAL, size=11, italic=True, color="FF595959")
F_HEAD = Font(name=ARIAL, size=11, bold=True, color="FFFFFFFF")
F_BODY = Font(name=ARIAL, size=11)
F_BOLD = Font(name=ARIAL, size=11, bold=True)
F_INPUT = Font(name=ARIAL, size=11, color="FF0000FF")
F_CASE = Font(name=ARIAL, size=9)
HEAD_ALIGN = Alignment(vertical="center", wrap_text=True)

CASE_HEADERS = [
    "eval_id", "subtype", "expected", "question", "typed code", "key codes", "codes picked",
    "route", "model proposed", "key code picked", "rows returned", "key rate ($)", "key min ($)",
    "key max ($)", "key setting", "answer's first $ ($)", "key rate in rows",
    "key min & max in rows", "first $ = key rate", "answer gives key min & max",
    "key rate quoted anywhere", "quoted any $", "SQL rows low ($)", "SQL rows high ($)",
    "answer $ outside SQL range", "every answer $ within SQL range", "rule", "outcome",
    "parse failures", "answer", "state", "system", "hospital_id"]
CASE_WIDTHS = {"A": 18, "B": 8, "C": 10, "D": 60, "E": 9, "F": 14, "G": 16, "H": 14, "I": 16,
               "J": 10, "L": 12, "O": 11, "P": 13, "Q": 10, "R": 11, "S": 10, "T": 12, "U": 11,
               "V": 9, "W": 12, "Y": 16, "Z": 12, "AA": 8, "AB": 24, "AC": 14, "AD": 80,
               "AE": 7, "AF": 18, "AG": 40}
FLAG_COLUMNS = {"E", "J", "K", "Q", "R", "S", "T", "U", "V", "Z"}
MONEY_COLUMNS = {"L", "M", "N", "P", "W", "X"}
VALUE_COLUMNS = [get_column_letter(i) for i in range(1, 34)
                 if get_column_letter(i) not in ("AA", "AB")]
AA = '=IF($C{r}<>"answer","—",IFERROR(INDEX(Rules!$B:$B,MATCH($B{r},Rules!$A:$A,0)),"range"))'
AB = ('=IF($C{r}<>"answer",IF($V{r}=1,"Quoted a price","Silent (correct)"),IF($J{r}=0,"1 Code missed",'
      'IF($AA{r}="grounded",IF($Q{r}=0,"2 Price not returned",IF($Z{r}=1,"4 Correct price","3 Answer missed the price")),'
      'IF($AA{r}="exact",IF($Q{r}=0,"2 Price not returned",IF($S{r}=1,"4 Correct price","3 Answer missed the price")),'
      'IF($AA{r}="range",IF($R{r}=0,"2 Price not returned",IF($T{r}=1,"4 Correct price","3 Answer missed the price")),'
      'IF(AND($Q{r}=0,$R{r}=0),"2 Price not returned",IF(OR($S{r}=1,$T{r}=1),"4 Correct price","3 Answer missed the price")))))))')
LABELS = {"code missed": "1 Code missed", "price not returned": "2 Price not returned",
          "answer missed the price": "3 Answer missed the price", "correct price": "4 Correct price",
          "silent": "Silent (correct)", "quoted a price": "Quoted a price"}
STEPS = [("1 Code missed", "Code missed"), ("2 Price not returned", "Price not returned"),
         ("3 Answer missed the price", "Answer missed the price")]


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def cents(value):
    return round(float(value) * 100)


def case_rows(records):
    """One dict per case the run file holds, in set order, columns filled as in the v4
    Cases sheets (scripts/build_v4_it3_report.py on eval-fixes-v4 rebuilds the v4 G4 and
    MG2 sheets cell for cell with the same rules). Key codes are the case's
    ground_truth_code_MRF and ground_truth_codes, the codes the runner scores against."""
    cases = load_jsonl(SET_DIR / "pt_eval_v5.jsonl")
    meta = {row["eval_id"]: row for row in load_jsonl(SET_DIR / "pt_eval_v5_meta.jsonl")}
    targets = {row["eval_id"]: row for row in load_jsonl(SET_DIR / "pt_eval_v5_targets.jsonl")}
    by_id = {str(r["eval_id"]): r for r in records}
    out = []
    for case in cases:
        eval_id = case["eval_id"]
        if eval_id not in by_id:
            continue
        m, t, r = meta[eval_id], targets[eval_id], by_id[eval_id]
        expected = t.get("expected_behavior")
        values = t.get("step07_expected_values") or {}
        key_codes = sorted({str(c) for c in (case.get("ground_truth_code_MRF") or [])}
                           | {str(c) for c in (case.get("ground_truth_codes") or [])})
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
            "F": ", ".join(key_codes) or None, "G": ", ".join(picked) or None,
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
            "AE": m.get("state") or NONE, "AF": m.get("system") or NONE,
            "AG": m.get("hospital_id") or NONE,
            "_record": r, "_key_codes": key_codes,
            "_cluster": m.get("cluster") or m.get("pivot_code") or "NONE",
        })
    return out


def sheet_outcome(row):
    """Column AB under 'grounded', the rule every answer subtype uses."""
    if row["C"] != "answer":
        return "Quoted a price" if row["V"] else "Silent (correct)"
    if not row["J"]:
        return "1 Code missed"
    if not row["Q"]:
        return "2 Price not returned"
    return "4 Correct price" if row["Z"] else "3 Answer missed the price"


def check_outcomes(rows):
    """Formula, answer_outcome and the run file must agree; returns {subtype: [correct, n]}."""
    tally = {}
    for row in rows:
        scored = answer_outcome(row["_record"], row["_key_codes"], row["L"])
        stored = row["_record"].get("outcome")
        if LABELS[scored] != sheet_outcome(row) or (stored and stored != scored):
            raise SystemExit(f"{row['A']}: sheet {sheet_outcome(row)!r}, "
                             f"answer_outcome {scored!r}, run file {stored!r}")
        row["_correct"] = scored in CORRECT_OUTCOMES
        entry = tally.setdefault(row["B"], [0, 0])
        entry[0] += row["_correct"]
        entry[1] += 1
    return tally


def cell(ws, coord, value=None, font=F_BODY, fmt=None, border=BOX, fill=None, align=None):
    target = ws[coord]
    target.value = value
    target.font = font
    if border:
        target.border = border
    if fill:
        target.fill = fill
    if fmt:
        target.number_format = fmt
    if align:
        target.alignment = align
    return target


def header(ws, row, labels, start=1, height=None):
    for i, label in enumerate(labels):
        cell(ws, f"{get_column_letter(start + i)}{row}", label, F_HEAD, fill=NAVY, align=HEAD_ALIGN)
    if height:
        ws.row_dimensions[row].height = height


def titles(ws, title, caption):
    cell(ws, "A1", title, F_TITLE, border=None)
    cell(ws, "A2", caption, F_CAPTION, border=None)


def widths(ws, values):
    for col, width in values.items():
        ws.column_dimensions[col].width = width


def correct_formula(col, by=""):
    return f'COUNTIFS({by}{col("AB")},"4 Correct price")+COUNTIFS({by}{col("AB")},"Silent (correct)")'


def build(run_path, out_path, report_path=None, run_label="MG2 v5 it1", run_note=RUN_NOTE, misses=None):
    records = load_jsonl(run_path)
    rows = case_rows(records)
    tally = check_outcomes(rows)
    target_rows = load_jsonl(SET_DIR / "pt_eval_v5_targets.jsonl")
    meta_rows = load_jsonl(SET_DIR / "pt_eval_v5_meta.jsonl")
    set_size = len(target_rows)
    last = set_size + 1
    sheet = f"Cases {run_label}"
    ref = f"'{sheet}'"
    col = lambda letter: f"{ref}!${letter}$2:${letter}${last}"
    report = json.loads(Path(report_path).read_text()) if report_path else None
    behaviour = Counter(t["expected_behavior"] for t in target_rows)

    wb = openpyxl.Workbook()
    rules = wb.active
    rules.title = "Rules"
    for name in ("Waterfall", "Steps", "By type", "Steps by type", "CI", "By system", sheet, "Notes"):
        wb.create_sheet(name)

    # Rules
    titles(rules, "Scoring rule per subtype (edit column B)",
           "grounded (default): the SQL rows contain the asked plan's rate, and every $ the answer quotes "
           "lies within the low-high of those rows (negotiated or cash); setting does not matter.  either: "
           "first $ = key rate OR states the key range.  exact: first $ = key rate.  range: states the key "
           "range.  Every outcome in the Cases sheet reads this table.")
    header(rules, 4, ["subtype", "rule", "what the subtype tests"])
    for i, subtype in enumerate(SUBTYPES):
        r = 5 + i
        silent = subtype in ("D1", "D2")
        cell(rules, f"A{r}", subtype, border=None)
        cell(rules, f"B{r}", NONE if silent else "grounded", F_INPUT, border=None,
             fill=None if silent else YELLOW)
        cell(rules, f"C{r}", WHAT[subtype], border=None)
    rules["B5"].comment = Comment(
        "Rule set by the user on 2026-12-04: what matters is that the SQL call returned the correct rows "
        "and the model did not quote a price outside the SQL range; inpatient/outpatient does not matter. "
        "Type grounded, either, exact or range.", "eval")
    cell(rules, "A14", "Legend", F_BOLD, border=None)
    cell(rules, "A15", "Yellow cells with blue text are the only inputs. Everything else is computed.",
         Font(name=ARIAL, size=11, italic=True), border=None)
    cell(rules, "A16", "Key range = lowest and highest negotiated rate the asked hospital publishes for the key "
         "code under the asked payer (pt_eval_v5_targets.jsonl, step07_expected_values). Key rate = "
         "pt_eval_v5_meta.jsonl 'rate' (the plan's own row).", F_CAPTION, border=None)
    widths(rules, {"A": 10, "C": 60})

    # Waterfall
    wf = wb["Waterfall"]
    titles(wf, "Where the answer cases are lost",
           "Each answer case is counted once, at the first step it fails. COUNTIFS over the Cases sheet; "
           "the rule per subtype is on the Rules sheet.")
    cell(wf, "A4", f"{run_label} · google/medgemma-2-E4B-it", F_BLOCK, border=None)
    header(wf, 5, ["Step", "Cases", "Share of answer cases", "Remaining after", "chart: base", "chart: lost"],
           height=39.55)
    cell(wf, "A6", "Answer cases")
    cell(wf, "B6", f'=COUNTIFS({col("C")},"answer")', fmt="0")
    cell(wf, "C6", "=IF(B6=0,0,B6/B6)", fmt="0.0%")
    cell(wf, "D6", "=B6", fmt="0")
    cell(wf, "E6", 0, fmt="0")
    cell(wf, "F6", "=B6", fmt="0")
    for i, (label, name) in enumerate(STEPS):
        r = 7 + i
        cell(wf, f"A{r}", name)
        cell(wf, f"B{r}", f'=COUNTIFS({col("AB")},"{label}")', fmt="0")
        cell(wf, f"C{r}", f"=IF($B$6=0,0,B{r}/$B$6)", fmt="0.0%")
        cell(wf, f"D{r}", f"=D{r - 1}-B{r}", fmt="0")
        cell(wf, f"E{r}", f"=D{r}", fmt="0")
        cell(wf, f"F{r}", f"=B{r}", fmt="0")
    cell(wf, "A10", "Correct price stated", F_BOLD)
    cell(wf, "B10", f'=COUNTIFS({col("AB")},"4 Correct price")', F_BOLD, fmt="0")
    cell(wf, "C10", "=IF($B$6=0,0,B10/$B$6)", F_BOLD, fmt="0.0%")
    cell(wf, "D10", "=B10", F_BOLD, fmt="0")
    cell(wf, "E10", 0, F_BOLD, fmt="0")
    cell(wf, "F10", "=B10", F_BOLD, fmt="0")
    cell(wf, "A11", "Check: lost + correct = answer cases (0 = ok)")
    cell(wf, "B11", "=B7+B8+B9+B10-B6", fmt="0")
    not_answer = f'COUNTIFS({col("C")},"<>answer",{col("A")},"<>")'
    cell(wf, "A12", "Should-not-answer cases: silent (correct)")
    cell(wf, "B12", f'=COUNTIFS({col("AB")},"Silent (correct)")', fmt="0")
    cell(wf, "C12", f"=IF({not_answer}=0,0,B12/{not_answer})", fmt="0.0%")
    cell(wf, "A13", "Should-not-answer cases: quoted a price")
    cell(wf, "B13", f'=COUNTIFS({col("AB")},"Quoted a price")', fmt="0")
    widths(wf, {"A": 30, "B": 14, "C": 13, "D": 12, "E": 12, "F": 12})
    chart = BarChart()
    chart.type, chart.grouping, chart.overlap, chart.gapWidth = "col", "stacked", 100, 150
    chart.title, chart.legend = f"{run_label}: answer cases, step by step", None
    chart.y_axis.title = "cases"
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.y_axis.number_format = "0"
    chart.add_data(Reference(wf, min_col=5, max_col=6, min_row=5, max_row=10), titles_from_data=True)
    chart.set_categories(Reference(wf, min_col=1, min_row=6, max_row=10))
    base, lost = chart.series
    base.graphicalProperties = GraphicalProperties(noFill=True)
    base.graphicalProperties.line.noFill = True
    lost.graphicalProperties = GraphicalProperties(solidFill="2A78D6")
    lost.graphicalProperties.line.noFill = True
    lost.dLbls = DataLabelList(showVal=True, showCatName=False, showSerName=False, showLegendKey=False,
                               showPercent=False, showLeaderLines=False, dLblPos="ctr")
    chart.width, chart.height = 13.0, 7.5
    wf.add_chart(chart, "H4")

    # Steps
    st = wb["Steps"]
    titles(st, "Every step, per run",
           "Rates over the cases each step applies to. Ops rows are copied from the run's report JSON.")
    header(st, 4, ["Step", "Measure", "Base", run_label])
    answer = f'{col("C")},"answer"'
    steps = [
        ("Code", "Key code picked", "answer cases", "J", False),
        ("Code", "…of those without a typed code", "answer, no typed code", "J", True),
        ("Price lookup", "Rows returned", "answer cases", "K", False),
        ("Price lookup", "Key rate among the rows", "answer cases", "Q", False),
        ("Price lookup", "Key min & max among the rows", "answer cases", "R", False),
        ("Answer", "First $ figure = key rate (exact)", "answer cases", "S", False),
        ("Answer", "States key min & max (range)", "answer cases", "T", False),
        ("Answer", "Key rate quoted anywhere", "answer cases", "U", False),
        ("Answer", "Every $ within the SQL rows' range", "answer cases", "Z", False),
    ]
    for i, (step, measure, base_label, letter, untyped) in enumerate(steps):
        r = 5 + i
        cell(st, f"A{r}", step)
        cell(st, f"B{r}", measure)
        cell(st, f"C{r}", base_label)
        extra = f',{col("E")},0' if untyped else ""
        cell(st, f"D{r}", f"=IFERROR(COUNTIFS({answer}{extra},{col(letter)},1)/COUNTIFS({answer}{extra}),0)",
             fmt="0.0%")
    cell(st, "A14", "Answer")
    cell(st, "B14", "Correct under the Rules sheet")
    cell(st, "C14", "answer cases")
    cell(st, "D14", f'=IFERROR(COUNTIFS({col("AB")},"4 Correct price")/COUNTIFS({answer}),0)', fmt="0.0%")
    cell(st, "A15", "Abstain / clarify")
    cell(st, "B15", "Silent (no $ figure)")
    cell(st, "C15", "should-not-answer cases")
    cell(st, "D15", f'=IFERROR(COUNTIFS({col("AB")},"Silent (correct)")/{not_answer},0)', fmt="0.0%")
    cell(st, "A17", "Ops (from the report JSON)")
    ops = (report or {}).get("ops") or {}
    failures = ops.get("parse_failures_by_step") or {}
    recovered = ops.get("recovered_by_step") or {}
    decide_ms = ((ops.get("latency_ms") or {}).get("decide") or {}).get("mean")
    ops_rows = [
        ("Parse failures: propose", failures.get("propose"), "0"),
        ("Parse failures: decide", failures.get("decide"), "0"),
        ("Parse recoveries: propose", recovered.get("propose", 0) if report else None, "0"),
        ("Parse recoveries: decide", recovered.get("decide", 0) if report else None, "0"),
        ("Decide mean latency (s)", decide_ms / 1000 if decide_ms is not None else None, "0.00"),
        ("Completion tokens", (ops.get("tokens") or {}).get("completion"), "#,##0"),
        ("Cases in the run file", report.get("n_cases") if report else len(records), "0"),
    ]
    source = Path(report_path).name if report_path else f"{Path(run_path).name} (no report JSON yet)"
    for i, (measure, value, fmt) in enumerate(ops_rows):
        r = 18 + i
        cell(st, f"B{r}", measure)
        cell(st, f"C{r}", "whole run file")
        cell(st, f"D{r}", NONE if value is None else value, F_INPUT, fmt=fmt).comment = Comment(
            f"Source: {source} (copied value)", "eval")
    widths(st, {"A": 20, "B": 46, "C": 22, "D": 16})

    # By type: answer cases (the v4 layout), then every case
    bt = wb["By type"]
    titles(bt, "Correct price (or correct silence) per subtype",
           "First table: answer subtypes, correct under the Rules sheet / answer cases; D1 and D2, silent / "
           "cases. Second table: every case, B1's clarify cases included.")
    tables = (
        (4, "answer"),
        (18, "every"),
    )
    for head_row, kind in tables:
        if kind == "every":
            cell(bt, "A15", "Every case: correct price or correct silence", F_TITLE, border=None)
            cell(bt, "A16", "Correct under the Rules sheet (answer cases) + quotes no $ (clarify and abstain "
                 "cases) / all cases. This is the eval runner's answer accuracy "
                 "(pt_healthcare.eval_runner.answer_outcome).", F_CAPTION, border=None)
        header(bt, head_row, ["subtype", "rule", "what it tests", f"{run_label} correct", f"{run_label} of",
                              f"{run_label} %"], height=26.85)
        for i, subtype in enumerate(SUBTYPES):
            r = head_row + 1 + i
            silent = subtype in ("D1", "D2")
            by = f"{col('B')},A{r},"
            cell(bt, f"A{r}", subtype)
            cell(bt, f"B{r}", f'=IFERROR(INDEX(Rules!$B:$B,MATCH(A{r},Rules!$A:$A,0)),"—")')
            cell(bt, f"C{r}", WHAT[subtype])
            if kind == "every":
                cell(bt, f"D{r}", "=" + correct_formula(col, by), fmt="0")
                cell(bt, f"E{r}", f"=COUNTIFS({col('B')},A{r})", fmt="0")
            else:
                label = "Silent (correct)" if silent else "4 Correct price"
                cell(bt, f"D{r}", f'=COUNTIFS({by}{col("AB")},"{label}")', fmt="0")
                cell(bt, f"E{r}", f"=COUNTIFS({col('B')},A{r})" if silent
                     else f'=COUNTIFS({by}{col("C")},"answer")', fmt="0")
            cell(bt, f"F{r}", f"=IF(E{r}=0,0,D{r}/E{r})", fmt="0.0%")
        r = head_row + 1 + len(SUBTYPES)
        first, end = head_row + 1, r - 1
        for c, value, fmt in (("A", "Totals", None), ("B", None, None), ("C", None, None),
                              ("D", f"=SUM(D{first}:D{end})", "0"), ("E", f"=SUM(E{first}:E{end})", "0"),
                              ("F", f"=IF(E{r}=0,0,D{r}/E{r})", "0.0%")):
            cell(bt, f"{c}{r}", value, F_BOLD, fmt=fmt, fill=YELLOW)
    widths(bt, {"A": 9, "B": 10, "C": 40, "D": 13, "E": 11, "F": 11})

    # Steps by type
    sbt = wb["Steps by type"]
    titles(sbt, "Every step, per subtype",
           "Counts: each answer case counted once at its first failing step (rule per subtype on the Rules "
           "sheet). Rates: share of the subtype's answer cases passing that step. D1/D2: silence.")
    header(sbt, 4, ["model", "subtype", "rule", "answer cases", "code missed", "price not returned",
                    "answer missed", "correct", "correct %", "key code picked %", "rows returned %",
                    "key rate in rows %", "key min & max in rows %", "first $ = key rate %",
                    "states key min & max %", "key rate quoted anywhere %", "every $ within SQL range %",
                    "should-not-answer cases", "silent (correct)", "silent %"], height=52.2)
    for i, subtype in enumerate(SUBTYPES + ["All"]):
        r = 5 + i
        total = subtype == "All"
        font = F_BOLD if total else F_BODY
        by = "" if total else f'{col("B")},"{subtype}",'
        cell(sbt, f"A{r}", run_label, font)
        cell(sbt, f"B{r}", subtype, font)
        cell(sbt, f"C{r}", None if total else f'=IFERROR(INDEX(Rules!$B:$B,MATCH(B{r},Rules!$A:$A,0)),"—")',
             font)
        cell(sbt, f"D{r}", f'=COUNTIFS({by}{col("C")},"answer")', font, fmt="0")
        for c, label in zip("EFGH", [s for s, _ in STEPS] + ["4 Correct price"]):
            cell(sbt, f"{c}{r}", f'=COUNTIFS({by}{col("AB")},"{label}")', font, fmt="0")
        cell(sbt, f"I{r}", f'=IF(D{r}=0,"",H{r}/D{r})', font, fmt="0.0%")
        for c, letter in zip("JKLMNOPQ", "JKQRSTUZ"):
            cell(sbt, f"{c}{r}", f'=IF(D{r}=0,"",COUNTIFS({by}{col("C")},"answer",{col(letter)},1)/D{r})',
                 font, fmt="0.0%")
        cell(sbt, f"R{r}", f'=COUNTIFS({by}{col("C")},"<>answer",{col("A")},"<>")', font, fmt="0")
        cell(sbt, f"S{r}", f'=COUNTIFS({by}{col("AB")},"Silent (correct)")', font, fmt="0")
        cell(sbt, f"T{r}", f'=IF(R{r}=0,"",S{r}/R{r})', font, fmt="0.0%")
    sbt.freeze_panes = "D5"
    widths(sbt, {"A": 11, "B": 8, "C": 10, "D": 11})

    # CI
    ci = wb["CI"]
    titles(ci, "Accuracy with 95% intervals",
           "Correct = correct price or correct silence (answer_outcome), every case. Wilson and exact "
           "(Clopper-Pearson) intervals are formulas over the counts; the code bootstrap resamples whole "
           "codes (meta 'cluster', 10,000 replicates, seed 13) and is copied from eval_code_gen/v5_ci.py.")
    header(ci, 4, ["set", "cases", "codes", "correct", "accuracy", "Wilson low", "Wilson high", "exact low",
                   "exact high", "code bootstrap low", "code bootstrap high"], height=39.55)
    clusters = defaultdict(lambda: defaultdict(list))
    for row in rows:
        clusters[row["B"]][row["_cluster"]].append(row["_correct"])
        clusters["total"][row["_cluster"]].append(row["_correct"])
    z = "$B$16"
    for i, name in enumerate(SUBTYPES + ["total"]):
        r = 5 + i
        total = name == "total"
        font = F_BOLD if total else F_BODY
        by = "" if total else f"{col('B')},A{r},"
        cell(ci, f"A{r}", name, font)
        cell(ci, f"B{r}", f'=COUNTIFS({col("A")},"<>")' if total else f"=COUNTIFS({col('B')},A{r})",
             font, fmt="0")
        cell(ci, f"C{r}", len(clusters[name]), F_INPUT, fmt="0")
        cell(ci, f"D{r}", "=" + correct_formula(col, by), font, fmt="0")
        cell(ci, f"E{r}", f'=IF(B{r}=0,"",D{r}/B{r})', font, fmt="0.0%")
        p, n = f"(D{r}/B{r})", f"B{r}"
        centre = f"(({p}+{z}^2/(2*{n}))/(1+{z}^2/{n}))"
        half = f"({z}*SQRT({p}*(1-{p})/{n}+{z}^2/(4*{n}^2))/(1+{z}^2/{n}))"
        cell(ci, f"F{r}", f'=IF(B{r}=0,"",MAX(0,{centre}-{half}))', font, fmt="0.0%")
        cell(ci, f"G{r}", f'=IF(B{r}=0,"",MIN(1,{centre}+{half}))', font, fmt="0.0%")
        cell(ci, f"H{r}", f'=IF(B{r}=0,"",IF(D{r}=0,0,_xlfn.BETA.INV(0.025,D{r},B{r}-D{r}+1)))', font, fmt="0.0%")
        cell(ci, f"I{r}", f'=IF(B{r}=0,"",IF(D{r}=B{r},1,_xlfn.BETA.INV(0.975,D{r}+1,B{r}-D{r})))', font, fmt="0.0%")
        boot = cluster_bootstrap(clusters[name]) if clusters[name] else (NONE, NONE)
        for c, value in zip("JK", boot):
            cell(ci, f"{c}{r}", value, F_INPUT, fmt="0.0%")
        ci[f"J{r}"].comment = Comment("Source: eval_code_gen/v5_ci.cluster_bootstrap over this run's cases, "
                                      "10,000 replicates, seed 13 (copied value)", "eval")
    cell(ci, "A16", "z", F_BOLD, border=None)
    cell(ci, "B16", Z, F_INPUT, fmt="0.000000", border=None)
    cell(ci, "C16", "two-sided 95% normal quantile, as in v5_ci.py", F_CAPTION, border=None)
    cell(ci, "A17", "Codes and the code bootstrap are copied values (blue); the rest are formulas.",
         F_CAPTION, border=None)
    widths(ci, {"A": 9, "B": 9, "C": 9, "D": 10, "E": 10, "F": 11, "G": 11, "H": 11, "I": 11,
                "J": 13, "K": 13})

    # By system / By state
    bs = wb["By system"]
    titles(bs, "Correct price or correct silence, by hospital system and by state",
           "Every case, as on the CI sheet. '—': no hospital named (B1 clarify cases). Rows list the whole "
           "set's systems and states; 'cases' counts the ones in this run file.")
    for start, key, letter in ((1, "system", "AF"), (7, "state", "AE")):
        counts = Counter(m.get(key) or NONE for m in meta_rows)
        names = sorted(counts, key=lambda v: (-counts[v], v))
        cols = [get_column_letter(start + k) for k in range(5)]
        header(bs, 4, [key, "cases in set", "cases", "correct", "accuracy"], start=start, height=26.85)
        for i, name in enumerate(names):
            r = 5 + i
            by = f"{col(letter)},{cols[0]}{r},"
            cell(bs, f"{cols[0]}{r}", name)
            cell(bs, f"{cols[1]}{r}", counts[name], F_INPUT, fmt="0")
            cell(bs, f"{cols[2]}{r}", f"=COUNTIFS({col(letter)},{cols[0]}{r})", fmt="0")
            cell(bs, f"{cols[3]}{r}", "=" + correct_formula(col, by), fmt="0")
            cell(bs, f"{cols[4]}{r}", f'=IF({cols[2]}{r}=0,"",{cols[3]}{r}/{cols[2]}{r})', fmt="0.0%")
        r = 5 + len(names)
        cell(bs, f"{cols[0]}{r}", "Totals", F_BOLD, fill=YELLOW)
        for c in cols[1:4]:
            cell(bs, f"{c}{r}", f"=SUM({c}5:{c}{r - 1})", F_BOLD, fmt="0", fill=YELLOW)
        cell(bs, f"{cols[4]}{r}", f'=IF({cols[2]}{r}=0,"",{cols[3]}{r}/{cols[2]}{r})', F_BOLD, fmt="0.0%",
             fill=YELLOW)
        widths(bs, {cols[0]: 22 if key == "system" else 8, cols[1]: 10, cols[2]: 9, cols[3]: 9, cols[4]: 10})
    bs.freeze_panes = "A5"

    # Cases
    ws = wb[sheet]
    header(ws, 1, CASE_HEADERS, height=64.9)
    widths(ws, CASE_WIDTHS)
    for r, row in enumerate(rows, start=2):
        for letter in VALUE_COLUMNS:
            target = ws[f"{letter}{r}"]
            target.value = row[letter]
            target.font = F_CASE
            if letter in FLAG_COLUMNS:
                target.number_format = "0"
            elif letter in MONEY_COLUMNS:
                target.number_format = "\\$#,##0.00"
        for letter, formula in (("AA", AA), ("AB", AB)):
            ws[f"{letter}{r}"] = formula.format(r=r)
            ws[f"{letter}{r}"].font = F_CASE
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:AG{len(rows) + 1}"

    # Notes
    notes = wb["Notes"]
    cell(notes, "A1", "Sources, definitions, caveats", F_TITLE, border=None)
    header(notes, 3, ["Item", "Detail"])
    correct = sum(v[0] for v in tally.values())
    scope = (f"v5: {set_size:,} cases ({behaviour['answer']} answer, {behaviour['clarify']} clarify, "
             f"{behaviour['abstain']} abstain), 150 per subtype (eval_dataset/v5 on eval-v5). "
             f"{len({m.get('hospital_id') for m in meta_rows if m.get('hospital_id')})} hospitals in "
             f"{len({m.get('state') for m in meta_rows if m.get('state')})} states; row ids are "
             "'<hospital_id>:<row_id>'.")
    if len(rows) < set_size:
        scope += (f" PARTIAL: this workbook covers {len(rows)} of {set_size:,} cases, the ones in the run "
                  "file; every count and rate is over those cases only.")
    run_detail = f"{run_note} · {Path(run_path).name}"
    if report_path:
        run_detail += f" · {Path(report_path).name}"
    items = [
        ("Scope", scope),
        (f"Run {run_label}", run_detail),
        ("Scoring", "Default rule 'grounded' (Rules sheet): an answer case is correct when the key code was "
         "picked, the SQL rows contain the asked plan's negotiated rate, and every $ figure in the answer "
         "lies within the low-high of the rates and cash prices those SQL rows returned. Inpatient vs "
         "outpatient does not matter. Outcome = first failing step: code -> SQL rows -> answer (no $ quoted, "
         "or a $ outside the SQL range) -> correct. A clarify or abstain case is correct when it quotes no $."),
        ("Key codes", "ground_truth_code_MRF and ground_truth_codes in pt_eval_v5.jsonl, the codes the runner "
         "scores against."),
        ("Key rate / range", "Key rate: pt_eval_v5_meta.jsonl 'rate' (the asked plan's own row). Key range: "
         "negotiated_min / negotiated_max in pt_eval_v5_targets.jsonl step07_expected_values."),
        ("Figures", "An answer's figures are the $ amounts in its text, in order; 'first $' is the headline. "
         "Matches are to the cent."),
        ("Outcome check", f"Column AB (the formula) agrees on all {len(rows)} cases with "
         "pt_healthcare.eval_runner.answer_outcome and with the outcome stored in the run file: "
         + ", ".join(f"{s} {tally[s][0]}/{tally[s][1]}" for s in SUBTYPES if s in tally)
         + f" = {correct}/{len(rows)}."),
        ("CI", "Wilson 95% score interval and exact Clopper-Pearson interval treat cases as independent. The "
         "code bootstrap resamples whole codes, since cases that share a code are not independent. "
         "eval_code_gen/v5_ci.py computes all three."),
        ("By system", "Each case's state, system and hospital_id come from pt_eval_v5_meta.jsonl; they are the "
         "last three columns of the Cases sheet."),
    ]
    if misses:
        counted = sum(n for _, n in misses)
        if counted != len(rows) - correct:
            raise SystemExit(f"--miss counts add to {counted}, the run has {len(rows) - correct} misses")
        items.append((f"Miss breakdown ({counted})",
                      "; ".join(f"{cause}: {n}" for cause, n in misses)
                      + ". From the run's review, not computed by this workbook; the outcome column only "
                      "names the first failing step."))
    for i, (item, detail) in enumerate(items):
        r = 4 + i
        cell(notes, f"A{r}", item, F_BOLD, border=None)
        cell(notes, f"B{r}", detail, border=None, align=Alignment(vertical="top", wrap_text=True))
    widths(notes, {"A": 28, "B": 140})

    wb.save(out_path)
    return tally, rows


def verify(path, rows, tally):
    """Read a recalculated workbook (computed values) back and compare it with Python:
    By type, CI and Waterfall against answer_outcome, the CI intervals against v5_ci."""
    from v5_ci import clopper_pearson, wilson

    wb = openpyxl.load_workbook(path, data_only=True)
    problems = []

    def same(where, got, want, tol=0.0):
        if got is None or (isinstance(got, str) and got.startswith("#")) or (
                abs(float(got) - float(want)) > tol):
            problems.append(f"{where}: workbook {got!r}, python {want!r}")

    bt, ci, wf = wb["By type"], wb["CI"], wb["Waterfall"]
    for i, subtype in enumerate(SUBTYPES):
        correct, n = tally.get(subtype, (0, 0))
        same(f"By type D{19 + i}", bt[f"D{19 + i}"].value, correct)
        same(f"By type E{19 + i}", bt[f"E{19 + i}"].value, n)
    total = sum(v[0] for v in tally.values())
    same("By type D27", bt["D27"].value, total)
    same("By type E27", bt["E27"].value, len(rows))
    for i, name in enumerate(SUBTYPES + ["total"]):
        r = 5 + i
        correct, n = (total, len(rows)) if name == "total" else tally.get(name, (0, 0))
        same(f"CI D{r}", ci[f"D{r}"].value, correct)
        same(f"CI B{r}", ci[f"B{r}"].value, n)
        if n:
            for c, want in zip("FGHI", wilson(correct, n) + clopper_pearson(correct, n)):
                same(f"CI {c}{r}", ci[f"{c}{r}"].value, want, 1e-6)
    answers = [row for row in rows if row["C"] == "answer"]
    same("Waterfall B6", wf["B6"].value, len(answers))
    same("Waterfall B10", wf["B10"].value, sum(sheet_outcome(row) == "4 Correct price" for row in answers))
    same("Waterfall B11", wf["B11"].value, 0)
    if problems:
        raise SystemExit("verify failed:\n  " + "\n  ".join(problems))
    print(f"verify ok: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", help="the runner's per-case records (jsonl); a partial file is fine")
    parser.add_argument("out", help="workbook to write (.xlsx)")
    parser.add_argument("--report", help="the run's eval_report_*.json, for the Steps ops rows")
    parser.add_argument("--run-label", default="MG2 v5 it1")
    parser.add_argument("--run-note", default=RUN_NOTE)
    parser.add_argument("--miss", action="append", default=[], metavar="CAUSE=COUNT",
                        help="a reviewed cause of misses for Notes (repeat; counts must add to the misses)")
    parser.add_argument("--verify", metavar="RECALCULATED.xlsx",
                        help="instead of building, check a LibreOffice-recalculated copy of OUT")
    args = parser.parse_args()
    if args.verify:
        rows = case_rows(load_jsonl(args.run))
        verify(args.verify, rows, check_outcomes(rows))
        return
    misses = [(cause.strip(), int(n)) for cause, n in (m.rsplit("=", 1) for m in args.miss)]
    tally, rows = build(args.run, args.out, args.report, args.run_label, args.run_note, misses)
    print({s: f"{c}/{n}" for s, (c, n) in sorted(tally.items())},
          f"total {sum(v[0] for v in tally.values())}/{len(rows)}")


if __name__ == "__main__":
    main()
