"""Headless eval for a GCE VM: notebooks/HPT_eval_colab.ipynb cells 1-7, without Colab.

The MRF comes from Google Drive through the Drive API with a service account, in
place of drive.mount(). Results stay on the VM's disk: a service account has no
storage quota, so it can read a file shared with it but cannot upload to a
personal Drive.

Once per VM:

    git clone https://github.com/adi274903/HPT_Prototype && cd HPT_Prototype
    python3 -m venv .venv && .venv/bin/pip install -r requirements-eval.txt
    export HF_TOKEN=hf_...      # the account must have accepted the MedGemma license

and in Drive, share everyUPMCmrf_clean.csv with the service account's email
(the "client_email" in its JSON key) as Viewer.

Run (A0 only; drop --subtypes for the whole set):

    .venv/bin/python scripts/run_eval_gce.py --drive-key ~/sa.json --subtypes A0

Another model: --model google/gemma-4-E4B-it (needs vllm>=0.19.1). Output files
carry the model name, e.g. eval_run_v4_gemma-4-e4b-it.jsonl.

A stopped spot VM resumes: rerun the same command and the cases already in the
run file are skipped. --fresh starts over.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# Keep vLLM's scheduler in this process, as in the notebook, where a spawned
# EngineCore could not handshake. Must be set before vllm is imported.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MRF_NAME = "everyUPMCmrf_clean.csv"
EXPECT_EXT = 10_305_667  # rows_ext of the snapshot the ground-truth row ids were built on


# ---------------------------------------------------------------------------
def download_from_drive(key: str, dest: Path, name: str, file_id: str = "") -> None:
    """Fetch one Drive file shared with the service account, in 100 MB chunks."""
    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload

    creds = service_account.Credentials.from_service_account_file(
        key, scopes=["https://www.googleapis.com/auth/drive.readonly"])
    drive = build("drive", "v3", credentials=creds, cache_discovery=False)

    if file_id:
        meta = drive.files().get(fileId=file_id, fields="id,name,size",
                                 supportsAllDrives=True).execute()
    else:
        found = drive.files().list(
            q=f"name = '{name}' and trashed = false",
            fields="files(id,name,size)",
            supportsAllDrives=True, includeItemsFromAllDrives=True,
        ).execute().get("files", [])
        if not found:
            raise SystemExit(
                f"{name!r} is not visible to {creds.service_account_email}. Share it "
                "with that address (Viewer) in Drive, or pass --drive-file-id.")
        if len(found) > 1:
            listing = ", ".join(f"{f['id']} ({int(f.get('size', 0)):,} B)" for f in found)
            raise SystemExit(f"{len(found)} files named {name!r}: {listing}. "
                             "Pick one with --drive-file-id.")
        meta = found[0]

    size = int(meta.get("size", 0))
    print(f"drive: {meta['name']} ({size / 1e9:.2f} GB) -> {dest}")

    part = dest.with_suffix(dest.suffix + ".part")
    request = drive.files().get_media(fileId=meta["id"], supportsAllDrives=True)
    with open(part, "wb") as handle:
        downloader = MediaIoBaseDownload(handle, request, chunksize=100 * 1024 * 1024)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                print(f"  {status.progress():.0%}", flush=True)

    if size and part.stat().st_size != size:
        raise SystemExit(f"download incomplete: {part.stat().st_size:,} of {size:,} bytes")
    part.rename(dest)


# ---------------------------------------------------------------------------
def stage_cases(eval_set: str, stage: Path):
    """Write the set under the filenames the runner reads (pt_eval_v2*.jsonl)."""
    src = ROOT / "eval_dataset"
    stage.mkdir(parents=True, exist_ok=True)

    if eval_set in ("v3", "v4"):
        cases = [json.loads(line) for line in open(src / f"pt_eval_{eval_set}.jsonl")]
        targets = [json.loads(line) for line in open(src / f"pt_eval_{eval_set}_targets.jsonl")]

        # v3/v4 case files carry no subtype; the runner needs one per case.
        subtype = {t["eval_id"]: t["subtype"] for t in targets}
        cases = [{**c, "subtype": subtype[c["eval_id"]]} for c in cases]

        # v2 targets exposed intent + canonical; v3/v4 keep them elsewhere.
        def as_v2(target):
            entities = target.get("step01_entities") or {}
            canonical = {k: [e["canonical"] for e in (entities.get(k) or []) if e.get("canonical")]
                         for k in ("medical", "hospital", "insurer", "medication")}
            return {**target, "intent": "price", "canonical": canonical}

        targets = [as_v2(t) for t in targets]
    else:
        cases = [json.loads(line) for line in open(src / "pt_eval_v2.jsonl")]
        targets = [json.loads(line) for line in open(src / "pt_eval_v2_targets.jsonl")]

    assert len(cases) == len(targets), "cases and targets disagree"

    for name, rows in (("pt_eval_v2.jsonl", cases), ("pt_eval_v2_targets.jsonl", targets)):
        with open(stage / name, "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    catalog = src / "code_catalog.json.gz"
    if not (stage / catalog.name).exists():
        (stage / catalog.name).symlink_to(catalog.resolve())

    return cases, targets


# ---------------------------------------------------------------------------
def check_row_ids(con, cases) -> dict:
    """Do the ground-truth row ids land on the right rows in this DB? (notebook cell 4)"""
    checks = []
    for case in cases:
        ids = list(case.get("ground_truth_row_ids") or [])
        if not ids:
            continue
        codes = {str(code) for code in case["ground_truth_codes"]}
        ext = con.execute("select row_id, cpt, hcpcs from rows_ext where row_id in (select unnest(?))",
                          [ids]).fetchall()
        checks.append({
            "eval_id": case["eval_id"], "n_gt": len(ids), "n_ext": len(ext),
            "wrong_code": sum(1 for row in ext if row[1] not in codes and row[2] not in codes),
        })

    total = lambda key: sum(row[key] for row in checks)  # noqa: E731
    if checks:
        print(f"gt row ids: {total('n_gt')} across {len(checks)} answer cases, "
              f"{total('n_ext') / total('n_gt'):.1%} in rows_ext, "
              f"{total('wrong_code')} carrying the wrong code")
    return {row["eval_id"]: row["wrong_code"] == 0 and row["n_ext"] == row["n_gt"] for row in checks}


# ---------------------------------------------------------------------------
def write_csv(cases, targets, run_jsonl: Path, csv_path: Path, row_ok: dict) -> None:
    """One row per case (notebook cell 6)."""
    import pandas as pd

    from pt_healthcare.eval_runner import load_jsonl

    records = {r["eval_id"]: r for r in load_jsonl(run_jsonl)}
    target_by_id = {t["eval_id"]: t for t in targets}

    def joined(value):
        if isinstance(value, (list, tuple)):
            return ", ".join(str(item) for item in value)
        return "" if value is None else str(value)

    rows = []
    for case in cases:
        record = records.get(case["eval_id"], {})
        target = target_by_id[case["eval_id"]]
        ids = list(case.get("ground_truth_row_ids") or [])
        rows.append({
            "eval_id": case["eval_id"],
            "subtype": case["subtype"],
            "expected_behavior": target.get("expected_behavior"),
            "eval_query": case["eval_query"],
            "gt_codes": joined(case["ground_truth_codes"]),
            "gt_row_ids": joined(ids),
            "sql_row_ids": joined(target.get("step06_row_ids_pipeline") or []),
            "gt_rowid_ok": row_ok.get(case["eval_id"]),
            "route": record.get("route"),
            "codes_pred": joined(record.get("codes_pred")),
            "rows_pred": joined(record.get("rows_pred")),
            "rows_pred_hit_gt": joined(sorted(set(ids) & set(record.get("rows_pred") or []))),
            "rates_pred": joined(record.get("rates_pred")),
            "answer": record.get("answer"),
            "parse_failures": joined(record.get("parse_failures")),
            "latency_ms_total": sum((record.get("latency_ms") or {}).values()),
            "mrr": (record.get("retrieval") or {}).get("mrr"),
        })

    frame = pd.DataFrame(rows)
    frame = frame[frame["eval_id"].isin(records)]  # only the cases this run scored
    frame.to_csv(csv_path, index=False)
    print(f"{len(frame)} rows -> {csv_path}")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", default=str(Path.home() / "hpt_work"),
                    help="MRF, price DB and results live here (default ~/hpt_work)")
    ap.add_argument("--mrf", default="", help=f"local MRF csv (default <work>/{MRF_NAME})")
    ap.add_argument("--drive-key", default=os.getenv("GOOGLE_APPLICATION_CREDENTIALS", ""),
                    help="service-account JSON key; used only when the MRF is not on disk")
    ap.add_argument("--drive-name", default=MRF_NAME)
    ap.add_argument("--drive-file-id", default="")
    ap.add_argument("--eval-set", default="v4", choices=("v2", "v3", "v4"))
    ap.add_argument("--subtypes", default="", help="comma separated, e.g. A0 or A0,A1")
    ap.add_argument("--model", default="google/medgemma-1.5-4b-it")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--candidates", default="priced", choices=("priced", "all"),
                    help="priced: narrow code candidates to codes the MRF prices; all: as before")
    ap.add_argument("--decide-mode", default="consensus", choices=("consensus", "search"),
                    help="consensus: the model names its own codes first, checked in the index "
                         "and the MRF, merged with the search's; search: as before")
    ap.add_argument("--fresh", action="store_true", help="discard the cases already run")
    ap.add_argument("--allow-snapshot-mismatch", action="store_true")
    args = ap.parse_args()

    os.chdir(ROOT)
    work = Path(args.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)

    print(subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True,
                         text=True).stdout.strip())

    # nvidia-smi, not torch.cuda: touching CUDA before vLLM starts is what broke the notebook.
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    if not gpu:
        raise SystemExit("no GPU visible (nvidia-smi printed nothing)")
    # MedGemma 2 reasons in plain text before its JSON even with thinking off; the
    # default budgets cut its decide and propose outputs off mid-thought.
    if "medgemma-2" in args.model.lower():
        os.environ.setdefault("PT_MAX_NEW_TOKENS_DECIDE", "4096")
        os.environ.setdefault("PT_MAX_NEW_TOKENS_PROPOSE", "2048")

    # MedGemma is gated; Gemma 4 (apache-2.0) downloads without a token.
    if "medgemma" in args.model.lower() and not any(
            os.getenv(n) for n in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN")):
        raise SystemExit("export HF_TOKEN=... (an account that accepted the MedGemma license)")
    print("gpu:", gpu.splitlines()[0])

    # 1. MRF ----------------------------------------------------------------
    mrf = Path(args.mrf).expanduser() if args.mrf else work / MRF_NAME
    db = work / "mrf_eval.duckdb"
    if not db.exists() and not mrf.is_file():
        if not args.drive_key:
            raise SystemExit(f"{mrf} is missing: pass --drive-key <service-account.json> "
                             "to fetch it from Drive, or --mrf <path>")
        download_from_drive(args.drive_key, mrf, args.drive_name, args.drive_file_id)

    # 2. price DB, once per disk (~8 min) ------------------------------------
    if not db.exists():
        subprocess.run([sys.executable, "-u", "scripts/prepare_eval_mrf.py",
                        "--mrf", str(mrf), "--out", str(db)], check=True)

    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    has_codes = "mrf_codes" in {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    con.close()
    if not has_codes:  # a DB built before the table existed: add it, no rebuild
        subprocess.run([sys.executable, "-u", "scripts/prepare_eval_mrf.py",
                        "--out", str(db), "--codes-only"], check=True)

    con = duckdb.connect(str(db), read_only=True)
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if not {"combos", "rows_ext"} <= tables:
        raise SystemExit(f"{db} is incomplete; delete it and rerun")
    ext = con.execute("select count(*) from rows_ext").fetchone()[0]
    print(f"rows_ext {ext:,} (expected {EXPECT_EXT:,})")

    # 3-4. stage the cases, check the snapshot --------------------------------
    cases, targets = stage_cases(args.eval_set, work / "_stage")
    row_ok = check_row_ids(con, cases)
    con.close()

    if ext != EXPECT_EXT and not args.allow_snapshot_mismatch:
        raise SystemExit("different MRF snapshot: the ground-truth row ids will not resolve "
                         "and rows_dice reads ~0. Use the copy the dataset was built from, "
                         "or pass --allow-snapshot-mismatch.")

    # 5. the eval -------------------------------------------------------------
    from pt_healthcare.eval_runner import evaluate, format_report

    subtypes = [s.strip() for s in args.subtypes.split(",") if s.strip()]
    # The model is in the name: runs resume from their own file, so a second model
    # must never pick up (and mix with) another model's finished cases.
    model_tag = re.sub(r"[^a-z0-9.]+", "-", args.model.split("/")[-1].lower()).strip("-")
    tag = "_".join([args.eval_set, *subtypes, model_tag]
                   + (["allcands"] if args.candidates == "all" else [])
                   + (["search"] if args.decide_mode == "search" else []))
    run_jsonl = work / f"eval_run_{tag}.jsonl"
    report_json = work / f"eval_report_{tag}.json"
    results_csv = work / f"eval_results_{tag}.csv"

    report = evaluate(
        work / "_stage", out=run_jsonl, report_path=report_json,
        backend="vllm", model=args.model, dtype="bfloat16",
        subtypes=subtypes, per_subtype=0, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        db=str(db), fresh=args.fresh, candidates=args.candidates,
        decide_mode=args.decide_mode,
    )
    print(format_report(report))

    # 6. per-case CSV -----------------------------------------------------------
    write_csv(cases, targets, run_jsonl, results_csv, row_ok)
    print(f"\nresults in {work}:\n  {run_jsonl.name}\n  {report_json.name}\n  {results_csv.name}")


if __name__ == "__main__":
    main()
