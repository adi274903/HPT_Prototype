#!/usr/bin/env python3
"""Score a v5 set's naturalness and faithfulness with a pinned open-weights validator on Colab.

Two modes, one file:

  local   python3 eval_code_gen/colab_v5_validate.py --bundle eval_dataset/v5_pilot
          writes .cache/v5_bundle.tgz: the set, v5_score.py, its prompt, codes_v3.py,
          categories.py and a CPT-descriptor subset (the codes the scorer shows). No model.
  vm      python3 colab_v5_validate.py            (on the Colab A100, from /content)
          unpacks /content/v5_bundle.tgz, installs vLLM, serves the validator at the
          pinned revision, runs v5_score.py against it, writes /content/v5_results.tgz,
          stops the server.

The Colab sequence (A100, ~15-25 min, released at the end):

    colab new -s v5val --gpu A100
    colab upload -s v5val .cache/v5_bundle.tgz /content/v5_bundle.tgz
    colab upload -s v5val eval_code_gen/colab_v5_validate.py /content/colab_v5_validate.py
    colab exec -s v5val "!cd /content && python3 colab_v5_validate.py"
    colab download -s v5val /content/v5_results.tgz .cache/v5_results.tgz
    colab stop -s v5val

then ``tar -xzf .cache/v5_results.tgz -C eval_dataset/v5_pilot``. The cache that comes
back (v5_quality_cache.jsonl) lets ``v5_score.py`` rebuild the report offline.
"""
from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

MODEL = "NousResearch/Hermes-4-14B"
REVISION = "d6ce765c8b83f847357b98254be079afa0c6ca76"   # HF main on 2026-12-17
VLLM = "0.34.0"                                          # released 2026-11-16
PORT = 8000
SET_FILES = ("pt_eval_v5.jsonl", "pt_eval_v5_meta.jsonl", "pt_eval_v5_targets.jsonl")


def bundle(set_dir: Path, out: Path) -> None:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from categories import CATEGORIES, load_catalog

    catalog = load_catalog()["CPT"]
    wanted = sorted({c for cat in CATEGORIES.values() for c in cat.codes if c in catalog})
    cpt = io.StringIO()
    writer = csv.writer(cpt)
    writer.writerow(["code", "text"])
    writer.writerows([c, catalog[c]] for c in wanted)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for name in ("v5_score.py", "codes_v3.py", "categories.py", "v5_prompts/validator.txt"):
            tar.add(here / name, arcname=f"eval_code_gen/{name}")
        for name in SET_FILES:
            tar.add(set_dir / name, arcname=f"set/{name}")
        for name, text in (("cpt.csv", cpt.getvalue()), ("hcpcs.csv", "code,text\n")):
            data = text.encode()
            info = tarfile.TarInfo(f"data/codes/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB, {len(wanted)} CPT descriptors)")


def say(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def vm() -> int:
    work = Path("/content/v5")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/content/v5_bundle.tgz") as tar:
        tar.extractall(work, filter="data")
    say(f"installing vllm=={VLLM}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"vllm=={VLLM}"], check=True)
    version = subprocess.run([sys.executable, "-c", "import vllm; print(vllm.__version__)"],
                             capture_output=True, text=True).stdout.strip()
    say(f"vllm {version}; starting {MODEL}@{REVISION[:10]}")
    log = open("/content/vllm_server.log", "w")
    server = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL,
         "--revision", REVISION, "--dtype", "bfloat16", "--max-model-len", "4096",
         "--gpu-memory-utilization", "0.85", "--seed", "13", "--port", str(PORT)],
        stdout=log, stderr=subprocess.STDOUT)
    try:
        for i in range(120):                       # up to 30 min for download + load
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
                break
            except Exception:
                if server.poll() is not None:
                    raise SystemExit("vllm server exited; see /content/vllm_server.log")
                if i % 2 == 0:
                    say("waiting for the server")
                time.sleep(15)
        else:
            raise SystemExit("server did not come up in 30 min")
        say("server up; scoring")
        subprocess.run([sys.executable, str(work / "eval_code_gen" / "v5_score.py"), "--set", str(work / "set"),
                        "--base-url", f"http://127.0.0.1:{PORT}/v1", "--model", MODEL,
                        "--revision", REVISION, "--concurrency", "32"], check=True, cwd=work)
    finally:
        server.terminate()
        server.wait(timeout=60)
    (work / "set" / "vllm_version.txt").write_text(version + "\n")
    with tarfile.open("/content/v5_results.tgz", "w:gz") as tar:
        for name in ("v5_quality.jsonl", "v5_quality_cache.jsonl", "v5_quality_run.json",
                     "v5_quality_report.md", "vllm_version.txt"):
            tar.add(work / "set" / name, arcname=name)
    say("wrote /content/v5_results.tgz")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, help="local mode: the set directory to pack")
    ap.add_argument("--out", type=Path, default=Path(".cache/v5_bundle.tgz"))
    args = ap.parse_args()
    if args.bundle:
        bundle(args.bundle, args.out)
        return 0
    return vm()


if __name__ == "__main__":
    raise SystemExit(main())
