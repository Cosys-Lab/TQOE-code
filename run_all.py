"""Run the scripts of every chapter (or of some) and report which ones rebuilt their figures.

    python run_all.py                 every chapter, one script at a time
    python run_all.py 6.3 8.2         only these chapters
    python run_all.py --jobs 4        four scripts at a time (chapters run in parallel, scripts of one chapter in order)
    python run_all.py --list          the chapters, their scripts and the expected run time

Each script runs in its own chapter's code/ folder and writes that chapter's figures/ (PDFs, and numbers.tex with
the numbers quoted in the book). The order of the scripts within a chapter comes from release.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def wanted(chapter, keys):
    if not keys:
        return True
    pos = chapter.split(" - ")[0]                          # "06.3"
    short = pos.lstrip("0") if not pos.startswith("0.") else pos
    return any(k in (pos, short, pos.lstrip("0")) for k in keys)


def run_chapter(ch, timeout):
    res = []
    for name in ch["run"]:
        code = ROOT / "Book" / ch["chapter"] / "code"
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, name], cwd=code, capture_output=True, text=True, timeout=timeout,
                               env={**os.environ, "MPLBACKEND": "Agg"})
            ok, err = p.returncode == 0, (p.stderr.strip().splitlines() or [""])[-1]
        except subprocess.TimeoutExpired:
            ok, err = False, f"timeout after {timeout} s"
        dt = time.time() - t0
        print(f"{'ok  ' if ok else 'FAIL'} {dt:7.1f} s  {ch['chapter']}/code/{name}" + ("" if ok else f"  {err}"),
              flush=True)
        res.append({"chapter": ch["chapter"], "script": name, "ok": ok, "seconds": round(dt, 1), "error": err})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chapters", nargs="*", help="chapter positions, e.g. 6.3")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per script")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    chapters = [c for c in json.loads((ROOT / "release.json").read_text(encoding="utf-8"))
                if wanted(c["chapter"], a.chapters)]
    if a.list:
        for c in chapters:
            print(f"{c['chapter']:60s} {len(c['run'])} scripts, about {max(1, round(c['seconds'] / 60))} min")
        return
    with ThreadPoolExecutor(a.jobs) as ex:
        res = [r for rs in ex.map(lambda c: run_chapter(c, a.timeout), chapters) for r in rs]
    bad = [r for r in res if not r["ok"]]
    (ROOT / "run_all.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n{len(res) - len(bad)} of {len(res)} scripts ran"
          + ("" if not bad else ":\n" + "\n".join(f"  {r['chapter']}/{r['script']}: {r['error']}" for r in bad)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
