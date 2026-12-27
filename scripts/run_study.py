"""Runs the study in stages; every stage writes one JSON file to results/ (see PLAN.md).

python scripts/run_study.py forward        accept or reject the forward construction
python scripts/run_study.py development    all numbers on the development period, and the choice of entrant
python scripts/run_study.py controls       synthetic and truncation checks
python scripts/run_study.py rehearsal      the holdout command on the last six months of the fit period
python scripts/run_study.py holdout        once; refuses if a result exists or anything is uncommitted
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from volsurf import _core  # noqa: E402
from volsurf.study import controls, q1, q2  # noqa: E402
from volsurf.study import trades as T  # noqa: E402

RESULTS = ROOT / "results"
PERIODS = {
    "development": ("2024-11-21", "2025-12-26"),
    "rehearsal": ("2025-12-27", "2026-06-26"),
    "holdout": ("2026-06-27", "2026-12-26"),
}
CONTROL_DAYS = 200


def epoch_day(iso: str) -> int:
    return dt.date.fromisoformat(iso).toordinal() - dt.date(1970, 1, 1).toordinal()


def plain(x: Any) -> Any:
    """JSON-ready copy: NumPy scalars become numbers and non-finite numbers become null."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def write(name: str, result: dict[str, Any]) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(plain(result), indent=1) + "\n", encoding="utf-8")


def read(name: str) -> dict[str, Any]:
    path = RESULTS / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"run the '{name}' stage first: {path} is missing")
    return dict(json.loads(path.read_text(encoding="utf-8")))


def files_between(first: str, last: str) -> list[Path]:
    return [f for part in ("fit", "holdout") for f in T.day_files(part) if first <= f.stem <= last]


def config() -> dict[str, Any]:
    fit = _core.FitConfig()
    names = [n for n in dir(fit) if not n.startswith("_")]
    keep = {
        m.__name__.rsplit(".", 1)[-1]: {
            k: v for k, v in vars(m).items() if k.isupper() and isinstance(v, int | float | str | tuple)
        }
        for m in (q1, q2, T)
    }
    return {"fit": {n: getattr(fit, n) for n in names}, "periods": PERIODS} | keep


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "safe.directory=*", *args], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def provenance(files: list[Path]) -> dict[str, Any]:
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.stem.encode() + hashlib.sha256(f.read_bytes()).digest())
    cfg = json.dumps(plain(config()), sort_keys=True)
    return {
        "commit": git("rev-parse", "HEAD"),
        "uncommitted": uncommitted(),
        "config": json.loads(cfg),
        "config_sha256": sha(cfg.encode()),
        "data_sha256": digest.hexdigest(),
        "files": len(files),
        "run_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


def uncommitted() -> list[str]:
    paths = ("PLAN.md", "CMakeLists.txt", "cpp", "bindings", "python", "scripts")
    return [line for line in git("status", "--porcelain", "--", *paths).splitlines() if line]


def score(name: str, entrant: str | None) -> dict[str, Any]:
    """Every Q1 and Q2 number of one period. The hedge coefficients may look back before its first day."""
    first, last = PERIODS[name]
    start = time.time()
    files = files_between(first, last)
    r = q1.run_days(files)
    if entrant is None:  # development only: the rule of PLAN.md picks the arbitrage-free entrant
        trial = q1.summarise(r, "constrained")
        clean = trial["arbitrage"]["constrained"]
        free = clean["traded_any"] == 0 and clean["wide_any"] == 0 and clean["material"] == 0
        entrant = (
            "constrained"
            if free and trial["inside_vol"]["constrained"]["estimate"] < trial["inside_vol"]["ssvi"]["estimate"]
            else "ssvi"
        )
    one = q1.summarise(r, entrant)
    t1 = time.time()
    lookback = (dt.date.fromisoformat(first) - dt.timedelta(days=q2.TRAIN_DAYS + 5)).isoformat()
    pairs = q2.make_pairs(files_between(lookback, last), entrant, q2.load_perpetual())
    scored = q2.hedge(pairs, epoch_day(first), epoch_day(last) - 1)
    two = q2.summarise(pairs, scored, epoch_day(first), epoch_day(last) - 1)
    return {
        "period": name,
        "first_day": first,
        "last_day": last,
        "entrant": entrant,
        "q1": one,
        "q2": two,
        "seconds": {"q1": t1 - start, "q2": time.time() - t1},
        "provenance": provenance(files),
    }


def guard_holdout() -> str:
    if (RESULTS / "holdout.json").exists():
        raise SystemExit("results/holdout.json exists: the holdout is scored once")
    if dirty := uncommitted():
        raise SystemExit("uncommitted changes, commit them first:\n" + "\n".join(dirty))
    checks = read("controls")
    if not checks["pass"] or not read("forward_check")["pass"]:
        raise SystemExit("a control or the forward check has not passed")
    if read("rehearsal")["entrant"] != read("development")["entrant"]:
        raise SystemExit("the rehearsal used a different entrant")
    return str(read("development")["entrant"])


def run_controls(entrant: str) -> dict[str, Any]:
    dev = files_between(*PERIODS["development"])
    out: dict[str, Any] = {"synthetic_surface": controls.synthetic_surface(dev[:30], entrant)}
    out["hedging"] = controls.hedging_worlds(dev[:CONTROL_DAYS], entrant)
    out["truncation"] = controls.truncation(dev[:110], entrant)
    out["pass"] = (
        out["synthetic_surface"]["pass"]
        and all(w["pass"] for w in out["hedging"].values())
        and out["truncation"]["pass"]
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["forward", "controls", *PERIODS])
    stage = ap.parse_args().stage
    if stage == "forward":
        write("forward_check", controls.forward_check(files_between(*PERIODS["development"])))
    elif stage == "controls":
        write("controls", run_controls(read("development")["entrant"]))
    elif stage == "development":
        write(stage, score(stage, None))
    elif stage == "rehearsal":
        write(stage, score(stage, read("development")["entrant"]))
    else:
        write(stage, score(stage, guard_holdout()))


if __name__ == "__main__":
    main()
