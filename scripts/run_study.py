"""Runs the study in stages; every stage writes one JSON file to results/ (see PLAN.md).

python scripts/run_study.py forward        accept or reject the forward construction
python scripts/run_study.py development    all numbers on the development period, and the choice of entrant
python scripts/run_study.py controls       synthetic and truncation checks
python scripts/run_study.py rehearsal      once; the holdout command on the last six months of the fit period
python scripts/run_study.py holdout        once; refuses if a result exists or anything is uncommitted
python scripts/run_study.py reproduce      recompute every stage and compare it with results/, writing nothing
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
    """The processed files of every day from ``first`` to ``last``; a missing day is an error."""
    found = {f.stem: f for part in ("fit", "holdout") for f in T.day_files(part)}
    start = dt.date.fromisoformat(first)
    days = [(start + dt.timedelta(days=i)).isoformat() for i in range((dt.date.fromisoformat(last) - start).days + 1)]
    if gaps := [d for d in days if d not in found]:
        raise SystemExit(f"no processed data for {len(gaps)} days, starting with {gaps[0]}")
    return [found[d] for d in days]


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


def digest(files: list[Path]) -> str:
    total = hashlib.sha256()
    for f in files:
        total.update(f.name.encode() + hashlib.sha256(f.read_bytes()).digest())
    return total.hexdigest()


def code_state() -> dict[str, Any]:
    """What decides a number besides the data: the study's sources, the compiled module and the settings."""
    cfg = json.dumps(plain(config()), sort_keys=True)
    return {
        "source_sha256": digest(sorted((ROOT / "python" / "volsurf").rglob("*.py"))),
        "module_sha256": digest([Path(_core.__file__)]),
        "config_sha256": sha(cfg.encode()),
    }


def provenance(files: list[Path]) -> dict[str, Any]:
    futures = sorted(q2.RAW_FUTURES.glob("*.parquet"))
    return {
        "commit": git("rev-parse", "HEAD"),
        "uncommitted": uncommitted(),
        "config": plain(config()),
        **code_state(),
        "options_sha256": digest(files),
        "futures_sha256": digest(futures),
        "files": [files[0].stem, files[-1].stem, len(files)],
        "run_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


def uncommitted() -> list[str]:
    paths = ("PLAN.md", "CMakeLists.txt", "cpp", "bindings", "python", "scripts", "results")
    return [line for line in git("status", "--porcelain", "--", *paths).splitlines() if line]


def score(name: str, entrant: str | None) -> dict[str, Any]:
    """Every Q1 and Q2 number of one period. The hedge coefficients may look back before its first day."""
    first, last = PERIODS[name]
    start = time.time()
    files = files_between(first, last)
    # development starts with the data, so its first coefficients simply come later
    lookback = max(
        PERIODS["development"][0], (dt.date.fromisoformat(first) - dt.timedelta(days=q2.TRAIN_DAYS + 5)).isoformat()
    )
    q2_files = files_between(lookback, last)
    before = provenance(q2_files)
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
    perpetual = q2.load_perpetual()
    pairs = q2.make_pairs(q2_files, entrant, perpetual)
    scored = q2.hedge(pairs, epoch_day(first), epoch_day(last) - 1)
    two = q2.summarise(pairs, scored, epoch_day(first), epoch_day(last) - 1)
    path = controls.same_path(q2_files, entrant, scored, epoch_day(first), epoch_day(last) - 1, perpetual)
    two["same_path"] = path
    two["claim"] = q2.claim(two["P2"], two["influence"]["G_without_it"], path["real_minus_constant_log_ratio"])
    if git("rev-parse", "HEAD") != before["commit"] or uncommitted() != before["uncommitted"]:
        raise SystemExit("the code changed while the study was running; nothing was written")
    return {
        "period": name,
        "first_day": first,
        "last_day": last,
        "entrant": entrant,
        "q1": one,
        "q2": two,
        "seconds": {"q1": t1 - start, "q2": time.time() - t1},
        "provenance": before,
    }


def guard_once(name: str) -> str:
    """Rehearsal and holdout run once, on committed code that is the code of every earlier stage."""
    if (RESULTS / f"{name}.json").exists():
        raise SystemExit(f"results/{name}.json exists: this period is scored once")
    if dirty := uncommitted():
        raise SystemExit("uncommitted changes, commit them first:\n" + "\n".join(dirty))
    if not read("controls")["pass"] or not read("forward_check")["pass"]:
        raise SystemExit("a control or the forward check has not passed")
    now = code_state()
    for stage in ("forward_check", "development", "controls", *(("rehearsal",) if name == "holdout" else ())):
        made_by = read(stage)["provenance"]
        if changed := [k for k, v in now.items() if made_by[k] != v]:
            raise SystemExit(f"'{stage}' was run with other code or settings ({', '.join(changed)}): run it again")
    return str(read("development")["entrant"])


def run_controls(entrant: str) -> dict[str, Any]:
    dev = files_between(*PERIODS["development"])
    out: dict[str, Any] = {"synthetic_surface": controls.synthetic_surface(dev[:30], entrant)}
    out["hedging"] = controls.hedging_worlds(dev, entrant)
    out["truncation"] = controls.truncation(dev[:110], entrant)
    out["pass"] = (
        out["synthetic_surface"]["pass"]
        and all(w["pass"] for w in out["hedging"].values())
        and out["truncation"]["pass"]
    )
    return out


def differences(new: Any, old: Any, path: str = "") -> list[tuple[str, float]]:
    """Every number of ``old`` with its relative distance to ``new``; infinity where anything else differs."""
    if isinstance(old, dict) and isinstance(new, dict) and old.keys() == new.keys():
        return [d for k in old for d in differences(new[k], old[k], f"{path}.{k}")]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [d for i, (a, b) in enumerate(zip(new, old, strict=True)) for d in differences(a, b, f"{path}[{i}]")]
    if new == old:
        return [(path, 0.0)]
    if isinstance(new, int | float) and isinstance(old, int | float) and not isinstance(old, bool):
        return [(path, abs(new - old) / max(abs(new), abs(old), 1e-6))]
    return [(path, math.inf)]


def reproduce(tolerance: float = 1e-6) -> None:
    """Recompute what results/ holds. Scoring the holdout again here changes nothing: no choice can follow it."""
    dev = files_between(*PERIODS["development"])
    failed = False
    for name in ("forward_check", "development", "controls", "rehearsal", "holdout"):
        if not (RESULTS / f"{name}.json").exists():
            print(f"{name}: no stored result")
            continue
        old = read(name)
        if name == "forward_check":
            new = controls.forward_check(dev)
        elif name == "controls":
            new = {"entrant": old["entrant"]} | run_controls(old["entrant"])
        else:
            new = score(name, None if name == "development" else old["entrant"])
        for skip in ("provenance", "seconds"):
            new.pop(skip, None), old.pop(skip, None)
        found = differences(plain(new), old)
        path, worst = max(found, key=lambda d: d[1])
        failed |= worst > tolerance
        print(f"{name}: {len(found):,} values, largest relative difference {worst:.1e} ({path.lstrip('.')})")
    if failed:
        raise SystemExit("some results were not reproduced")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["forward", "controls", *PERIODS, "reproduce"])
    stage = ap.parse_args().stage
    if stage == "reproduce":
        reproduce()
        return
    dev = files_between(*PERIODS["development"])
    if stage == "forward":
        write("forward_check", controls.forward_check(dev) | {"provenance": provenance(dev)})
    elif stage == "controls":
        state = provenance(dev)
        entrant = str(read("development")["entrant"])
        write("controls", {"entrant": entrant} | run_controls(entrant) | {"provenance": state})
    elif stage == "development":
        write(stage, score(stage, None))
    else:
        write(stage, score(stage, guard_once(stage)))


if __name__ == "__main__":
    main()
