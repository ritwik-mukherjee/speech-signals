#!/usr/bin/env python3
"""Run history for speech-signals — turns one-off feedback into a trend.

Every successful ``extract.py`` run is recorded here (opt out with
``--no-history``). Entries are keyed by the recording's sha256, so analysing
the same file again updates its entry instead of duplicating it.

    python history.py list                      # table of past runs
    python history.py compare <run.json>        # deltas vs previous runs (JSON)
    python history.py compare <run.json> --last 10
    python history.py forget <sha256-prefix>    # remove one entry

Storage: ``$SPEECH_SIGNALS_HOME/history/`` (default ``~/.speech-signals``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

HOME = Path(os.environ.get("SPEECH_SIGNALS_HOME", Path.home() / ".speech-signals"))
HISTORY_DIR = HOME / "history"
INDEX = HISTORY_DIR / "index.json"

# The headline metrics tracked over time. Key → (path in the run JSON, higher-is-better?)
# ``None`` for direction means "no inherent direction" — just report the change.
TRACKED: dict[str, tuple[list[str], Optional[bool]]] = {
    "wpm_speaking":                  (["signals", "pace", "wpm_speaking"], None),
    "pace_variance":                 (["signals", "pace", "pace_variance"], None),
    "disfluency_per_min":            (["signals", "fillers", "disfluency", "per_minute"], False),
    "discourse_marker_per_min":      (["signals", "fillers", "discourse_marker", "per_minute"], False),
    "restarts_per_min":              (["signals", "restarts", "per_minute"], False),
    "dead_air_count":                (["signals", "pauses", "counts", "dead_air"], False),
    "median_gap_sec":                (["signals", "pauses", "median_gap_sec"], None),
    "f0_semitone_stdev":             (["signals", "pitch", "f0_semitone_stdev"], None),
    "energy_stdev_db":               (["signals", "energy", "energy_stdev_db"], None),
    "trailing_off_sentence_fraction": (["signals", "energy", "trailing_off_sentence_fraction"], False),
}


def _dig(d: dict, path: list[str]) -> Any:
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def summarise(run: dict) -> dict[str, Any]:
    return {k: _dig(run, path) for k, (path, _) in TRACKED.items()}


def _load_index() -> list[dict]:
    if not INDEX.is_file():
        return []
    try:
        return json.loads(INDEX.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _save_index(entries: list[dict]) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def record(run: dict, label: Optional[str] = None) -> Path:
    """Store a run. Returns the path of the stored JSON."""
    sha = run["source"]["sha256"]
    src = Path(run["source"]["path"])
    try:
        recorded_at = datetime.fromtimestamp(src.stat().st_mtime, tz=timezone.utc).isoformat()
    except OSError:
        recorded_at = None
    entry = {
        "sha256": sha,
        "label": label or src.name,
        "path": str(src),
        "recorded_at": recorded_at,                       # when the recording was made (file mtime)
        "analysed_at": datetime.now(timezone.utc).isoformat(),
        "duration_sec": run["source"]["duration_sec"],
        "asr_model": run["asr"]["model"],
        "warnings": len(run.get("warnings", [])),
        "metrics": summarise(run),
    }
    entries = [e for e in _load_index() if e["sha256"] != sha]
    entries.append(entry)
    entries.sort(key=lambda e: (e["recorded_at"] or e["analysed_at"]))
    _save_index(entries)
    dest = HISTORY_DIR / f"{sha}.json"
    dest.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


def compare(run: dict, last: int = 5) -> dict[str, Any]:
    """Headline metrics for this run vs the previous run and the last-N trend."""
    sha = run["source"]["sha256"]
    entries = [e for e in _load_index() if e["sha256"] != sha]
    entries = entries[-last:]
    current = summarise(run)
    prev = entries[-1] if entries else None
    out: dict[str, Any] = {
        "current": {"label": run["source"]["path"], "metrics": current},
        "previous": None,
        "history_count": len(entries),
        "deltas": {},
        "trend": [],
    }
    if prev:
        out["previous"] = {"label": prev["label"], "recorded_at": prev["recorded_at"],
                           "duration_sec": prev["duration_sec"], "metrics": prev["metrics"]}
        for k, (_, better) in TRACKED.items():
            a, b = prev["metrics"].get(k), current.get(k)
            if a is None or b is None:
                out["deltas"][k] = None
                continue
            delta = round(b - a, 2)
            direction = None
            if better is not None and delta != 0:
                direction = "improved" if (delta < 0) == (better is False) else "worse"
            out["deltas"][k] = {"from": a, "to": b, "delta": delta, "direction": direction}
    for e in entries:
        out["trend"].append({"label": e["label"], "recorded_at": e["recorded_at"],
                             "metrics": e["metrics"]})
    return out


def cmd_list(_args) -> int:
    entries = _load_index()
    if not entries:
        print("no runs recorded yet")
        return 0
    cols = ["restarts_per_min", "disfluency_per_min", "wpm_speaking", "trailing_off_sentence_fraction",
            "f0_semitone_stdev"]
    print(f"{'recorded':<20} {'label':<32} {'dur':>6}  " + "  ".join(f"{c[:14]:>14}" for c in cols))
    for e in entries:
        rec = (e["recorded_at"] or e["analysed_at"])[:16].replace("T", " ")
        vals = "  ".join(f"{'-' if e['metrics'].get(c) is None else e['metrics'][c]:>14}" for c in cols)
        print(f"{rec:<20} {e['label'][:32]:<32} {e['duration_sec']:>6.0f}  {vals}")
    return 0


def cmd_compare(args) -> int:
    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    print(json.dumps(compare(run, last=args.last), indent=2, ensure_ascii=False))
    return 0


def cmd_forget(args) -> int:
    entries = _load_index()
    keep = [e for e in entries if not e["sha256"].startswith(args.sha)]
    removed = [e for e in entries if e["sha256"].startswith(args.sha)]
    if len(removed) != 1:
        print(f"error: prefix matches {len(removed)} entries; be more specific", file=sys.stderr)
        return 2
    _save_index(keep)
    (HISTORY_DIR / f"{removed[0]['sha256']}.json").unlink(missing_ok=True)
    print(f"forgot {removed[0]['label']}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="history.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="table of past runs").set_defaults(fn=cmd_list)
    c = sub.add_parser("compare", help="deltas vs previous runs, as JSON")
    c.add_argument("run", help="a speech-signals JSON file")
    c.add_argument("--last", type=int, default=5, help="how many previous runs to include")
    c.set_defaults(fn=cmd_compare)
    f = sub.add_parser("forget", help="remove one entry by sha256 prefix")
    f.add_argument("sha")
    f.set_defaults(fn=cmd_forget)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
