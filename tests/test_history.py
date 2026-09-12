"""history.py — record / compare against a temporary home."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def hist(tmp_path, monkeypatch):
    import history
    monkeypatch.setattr(history, "HOME", tmp_path)
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(history, "INDEX", tmp_path / "history" / "index.json")
    return history


def _run(tmp_path, name, sha, **metrics):
    src = tmp_path / name
    src.write_bytes(b"x")
    m = {"wpm_speaking": 150.0, "disfluency_per_min": 3.0, "restarts_per_min": 1.0,
         "trailing_off_sentence_fraction": 0.3}
    m.update(metrics)
    return {
        "schema_version": "1.1",
        "source": {"path": str(src), "sha256": sha, "duration_sec": 60.0},
        "asr": {"model": "faster-whisper-small"},
        "warnings": [],
        "signals": {
            "pace": {"wpm_speaking": m["wpm_speaking"], "pace_variance": None},
            "pauses": {"counts": {"dead_air": 0}, "median_gap_sec": 0.5},
            "fillers": {"disfluency": {"per_minute": m["disfluency_per_min"]},
                        "discourse_marker": {"per_minute": 2.0}},
            "restarts": {"per_minute": m["restarts_per_min"]},
            "pitch": {"f0_semitone_stdev": 3.0},
            "energy": {"energy_stdev_db": 5.0,
                       "trailing_off_sentence_fraction": m["trailing_off_sentence_fraction"]},
        },
    }


def test_record_dedupes_by_sha(hist, tmp_path):
    r = _run(tmp_path, "a.wav", "aaa")
    hist.record(r, label="first")
    hist.record(r, label="first again")
    idx = hist._load_index()
    assert len(idx) == 1 and idx[0]["label"] == "first again"
    assert (tmp_path / "history" / "aaa.json").is_file()


def test_compare_reports_direction(hist, tmp_path):
    hist.record(_run(tmp_path, "a.wav", "aaa", disfluency_per_min=6.0, trailing_off_sentence_fraction=0.4))
    cur = _run(tmp_path, "b.wav", "bbb", disfluency_per_min=3.0, trailing_off_sentence_fraction=0.5)
    c = hist.compare(cur)
    assert c["history_count"] == 1
    assert c["deltas"]["disfluency_per_min"]["direction"] == "improved"
    assert c["deltas"]["trailing_off_sentence_fraction"]["direction"] == "worse"
    assert c["deltas"]["wpm_speaking"]["direction"] is None      # no inherent direction
    assert c["deltas"]["pace_variance"] is None                   # null on both sides


def test_compare_excludes_self_and_limits_last(hist, tmp_path):
    for i in range(7):
        hist.record(_run(tmp_path, f"{i}.wav", f"s{i}"))
    cur = _run(tmp_path, "3.wav", "s3")
    c = hist.compare(cur, last=3)
    assert c["history_count"] == 3
    assert all(t["label"] != "3.wav" for t in c["trend"])


def test_compare_with_empty_history(hist, tmp_path):
    c = hist.compare(_run(tmp_path, "a.wav", "aaa"))
    assert c["previous"] is None and c["deltas"] == {} and c["trend"] == []
