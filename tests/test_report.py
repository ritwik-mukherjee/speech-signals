"""report.py — renders for both a populated run and an all-null run."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report  # noqa: E402
from schema import (  # noqa: E402
    Result, Source, ASR, Transcript, Signals, Word, Sentence, Pace, Pauses, Fillers, FillerClass,
    Restarts, Pitch, Energy,
)


def _base(warnings=None):
    return Result(
        source=Source(path="/x/talk.ogg", sha256="abc", duration_sec=90.0, container="ogg"),
        asr=ASR(model="faster-whisper-small", licence="MIT", language_detected="en",
                filler_detection_confidence="partial"),
        transcript=Transcript(text="", words=[], sentences=[]),
        signals=Signals(),
        warnings=warnings or [],
    ).to_dict()


def test_report_handles_all_null_run():
    d = _base(warnings=["No speech detected — transcript is empty and all signals are null."])
    text = report.build(d, None)
    assert "No speech detected" in text
    assert "n/a" in text
    assert "## Transcript" in text


def test_report_cites_timestamps_and_words():
    words = [Word("So", 0.0, 0.3), Word("um", 0.4, 0.6), Word("today", 0.7, 1.0),
             Word("we", 1.1, 1.3), Word("we", 1.6, 1.8), Word("ship.", 1.9, 2.3)]
    r = Result(
        source=Source(path="/x/talk.ogg", sha256="abc", duration_sec=90.0, container="ogg"),
        asr=ASR(model="faster-whisper-small", licence="MIT", language_detected="en",
                filler_detection_confidence="partial"),
        transcript=Transcript(text="So um today we we ship.", words=words,
                              sentences=[Sentence("So um today we we ship.", 0.0, 2.3)]),
        signals=Signals(
            pace=Pace(150.0, 120.0, 12.0, [{"t": 0.0, "wpm": 150.0}, {"t": 5.0, "wpm": 170.0}]),
            pauses=Pauses({"micro": 1, "natural": 2, "long": 0, "dead_air": 1}, 0.4, 0.9,
                          [{"start": 2.3, "end": 5.0, "duration": 2.7}]),
            fillers=Fillers(disfluency=FillerClass(1, 0.67, {"um": 1}, [{"token": "um", "t": 0.4}]),
                            discourse_marker=FillerClass(1, 0.67, {"so": 1}, [{"token": "so", "t": 0.0}])),
            restarts=Restarts(1, 0.67, {"repeat": 1, "restart": 0},
                              [{"type": "repeat", "text": "we we", "t": 1.1}]),
            pitch=Pitch(120.0, 3.1, 0.6),
            energy=Energy(5.0, [-20.0], {"start": 0.0, "end": 5.0, "mean_db": -22.0},
                          {"start": 0.0, "end": 5.0, "mean_db": -18.0}, 0.2),
        ),
    ).to_dict()
    trend = {"previous": {"label": "last week", "duration_sec": 80.0, "metrics": {}},
             "deltas": {"restarts_per_min": {"from": 2.0, "to": 0.67, "delta": -1.33, "direction": "improved"},
                        "wpm_speaking": {"from": 150.0, "to": 150.0, "delta": 0.0, "direction": None}},
             "trend": [], "history_count": 1}
    text = report.build(d := r, trend)
    assert "0:00" in text and '"we we"' in text
    assert "restarts_per_min: 2.0 → 0.67 (✓ improved)" in text
    assert "wpm_speaking: 150.0" not in text          # zero delta is omitted
    assert "0:05: 170.0 wpm" in text
    assert "Dead air" in text and "2.7 s" in text
