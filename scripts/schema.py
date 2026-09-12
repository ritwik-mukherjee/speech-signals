"""Output schema for speech-signals (spec §5).

The JSON shape produced here is a contract: SKILL.md and reference/rubric.md
reference these keys literally. Do not add, rename or re-nest fields.

Every metric that cannot be computed is emitted as ``null`` with an entry in
``warnings`` explaining why. Keys are never omitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

SCHEMA_VERSION = "1.1"

# Bump whenever any computation changes in a way that alters output numbers.
# It is folded into the cache key so stale JSON is never served.
PIPELINE_VERSION = "1.2.1"


@dataclass
class Word:
    w: str
    start: float
    end: float


@dataclass
class Sentence:
    text: str
    start: float
    end: float


@dataclass
class Source:
    path: str
    sha256: str
    duration_sec: Optional[float]
    container: str
    sample_rate_analysed: int = 16000


@dataclass
class ASR:
    model: str
    licence: str
    language_detected: Optional[str]
    filler_detection_confidence: str  # "partial" | "verbatim" | "unsupported_language"


@dataclass
class Transcript:
    text: str
    words: list[Word] = field(default_factory=list)
    sentences: list[Sentence] = field(default_factory=list)


@dataclass
class Pace:
    wpm_speaking: Optional[float] = None
    wpm_wall_clock: Optional[float] = None
    pace_variance: Optional[float] = None
    rolling_wpm: Optional[list[dict[str, float]]] = None


@dataclass
class Pauses:
    counts: Optional[dict[str, int]] = None
    median_gap_sec: Optional[float] = None
    p90_gap_sec: Optional[float] = None
    dead_air_events: Optional[list[dict[str, float]]] = None


@dataclass
class FillerClass:
    total: Optional[int] = None
    per_minute: Optional[float] = None
    by_token: Optional[dict[str, int]] = None
    occurrences: Optional[list[dict[str, Any]]] = None


@dataclass
class Fillers:
    disfluency: FillerClass = field(default_factory=FillerClass)
    discourse_marker: FillerClass = field(default_factory=FillerClass)


@dataclass
class Restarts:
    """Repeated n-grams and abandoned starts, measured from the token stream.
    Added in schema 1.1."""
    total: Optional[int] = None
    per_minute: Optional[float] = None
    by_type: Optional[dict[str, int]] = None        # {"repeat": n, "restart": n}
    occurrences: Optional[list[dict[str, Any]]] = None  # {"type", "text", "t"}


@dataclass
class Pitch:
    f0_median_hz: Optional[float] = None
    f0_semitone_stdev: Optional[float] = None
    voiced_fraction: Optional[float] = None


@dataclass
class Energy:
    energy_stdev_db: Optional[float] = None
    series_1hz: Optional[list[float]] = None
    quietest_window: Optional[dict[str, float]] = None
    loudest_window: Optional[dict[str, float]] = None
    trailing_off_sentence_fraction: Optional[float] = None


@dataclass
class Signals:
    pace: Pace = field(default_factory=Pace)
    pauses: Pauses = field(default_factory=Pauses)
    fillers: Fillers = field(default_factory=Fillers)
    restarts: Restarts = field(default_factory=Restarts)
    pitch: Pitch = field(default_factory=Pitch)
    energy: Energy = field(default_factory=Energy)


@dataclass
class Result:
    source: Source
    asr: ASR
    transcript: Transcript
    signals: Signals
    warnings: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        # Explicit key order so the JSON is byte-stable across runs.
        return {
            "schema_version": self.schema_version,
            "source": asdict(self.source),
            "asr": asdict(self.asr),
            "warnings": list(self.warnings),
            "transcript": asdict(self.transcript),
            "signals": asdict(self.signals),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"


def r2(x: Optional[float]) -> Optional[float]:
    """Round a metric to 2 dp (None passes through). Keeps JSON deterministic."""
    return None if x is None else round(float(x), 2)


def r3(x: Optional[float]) -> Optional[float]:
    """Round a timestamp to 3 dp."""
    return None if x is None else round(float(x), 3)
