# Output schema — `schema_version` 1.1

`extract.py` writes exactly this shape. Keys are never omitted: a metric that
could not be computed is `null`, with an entry in `warnings` explaining why.

```json
{
  "schema_version": "1.1",
  "source": {
    "path": "/abs/path/recording.ogg",
    "sha256": "…",
    "duration_sec": 126.69,
    "container": "ogg",
    "sample_rate_analysed": 16000
  },
  "asr": {
    "model": "faster-whisper-large-v3",
    "licence": "MIT",
    "language_detected": "en",
    "filler_detection_confidence": "partial"
  },
  "warnings": [],
  "transcript": {
    "text": "Three things happened there. It never read the list of trade…",
    "words": [
      {
        "w": "Three",
        "start": 0.77,
        "end": 0.86
      },
      {
        "w": "things",
        "start": 0.86,
        "end": 1.16
      }
    ],
    "sentences": [
      {
        "text": "Three things happened there.",
        "start": 0.77,
        "end": 1.96
      }
    ]
  },
  "signals": {
    "pace": {
      "wpm_speaking": 209.42,
      "wpm_wall_clock": 170.96,
      "pace_variance": 9.34,
      "rolling_wpm": [
        {
          "t": 0.0,
          "wpm": 164.0
        },
        {
          "t": 5.0,
          "wpm": 168.0
        }
      ]
    },
    "pauses": {
      "counts": {
        "micro": 7,
        "natural": 33,
        "long": 5,
        "dead_air": 0
      },
      "median_gap_sec": 0.54,
      "p90_gap_sec": 0.79,
      "dead_air_events": []
    },
    "fillers": {
      "disfluency": {
        "total": 0,
        "per_minute": 0.0,
        "by_token": {},
        "occurrences": []
      },
      "discourse_marker": {
        "total": 9,
        "per_minute": 4.26,
        "by_token": {
          "like": 1,
          "you know": 1,
          "actually": 1,
          "so": 6
        },
        "occurrences": [
          {
            "token": "so",
            "t": 8.02
          }
        ]
      }
    },
    "restarts": {
      "total": 3,
      "per_minute": 1.42,
      "by_type": {
        "repeat": 2,
        "restart": 1
      },
      "occurrences": [
        {
          "type": "repeat",
          "text": "not not",
          "t": 60.02
        }
      ]
    },
    "pitch": {
      "f0_median_hz": 122.05,
      "f0_semitone_stdev": 4.01,
      "voiced_fraction": 0.72
    },
    "energy": {
      "energy_stdev_db": 7.94,
      "series_1hz": [
        -17.55,
        -16.88,
        -18.67
      ],
      "quietest_window": {
        "start": 32.0,
        "end": 37.0,
        "mean_db": -25.04
      },
      "loudest_window": {
        "start": 91.0,
        "end": 96.0,
        "mean_db": -19.45
      },
      "trailing_off_sentence_fraction": 0.35
    }
  }
}
```

## Field notes

| Field | Meaning |
|---|---|
| `source.duration_sec` | Length of the 16 kHz canonical wav. |
| `asr.filler_detection_confidence` | `partial` (faster-whisper — fillers are a floor), `verbatim` (reserved for the planned verbatim path), `unsupported_language` (non-English; filler counts are null). |
| `warnings` | Read first. A `Multiple speakers…` warning, if present, is always first and invalidates every metric. |
| `transcript.words[].start/end` | Whisper word spans trimmed to the audible region (see README). |
| `transcript.sentences` | Split on terminal punctuation; falls back to gaps > 0.8 s when the ASR emits none. |
| `pace.wpm_speaking` | Words ÷ (first-word-start → last-word-end, minus pauses > 0.3 s). |
| `pace.wpm_wall_clock` | Words ÷ file duration. |
| `pace.rolling_wpm` | 15 s windows, 5 s hop; `t` is the window start. `null` under 20 s. |
| `pace.pace_variance` | Standard deviation of `rolling_wpm`, in WPM. |
| `pauses.counts` | Gaps between consecutive words: micro 0.15–0.3 s, natural 0.3–0.8, long 0.8–2.0, dead_air > 2.0. Gaps < 0.15 s are articulation and ignored. |
| `fillers.disfluency` | um, uh, er, ah, hmm, mm. |
| `fillers.discourse_marker` | like, you know, i mean, basically, actually, literally, so, right, okay. Every instance is counted, including legitimate uses. |
| `restarts` | `repeat`: an n-gram (≤ 3 words) said twice in a row. `restart`: X·Y·X with ≥ 0.15 s pause before the second X; X is never an article/conjunction. |
| `pitch.f0_semitone_stdev` | Std-dev of voiced-frame f0 in semitones (pyin, C2–C6). ~<2 flat, 2–4 conversational, >4 animated — heuristics. |
| `pitch.voiced_fraction` | Share of frames pyin marked voiced. < 0.25 triggers an unreliability warning. |
| `energy.series_1hz` | Mean power per second, dBFS. |
| `energy.energy_stdev_db` | Std-dev of 100 ms frame levels over *speech frames only* (inside a word span and above −80 dBFS). |
| `energy.quietest_window` / `loudest_window` | 5 s windows, 1 s hop, ranked only among windows that are ≥ 50 % speech. |
| `energy.trailing_off_sentence_fraction` | Fraction of sentences ≥ 2 s whose final 20 % has an energy slope steeper than −8 dB/s. |

All timestamps are seconds from the start of the file, 3 dp. Metrics are 2 dp.

## Versioning

`schema_version` changes when keys are added or their meaning changes.
`PIPELINE_VERSION` (in `scripts/schema.py`) changes whenever any number would
change; it is part of the cache key.

| schema | change |
|---|---|
| 1.0 | initial |
| 1.1 | added `signals.restarts` |
