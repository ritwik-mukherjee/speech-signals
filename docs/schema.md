# Output schema — `schema_version` 1.2

`extract.py` writes exactly this shape. Keys are never omitted: a metric that
could not be computed is `null`, with an entry in `warnings` explaining why.

```json
{
  "schema_version": "1.2",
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
    "filler_detection_confidence": "partial",
    "priming": "disfluent-v1"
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
      ],
      "rolling_wpm_3s": [{"t": 0.0, "wpm": 140.0}, {"t": 1.0, "wpm": 160.0}],
      "peak_wpm_3s": {"t": 27.0, "wpm": 340.0},
      "fastest_run": {"start": 26.2, "end": 30.9, "words": 26, "wpm": 331.91}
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
        "occurrences": [],
        "candidates": [
          {"t": 12.4, "end": 12.8, "duration": 0.4, "mean_db": -21.0, "voiced_fraction": 1.0,
           "confidence": "medium", "between": ["time", "without"]}
        ],
        "unsupported_by_audio": []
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
        ],
        "candidates": null,
        "unsupported_by_audio": null,
        "not_counted": {"so": 2}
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
      ],
      "candidates": [
        {"type": "determiner_repeat", "text": "the benchmark the test", "t": 75.01,
         "confidence": "low", "reason": "'the benchmark' restarted as 'the …'; not part of a list"}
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
      "trailing_off_sentence_fraction": 0.35,
      "closing_sentence": {
        "start": 89.43, "end": 93.9,
        "first_third_db": -16.87, "last_third_db": -24.21,
        "drop_db": 7.33, "trailing_off": true
      }
    }
  }
}
```

## Field notes

| Field | Meaning |
|---|---|
| `source.duration_sec` | Length of the 16 kHz canonical wav. |
| `asr.filler_detection_confidence` | `partial` (faster-whisper — fillers are a floor), `verbatim` (reserved for the planned verbatim path), `unsupported_language` (non-English; filler counts are null). |
| `asr.priming` | *(1.2)* Which Whisper `initial_prompt` was used: `disfluent-v1` (default), `custom` (`--initial-prompt`), `none` (`--no-prime`, v1 behaviour). `null` in v1.0/1.1 files. |
| `warnings` | Read first. A `Multiple speakers…` warning, if present, is always first and invalidates every metric. |
| `transcript.words[].start/end` | Whisper word spans trimmed to the audible region (see README). |
| `transcript.sentences` | Split on terminal punctuation; falls back to gaps > 0.8 s when the ASR emits none. |
| `pace.wpm_speaking` | Words ÷ (first-word-start → last-word-end, minus pauses > 0.3 s). |
| `pace.wpm_wall_clock` | Words ÷ file duration. |
| `pace.rolling_wpm` | 15 s windows, 5 s hop; `t` is the window start. `null` under 20 s. |
| `pace.pace_variance` | Standard deviation of `rolling_wpm`, in WPM. |
| `pace.rolling_wpm_3s` | *(1.2)* Same measure as `rolling_wpm` over 3 s windows, 1 s hop (`t` = window start). `null` under 20 s. A 15 s window smears a short burst; this does not. |
| `pace.peak_wpm_3s` | *(1.2)* `{t, wpm}` of the fastest 3 s window. Quantised to 20 wpm per word, so quote as "about". `null` under 20 s. |
| `pace.fastest_run` | *(1.2)* `{start, end, words, wpm}`: the fastest window of ≥ 20 consecutive words spanning ≥ 3 s, extended word by word while the rate stays ≥ 90 % of its peak. Pauses inside count as time. `null` if no such window exists. Not suppressed on short clips. |
| `pauses.counts` | Gaps between consecutive words: micro 0.15–0.3 s, natural 0.3–0.8, long 0.8–2.0, dead_air > 2.0. Gaps < 0.15 s are articulation and ignored. |
| `fillers.disfluency` | um, uh, er, ah, hmm, mm (spellings such as "Umm", "uhh", "hmmm" fold onto these). An ASR-reported filler is counted only if the audio shows activity at its timestamp ± 0.3 s (else it goes to `unsupported_by_audio`). |
| `fillers.disfluency.candidates` | *(1.2)* **Not counted.** Acoustic events inside inter-word gaps (≥ 0.25 s) that look like a dropped filler: 0.20–0.80 s, ≥ 12 dB above the noise floor, steady level (std ≤ 4 dB), within 12 dB of the speaker's level, ≥ 70 % voiced, separated from both neighbouring words by a ≥ 40 ms dip, and not within 0.5 s of an ASR filler. `confidence` is `medium` for std ≤ 3 dB, ≥ 90 % voiced, ≥ 0.25 s, else `low`. `null` when called without audio. |
| `fillers.disfluency.unsupported_by_audio` | *(1.2)* ASR fillers with no audible activity at their timestamps (possible prompt-induced hallucination). Excluded from `total`. A warning is also emitted. |
| `fillers.discourse_marker` | like, you know, i mean, basically, actually, literally, so, right, okay. `basically`, `actually`, `literally`, `you know`, `i mean` count wherever they occur. *(1.2)* `so`, `like`, `right`, `okay` count only in discourse position — opening a unit (first word, after `.!?`, after a pause ≥ 0.3 s, or right after a disfluency filler) or, for `like`/`right`/`okay`, after a comma. `so` after a comma is a conjunction and never counts. |
| `fillers.discourse_marker.not_counted` | *(1.2)* Ambiguous tokens judged to be ordinary words and therefore excluded: `{"so": 2}`. |
| `restarts` | `repeat`: an n-gram (≤ 3 words) said twice in a row (*1.2:* not across terminal punctuation: "say so. So," is not a repeat). `restart`: X·Y·X with ≥ 0.15 s pause before the second X; X is never an article/conjunction. |
| `restarts.candidates` | *(1.2)* **Not counted** in `total`. `{type, text, t, confidence, reason}`. Types: `determiner_repeat` (DET·W·DET·W2 not part of a list: the determiner recurs < 3 times within ±6 tokens, no and/or beside it, no terminal punctuation after W), `word_swap` (two different pronouns/demonstratives back to back, `this`→`that` only for `that`; needs a filler before, medium, or a ≥ 0.15 s pause, low), `fragment` (an ASR token ending in `-`). The interpreting model confirms or drops each. |
| `pitch.f0_semitone_stdev` | Std-dev of voiced-frame f0 in semitones (pyin, C2–C6). ~<2 flat, 2–4 conversational, >4 animated — heuristics. |
| `pitch.voiced_fraction` | Share of frames pyin marked voiced. < 0.25 triggers an unreliability warning. |
| `energy.series_1hz` | Mean power per second, dBFS. |
| `energy.energy_stdev_db` | Std-dev of 100 ms frame levels over *speech frames only* (inside a word span and above −80 dBFS). |
| `energy.quietest_window` / `loudest_window` | 5 s windows, 1 s hop, ranked only among windows that are ≥ 50 % speech. |
| `energy.trailing_off_sentence_fraction` | Fraction of sentences ≥ 2 s that trail off. *(1.2)* A sentence counts if its final-20 % energy slope is steeper than −8 dB/s **or** its last third is ≥ 6 dB quieter than its first third (power mean over speech frames). The last sentence's end is extended over audio still ≥ 10 dB above the noise floor (max 1 s). Not comparable with 1.0/1.1 runs. |
| `energy.closing_sentence` | *(1.2)* The last sentence's `{start, end, first_third_db, last_third_db, drop_db, trailing_off}`; `trailing_off` is `drop_db ≥ 6`. `null` with a warning if a third holds < 0.3 s of speech. |

All timestamps are seconds from the start of the file, 3 dp. Metrics are 2 dp.

## Versioning

`schema_version` changes when keys are added or their meaning changes.
`PIPELINE_VERSION` (in `scripts/schema.py`) changes whenever any number would
change; it is part of the cache key.

| schema | change |
|---|---|
| 1.0 | initial |
| 1.1 | added `signals.restarts` |
| 1.2 | **additive only; every 1.0/1.1 key is unchanged in name, position and type.** Added `asr.priming`; `pace.rolling_wpm_3s`, `pace.peak_wpm_3s`, `pace.fastest_run`; `fillers.disfluency.candidates` / `.unsupported_by_audio`; `fillers.discourse_marker.not_counted`; `restarts.candidates`; `energy.closing_sentence`. **Meaning changes** (same keys, different numbers): `discourse_marker` counts only discourse-position uses of `so`/`like`/`right`/`okay`; `disfluency` is now measured on a primed transcript and excludes audio-unsupported fillers; `trailing_off_sentence_fraction` includes the fade test; `restarts.occurrences` no longer counts a repeat across a sentence boundary. `PIPELINE_VERSION` 2.0.0, so v1 caches are not reused. Readers of a 1.0/1.1 file must treat the new keys as absent. |
