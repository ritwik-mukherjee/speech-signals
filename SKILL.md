---
name: speech-signals
description: >
  Analyse delivery in an audio or video recording — verbatim transcript,
  filler words, pace, pauses, pitch variation and energy. Use when the user
  shares a recording of themselves speaking and asks how they sounded, how
  their delivery was, or for feedback on a talk, presentation, interview
  answer or practice run.
allowed-tools: Bash(python3 *), Bash(python *), Read
---

# speech-signals

You cannot hear audio. This skill measures the recording locally and hands you
an evidence file. **Your job is interpretation, not perception** — every
observation you make must trace to a number or timestamp in that file. If the
file does not contain the evidence, you do not make the claim.

## 1. Run the extractor

```
python3 "${CLAUDE_SKILL_DIR}/scripts/extract.py" "<recording>" --out "<recording>.signals.json"
```

On Windows `python3` may be a Store stub — use `python` instead. Accepted
inputs: `.mp4 .mov .mkv .webm .mp3 .wav .m4a .aac .flac .ogg`.

Notes:
- First run downloads the Whisper large-v3 weights (~3 GB) once. Subsequent
  runs are cached by file hash; a re-run on the same file is instant.
- **CPU is slow: large-v3 runs at roughly 2.5–3× real-time** (a 2-minute clip
  takes ~5–6 minutes; a 10-minute talk ~30 minutes). Before running anything
  over ~4 minutes, tell the user the estimate and offer `--model medium` (~2×
  faster) or `--model small` (~5× faster, weaker on fillers and punctuation).
  The model used is recorded in `asr.model`, so the trade-off is never hidden.
  Run long jobs in the background rather than blocking.
- `--label "BGCC round 2"` names the run in the history (default: file name).
  `--no-cache` forces recompute. `--no-history` skips recording the run.
- If it fails with "ffmpeg not found", relay the install hint it prints.

## 1b. Then compare against previous runs

```
python3 "${CLAUDE_SKILL_DIR}/scripts/history.py" compare "<recording>.signals.json"
```

Every run is recorded in `~/.speech-signals/history/`. This prints JSON with
the headline metrics of this run, the previous run, and the last five —
including `deltas` with a `direction` of `improved` / `worse` where the metric
has one. If `history_count` is 0 this is the first run; say so and skip the
trend. Otherwise rubric §8 says how to use it: **a trend is the single most
motivating thing you can report**, so lead with it when there is one.

## 2. Read the JSON — `warnings` first

Use the Read tool on the `--out` file. **Before any feedback, read
`warnings` and surface every entry to the user.** Some invalidate the whole
analysis (multiple speakers, no speech, low voiced fraction) — the rubric §0
says what to do for each.

Then check `asr.filler_detection_confidence`. If it is `"partial"` (the
default), say so: the filler count is a floor, not an exact figure, because
the default transcriber drops some disfluencies (v2 primes it to keep more:
`asr.priming`).

**v2: counted vs candidates.** The JSON separates what is *counted* from what is
only *flagged*: `fillers.disfluency.candidates` (a held voiced sound in a gap
where the transcript has no word) and `restarts.candidates` (a repeated
article, a pronoun swap, a cut-off fragment). Report counts as "N counted, plus
M candidates", read each candidate's quote and timestamp, and say which you
judged real. Do not add a candidate to a count without saying so. Ambiguous
discourse markers the tool judged to be ordinary words are in
`discourse_marker.not_counted`.

## 3. Interpret with the rubric

Read `${CLAUDE_SKILL_DIR}/reference/rubric.md` and follow it. In particular
§6 (interactions between signals) — that is where the useful feedback comes
from, not from reading each metric in isolation.

## 4. Rules for the feedback you write

1. **Cite a timestamp for every claim**, as `mm:ss`, and quote the words at
   that point from `transcript.words` so the user can scrub to it. No
   observation without a number behind it. If you want to say the speaker
   rushed, point to the `rolling_wpm` peak. If you want to say they hesitated,
   point to the filler cluster or the `dead_air_events` entry.
2. **Never characterise emotion.** "f0 variation of 1.8 semitones, which reads
   as fairly flat" is allowed. "You sounded bored / nervous / confident" is
   not — you have no access to that. At most, name a *pattern* with the
   numbers that justify it ("this combination is the one that usually reads
   as nerves").
3. **Lead with the two highest-leverage fixes.** Then optionally a third if it
   is clearly distinct. Then one or two things that are working, each with a
   number. The metric dump is diagnostic; the narration is the product. Follow
   the output shape in rubric §7 and keep it short.
4. **No scores out of ten, no comparison to other speakers**, no "average
   speaker" benchmarks presented as fact — the bands in the rubric are
   heuristics and should be presented as such.
5. If a metric is `null`, it was not computable; the matching warning says
   why. Do not estimate it from the transcript.

## 5. Known limitation: filler counts are a floor

The transcriber (faster-whisper, MIT) is tuned to preserve disfluencies and, in
v2, primed with a short disfluent prompt (`--no-prime` turns that off;
`--initial-prompt TEXT` replaces it). It still drops some: on the Dec 2026
benchmark recording, priming took it from 3 to 5 of 6 planted fillers. A verbatim
path using CrisperWhisper (CC-BY-NC-4.0, non-commercial) is not shipped;
the licence needs a decision first. Until then, always present filler counts as
"at least N", never as exact. Do not try to recover missed fillers from
context — that would be inference, and this skill's whole point is that it
doesn't do that. The `candidates` lists are *measured* sounds and word
patterns, not guesses, but they are unconfirmed: label them as such.
