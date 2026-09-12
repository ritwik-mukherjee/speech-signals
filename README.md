# speech-signals

**Give Claude an ear.** A [Claude Code](https://claude.com/claude-code) skill
that measures how you *sounded* — verbatim transcript, fillers, restarts,
pace, pauses, pitch range, energy, trailing-off — so Claude can coach your
delivery from evidence instead of making it up.

Claude has no audio modality. Ask it "how did I sound?" with a recording today
and it will confidently invent an answer. This skill closes that gap: every
number comes from a computation on the waveform, every claim in the feedback
cites a timestamp, and nothing leaves your machine.

```
> here's my BGCC practice answer, how was the delivery?   [recording.m4a]

Since last time (BGCC round 1): restarts 3.1 → 1.4/min, trailing-off 0.35 → 0.12.

Fix 1 — the calendar logic gets rushed
  Where: 0:52–1:19 — "Tuesday morning looks booked it is not *not* for us…"
  What happened: rolling WPM climbs 164 → 188 here, and all three
  restarts in the talk fall inside this stretch.
  Do instead: rehearse this passage alone, full stop after every clause.
…
```

## What it measures

| Signal | What you get |
|---|---|
| Transcript | Verbatim-leaning words with timestamps, sentences |
| Fillers | `um/uh/er…` (disfluency) vs `like/basically/so…` (discourse markers) — counted separately, with timestamps |
| Restarts | Repeated n-grams ("not not") and abandoned starts ("that the… that") |
| Pace | WPM over *speaking time* (pauses removed) vs wall clock; 15 s rolling series |
| Pauses | micro / natural / long / dead-air counts, every dead-air event located |
| Pitch | median f0 and range in **semitones** (comparable across voices) |
| Energy | dynamic range, loudest/quietest passage, **trailing-off** at sentence ends |
| History | every run recorded; `history.py compare` gives deltas vs your last five |
| Report | `report.py` — a paste-anywhere markdown digest for people without Claude Code |

Anything that can't be measured is `null` with a warning saying why. Multiple
speakers, silence, music and non-English audio are detected and flagged rather
than producing garbage.

## Install

Requires Python ≥ 3.10 and `ffmpeg` on PATH.

```bash
git clone https://github.com/ritwik-mukherjee/AUDIO-CONNECTOR-FOR-CLAUDE ~/.claude/skills/speech-signals
pip install -r ~/.claude/skills/speech-signals/requirements.txt
```

ffmpeg: `brew install ffmpeg` · `sudo apt install ffmpeg` · `winget install Gyan.FFmpeg`

That's it. In Claude Code, share a recording and ask how you sounded. The
first run downloads Whisper large-v3 (~3 GB) once.

### Speed

Everything runs locally. On CPU, large-v3 takes roughly **2.5–3× the length
of the recording**; on a CUDA GPU it's a few seconds. For long recordings
Claude will offer `--model medium` or `--model small`.

## Without Claude Code (works with free Claude, ChatGPT, anything)

The measuring half needs no Claude account at all. Run the extractor, turn the
result into a compact report, and paste that into whatever chat model you use:

```bash
python scripts/extract.py talk.mp4 --out talk.signals.json
python scripts/report.py talk.signals.json --out talk.report.md
```

`talk.report.md` is ~1,300 words: the coaching rules, the warnings, the
headline numbers, every filler/restart/dead-air with its timestamp and the
words around it, the timestamped transcript, and the interpretation bands.
Paste it in and the model coaches from measurements instead of guessing. You
lose the Claude Code integration (it can't scrub the full word list), but the
evidence is the same.

## Use it as a plain CLI

```bash
python scripts/extract.py talk.mp4 --out talk.signals.json
python scripts/history.py list
python scripts/history.py compare talk.signals.json
```

`extract.py` is a pure CLI: same file in → byte-identical JSON out. The schema
is documented in [docs/schema.md](docs/schema.md); the interpretation
heuristics Claude uses are in [reference/rubric.md](reference/rubric.md).

## Design decisions

- **Measured, never inferred.** No emotion labels, no 1–10 score, no
  comparison against "average speakers". Scores get optimised; behaviour
  doesn't.
- **Pace over speaking time.** Wall-clock WPM conflates "talks slowly" with
  "pauses a lot" — opposite coaching notes.
- **Semitones, not Hz.** Pitch variance in Hz isn't comparable between a bass
  and a soprano.
- **Fillers split in two.** "um" is hesitation; "basically" is a tic. Different
  fixes.
- **Single speaker.** No diarization. Two voices are detected and the run is
  flagged as invalid rather than blended.
- **Whisper's word timestamps are contiguous** — every pause gets folded into
  the next word. We trim word spans to the audible region using the file's
  own noise floor, otherwise pause metrics read zero on real speech.

## Roadmap

- **Verbatim transcription.** The default transcriber drops some fillers, so
  counts are reported as a floor. [CrisperWhisper](https://huggingface.co/nyrahealth/CrisperWhisper)
  is trained for verbatim output (tags `[UM]`/`[UH]`, much tighter timestamps
  around pauses) but is **CC-BY-NC-4.0** and needs a forked transformers
  build, so it will ship as an explicit opt-in with a licence warning, never
  as the default. `asr.filler_detection_confidence` already reserves the
  `"verbatim"` value for it.
- **Sentence-start attack** — the mirror of trailing-off.
- **Question → first-word latency** for interview practice.
- **Emphasis detection** — where pitch and energy peak together in a
  sentence, so Claude can check the stressed word was the important one.

Not planned, on purpose: diarization, video frames, emotion labels, scores
out of ten.

## Tests

```bash
pytest tests/
```

Fixtures are synthesised with known ground truth (a 3-second gap at a known
offset, a 220 Hz tone, a planted word rate) so the numbers are checked against
what was planted, not hand-labelled.

## Licence

MIT. Whisper weights are MIT (Systran/faster-whisper).
