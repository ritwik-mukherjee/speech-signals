[speech-signals-README.md](https://github.com/user-attachments/files/32161267/speech-signals-README.md)
# speech-signals

**Give Claude an ear.** A [Claude Code](https://claude.com/claude-code) skill that measures how you *sounded* — transcript, fillers, restarts, pace, pauses, pitch, energy, and trailing-off — so Claude can coach your delivery from evidence instead of making it up.

Claude has no audio modality. Ask it "how did I sound?" with a recording and it can confidently invent an answer.

**speech-signals closes that gap.**

Every number comes from a computation on the waveform. Every coaching claim cites a timestamp. And nothing leaves your machine.

```text
> here's my practice recording, how was the delivery?   [recording.m4a]

Since last time: restarts 3.1 → 1.4/min, trailing-off 0.35 → 0.12.

Fix 1 — this section gets rushed
  Where: 0:52–1:19 — "Tuesday morning looks booked it is not *not* for us…"
  What happened: rolling WPM climbs 164 → 188 here, and all three
  restarts in the talk fall inside this stretch.
  Do instead: rehearse this passage alone, full stop after every clause.

Fix 2 — the ending loses energy
  Where: 1:41–1:56
  What happened: energy falls continuously through the final sentence,
  with trailing-off reaching 0.12.
  Do instead: pause before the final sentence and keep your volume
  steady through the last word.

...
```

## What it measures

| Signal | What you get |
|---|---|
| **Transcript** | Verbatim-leaning words with timestamps and sentences |
| **Fillers** | `um/uh/er…` (disfluency) vs `like/basically/so…` (discourse markers), counted separately with timestamps. v2: Whisper is primed to keep ums/uhs, `so/like/right/okay` count only in discourse position, and a gap detector lists *candidate* dropped fillers (never counted) |
| **Restarts** | Repeated n-grams (`not not`) and abandoned starts (`that the… that`). v2 adds uncounted *candidates* (`the benchmark, the test`, `uh this that`) for the model to confirm |
| **Pace** | WPM over *speaking time* vs wall clock; 15-second rolling series. v2 adds a 3-second series and the fastest-3 s peak, so a short burst is not averaged away |
| **Pauses** | Micro / natural / long / dead-air counts, with every dead-air event located |
| **Pitch** | Median f0 and range in **semitones**, comparable across voices |
| **Energy** | Dynamic range, loudest/quietest passage, and **trailing-off** at sentence ends. v2 adds an explicit closing-sentence fade (last third vs first third) |
| **History** | Every run recorded; `history.py compare` gives deltas against your last five |
| **Report** | `report.py` — a paste-anywhere markdown digest for people without Claude Code |

Anything that can't be measured is returned as `null` with a warning explaining why.

Multiple speakers, silence, music, and non-English audio are detected and flagged rather than producing misleading results.

## Install

Requires **Python ≥ 3.10** and `ffmpeg` on PATH.

```bash
git clone https://github.com/ritwik-mukherjee/speech-signals ~/.claude/skills/speech-signals
pip install -r ~/.claude/skills/speech-signals/requirements.txt
```

Install `ffmpeg`:

```bash
brew install ffmpeg
sudo apt install ffmpeg
winget install Gyan.FFmpeg
```

That's it.

In Claude Code, share a recording and ask how you sounded.

The first run downloads Whisper large-v3 (~3 GB) once.

### Speed

Everything runs locally.

- **CPU:** roughly 2.5–3× the length of the recording
- **CUDA GPU:** a few seconds for typical recordings
- **Long recordings:** Claude can use `--model medium` or `--model small`

## Without Claude Code

The measurement engine doesn't require Claude.

Run the extractor, generate a compact report, and paste it into **Claude, ChatGPT, or any other chat model**:

```bash
python scripts/extract.py talk.mp4 --out talk.signals.json
python scripts/report.py talk.signals.json --out talk.report.md
```

`talk.report.md` contains:

- coaching rules
- warnings
- headline numbers
- every filler, restart, and dead-air event with timestamps
- surrounding words for each event
- timestamped transcript
- interpretation bands

Paste the report into your model and it can coach from measurements instead of guessing.

You lose the Claude Code integration — it can't directly scrub the full word list — but **the underlying evidence is identical**.

## Use it as a plain CLI

You can also use `speech-signals` entirely from the command line:

```bash
python scripts/extract.py talk.mp4 --out talk.signals.json
python scripts/history.py list
python scripts/history.py compare talk.signals.json
```

`extract.py` is a pure CLI:

**same file in → byte-identical JSON out.**

The schema is documented in [`docs/schema.md`](docs/schema.md), and the interpretation heuristics used by Claude are documented in [`reference/rubric.md`](reference/rubric.md).

## Design decisions

### Measured, never inferred

No emotion labels. No 1–10 score. No comparison against "average speakers".

Scores get optimised. Behaviour doesn't.

### Pace over speaking time

Wall-clock WPM conflates "talks slowly" with "pauses a lot" — which can lead to completely different coaching.

So pace is measured over actual speaking time, with wall-clock pace reported separately.

### Semitones, not Hz

Raw pitch variance in Hz isn't directly comparable between a lower and higher voice.

Pitch range is therefore represented in semitones.

### Fillers are split in two

`um`, `uh`, and `er` are treated as disfluencies.

`like`, `basically`, and `so` are treated as discourse markers.

They represent different behaviours and therefore need different coaching.

### Counted vs candidate (v2)

A detector that can be wrong lists its findings as `candidates` with a confidence and a reason. The interpreting model confirms them; they are never silently added to a count.

### Priming Whisper (v2)

A short disfluent `initial_prompt` (no topic words) makes Whisper keep more ums and uhs, and every ASR-reported filler is checked against the audio. `--no-prime` restores v1 behaviour for A/B comparison. Priming can also change the transcript elsewhere, so treat it as an aid, not a guarantee.

### What v2 is validated on

Measured on one real 94-second clip with ground truth, plus synthetic clips: fillers 3/6 to 5/6 (no false alarms), discourse markers 5 to 3, closing fade detected (8.9 dB), a ~330 WPM burst that the 15 s average hid at 204. One filler is still missed and restarts are flagged as candidates rather than counted. That is one clip, not a benchmark: do not read it as general accuracy.

### Single speaker by design

There is no diarization.

If two voices are detected, the run is flagged as invalid rather than blending them into one set of measurements.

### Audio evidence comes first

Whisper's word timestamps are contiguous — pauses can get folded into the next word.

`speech-signals` trims word spans to the audible region using the recording's own noise floor. Without this correction, pause metrics can incorrectly read as zero on real speech.

## Roadmap

### Verbatim transcription

The default transcriber can drop some disfluencies, so filler counts are reported as a **floor**, not an exact count.

[CrisperWhisper](https://huggingface.co/nyrahealth/CrisperWhisper) is trained for verbatim output, including `[UM]` / `[UH]` tags and tighter timestamps around pauses.

However, it is **CC-BY-NC-4.0** and requires a forked transformers build.

It will therefore ship as an explicit opt-in with a licence warning, never as the default.

`asr.filler_detection_confidence` already reserves the `"verbatim"` value for it.

### More signals

- **Sentence-start attack** — the mirror of trailing-off
- **Question → first-word latency** — useful for interview practice
- **Emphasis detection** — identify where pitch and energy peak together so Claude can check whether the stressed word was actually important

### Not planned

These are intentionally out of scope:

- Diarization
- Video-frame analysis
- Emotion labels
- Scores out of ten

The goal is not to make AI *pretend* it can hear.

The goal is to give AI **measurable evidence about what actually happened in the audio.**

## Tests

```bash
pytest tests/
```

Fixtures are synthesised with known ground truth:

- a 3-second gap at a known offset
- a 220 Hz tone
- a planted word rate

The numbers are checked against what was actually planted, rather than relying on hand-labelled examples.

## Development Note

Claude Code was used as an AI-assisted development tool during implementation and iteration.

The speech analysis pipeline itself runs locally and produces deterministic, evidence-backed measurements before any AI interpretation happens.

## Licence

MIT.

Whisper weights are MIT ([Systran/faster-whisper](https://github.com/SYSTRAN/faster-whisper)).
