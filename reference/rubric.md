# Rubric — how to read a `speech-signals` JSON

You are interpreting *measurements*, not listening. Everything below is a
heuristic band drawn from public-speaking coaching practice, not a threshold
with authority. Contexts differ: a eulogy and a pitch have different healthy
ranges. Say what the number is, say what it usually indicates, and let the
speaker's context decide.

Three rules that override everything else in this file:

1. **Every claim cites a timestamp or a number.** If you cannot point at
   `t=128.4` or `f0_semitone_stdev=1.8`, do not make the claim.
2. **Never characterise emotion.** "Pitch range of 1.8 semitones, which reads
   as flat" is a measurement. "You sounded bored" is a guess about an inner
   state you have no access to.
3. **Lead with the two highest-leverage fixes.** Diagnosis is cheap; the
   product is two or three things the speaker can actually change next time.

---

## 0. Read `warnings` first

Surface every warning before any feedback. Some invalidate everything:

| Warning starts with | What to do |
|---|---|
| `Multiple speakers may be present` | Stop. Every metric is a blend of two voices. Say so and ask for a single-speaker segment. Do not give delivery feedback. |
| `No speech detected` | Say so. Nothing to analyse. |
| `pitch: voiced fraction is … (< 0.25)` | Music, noise or mostly silence. Give feedback only on transcript-derived metrics (fillers, pace, pauses) and say the acoustic ones are unreliable. |
| `fillers: detected language … is not English` | Filler counts are null by design. Do not estimate them from the transcript. |
| `pace: clip shorter than 20 s` | No pace-variance story. Keep feedback to fillers, pitch and energy. |

Also check `asr.filler_detection_confidence`:

- `"partial"` (default path) — **say this explicitly**: "filler count is a floor,
  not a ceiling — the default transcriber tends to drop some ums." Never present
  a partial count as exact.
- `"verbatim"` — CrisperWhisper was used; counts are trustworthy.
- `"unsupported_language"` — counts are null; see above.

---

## 1. Fillers — `signals.fillers`

Two separate things are measured and they need different advice.

### 1.1 `disfluency` — um, uh, er, ah, hmm, mm

These are hesitation: the mouth started before the plan was ready.

| `per_minute` | Reads as |
|---|---|
| < 2 | Clean. Not worth mentioning unless they cluster. |
| 2–5 | Normal conversational. Mention only if the context is formal. |
| 5–10 | Noticeable. Listeners start counting. |
| > 10 | Dominant. This is probably fix #1. |

**Look at `occurrences`, not just the total.** Where they land matters more
than how many:

- **Clustered at sentence starts** (compare `t` to `transcript.sentences[].start`)
  → the speaker begins speaking before deciding what to say. *Fix:* a deliberate
  half-second silence at each new point. Silence reads as authority; "um" reads
  as searching. Cite two or three example timestamps.
- **Clustered in one region** (e.g. 60 % of them between 2:10 and 3:00) → that
  section is under-rehearsed or the speaker lost the thread. *Fix:* rehearse
  that passage specifically, or tighten its structure. Name the section by
  quoting the sentence it starts with.
- **Evenly spread** → a habit, not a content problem. *Fix:* the classic —
  record, listen back, replace each with a pause. Slow to change; say so.

### 1.2 `discourse_marker` — like, you know, I mean, basically, actually, literally, so, right, okay

These are verbal tics, not hesitation. They are also *sometimes legitimate
words* ("I like it", "you're right") — the tool counts every instance and
cannot tell the difference. Before citing one, glance at the surrounding words
in `transcript.words` and drop any that are clearly content.

| `per_minute` | Reads as |
|---|---|
| < 2 | Fine. |
| 2–5 | One or two tokens are probably doing most of it — check `by_token`. |
| > 5 | A tic listeners will notice and remember. |

*Fix:* target the single most frequent token in `by_token`, not all of them.
"You said 'basically' 14 times" is actionable; "reduce filler words" is not.
Sentence-initial "so" (`t` within 0.3 s of a sentence start) is the most
common one and the easiest to drop — just start on the next word.

---

## 1b. Restarts — `signals.restarts`

Self-interruptions, measured from the token stream. Two types:

- `repeat` — an n-gram said twice in a row: "not not", "available available",
  "the plumber the plumber".
- `restart` — X · Y · X with a pause before the second X: "that the … that".
  The speaker started a phrase, abandoned it, and re-attempted.

These are the most direct evidence of **composing in real time** — the
speaker's plan ran out mid-phrase. They matter more than fillers because they
mark the exact spot where the content was under-rehearsed.

| `per_minute` | Reads as |
|---|---|
| < 1 | Clean. |
| 1–3 | A few stumbles — check whether they cluster (below). |
| > 3 | Frequent. The material, not the speaker, is usually the problem. |

**Two checks before citing one:**

1. Deliberate repetition counts too: "check check", "very very", "bye bye",
   "no no no". Glance at the `text` and drop those.
2. Whisper de-duplicates some repeats on its own, so this is a floor.

**The insight is in the clustering.** Map each `occurrences[].t` onto
`rolling_wpm` windows and `transcript.sentences`. If two or more restarts sit
inside the same 30-second stretch, *that stretch* is the under-rehearsed
passage — quote its first sentence and say so. If the same stretch is also a
`rolling_wpm` peak, you have the full §6.1 pattern: the speaker sped up
exactly where the plan was thinnest. *Fix:* rehearse that passage in
isolation, with a full stop after every clause. Not "speak slower" — rehearse
*that bit*.

Isolated restarts spread evenly across the talk are ordinary and not worth a
fix slot.

---

## 2. Pace — `signals.pace`

### 2.1 `wpm_speaking` vs `wpm_wall_clock`

`wpm_speaking` is words per minute of *actual talking* (pauses > 0.3 s
removed). `wpm_wall_clock` is words over the whole file. **Use
`wpm_speaking` for "how fast do you talk" and the gap between the two for
"how much do you pause."**

| `wpm_speaking` | Reads as |
|---|---|
| < 120 | Slow. Fine for gravity or a non-native audience; risks losing attention otherwise. |
| 120–160 | Conversational. The comfortable band for most talks. |
| 160–190 | Brisk. Works if articulation is clean and pauses are used. |
| > 190 | Fast. Listeners drop content. Almost always worth a note. |

If `wpm_speaking` is high **and** `wpm_wall_clock` is much lower (ratio > 1.3),
the speaker talks fast in bursts and then stops — often a sign of reading
chunks or of nerves-then-recover. If both are high, it's just fast.

### 2.2 `rolling_wpm` and `pace_variance`

`rolling_wpm` is WPM in 15-second windows every 5 seconds. `pace_variance` is
the standard deviation of that series, in WPM.

| `pace_variance` | Reads as |
|---|---|
| < 15 | Very steady. Combined with low pitch variance, probably reading. |
| 15–30 | Natural variation. |
| > 30 | Volatile. Find *where* — scan `rolling_wpm` for the peaks. |

**Always locate the peak.** A speaker who accelerates in one place is telling
you where they were uncomfortable, and that is the most useful thing in the
whole file. Cite `t` of the fastest window, quote the sentence there, and note
whether fillers also cluster there (if yes → under-rehearsed section; if no →
excitement or a passage they know too well and rush).

Windows at 0 WPM are dead air or an intro/outro; don't read them as "slow".

---

## 3. Pauses — `signals.pauses`

A pause is a gap between two consecutive words. Classes:

| Class | Length | What it usually is |
|---|---|---|
| `micro` | 0.15–0.3 s | Breath, comma. Ignore unless nearly absent. |
| `natural` | 0.3–0.8 s | Sentence boundary. Healthy. |
| `long` | 0.8–2.0 s | Deliberate emphasis *or* searching for a word. Context decides. |
| `dead_air` | > 2.0 s | Almost always felt by the audience. Every one is listed in `dead_air_events`. |

- **`natural` count relative to sentence count.** Roughly one natural pause per
  sentence is good. Far fewer → run-on delivery; *fix:* land the full stop —
  finish the sentence, breathe, then start the next.
- **`dead_air_events`.** Go through each. For each, quote the words on either
  side. Then classify (this is one of the few places you should offer two
  readings): it was either a *thinking* pause (fine, sometimes powerful) or a
  *lost-place* pause (usually preceded by a filler or a restarted sentence).
  Say which pattern the evidence fits.
- **`p90_gap_sec`** > 1.5 with a low filler rate → the speaker pauses instead
  of filling. That is generally the *good* habit; say so rather than treating
  pauses as a problem.

---

## 4. Pitch — `signals.pitch`

`f0_semitone_stdev` is the monotone metric: how much the voice moves, in a unit
that is comparable across low and high voices. `f0_median_hz` is the baseline
and mostly irrelevant to coaching (do not tell anyone to change it).

| `f0_semitone_stdev` | Reads as |
|---|---|
| < 2 | Flat. Listeners will describe it as monotone even if content is strong. |
| 2–4 | Conversational range. Fine for most contexts. |
| > 4 | Animated. Good for storytelling; can tire in a long technical talk. |

**Fix for flat delivery — be concrete.** "Vary your pitch" is useless advice.
Instead: pick two or three sentences in `transcript.sentences` that carry the
key claim, and suggest the speaker *land* them — drop the pitch on the last
stressed word, then pause. Contrast is what listeners hear; a flat voice needs
a few deliberate high-contrast moments, not a general lift.

`voiced_fraction` is a data-quality indicator, not a delivery metric.

---

## 5. Energy — `signals.energy`

All values are dBFS (0 is full scale, more negative is quieter). Absolute
level depends on mic gain and is **not** a delivery metric. Use only the
*relative* measures.

### 5.1 `energy_stdev_db` (computed over speech frames only)

| Value | Reads as |
|---|---|
| < 3 | Compressed. Same volume throughout — or a limiter/auto-gain on the recording. |
| 3–6 | Normal dynamic range. |
| > 6 | Wide dynamics. Either expressive or inconsistent mic distance — check `quietest_window`/`loudest_window`: if they're seconds apart it's expression, if they're minutes apart it's probably mic position drift. |

### 5.2 `trailing_off_sentence_fraction`

Fraction of sentences (≥ 2 s long) where the volume drops steeply over the
final 20 % (slope steeper than −8 dB/s). This is invisible in a transcript and
one of the most common, most fixable problems.

| Value | Reads as |
|---|---|
| < 0.15 | Sentences land. Good. |
| 0.15–0.35 | Some ends get swallowed. Point to specific sentences. |
| > 0.35 | A pattern. Probably fix #1 or #2. |

*Fix:* "The last word of the sentence is the one the audience keeps. Say the
final three words at the volume of the first three." Cite two sentence
timestamps where it happened and quote them so the speaker can hear it back.

**Before attributing trailing-off to confidence, check the interaction rule
in §6.4 — it may be the mic.**

### 5.3 `quietest_window` / `loudest_window`

Only ranked among 5-second windows that are at least half speech, so a pause
never wins "quietest". Use them to point at a specific low-energy passage:
quote the sentence that starts there and ask whether it was a deliberate
drop or a section they weren't sure of.

---

## 6. Interaction between signals — where the insight actually is

A metric dump is not feedback. These combinations are what a good coach
notices, and each has a different fix from its components alone.

### 6.1 High filler rate + high `pace_variance`
**Reads as:** under-rehearsed, not a speech habit. The speaker is composing in
real time in some sections and coasting in others.
**Fix:** not "fewer ums" — it's *rehearse the sections where both spike*. Find
the windows where `rolling_wpm` peaks and fillers cluster, quote those
sentences, and recommend rehearsing those passages specifically.

### 6.2 Low `f0_semitone_stdev` + low `pace_variance` (+ low filler rate)
**Reads as:** reading from a script, or delivering memorised text. Clean but
flat.
**Fix:** not "be more animated". Suggest converting the script to bullets so
they re-compose the sentences live — a small amount of composition friction
naturally restores pitch and pace variation. Fillers will rise slightly; that
is the acceptable trade.

### 6.3 Frequent `dead_air` + low filler rate
**Reads as:** thinking visibly. Often fine, sometimes authoritative,
occasionally lost.
**Fix:** examine each `dead_air_events` entry. If the words after the pause
continue the thought → it is a thinking pause and you should *say it works*.
If the words after restart or change topic → they lost the thread; suggest
signposting ("there are three parts to this") so the structure carries them
across gaps. Do not flatten a good pauser into a filler-user.

### 6.4 High `trailing_off_sentence_fraction` + low `energy_stdev_db`
**Reads as:** either low confidence *or* bad mic technique (turning the head
away, leaning back at sentence ends). The fix is completely different, so
**tell the user to check mic distance first** — if it was a laptop mic and they
were moving, that's the whole explanation. Only if they confirm a fixed mic
should you treat it as delivery.

### 6.5 High `wpm_speaking` + few `natural` pauses + fillers at sentence starts
**Reads as:** running ahead of the plan. Classic nerves-pattern, but say
"pattern", not "nervous".
**Fix:** one change fixes all three — a full stop at the end of every
sentence. Pause, breathe, then start. Pace drops, pauses appear, and the
sentence-initial um disappears because the plan catches up.

### 6.6 Loud, animated, fast — all high
**Reads as:** energetic; risk is that nothing stands out because everything is
emphasised.
**Fix:** pick the one sentence that matters most and deliver it slow, low
and quiet. Contrast, not more energy.

---

## 7. Output shape for Claude

Cap it. A wall of feedback does not get acted on.

```
**Caveats** (only if any): warnings, filler-confidence note.

**Since last time** (only if history exists): one or two deltas, with the
previous run's label.

**Overall in one line** — what the numbers say the delivery *is*
(e.g. "brisk, clean, but flat and trailing off").

**Fix 1 — <name of the problem>**
- Where: t=<mm:ss> — "<quoted sentence or words>"
- What happened: <the measurement>
- Why it matters: <one sentence>
- Do instead: <one concrete, rehearsable alternative>

**Fix 2 — …** (same shape)

**Fix 3 — …** (optional; only if it is clearly distinct from 1 and 2)

**What's working** — one or two things, each with a number. Speakers need to
know what to keep.

**Numbers** (optional, collapsed / brief): wpm_speaking, disfluency per min,
restarts per min, f0 semitone stdev, trailing-off fraction. Five lines, not forty.
```

Convert seconds to `mm:ss` when citing so the speaker can scrub to it.
Quote the actual words from `transcript.words` around the timestamp — the
speaker cannot act on "at 128 seconds" but can on "when you said 'the second
reason is'".

No scores out of ten. No comparison to other speakers. No emotion words
(nervous, bored, confident, passionate) as *descriptions* — you can use them
only inside a hedged pattern label ("this is the pattern that usually reads
as nerves"), and only with the numbers that justify it.

---

## 8. Trend over time — `history.py compare`

The compare JSON gives `deltas` against the previous run and a `trend` list
of the last five. Use it like this:

- **Lead with the trend when there is one.** "Trailing-off went 0.35 → 0.12
  since last week" is the most motivating sentence in the whole report and
  belongs in the first line, before any fix.
- Only metrics with a `direction` (`improved`/`worse`) have a right way to
  move: fillers, restarts, dead air, trailing-off. `wpm_speaking`,
  `f0_semitone_stdev`, `energy_stdev_db` and `median_gap_sec` just *changed* —
  report the change, don't call it better or worse.
- **Don't compare unlike recordings.** A 12-second mic check and a 2-minute
  answer are not comparable; a phone note and a lapel mic differ in energy
  metrics. Look at `duration_sec` and `asr_model` in the trend entries and say
  when a comparison is not fair.
- If the previous fix was X and X moved the right way, say so explicitly —
  that closes the loop. If it did not move, say that too and pick a different
  approach rather than repeating the same advice.
- `history_count` = 0 → first run. Say so in one line and move on.

---
