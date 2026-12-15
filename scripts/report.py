#!/usr/bin/env python3
"""Compact, paste-anywhere report from a speech-signals JSON.

For people without Claude Code: run ``extract.py``, then this, and paste the
output into any chat model (free Claude, ChatGPT, a local model…). It carries
the evidence *and* the interpretation rules, so the model coaches from
measurements instead of guessing.

    python report.py talk.signals.json              # markdown to stdout
    python report.py talk.signals.json --out talk.report.md
    python report.py talk.signals.json --no-history # skip the trend section

The full transcript is included as timestamped sentences so the model can
quote the words at any moment it cites.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

MAX_OCCURRENCES = 12      # per filler class / restarts, to keep the paste short
MAX_PEAKS = 3


def mmss(t: Optional[float]) -> str:
    if t is None:
        return "--:--"
    t = int(round(t))
    return f"{t // 60}:{t % 60:02d}"


def fmt(x: Any, unit: str = "") -> str:
    return "n/a" if x is None else f"{x}{unit}"


def words_around(words: list[dict], t: float, before: int = 2, after: int = 3) -> str:
    """The word at t plus a little context, as a quotable string."""
    if not words:
        return ""
    idx = min(range(len(words)), key=lambda i: abs(words[i]["start"] - t))
    lo, hi = max(0, idx - before), min(len(words), idx + after + 1)
    return " ".join(w["w"] for w in words[lo:hi])


def sentence_at(sentences: list[dict], t: float) -> Optional[dict]:
    for s in sentences:
        if s["start"] <= t <= s["end"]:
            return s
    later = [s for s in sentences if s["start"] >= t]
    return later[0] if later else None


# -----------------------------------------------------------------------------

PREAMBLE = """\
You are coaching a speaker on *delivery*, using measurements taken from a
recording of them. You cannot hear the audio; everything you know is below.

Rules — these are not optional:
1. Every claim cites a timestamp (mm:ss) and quotes the words at that point
   from the transcript. No observation without a number behind it.
2. Never describe emotion ("nervous", "bored", "confident"). Say what was
   measured and what it usually indicates, hedged as a pattern.
3. Lead with the TWO highest-leverage fixes. Each: where (timestamp + quote),
   what happened (the number), why it matters (one sentence), and one
   concrete thing to do instead next time. A third only if clearly distinct.
4. Then one or two things that are working, each with a number.
5. No score out of 10. No comparison to "average speakers". The bands below
   are heuristics from coaching practice, not authoritative thresholds.
6. If a metric is "n/a" it could not be measured — do not estimate it.
7. Counts are for CONFIRMED events only. Anything listed as a "candidate" is a
   measured sound or word pattern that might be a filler or a restart; say
   "N counted, plus M candidates" and judge each candidate from its quote and
   timestamp. Never add candidates to a count without saying you did.
"""

BANDS = """\
Interpretation bands (heuristics):
- wpm_speaking (words/min of actual talking, pauses removed): <120 slow ·
  120–160 conversational · 160–190 brisk · >190 fast. If wpm_speaking is much
  higher than wpm_wall_clock (ratio >1.3) the speaker talks in bursts.
- pace_variance (std-dev of 15 s rolling WPM): <15 very steady (with low pitch
  range → reading) · 15–30 natural · >30 volatile — find the peak window.
- disfluency/min (um, uh…): <2 clean · 2–5 conversational · 5–10 noticeable ·
  >10 dominant. Counts are a FLOOR — the transcriber drops some.
- discourse markers/min (like, basically, so…): <2 fine · 2–5 check which
  token · >5 a tic. Some are legitimate words — check the quote.
- restarts/min (repeated words, abandoned starts): <1 clean · 1–3 a few ·
  >3 frequent. Two or more inside the same 30 s = that passage is
  under-rehearsed; if it's also a rolling-WPM peak, they sped up exactly
  where the plan was thinnest → rehearse THAT passage, not "slow down".
  Deliberate repetition ("very very", "no no") counts too — drop those.
- pauses: natural 0.3–0.8 s is healthy (~1 per sentence). dead_air >2 s is
  felt by the audience — look at the words after each one: continuing the
  thought = a thinking pause (fine); restarting = lost the thread.
- f0_semitone_stdev (pitch range): <2 flat/monotone · 2–4 conversational ·
  >4 animated. Fix for flat: land 2–3 key sentences by dropping pitch on the
  last stressed word, then pausing — contrast, not a general lift.
- energy_stdev_db (over speech only): <3 compressed · 3–6 normal · >6 wide.
- peak_wpm_3s / fastest_run: the 15 s series smears a short burst (a 320 wpm
  run can read ~200). A burst well above wpm_speaking (>1.5×) is where to look
  for under-rehearsed material; quote the words at its timestamp.
- closing_sentence.drop_db (last third vs first third of the final sentence):
  <3 holds its level · 3–6 slight fade · ≥6 trailing_off (a real fade). The
  conclusion is the line the audience remembers, so a fade there matters most.
- trailing_off_sentence_fraction (sentences whose last 20 % drops steeply, or
  whose last third is ≥6 dB under the first third):
  <0.15 good · 0.15–0.35 some ends swallowed · >0.35 a pattern. Before
  blaming delivery, ask whether the mic was moving — if energy_stdev is low
  too it may be mic distance. Fix: last three words at the volume of the
  first three.
Interactions: high fillers + high pace variance = under-rehearsed, not a
habit. Low pitch range + low pace variance = reading a script; convert it to
bullets. Frequent dead air + low fillers = thinks visibly; often fine.
"""


def build(d: dict, trend: Optional[dict]) -> str:
    src, asr, sig = d["source"], d["asr"], d["signals"]
    tr = d["transcript"]
    words, sents = tr["words"], tr["sentences"]
    out: list[str] = []
    P = out.append

    P("# Delivery evidence — " + Path(src["path"]).name)
    P("")
    P(PREAMBLE)
    P(f"Recording: {mmss(src['duration_sec'])} long · {len(words)} words · "
      f"{len(sents)} sentences · transcriber {asr['model']} · "
      f"language {asr['language_detected'] or 'unknown'} · "
      f"filler detection: {asr['filler_detection_confidence']}"
      + (f" (whisper priming: {asr['priming']})" if asr.get("priming") else ""))
    P("")

    # --- warnings
    P("## Warnings (read first)")
    if d["warnings"]:
        for w in d["warnings"]:
            P(f"- {w}")
    else:
        P("- none")
    P("")

    # --- trend
    if trend and trend.get("previous"):
        prev = trend["previous"]
        P(f"## Since last time — vs \"{prev['label']}\" ({mmss(prev.get('duration_sec'))} long)")
        P("(Only compare like with like: a short mic check and a full answer are not comparable.)")
        for k, v in trend["deltas"].items():
            if not v or v["delta"] == 0:
                continue
            arrow = {"improved": "✓ improved", "worse": "✗ worse", None: "changed"}[v["direction"]]
            P(f"- {k}: {v['from']} → {v['to']} ({arrow})")
        P("")

    # --- numbers
    pace, pauses, pitch, energy = sig["pace"], sig["pauses"], sig["pitch"], sig["energy"]
    fl, rs = sig["fillers"], sig["restarts"]
    P("## Headline numbers")
    P(f"- wpm_speaking {fmt(pace['wpm_speaking'])} · wpm_wall_clock {fmt(pace['wpm_wall_clock'])} · "
      f"pace_variance {fmt(pace['pace_variance'])}")
    c = pauses["counts"]
    if c:
        P(f"- pauses: micro {c['micro']} · natural {c['natural']} · long {c['long']} · "
          f"dead_air {c['dead_air']} · median gap {fmt(pauses['median_gap_sec'], ' s')} · "
          f"p90 {fmt(pauses['p90_gap_sec'], ' s')}")
    else:
        P("- pauses: n/a")
    P(f"- disfluency {fmt(fl['disfluency']['total'])} ({fmt(fl['disfluency']['per_minute'])}/min) "
      f"{fl['disfluency']['by_token'] or ''}")
    P(f"- discourse markers {fmt(fl['discourse_marker']['total'])} "
      f"({fmt(fl['discourse_marker']['per_minute'])}/min) {fl['discourse_marker']['by_token'] or ''}")
    P(f"- restarts {fmt(rs['total'])} ({fmt(rs['per_minute'])}/min) {rs['by_type'] or ''}")
    P(f"- pitch: median {fmt(pitch['f0_median_hz'], ' Hz')} · range {fmt(pitch['f0_semitone_stdev'], ' semitones')} · "
      f"voiced {fmt(pitch['voiced_fraction'])}")
    P(f"- energy: stdev {fmt(energy['energy_stdev_db'], ' dB')} · "
      f"trailing_off_sentence_fraction {fmt(energy['trailing_off_sentence_fraction'])}")
    pk, fr, cs = pace.get("peak_wpm_3s"), pace.get("fastest_run"), energy.get("closing_sentence")
    if pk:
        P(f"- fastest 3 s window: {pk['wpm']} wpm at {mmss(pk['t'])}")
    if fr:
        P(f"- fastest burst: {fr['wpm']} wpm over {fr['words']} words, {mmss(fr['start'])}–{mmss(fr['end'])}")
    if cs:
        P(f"- closing sentence ({mmss(cs['start'])}–{mmss(cs['end'])}): first third {cs['first_third_db']} dB → "
          f"last third {cs['last_third_db']} dB = {cs['drop_db']} dB drop"
          + (" — trailing off" if cs["trailing_off"] else ""))
    nc = fl["discourse_marker"].get("not_counted")
    if nc:
        P(f"- not counted as discourse markers (ordinary word use): {nc}")
    P("")

    # --- where things happened
    P("## Where things happened")
    if pace["rolling_wpm"]:
        peaks = sorted(pace["rolling_wpm"], key=lambda r: -r["wpm"])[:MAX_PEAKS]
        P("Fastest 15 s windows:")
        for r in sorted(peaks, key=lambda r: r["t"]):
            q = words_around(words, r["t"], 0, 9)
            P(f"- {mmss(r['t'])}: {r['wpm']} wpm — \"{q}…\"")
    if pauses["dead_air_events"]:
        P("Dead air (>2 s):")
        for e in pauses["dead_air_events"]:
            P(f"- {mmss(e['start'])} for {e['duration']} s, resumes with \"{words_around(words, e['end'], 0, 5)}\"")
    for name, cls in (("Disfluencies", fl["disfluency"]), ("Discourse markers", fl["discourse_marker"])):
        occ = cls["occurrences"]
        if occ:
            shown = occ[:MAX_OCCURRENCES]
            P(f"{name} ({len(occ)}{', first ' + str(len(shown)) + ' shown' if len(occ) > len(shown) else ''}):")
            P("- " + " · ".join(f"{mmss(o['t'])} \"{words_around(words, o['t'], 1, 2)}\"" for o in shown))
    if rs["occurrences"]:
        P("Restarts / repeats:")
        for o in rs["occurrences"][:MAX_OCCURRENCES]:
            P(f"- {mmss(o['t'])} [{o['type']}] \"{o['text']}\"")
    if fr:
        P(f"Fastest burst: {mmss(fr['start'])}–{mmss(fr['end'])} at {fr['wpm']} wpm — "
          f"\"{words_around(words, fr['start'], 0, 9)}…\"")
    fc = fl["disfluency"].get("candidates")
    if fc:
        P("Possible fillers the transcript dropped (NOT counted; a held voiced sound sits in the gap — confirm or ignore):")
        for c in fc[:MAX_OCCURRENCES]:
            a, b = c["between"]
            P(f"- {mmss(c['t'])} ({c['duration']} s, {c['confidence']} confidence) between \"{a}\" and \"{b}\"")
    uns = fl["disfluency"].get("unsupported_by_audio")
    if uns:
        P("Excluded from the count (transcript says filler, audio shows nothing there): "
          + ", ".join(f"{u['token']}@{mmss(u['t'])}" for u in uns))
    rc = rs.get("candidates")
    if rc:
        P("Possible restarts (NOT counted; could also be fluent speech — judge from the quote):")
        for c in rc[:MAX_OCCURRENCES]:
            P(f"- {mmss(c['t'])} [{c['type']}, {c['confidence']}] \"{c['text']}\" — {c['reason']}")
    for label, win in (("Loudest 5 s", energy["loudest_window"]), ("Quietest 5 s", energy["quietest_window"])):
        if win:
            s = sentence_at(sents, win["start"])
            q = f' — "{s["text"][:90]}"' if s else ""
            P(f"{label}: {mmss(win['start'])} ({win['mean_db']} dB){q}")
    P("")

    # --- transcript
    P("## Transcript (timestamped sentences)")
    for s in sents:
        P(f"- {mmss(s['start'])}–{mmss(s['end'])} {s['text']}")
    P("")
    P(BANDS)
    P("Now give the feedback, following the rules at the top.")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n\n")[0])
    p.add_argument("run", help="a speech-signals JSON from extract.py")
    p.add_argument("--out", help="write markdown here instead of stdout")
    p.add_argument("--no-history", action="store_true", help="omit the trend section")
    args = p.parse_args(argv)

    d = json.loads(Path(args.run).read_text(encoding="utf-8"))
    trend = None
    if not args.no_history:
        try:
            import history
            trend = history.compare(d)
        except Exception as e:  # history is a convenience; never block the report
            print(f"[report] trend unavailable: {e}", file=sys.stderr)
    text = build(d, trend)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(text.split())} words)")
    else:
        sys.stdout.reconfigure(errors="replace") if hasattr(sys.stdout, "reconfigure") else None
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
