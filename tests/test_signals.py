"""Synthetic ground-truth tests for signals.py (spec §9 Phase 5).

Fixtures are generated in-process with known properties so that every
assertion is against a number we planted, not one we hand-labelled.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import signals as S  # noqa: E402
from schema import Word, Sentence  # noqa: E402

SR = S.SR
FIXTURES = Path(__file__).parent / "fixtures"


# ----------------------------------------------------------------------------
# fixture helpers
# ----------------------------------------------------------------------------

def tone(freq: float, dur: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(dur: float) -> np.ndarray:
    return np.zeros(int(SR * dur), dtype=np.float32)


def words_at_rate(n: int, wpm: float, word_dur: float = 0.25, t0: float = 0.0) -> list[Word]:
    """n words evenly spaced so that speaking WPM == wpm (no gaps > 0.3 s)."""
    period = 60.0 / wpm
    assert period - word_dur <= S.SPEAKING_TIME_PAUSE, "gap would count as a pause"
    out = []
    for i in range(n):
        s = t0 + i * period
        out.append(Word(w=f"w{i}", start=round(s, 3), end=round(s + word_dur, 3)))
    return out


def write_fixture(name: str, y: np.ndarray) -> Path:
    import soundfile as sf
    FIXTURES.mkdir(exist_ok=True)
    p = FIXTURES / name
    sf.write(str(p), y, SR, subtype="PCM_16")
    return p


# ----------------------------------------------------------------------------
# pauses
# ----------------------------------------------------------------------------

def test_dead_air_found_at_known_offset():
    # words 0–10 s, a 3 s hole at 10–13 s, then words 13–20 s
    w = words_at_rate(40, 240, t0=0.0)            # 40 words over 10 s
    w += words_at_rate(28, 240, t0=13.0)          # resume at 13 s
    warnings = []
    p = S.compute_pauses(w, warnings)
    assert p.counts["dead_air"] == 1
    ev = p.dead_air_events[0]
    assert ev["start"] == pytest.approx(w[39].end, abs=1e-3)
    assert ev["end"] == pytest.approx(13.0, abs=1e-3)
    assert ev["duration"] == pytest.approx(13.0 - w[39].end, abs=1e-3)


def test_pause_classification_boundaries():
    # gaps: 0.10 (ignored) 0.2 micro 0.5 natural 1.0 long 2.5 dead_air
    gaps = [0.10, 0.20, 0.50, 1.00, 2.50]
    w, t = [], 0.0
    for g in gaps + [0]:
        w.append(Word(w="x", start=round(t, 3), end=round(t + 0.2, 3)))
        t += 0.2 + g
    p = S.compute_pauses(w, [])
    assert p.counts == {"micro": 1, "natural": 1, "long": 1, "dead_air": 1}
    assert p.median_gap_sec == pytest.approx(0.75, abs=0.01)   # median of [.2,.5,1,2.5]


def test_pauses_null_for_single_word():
    warnings = []
    p = S.compute_pauses([Word(w="hi", start=0, end=0.3)], warnings)
    assert p.counts is None and warnings


# ----------------------------------------------------------------------------
# pace
# ----------------------------------------------------------------------------

def test_wpm_speaking_matches_planted_rate():
    w = words_at_rate(120, 150.0)                  # 120 words at 150 wpm = 48 s
    duration = 60.0                                # 12 s trailing silence
    p = S.compute_pace(w, duration, [])
    # speaking span = first start → last end = 119*0.4 + 0.25 = 47.85 s
    assert p.wpm_speaking == pytest.approx(120 / 47.85 * 60, abs=0.5)
    assert p.wpm_wall_clock == pytest.approx(120.0, abs=0.01)
    assert p.rolling_wpm is not None and len(p.rolling_wpm) > 2
    assert p.pace_variance is not None


def test_wpm_speaking_excludes_long_pauses():
    w = words_at_rate(40, 150.0) + words_at_rate(40, 150.0, t0=16.0 + 5.0)  # 5 s hole
    p = S.compute_pace(w, 40.0, [])
    # 80 words; span = 21 + 39*0.4 + 0.25 = 36.85; minus 5 s pause (well, gap = 21 - last end)
    last_end_first_block = w[39].end
    gap = 21.0 - last_end_first_block
    speaking = (w[-1].end - w[0].start) - gap
    assert p.wpm_speaking == pytest.approx(80 / speaking * 60, abs=0.5)


def test_short_clip_suppresses_rolling():
    w = words_at_rate(20, 150.0)
    warnings = []
    p = S.compute_pace(w, 10.0, warnings)
    assert p.wpm_speaking is not None
    assert p.rolling_wpm is None and p.pace_variance is None
    assert any("shorter than" in m for m in warnings)


# ----------------------------------------------------------------------------
# fillers
# ----------------------------------------------------------------------------

def _w(tokens: list[str]) -> list[Word]:
    return [Word(w=t, start=round(i * 0.5, 3), end=round(i * 0.5 + 0.3, 3)) for i, t in enumerate(tokens)]


def test_filler_word_boundary_not_substring():
    words = _w(["Um,", "the", "umbrella", "is", "alike", "but", "I", "like", "it."])
    f = S.compute_fillers(words, 10.0, "en", [])
    assert f.disfluency.by_token == {"um": 1}
    assert f.disfluency.occurrences == [{"token": "um", "t": 0.0}]
    # v2: "I like it" is a verb, not a discourse marker (root cause 3 of the Dec 14 benchmark)
    assert f.discourse_marker.by_token == {}
    assert f.discourse_marker.not_counted == {"like": 1}


def test_multiword_markers_span_tokens():
    words = _w(["you", "know,", "I", "mean", "it", "is,", "you", "know."])
    f = S.compute_fillers(words, 60.0, "en", [])
    assert f.discourse_marker.by_token == {"you know": 2, "i mean": 1}
    assert f.discourse_marker.total == 3
    assert f.discourse_marker.per_minute == pytest.approx(3.0)


def test_fillers_split_disfluency_vs_discourse():
    words = _w(["so", "uh", "basically", "er", "right"])
    f = S.compute_fillers(words, 30.0, "en", [])
    assert f.disfluency.total == 2 and f.discourse_marker.total == 3


def test_fillers_null_for_non_english():
    warnings = []
    f = S.compute_fillers(_w(["um", "ja"]), 10.0, "de", warnings)
    assert f.disfluency.total is None and f.discourse_marker.total is None
    assert any("English-only" in m for m in warnings)


def test_crisper_tags_normalise():
    assert S.normalise_token("[UM]") == "um"
    assert S.normalise_token("[UH],") == "uh"


# ----------------------------------------------------------------------------
# sentences
# ----------------------------------------------------------------------------

def test_sentences_split_on_punctuation():
    words = _w(["Hello", "there.", "How", "are", "you?", "Fine"])
    s = S.segment_sentences(words)
    assert [x.text for x in s] == ["Hello there.", "How are you?", "Fine"]
    assert s[0].start == 0.0 and s[0].end == pytest.approx(0.8)


def test_sentences_fallback_to_gaps():
    words = [Word("a", 0.0, 0.3), Word("b", 0.4, 0.7), Word("c", 2.0, 2.3), Word("d", 2.4, 2.7)]
    s = S.segment_sentences(words)
    assert [x.text for x in s] == ["a b", "c d"]


# ----------------------------------------------------------------------------
# pitch
# ----------------------------------------------------------------------------

def test_pure_tone_220hz_median():
    y = tone(220.0, 3.0)
    write_fixture("tone_220hz_3s.wav", y)
    p, f0, times = S.compute_pitch(y, [])
    assert p.f0_median_hz == pytest.approx(220.0, abs=3.0)
    assert p.f0_semitone_stdev < 0.5
    assert p.voiced_fraction > 0.8


def test_two_tone_gives_expected_semitone_spread():
    # 2 s at 220 Hz then 2 s at 440 Hz = one octave = 12 semitones apart
    y = np.concatenate([tone(220.0, 2.0), tone(440.0, 2.0)])
    p, _, _ = S.compute_pitch(y, [])
    # population is half at -12 st(rel 440) and half at 0 → sample stdev ≈ 6
    assert p.f0_semitone_stdev == pytest.approx(6.0, abs=0.5)


def test_silence_has_no_voiced_frames():
    warnings = []
    y = silence(3.0)
    write_fixture("silence_3s.wav", y)
    p, _, _ = S.compute_pitch(y, warnings)
    assert p.f0_median_hz is None
    assert p.voiced_fraction == 0.0
    assert warnings


def test_multi_speaker_flag_fires_on_bimodal_pitch():
    # alternate 5 s blocks of 110 Hz and 220 Hz: 12 semitones apart, 50/50
    blocks = [tone(110.0, 5.0) if i % 2 == 0 else tone(220.0, 5.0) for i in range(8)]
    y = np.concatenate(blocks)
    warnings = []
    _, f0, times = S.compute_pitch(y, warnings)
    assert S.detect_multi_speaker(f0, times, warnings) is True
    assert warnings[0].startswith("Multiple speakers")


def test_multi_speaker_flag_silent_on_single_pitch():
    y = tone(150.0, 40.0)
    warnings = []
    _, f0, times = S.compute_pitch(y, warnings)
    assert S.detect_multi_speaker(f0, times, warnings) is False


# ----------------------------------------------------------------------------
# energy
# ----------------------------------------------------------------------------

def test_energy_series_and_windows():
    # 10 s quiet (amp .05) then 10 s loud (amp .5), "speech" throughout
    y = np.concatenate([tone(200.0, 10.0, amp=0.05), tone(200.0, 10.0, amp=0.5)])
    words = [Word("w", 0.0, 20.0)]
    e = S.compute_energy(y, words, [], [])
    assert len(e.series_1hz) == 20
    # sine RMS = amp/√2 → dBFS
    assert e.series_1hz[0] == pytest.approx(20 * np.log10(0.05 / np.sqrt(2)), abs=0.2)
    assert e.series_1hz[-1] == pytest.approx(20 * np.log10(0.5 / np.sqrt(2)), abs=0.2)
    assert e.quietest_window["start"] <= 5.0   # any window fully inside the quiet half
    assert e.loudest_window["start"] >= 10.0
    assert e.energy_stdev_db == pytest.approx(10.0, abs=0.5)   # two levels 20 dB apart


def test_trailing_off_detected():
    # sentence A: constant amplitude (no trailing off)
    a = tone(200.0, 4.0, amp=0.3)
    # sentence B: fades over the last 1 s from 0.3 → 0.01 (steep drop)
    b = tone(200.0, 4.0, amp=0.3)
    fade = np.linspace(1.0, 0.03, SR)
    b[-SR:] *= fade
    y = np.concatenate([a, b])
    words = [Word("a", 0.0, 4.0), Word("b", 4.0, 8.0)]
    sents = [Sentence("a", 0.0, 4.0), Sentence("b", 4.0, 8.0)]
    e = S.compute_energy(y, words, sents, [])
    assert e.trailing_off_sentence_fraction == pytest.approx(0.5)


def test_energy_null_without_words():
    warnings = []
    e = S.compute_energy(tone(200.0, 3.0), [], [], warnings)
    assert e.series_1hz is not None and len(e.series_1hz) == 3
    assert e.energy_stdev_db is None and e.quietest_window is None
    assert warnings


# ----------------------------------------------------------------------------
# word-boundary refinement (Whisper hands out contiguous spans; pauses hide inside words)
# ----------------------------------------------------------------------------

def test_refine_recovers_pause_hidden_in_contiguous_spans():
    # audio: tone 0–1.0, silence 1.0–1.6, tone 1.6–2.6 (+ tiny noise floor)
    rng = np.random.default_rng(0)
    y = np.concatenate([tone(180.0, 1.0), silence(0.6), tone(180.0, 1.0)])
    y = y + rng.normal(0, 1e-4, y.size).astype(np.float32)
    # Whisper-style contiguous words: the pause has been folded into word b
    words = [Word("a", 0.0, 1.0), Word("b", 1.0, 2.6)]
    out = S.refine_word_boundaries(y, words)
    assert out[0].start == pytest.approx(0.0, abs=0.03)
    assert out[0].end == pytest.approx(1.0, abs=0.03)
    assert out[1].start == pytest.approx(1.6, abs=0.03)
    assert out[1].end == pytest.approx(2.6, abs=0.03)
    p = S.compute_pauses(out, [])
    assert p.counts["natural"] == 1


def test_refine_never_extends_and_keeps_inaudible_words():
    y = tone(180.0, 2.0)
    words = [Word("a", 0.5, 1.0)]
    out = S.refine_word_boundaries(y, words)
    assert out[0].start >= 0.5 and out[0].end <= 1.0
    # a word placed over pure silence keeps its original span rather than vanishing
    words = [Word("z", 0.2, 0.6)]
    out = S.refine_word_boundaries(silence(2.0), words)
    assert (out[0].start, out[0].end) == (0.2, 0.6)


def test_refine_drops_previous_word_spill_before_internal_pause():
    # audio: tone 0–1.0, silence 1.0–1.6, tone 1.6–2.6
    y = np.concatenate([tone(180.0, 1.0), silence(0.6), tone(180.0, 1.0)])
    # Whisper-style: word b's span starts inside the tail of word a
    words = [Word("a", 0.0, 0.9), Word("b", 0.9, 2.6)]
    out = S.refine_word_boundaries(y, words)
    assert out[1].start == pytest.approx(1.6, abs=0.03)
    p = S.compute_pauses(out, [])
    assert p.counts["natural"] == 1 and p.median_gap_sec == pytest.approx(0.7, abs=0.05)


# ----------------------------------------------------------------------------
# restarts / repeats
# ----------------------------------------------------------------------------

def _wt(tokens_with_gaps):
    """[(token, gap_before_sec), ...] → words with 0.3 s duration each."""
    out, t = [], 0.0
    for tok, gap in tokens_with_gaps:
        t += gap
        out.append(Word(tok, round(t, 3), round(t + 0.3, 3)))
        t += 0.3
    return out


def test_repeat_single_word():
    w = _wt([("it", 0), ("is", 0.05), ("not", 0.05), ("not", 0.05), ("for", 0.05), ("us", 0.05)])
    r = S.compute_restarts(w, 60.0, [])
    assert r.total == 1
    assert r.by_type == {"repeat": 1, "restart": 0}
    assert r.occurrences[0]["type"] == "repeat"
    assert r.occurrences[0]["text"] == "not not"
    assert r.occurrences[0]["t"] == pytest.approx(w[2].start)


def test_repeat_bigram_counted_once():
    w = _wt([("the", 0), ("plumber", 0.05), ("the", 0.05), ("plumber", 0.05), ("is", 0.05)])
    r = S.compute_restarts(w, 60.0, [])
    assert r.total == 1
    assert r.occurrences[0]["text"] == "the plumber the plumber"


def test_restart_requires_gap():
    # "that the that" with a pause before the second "that" → restart
    w = _wt([("says", 0), ("that", 0.05), ("the", 0.05), ("that", 0.25), ("puts", 0.05)])
    r = S.compute_restarts(w, 60.0, [])
    assert r.by_type == {"repeat": 0, "restart": 1}
    assert r.occurrences[0]["text"] == "that the that"
    # idiom with no pause → not a restart
    w = _wt([("day", 0), ("by", 0.05), ("day", 0.05), ("it", 0.05)])
    assert S.compute_restarts(w, 60.0, []).total == 0


def test_restarts_per_minute_and_null_without_words():
    w = _wt([("no", 0), ("no", 0.05)])
    r = S.compute_restarts(w, 30.0, [])
    assert r.per_minute == pytest.approx(2.0)
    warnings = []
    r = S.compute_restarts([], 30.0, warnings)
    assert r.total is None and warnings


def test_restart_ignores_articles_across_sentence_boundary():
    # "…what the agent offered | the only signal" — no punctuation, pause before 2nd "the"
    w = _wt([("what", 0), ("the", 0.05), ("agent", 0.05), ("offered", 0.05), ("the", 0.4), ("only", 0.05)])
    assert S.compute_restarts(w, 60.0, []).total == 0


def test_long_unpunctuated_run_is_split_on_pauses():
    # Whisper sometimes drops punctuation for a stretch: "a." then a 20 s run
    # with real pauses inside it, then "z."
    words = [Word("a.", 0.0, 0.5)]
    t = 1.0
    for i in range(40):                       # 40 words over ~20 s, pause > 0.8 s every 10 words
        words.append(Word(f"w{i}", round(t, 3), round(t + 0.3, 3)))
        t += 0.3 + (1.0 if (i + 1) % 10 == 0 else 0.15)
    words.append(Word("z.", round(t, 3), round(t + 0.5, 3)))
    s = S.segment_sentences(words)
    texts = [x.text for x in s]
    assert texts[0] == "a." and texts[-1] == "z."
    assert len(s) == 2 + 4                    # the run split into 4 phrases at the 3 long gaps
    assert all((x.end - x.start) < S.SENTENCE_MAX_SEC for x in s)


def test_normal_sentence_with_one_long_pause_is_not_split():
    # a 6 s sentence with a 1 s dramatic pause inside stays one sentence
    words = [Word("The", 0.0, 0.3), Word("answer", 0.4, 0.8), Word("is", 2.0, 2.2), Word("yes.", 2.3, 2.7)]
    assert [x.text for x in S.segment_sentences(words)] == ["The answer is yes."]


def test_long_run_without_big_pauses_splits_on_natural_ones():
    # 25 s run, no gap > 0.8 s, but 0.6 s gaps every 8 words
    words = [Word("a.", 0.0, 0.5)]
    t = 1.0
    for i in range(50):
        words.append(Word(f"w{i}", round(t, 3), round(t + 0.3, 3)))
        t += 0.3 + (0.6 if (i + 1) % 8 == 0 else 0.15)
    s = S.segment_sentences(words)
    assert len(s) > 3
    assert all((x.end - x.start) < S.SENTENCE_MAX_SEC for x in s)
