"""v2 detectors: positive AND negative fixtures for every new rule.

Same philosophy as test_signals.py: fixtures are built in-process with known
properties. The negative cases matter as much as the positive ones: each of
them is a thing a naive rule would flag but this tool must not.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import signals as S  # noqa: E402
import extract  # noqa: E402
import report  # noqa: E402
from schema import Word, Sentence, Result, Source, ASR, Transcript, Signals  # noqa: E402

SR = S.SR


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def tone(freq, dur, amp=0.3):
    t = np.arange(int(SR * dur)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(dur):
    return np.zeros(int(SR * dur), dtype=np.float32)


def noise(dur, amp, seed=0):
    return np.random.default_rng(seed).normal(0, amp, int(SR * dur)).astype(np.float32)


def seq(tokens_with_gaps, dur=0.3):
    """[(token, gap_before_sec), ...] -> words of `dur` seconds each."""
    out, t = [], 0.0
    for tok, gap in tokens_with_gaps:
        t += gap
        out.append(Word(tok, round(t, 3), round(t + dur, 3)))
        t += dur
    return out


def flat(tokens, gap=0.05):
    return seq([(t, 0 if i == 0 else gap) for i, t in enumerate(tokens)])


# ============================================================================
# 3. discourse markers: ambiguous words only count in discourse position
# ============================================================================

def test_so_counts_only_when_it_opens_a_unit():
    # "…the timer wasn't waiting, so the number was wrong. Say so. So now I write…"
    w = seq([("the", 0), ("timer", .05), ("was", .05), ("wrong,", .05), ("so", .05), ("the", .05),
             ("number", .05), ("slipped.", .05), ("I", .05), ("will", .05), ("say", .05), ("so", .05),
             ("then", .05), ("So", .6), ("now", .05), ("I", .05), ("write", .05)])
    f = S.compute_fillers(w, 60.0, "en", [])
    assert f.discourse_marker.by_token == {"so": 1}                 # only "So now"
    assert f.discourse_marker.not_counted == {"so": 2}              # ", so the" and "say so"
    assert f.discourse_marker.occurrences[0]["t"] == pytest.approx(w[13].start)


def test_comma_then_pause_then_so_is_still_a_conjunction():
    w = seq([("it", 0), ("is", .05), ("simple,", .05), ("so", .5), ("it", .05), ("stays", .05), ("fast", .05)])
    f = S.compute_fillers(w, 60.0, "en", [])
    assert f.discourse_marker.total == 0 and f.discourse_marker.not_counted == {"so": 1}
    # …but a comma after a FILLER does not make it a conjunction
    w = seq([("well", 0), ("uh,", .05), ("so", .5), ("yes", .05)])
    assert S.compute_fillers(w, 60.0, "en", []).discourse_marker.by_token == {"so": 1}


def test_so_after_terminal_punctuation_or_filler_counts():
    w = flat(["it", "works.", "So", "we", "go", "uh", "so", "yes"])
    f = S.compute_fillers(w, 60.0, "en", [])
    assert f.discourse_marker.by_token == {"so": 2}


def test_like_verb_not_counted_but_comma_delimited_like_is():
    verb = flat(["I", "like", "it", "a", "lot"])
    assert S.compute_fillers(verb, 60.0, "en", []).discourse_marker.total == 0
    marker = flat(["it", "was,", "like,", "huge"])
    f = S.compute_fillers(marker, 60.0, "en", [])
    assert f.discourse_marker.by_token == {"like": 1}


def test_like_and_right_after_a_pause_count_directions_do_not():
    w = seq([("measurement", 0), ("first", .05), ("like", .5), ("so", 0.05), ("turn", .05),
             ("right", .05), ("at", .05), ("the", .05), ("corner", .05)])
    f = S.compute_fillers(w, 60.0, "en", [])
    assert f.discourse_marker.by_token == {"like": 1}               # "turn right at" is a direction
    assert f.discourse_marker.not_counted == {"so": 1, "right": 1}


def test_unambiguous_markers_count_anywhere():
    w = flat(["a", "basically", "number", "you", "know", "is", "literally", "a", "story"])
    f = S.compute_fillers(w, 60.0, "en", [])
    assert f.discourse_marker.by_token == {"basically": 1, "you know": 1, "literally": 1}
    assert f.discourse_marker.not_counted == {}


def test_disfluency_spellings_fold_onto_the_lexicon():
    for raw, canon in [("Umm,", "um"), ("uhh", "uh"), ("Uhm", "um"), ("hmmm", "hmm"), ("Erm", "um")]:
        assert S.normalise_token(raw) == canon, raw
    # …without swallowing real words
    for raw in ["umbrella", "human", "hum", "error", "ahead", "mum", "summer"]:
        assert S.normalise_token(raw) == raw, raw
    w = flat(["well", "Umm,", "the", "uhh", "plan"])
    assert S.compute_fillers(w, 60.0, "en", []).disfluency.by_token == {"um": 1, "uh": 1}


# ============================================================================
# 1. fillers: audio check on ASR fillers + gap candidates
# ============================================================================

def _speech_and_gap(gap_audio, gap_len=0.9, level=0.3):
    """word A (tone) · gap_audio · word B (tone), plus a faint noise floor."""
    a, b = tone(180.0, 1.0, level), tone(180.0, 1.0, level)
    y = np.concatenate([a, gap_audio, b]) + noise(2.0 + gap_len, 1e-4)
    words = [Word("one", 0.0, 1.0), Word("two", 1.0 + gap_len, 2.0 + gap_len)]
    return y, words


def _candidates(y, words, asr_times=()):
    _, f0, times = S.compute_pitch(y, [])
    return S.find_gap_filler_candidates(y, words, f0, times, list(asr_times))


def test_gap_candidate_found_for_held_voiced_sound():
    # a steady 0.4 s "uhh" (120 Hz, ~10 dB under the words) in the middle of a 0.9 s gap
    gap = np.concatenate([silence(0.25), tone(120.0, 0.4, 0.1), silence(0.25)])
    y, words = _speech_and_gap(gap)
    c = _candidates(y, words)
    assert len(c) == 1
    assert c[0]["t"] == pytest.approx(1.25, abs=0.06)
    assert c[0]["duration"] == pytest.approx(0.4, abs=0.08)
    assert c[0]["voiced_fraction"] >= S.GAP_MIN_VOICED
    assert c[0]["between"] == ["one", "two"]
    assert c[0]["confidence"] in ("low", "medium")


def test_gap_candidates_are_reported_but_never_counted():
    gap = np.concatenate([silence(0.25), tone(120.0, 0.4, 0.1), silence(0.25)])
    y, words = _speech_and_gap(gap)
    _, f0, times = S.compute_pitch(y, [])
    f = S.compute_fillers(words, 5.0, "en", [], y=y, f0=f0, f0_times=times)
    assert f.disfluency.total == 0 and f.disfluency.by_token == {}
    assert len(f.disfluency.candidates) == 1


def test_gap_negative_silent_gap():
    y, words = _speech_and_gap(silence(0.9))
    assert _candidates(y, words) == []


def test_gap_negative_decaying_word_tail():
    # the end of a word dying away over 0.5 s: audible but not a held sound
    decay = tone(150.0, 0.5, 0.15) * np.exp(-np.linspace(0, 6, int(SR * 0.5))).astype(np.float32)
    gap = np.concatenate([decay, silence(0.4)])
    y, words = _speech_and_gap(gap)
    assert _candidates(y, words) == []


def test_gap_negative_held_vowel_that_touches_the_previous_word():
    # Whisper ended word A early, so A's last syllable sits in the "gap": a steady
    # voiced sound with no dip after the word. Must not be called a filler.
    gap = np.concatenate([tone(180.0, 0.35, 0.2), silence(0.55)])
    y, words = _speech_and_gap(gap)
    assert _candidates(y, words) == []


def test_gap_negative_held_vowel_that_touches_the_next_word():
    gap = np.concatenate([silence(0.55), tone(180.0, 0.35, 0.2)])
    y, words = _speech_and_gap(gap)
    assert _candidates(y, words) == []


def test_gap_negative_unvoiced_noise_burst_like_a_breath():
    gap = np.concatenate([silence(0.2), noise(0.4, 0.03, seed=3), silence(0.3)])
    y, words = _speech_and_gap(gap)
    assert _candidates(y, words) == []


def test_gap_negative_faint_background_voice():
    # voiced and steady but 35 dB under the speaker: someone else in the room
    gap = np.concatenate([silence(0.2), tone(160.0, 0.45, 0.004), silence(0.25)])
    y, words = _speech_and_gap(gap)
    assert _candidates(y, words) == []


def test_gap_negative_too_short_and_too_long():
    short = np.concatenate([silence(0.3), tone(120.0, 0.1, 0.1), silence(0.5)])
    y, words = _speech_and_gap(short)
    assert _candidates(y, words) == []
    long_ = np.concatenate([silence(0.1), tone(120.0, 1.0, 0.1), silence(0.1)])
    y, words = _speech_and_gap(long_, gap_len=1.2)
    assert _candidates(y, words) == []


def test_gap_candidate_suppressed_next_to_an_asr_filler():
    gap = np.concatenate([silence(0.25), tone(120.0, 0.4, 0.1), silence(0.25)])
    y, words = _speech_and_gap(gap)
    assert _candidates(y, words, asr_times=[1.3]) == []


def test_gap_candidates_need_voicing_info():
    gap = np.concatenate([silence(0.25), tone(120.0, 0.4, 0.1), silence(0.25)])
    y, words = _speech_and_gap(gap)
    assert S.find_gap_filler_candidates(y, words, None, None, []) == []


def test_asr_filler_over_silence_is_excluded_as_unsupported():
    # a primed model can write "um" where nothing was said
    y = np.concatenate([tone(180.0, 1.0), silence(1.0), tone(180.0, 1.0)]) + noise(3.0, 1e-4)
    words = [Word("so", 0.0, 1.0), Word("um", 1.3, 1.6), Word("yes", 2.0, 3.0)]
    w = []
    f = S.compute_fillers(words, 3.0, "en", w, y=y, f0=np.full(10, np.nan), f0_times=np.arange(10) * .016)
    assert f.disfluency.total == 0
    assert f.disfluency.unsupported_by_audio == [{"token": "um", "t": 1.3}]
    assert any("no audible activity" in m for m in w)


def test_asr_filler_over_real_sound_is_kept():
    y = np.concatenate([tone(180.0, 1.0), tone(120.0, 0.4, 0.1), silence(0.5), tone(180.0, 1.0)]) + noise(2.9, 1e-4)
    words = [Word("so", 0.0, 1.0), Word("um", 1.0, 1.4), Word("yes", 1.9, 2.9)]
    f = S.compute_fillers(words, 3.0, "en", [], y=y, f0=np.full(10, np.nan), f0_times=np.arange(10) * .016)
    assert f.disfluency.by_token == {"um": 1}
    assert f.disfluency.unsupported_by_audio == []


def test_compute_fillers_v1_signature_still_works():
    f = S.compute_fillers(flat(["uh", "yes"]), 10.0, "en", [])
    assert f.disfluency.total == 1
    assert f.disfluency.candidates is None and f.disfluency.unsupported_by_audio is None


# ============================================================================
# 2. restarts: candidates for determiner restarts and word swaps
# ============================================================================

def _cands(tokens, **kw):
    w = flat(tokens) if not kw else seq(tokens)
    return S.compute_restarts(w, 60.0, [])


def test_determiner_restart_is_a_candidate_not_a_count():
    r = _cands(["without", "exception", "the", "benchmark", "the", "test", "is", "only", "useful"])
    assert r.total == 0                                  # counted classes unchanged
    assert [c["type"] for c in r.candidates] == ["determiner_repeat"]
    assert r.candidates[0]["text"] == "the benchmark the test"
    assert r.candidates[0]["t"] == pytest.approx(0.05 * 2 + 0.3 * 2)


def test_enumeration_is_not_a_restart_candidate():
    for toks in (
        "I write down the GPU the driver the precision and the batch size".split(),
        "the model the batch size the precision and the method all change it".split(),
        "we need the tasks the exams the labs and the reading".split(),
    ):
        assert _cands(toks).candidates == [], toks


def test_ordinary_fluent_sentences_have_no_candidates():
    for toks in (
        "the cat sat on the mat and the dog slept".split(),
        "it is the end of the day and the sun is out".split(),
        "I think that we should ask the team about the plan".split(),
        "this is why that approach works for both of us".split(),
        "do it this way and make it that way".split(),
    ):
        r = _cands(toks)
        assert r.total == 0 and r.candidates == [], toks


def test_sentence_boundary_between_noun_phrases_is_not_a_restart():
    # "In the morning. The sun rose" — punctuation says the first unit ended
    r = _cands(["in", "the", "morning.", "the", "sun", "rose"])
    assert r.candidates == []


def test_determiner_restart_already_counted_as_repeat_is_not_duplicated():
    r = _cands(["so", "the", "plumber", "the", "plumber", "came"])
    assert r.total == 1 and r.by_type["repeat"] == 1
    assert r.candidates == []


def test_word_swap_after_filler_is_medium_confidence():
    r = _cands(["it", "is", "uh", "this", "that", "is", "the", "whole", "idea"])
    sw = [c for c in r.candidates if c["type"] == "word_swap"]
    assert len(sw) == 1 and sw[0]["confidence"] == "medium"
    assert sw[0]["text"] == "this that is"
    assert r.total == 0


def test_word_swap_after_pause_is_low_confidence_and_needs_evidence():
    paused = S.compute_restarts(seq([("so", 0), ("we", .05), ("I", .4), ("think", .05)]), 60.0, [])
    assert [(c["type"], c["confidence"]) for c in paused.candidates] == [("word_swap", "low")]
    # same words flowing with no pause and no filler: ordinary speech, not flagged
    fluent = S.compute_restarts(flat(["so", "we", "I", "think"]), 60.0, [])
    assert fluent.candidates == []


def test_word_swap_ignores_complementizer_and_object_pairs():
    for toks in ("I think that we can".split(), "I told you that he left".split(),
                 "make it that way".split(), "give it this time".split()):
        assert S.compute_restarts(seq([(t, 0.4) for t in toks]), 60.0, []).candidates == [], toks


def test_asr_cut_off_fragment_is_a_candidate():
    r = _cands(["I", "want", "to", "th-", "this", "thing"])
    frag = [c for c in r.candidates if c["type"] == "fragment"]
    assert len(frag) == 1 and frag[0]["text"] == "th- this"


def test_repeat_across_a_sentence_boundary_is_not_a_repeat():
    r = _cands(["if", "it", "fails", "I", "will", "say", "so.", "So,", "the", "next", "idea"])
    assert r.total == 0
    # …while a genuine immediate repeat without punctuation still counts
    assert _cands(["we", "we", "need", "a", "plan"]).total == 1


def test_v1_restart_classes_unchanged():
    r = _cands(["it", "is", "not", "not", "for", "us"])
    assert r.total == 1 and r.by_type == {"repeat": 1, "restart": 0}


# ============================================================================
# 5. pace: a short burst must not be averaged away
# ============================================================================

def _paced(blocks):
    """blocks: [(n_words, wpm)] back to back, each word 60% of its period."""
    words, t = [], 0.0
    for n, wpm in blocks:
        period = 60.0 / wpm
        for _ in range(n):
            words.append(Word("w", round(t, 3), round(t + 0.6 * period, 3)))
            t += period
    return words, t


def test_short_burst_is_visible_where_the_15s_window_smears_it():
    words, dur = _paced([(40, 120), (34, 330), (40, 120)])     # a ~6 s burst at 330 wpm
    p = S.compute_pace(words, dur + 1.0, [])
    burst_start = 40 * 0.5
    assert p.fastest_run["wpm"] == pytest.approx(330, abs=35)   # extends while ≥ 90 % of peak
    assert p.fastest_run["start"] == pytest.approx(burst_start, abs=1.5)
    assert p.peak_wpm_3s["wpm"] >= 300
    assert burst_start - 1 <= p.peak_wpm_3s["t"] <= burst_start + 6
    assert max(r["wpm"] for r in p.rolling_wpm) < 250           # the v1 series: smeared
    assert max(r["wpm"] for r in p.rolling_wpm) < p.peak_wpm_3s["wpm"]


def test_steady_speech_reports_no_false_burst():
    words, dur = _paced([(120, 150)])
    p = S.compute_pace(words, dur, [])
    assert p.fastest_run["wpm"] == pytest.approx(150, abs=12)
    assert p.peak_wpm_3s["wpm"] <= 170


def test_burst_does_not_count_silence_as_speed():
    # 20 quick words, then a 6 s hole, then 20 quick words: pauses count as time
    a, t = _paced([(20, 300)])
    b = [Word("w", round(t + 6.0 + i * 0.2, 3), round(t + 6.0 + i * 0.2 + 0.12, 3)) for i in range(20)]
    p = S.compute_pace(a + b, 40.0, [])
    assert p.fastest_run["wpm"] == pytest.approx(300, abs=30)    # a quick block, not an inflated bridge
    assert p.fastest_run["end"] - p.fastest_run["start"] < 6.0


def test_too_few_words_for_a_burst():
    words, dur = _paced([(10, 300)])
    assert S.compute_pace(words, 30.0, []).fastest_run is None


def test_short_windows_suppressed_on_short_clips():
    words, dur = _paced([(30, 200)])
    p = S.compute_pace(words, 12.0, [])
    assert p.rolling_wpm_3s is None and p.peak_wpm_3s is None and p.pace_variance is None


# ============================================================================
# 4. trailing off: sustained fade and closing sentence
# ============================================================================

def _sentence(dur, fade_db=0.0, amp=0.3):
    y = tone(200.0, dur, amp)
    if fade_db:
        y *= (10 ** (-np.linspace(0, fade_db, y.size) / 20)).astype(np.float32)
    return y


def _energy(y, dur):
    words = [Word("w", 0.0, dur)]
    sents = [Sentence("w", 0.0, dur)]
    return S.compute_energy(y, words, sents, [])


def test_sustained_fade_is_caught_even_though_the_slope_rule_misses_it():
    # 10 dB over 4 s = about -2.5 dB/s at the end: nowhere near the -8 dB/s slope rule
    y = _sentence(4.0, fade_db=10.0)
    tail_slope = np.polyfit(np.arange(8) * 0.1, S._frame_db(y)[-8:], 1)[0]
    assert tail_slope > S.TRAILING_SLOPE_DB_PER_SEC
    e = _energy(y, 4.0)
    assert e.trailing_off_sentence_fraction == 1.0
    cs = e.closing_sentence
    assert cs["trailing_off"] is True
    assert cs["drop_db"] == pytest.approx(6.7, abs=0.6)
    assert cs["first_third_db"] > cs["last_third_db"]


def test_steady_level_is_not_trailing_off():
    e = _energy(_sentence(4.0), 4.0)
    assert e.trailing_off_sentence_fraction == 0.0
    assert e.closing_sentence["trailing_off"] is False
    assert abs(e.closing_sentence["drop_db"]) < 0.5


def test_natural_declination_below_threshold_is_not_trailing_off():
    e = _energy(_sentence(4.0, fade_db=4.0), 4.0)       # ordinary 4 dB sentence-final lowering
    assert e.trailing_off_sentence_fraction == 0.0
    assert 2.0 < e.closing_sentence["drop_db"] < S.TRAILING_DROP_DB


def test_a_mid_sentence_pause_cannot_fake_a_fade():
    # same level before and after a 1 s silence: speech-only comparison => no drop
    y = np.concatenate([tone(200.0, 1.0), silence(1.0), tone(200.0, 1.0)])
    words = [Word("a", 0.0, 1.0), Word("b", 2.0, 3.0)]
    e = S.compute_energy(y, words, [Sentence("a b", 0.0, 3.0)], [])
    assert e.closing_sentence["drop_db"] == pytest.approx(0.0, abs=0.5)
    assert e.closing_sentence["trailing_off"] is False


def test_fade_is_measured_even_when_the_asr_ends_the_last_word_early():
    # 12 dB fade over 4 s, but the ASR stamps the last word as ending at 3.5 s
    y = _sentence(4.0, fade_db=12.0) + noise(4.0, 1e-4)
    y = np.concatenate([y, noise(1.0, 1e-4)])
    words = [Word("w", 0.0, 3.5)]
    e = S.compute_energy(y, words, [Sentence("w", 0.0, 3.5)], [])
    assert e.closing_sentence["trailing_off"] is True
    assert e.closing_sentence["end"] == pytest.approx(4.0, abs=0.15)      # extended over the audible tail
    # without extension the faintest 0.5 s is lost and the drop is clearly smaller
    plain = S._third_levels(S._frame_db(y), S._speech_mask(S._frame_db(y), words), 0, 35)
    assert e.closing_sentence["drop_db"] > plain[2] + 0.5


def test_final_sentence_extension_stops_at_the_noise_floor():
    y = np.concatenate([tone(200.0, 3.0), silence(2.0)]) + noise(5.0, 1e-4)
    e = S.compute_energy(y, [Word("w", 0.0, 3.0)], [Sentence("w", 0.0, 3.0)], [])
    assert e.closing_sentence["end"] == pytest.approx(3.0, abs=0.15)
    assert e.closing_sentence["trailing_off"] is False


def test_closing_sentence_is_the_last_one_only():
    loud_then_fade = np.concatenate([_sentence(4.0), _sentence(4.0, fade_db=12.0)])
    words = [Word("a", 0.0, 4.0), Word("b", 4.0, 8.0)]
    sents = [Sentence("a", 0.0, 4.0), Sentence("b", 4.0, 8.0)]
    e = S.compute_energy(loud_then_fade, words, sents, [])
    assert e.closing_sentence["start"] == 4.0 and e.closing_sentence["trailing_off"] is True
    assert e.trailing_off_sentence_fraction == 0.5
    fade_then_loud = np.concatenate([_sentence(4.0, fade_db=12.0), _sentence(4.0)])
    e = S.compute_energy(fade_then_loud, words, sents, [])
    assert e.closing_sentence["trailing_off"] is False      # the early fade is not the closing one


def test_closing_sentence_null_with_warning_when_too_short():
    w = []
    y = tone(200.0, 0.4)
    e = S.compute_energy(y, [Word("w", 0.0, 0.4)], [Sentence("w", 0.0, 0.4)], w)
    assert e.closing_sentence is None
    assert any("closing sentence" in m for m in w)


# ============================================================================
# plumbing: CLI flags, schema compatibility, report
# ============================================================================

def test_cli_priming_flags():
    a = extract.parse_args(["x.wav"])
    assert a.no_prime is False and a.initial_prompt is None
    b = extract.parse_args(["x.wav", "--no-prime"])
    assert b.no_prime is True
    c = extract.parse_args(["x.wav", "--initial-prompt", "Um, uh."])
    assert c.initial_prompt == "Um, uh."


def test_default_prompt_is_fillers_and_function_words_only():
    import transcribe
    toks = {t.strip(".,").lower() for t in transcribe.DISFLUENT_PROMPT.split()}
    # no nouns/topics that could bias what gets transcribed
    assert toks <= {"umm", "um", "uh", "hmm", "let", "me", "think", "okay", "so", "yeah"}
    assert {"umm", "uh"} <= toks


def test_v1_json_keys_still_present_in_v2_output():
    d = Result(source=Source("/x.wav", "h", 1.0, "wav"),
               asr=ASR("m", "MIT", "en", "partial"),
               transcript=Transcript("", [], []), signals=Signals()).to_dict()
    pace = d["signals"]["pace"]
    for k in ("wpm_speaking", "wpm_wall_clock", "pace_variance", "rolling_wpm"):
        assert k in pace
    for k in ("total", "per_minute", "by_token", "occurrences"):
        assert k in d["signals"]["fillers"]["disfluency"]
        assert k in d["signals"]["fillers"]["discourse_marker"]
    for k in ("total", "per_minute", "by_type", "occurrences"):
        assert k in d["signals"]["restarts"]
    assert "trailing_off_sentence_fraction" in d["signals"]["energy"]
    assert d["schema_version"] == "1.2"
    # new keys exist (null until computed) so consumers never hit a missing key
    assert "closing_sentence" in d["signals"]["energy"]
    assert "candidates" in d["signals"]["restarts"] and "priming" in d["asr"]


def test_report_renders_v2_fields_and_labels_candidates_as_uncounted():
    words = [Word(w, round(i * 0.4, 3), round(i * 0.4 + 0.3, 3)) for i, w in
             enumerate("so um the benchmark the test is only useful".split())]
    d = Result(
        source=Source("/x/talk.ogg", "abc", 90.0, "ogg"),
        asr=ASR("faster-whisper-large-v3", "MIT", "en", "partial", priming="disfluent-v1"),
        transcript=Transcript("", words, [Sentence("so um the benchmark the test is only useful", 0.0, 3.5)]),
        signals=Signals(),
    ).to_dict()
    sig = d["signals"]
    sig["pace"].update({"wpm_speaking": 150.0, "wpm_wall_clock": 120.0, "pace_variance": 10.0,
                        "rolling_wpm": [{"t": 0.0, "wpm": 150.0}],
                        "peak_wpm_3s": {"t": 0.0, "wpm": 340.0},
                        "fastest_run": {"start": 0.0, "end": 3.0, "words": 8, "wpm": 320.0}})
    sig["fillers"]["disfluency"].update({"total": 1, "per_minute": 1.0, "by_token": {"um": 1},
                                         "occurrences": [{"token": "um", "t": 0.4}],
                                         "candidates": [{"t": 2.0, "end": 2.3, "duration": 0.3, "mean_db": -20.0,
                                                         "voiced_fraction": 1.0, "confidence": "medium",
                                                         "between": ["test", "is"]}],
                                         "unsupported_by_audio": []})
    sig["fillers"]["discourse_marker"].update({"total": 1, "per_minute": 1.0, "by_token": {"so": 1},
                                               "occurrences": [{"token": "so", "t": 0.0}],
                                               "not_counted": {"like": 2}})
    sig["restarts"].update({"total": 0, "per_minute": 0.0, "by_type": {"repeat": 0, "restart": 0},
                            "occurrences": [],
                            "candidates": [{"type": "determiner_repeat", "text": "the benchmark the test",
                                            "t": 0.8, "confidence": "low", "reason": "r"}]})
    sig["energy"].update({"energy_stdev_db": 5.0, "trailing_off_sentence_fraction": 1.0,
                          "closing_sentence": {"start": 0.0, "end": 3.5, "first_third_db": -17.0,
                                               "last_third_db": -24.0, "drop_db": 7.0, "trailing_off": True}})
    text = report.build(d, None)
    assert "whisper priming: disfluent-v1" in text
    assert "NOT counted" in text and "the benchmark the test" in text
    assert "fastest burst: 320.0 wpm" in text
    assert "7.0 dB drop — trailing off" in text
    assert "not counted as discourse markers" in text


def test_report_still_renders_a_v1_json_without_the_new_keys():
    d = Result(source=Source("/x/talk.ogg", "abc", 90.0, "ogg"),
               asr=ASR("m", "MIT", "en", "partial"),
               transcript=Transcript("", [], []), signals=Signals()).to_dict()
    # strip every v1.2 key, as an old cached JSON would
    d["asr"].pop("priming")
    for k in ("rolling_wpm_3s", "peak_wpm_3s", "fastest_run"):
        d["signals"]["pace"].pop(k)
    for k in ("candidates", "unsupported_by_audio", "not_counted"):
        d["signals"]["fillers"]["disfluency"].pop(k)
        d["signals"]["fillers"]["discourse_marker"].pop(k)
    d["signals"]["restarts"].pop("candidates")
    d["signals"]["energy"].pop("closing_sentence")
    d["schema_version"] = "1.1"
    assert "## Headline numbers" in report.build(d, None)
