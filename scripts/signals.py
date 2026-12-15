"""Acoustic and temporal signal extraction (spec §4.3, §4.4, §6).

Every function here is a pure computation over word timestamps and/or the
canonical 16 kHz mono waveform. Nothing is inferred: if a metric cannot be
computed the function returns ``None`` for it and appends a reason to the
``warnings`` list passed in.

All thresholds are module constants so they are visible, tunable and cited in
reference/rubric.md.
"""

from __future__ import annotations

import re
import statistics
from typing import Optional

import numpy as np

from schema import (
    Word, Sentence, Pace, Pauses, Fillers, FillerClass, Restarts, Pitch, Energy, r2, r3,
)

SR = 16000  # canonical analysis sample rate

# --- pauses (§4.3) ----------------------------------------------------------
PAUSE_MIN = 0.15          # below this is articulation, not a pause
PAUSE_NATURAL = 0.30
PAUSE_LONG = 0.80
PAUSE_DEAD_AIR = 2.00
SPEAKING_TIME_PAUSE = 0.30  # pauses longer than this are excluded from speaking time

# --- pace -------------------------------------------------------------------
ROLLING_WINDOW_SEC = 15.0
ROLLING_HOP_SEC = 5.0
MIN_DURATION_FOR_ROLLING = 20.0   # §6.3

# v2: the 15 s window smears a short burst (a ~320 wpm run reads as ~200), so
# also report a 3 s window series and the fastest pause-free run.
SHORT_WINDOW_SEC = 3.0
SHORT_HOP_SEC = 1.0
BURST_MIN_WORDS = 20              # a burst is at least this many words …
BURST_MIN_SEC = 3.0               # … over at least this long (two quick words are not a burst)
BURST_KEEP_FRACTION = 0.9         # a burst extends while it holds this share of its peak rate

# --- pitch ------------------------------------------------------------------
PITCH_FRAME = 1024   # 64 ms at 16 kHz
PITCH_HOP = 256      # 16 ms
MIN_VOICED_FRACTION = 0.25        # §6.2
MULTI_SPK_WINDOW_SEC = 5.0        # §6.4
MULTI_SPK_MIN_WINDOWS = 6
MULTI_SPK_GAP_SEMITONES = 4.0
MULTI_SPK_MIN_SHARE = 0.25
MULTI_SPK_MIN_VOICED_FRAMES = 20

# --- energy -----------------------------------------------------------------
ENERGY_FRAME_SEC = 0.10
ENERGY_WINDOW_SEC = 5.0
ENERGY_WINDOW_MIN_SPEECH = 0.5    # a 5 s window must be ≥50 % speech to be ranked
DB_FLOOR = -100.0
SPEECH_MIN_DB = -80.0             # frames quieter than this are digital silence, not speech
TRAILING_TAIL_FRACTION = 0.20
TRAILING_MIN_TAIL_FRAMES = 4      # ≥ 0.4 s of tail → sentence ≥ 2 s
TRAILING_SLOPE_DB_PER_SEC = -8.0  # steeper (more negative) than this = trailing off
# v2: the slope test alone missed a real ~4.7 dB/s fade, so a sentence is also
# flagged when its last third is this much quieter than its first third
# (power mean over speech frames only, so pauses cannot fake or hide a drop).
TRAILING_DROP_DB = 6.0
TRAILING_MIN_THIRD_FRAMES = 3     # ≥ 0.3 s of speech in each third to compare them
# Nothing follows the last word to bound it, and Whisper ends it early, which
# cuts the quietest part off a fade. The last sentence is therefore extended
# over audio still this far above the noise floor, by at most the cap below.
TRAILING_EXTEND_ABOVE_FLOOR_DB = 10.0
TRAILING_EXTEND_MAX_SEC = 1.0

# --- restarts ---------------------------------------------------------------
REPEAT_MAX_NGRAM = 3              # "not not", "the plumber the plumber", up to 3-grams
RESTART_MAX_INTERVENING = 1       # X [1 token] X
RESTART_MIN_GAP = PAUSE_MIN       # the re-attempt must come after a real pause
# Articles/conjunctions sit on both sides of unpunctuated sentence boundaries
# ("…the agent offered | the only signal…"); a restart on them is still caught
# by the immediate-repeat class ("the the").
RESTART_EXCLUDE = {"a", "an", "the", "and", "or", "of", "to"}
# v2 candidate classes (reported separately, never counted in restarts.total):
# fluent speech also says "the store the manager said" and "this, that, or the
# other", so text alone cannot confirm these; the interpreting model does.
CAND_DETERMINERS = {"the", "a", "an", "my", "our", "your", "his", "her", "their", "its"}
CAND_SWAP_FIRST = {"i", "we", "you", "they", "he", "she", "it", "this", "these", "those"}
CAND_SWAP_SECOND = CAND_SWAP_FIRST | {"that"}
# Adjacent pairs that are ordinary fluent English ("do it this way", "make it that way").
CAND_SWAP_FLUENT_PAIRS = {("it", "this"), ("it", "these"), ("it", "those"), ("it", "that")}
CAND_LIST_WINDOW = 6              # tokens either side searched for a list structure
CAND_LIST_MIN_REPEATS = 3         # the same determiner this often nearby = an enumeration
CAND_SWAP_MIN_GAP = PAUSE_MIN

# --- word-boundary refinement ----------------------------------------------
REFINE_FRAME_SEC = 0.010          # 10 ms frames
REFINE_FLOOR_PCTL = 5             # noise floor = this percentile of frame dB
REFINE_ABOVE_FLOOR_DB = 10.0      # speech must clear the floor by this much …
REFINE_BELOW_PEAK_DB = 30.0       # … or be within this of the loud speech level
REFINE_MIN_WORD_SEC = 0.03        # never shrink a word below this

# --- sentences (§4.4) -------------------------------------------------------
SENTENCE_TERMINAL = re.compile(r"[.!?…]+[\"'”’)\]]*$")
SENTENCE_FALLBACK_GAP = 0.80
SENTENCE_MAX_SEC = 15.0           # a punctuated "sentence" longer than this is a
                                  # dropped-punctuation run; split it on its pauses
SENTENCE_RUN_GAP = 0.50           # …and if still too long, on mid-natural pauses

# --- fillers (§4.2) ---------------------------------------------------------
DISFLUENCY_TOKENS = ["um", "uh", "er", "ah", "hmm", "mm"]
DISCOURSE_TOKENS = [
    "like", "you know", "i mean", "basically", "actually", "literally",
    "so", "right", "okay",
]
# v2: these four are ordinary words most of the time ("say so", "I like it",
# "turn right"). They count as discourse markers only in discourse position.
# "so" is the strictest: ", so the number…" is a conjunction, not a filler.
AMBIGUOUS_DISCOURSE = {"so", "like", "right", "okay"}
SENTENCE_START_PUNCT = re.compile(r"[.!?…][\"'”’)\]]*$")
CLAUSE_BREAK_PUNCT = re.compile(r"[,;:—–-][\"'”’)\]]*$")
DISCOURSE_PAUSE_BEFORE = PAUSE_NATURAL   # a pause this long before the token = it starts a unit

# --- gap fillers (v2) --------------------------------------------------------
# Whisper drops some "um"/"uh" even when primed. They leave a gap in the word
# timestamps that is not silent: a sustained, steady, voiced sound. This looks
# for exactly that inside inter-word gaps and reports it as a CANDIDATE.
GAP_CAND_MIN_GAP = 0.25           # only gaps at least this long are searched
GAP_FRAME_SEC = 0.010
GAP_ACTIVE_ABOVE_FLOOR_DB = 12.0  # active = this far above the file's noise floor …
GAP_MIN_RUN_SEC = 0.20            # … for at least this long (a word tail or click is shorter)
GAP_MAX_RUN_SEC = 0.80            # longer than this is speech or noise, not a filler
GAP_MERGE_DIP_FRAMES = 2          # dips shorter than 20 ms do not split a run
GAP_PLATEAU_STD_DB = 4.0          # a held vowel is level; a decaying word tail is not
GAP_PLATEAU_STD_MEDIUM_DB = 3.0
GAP_REL_LEVEL_DB = 12.0           # a filler is spoken within this of the speech level
GAP_MIN_VOICED = 0.70             # fraction of the run's frames pyin calls voiced
GAP_MIN_VOICED_MEDIUM = 0.90
# A held vowel that touches the previous or next word is indistinguishable from
# that word's own tail/onset: Whisper's word ends run 0.2–0.3 s early, which
# leaves a word's last syllable "in the gap" (every false candidate on the
# synthetic clips, and the one on the benchmark clip, had this profile). So a
# candidate must be separated from both neighbours by a quiet dip. Cost: a filler
# that flows straight out of a word without any dip is missed (recall).
GAP_MIN_SEPARATION_SEC = 0.04
GAP_NEAR_ASR_FILLER_SEC = 0.5     # already explained by an ASR-reported filler
ASR_FILLER_SUPPORT_MARGIN_DB = 10.0   # an ASR filler needs activity this far above the floor
ASR_FILLER_SUPPORT_PAD_SEC = 0.3      # … within its (loose) timestamps ± this


# =============================================================================
# helpers
# =============================================================================

def _gaps(words: list[Word]) -> list[tuple[int, float]]:
    """(index of the word before the gap, gap length) for every adjacent pair."""
    out = []
    for i in range(len(words) - 1):
        g = words[i + 1].start - words[i].end
        out.append((i, max(0.0, g)))
    return out


def _percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), p))


def _stdev(values) -> Optional[float]:
    v = list(values)
    if len(v) < 2:
        return None
    return float(np.std(np.asarray(v, dtype=float), ddof=1))


def hz_to_semitones(f0: np.ndarray, ref_hz: float = 440.0) -> np.ndarray:
    return 12.0 * np.log2(f0 / ref_hz)


# =============================================================================
# word-boundary refinement
# =============================================================================

def refine_word_boundaries(y: np.ndarray, words: list[Word]) -> list[Word]:
    """Tighten each word span to where the waveform actually carries energy.

    Whisper's word timestamps are contiguous — the end of word *n* is the start
    of word *n+1* — so any pause is silently folded into a neighbouring word
    and pause metrics read zero. This trims leading/trailing frames that sit
    below a threshold derived from the file's own noise floor. It only ever
    shrinks a span, and a word whose span is entirely below threshold keeps
    its original timestamps rather than vanishing."""
    if not words or y.size == 0:
        return words
    n = int(SR * REFINE_FRAME_SEC)
    nframes = len(y) // n
    if nframes == 0:
        return words
    frames = y[: nframes * n].reshape(nframes, n).astype(np.float64)
    with np.errstate(divide="ignore"):
        db = np.maximum(20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1))), DB_FLOOR)
    floor = float(np.percentile(db, REFINE_FLOOR_PCTL))
    peak = float(np.percentile(db, 95))
    thr = max(floor + REFINE_ABOVE_FLOOR_DB, peak - REFINE_BELOW_PEAK_DB)
    min_frames = max(1, int(round(REFINE_MIN_WORD_SEC / REFINE_FRAME_SEC)))

    out: list[Word] = []
    for w in words:
        a = int(np.floor(w.start / REFINE_FRAME_SEC))
        b = int(np.ceil(w.end / REFINE_FRAME_SEC))
        a, b = max(0, a), min(nframes, b)
        if b - a <= min_frames:
            out.append(w)
            continue
        loud = np.flatnonzero(db[a:b] > thr)
        if loud.size == 0:
            out.append(w)
            continue
        # Whisper attaches a pause to the *following* word, so a span often
        # reads: [tail of previous word][silence][this word]. If an internal
        # silent run is at least PAUSE_MIN long (shorter dips are stop
        # closures inside a word), the word starts after the last such run.
        quiet = db[a:b] <= thr
        min_gap = int(round(PAUSE_MIN / REFINE_FRAME_SEC))
        run_start, first_loud = None, int(loud[0])
        for i in range(first_loud, b - a):
            if quiet[i]:
                run_start = i if run_start is None else run_start
            else:
                if run_start is not None and i - run_start >= min_gap:
                    first_loud = i
                run_start = None
        na, nb = a + first_loud, a + int(loud[-1]) + 1
        if nb - na < min_frames:
            out.append(w)
            continue
        out.append(Word(w=w.w, start=r3(na * REFINE_FRAME_SEC), end=r3(nb * REFINE_FRAME_SEC)))
    return out


# =============================================================================
# sentence segmentation (§4.4)
# =============================================================================

def _split_on_gaps(buf: list[Word], gap: float) -> list[list[Word]]:
    out, cur = [], []
    for i, w in enumerate(buf):
        cur.append(w)
        nxt = buf[i + 1] if i + 1 < len(buf) else None
        if nxt is not None and (nxt.start - w.end) > gap:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _split_long_run(g: list[Word]) -> list[list[Word]]:
    """Split a dropped-punctuation run on its pauses: > 0.8 s first, and any
    piece still over SENTENCE_MAX_SEC on >= 0.5 s pauses."""
    out = []
    for piece in _split_on_gaps(g, SENTENCE_FALLBACK_GAP):
        if (piece[-1].end - piece[0].start) > SENTENCE_MAX_SEC:
            out.extend(_split_on_gaps(piece, SENTENCE_RUN_GAP - 1e-9))
        else:
            out.append(piece)
    return out


def segment_sentences(words: list[Word]) -> list[Sentence]:
    """Split on ASR terminal punctuation; fall back to gaps > 0.8 s if the
    transcript carries no terminal punctuation at all.

    Whisper also drops punctuation for *stretches* of an otherwise punctuated
    transcript, producing a 20–30 s "sentence". Any punctuated sentence longer
    than SENTENCE_MAX_SEC is treated as such a run and split on its pauses."""
    if not words:
        return []

    has_punct = any(SENTENCE_TERMINAL.search(w.w) for w in words)
    groups: list[list[Word]] = []
    buf: list[Word] = []
    for i, w in enumerate(words):
        buf.append(w)
        if has_punct:
            if SENTENCE_TERMINAL.search(w.w):
                groups.append(buf)
                buf = []
        else:
            nxt = words[i + 1] if i + 1 < len(words) else None
            if nxt is not None and (nxt.start - w.end) > SENTENCE_FALLBACK_GAP:
                groups.append(buf)
                buf = []
    if buf:
        groups.append(buf)

    final: list[list[Word]] = []
    for g in groups:
        if has_punct and (g[-1].end - g[0].start) > SENTENCE_MAX_SEC:
            final.extend(_split_long_run(g))
        else:
            final.append(g)

    return [Sentence(text=" ".join(w.w for w in g), start=r3(g[0].start), end=r3(g[-1].end))
            for g in final]


# =============================================================================
# pauses (§4.3)
# =============================================================================

def compute_pauses(words: list[Word], warnings: list[str]) -> Pauses:
    if len(words) < 2:
        warnings.append("pauses: fewer than 2 words — pause metrics not computed.")
        return Pauses()

    counts = {"micro": 0, "natural": 0, "long": 0, "dead_air": 0}
    gap_values: list[float] = []
    dead_air = []
    for i, g in _gaps(words):
        if g < PAUSE_MIN:
            continue
        gap_values.append(g)
        if g < PAUSE_NATURAL:
            counts["micro"] += 1
        elif g < PAUSE_LONG:
            counts["natural"] += 1
        elif g <= PAUSE_DEAD_AIR:
            counts["long"] += 1
        else:
            counts["dead_air"] += 1
            dead_air.append({
                "start": r3(words[i].end),
                "end": r3(words[i + 1].start),
                "duration": r3(g),
            })

    if not gap_values:
        return Pauses(counts=counts, median_gap_sec=None, p90_gap_sec=None,
                      dead_air_events=[])

    return Pauses(
        counts=counts,
        median_gap_sec=r2(statistics.median(gap_values)),
        p90_gap_sec=r2(_percentile(gap_values, 90)),
        dead_air_events=dead_air,
    )


# =============================================================================
# pace (§4.3)
# =============================================================================

def compute_pace(words: list[Word], duration_sec: float, warnings: list[str]) -> Pace:
    if not words:
        warnings.append("pace: no words — pace metrics not computed.")
        return Pace()

    n = len(words)
    span = words[-1].end - words[0].start
    long_pauses = sum(g for _, g in _gaps(words) if g > SPEAKING_TIME_PAUSE)
    speaking_time = span - long_pauses

    wpm_speaking = (n / speaking_time * 60.0) if speaking_time > 0 else None
    wpm_wall = (n / duration_sec * 60.0) if duration_sec > 0 else None
    if wpm_speaking is None:
        warnings.append("pace: zero speaking time — wpm_speaking not computed.")

    pace = Pace(wpm_speaking=r2(wpm_speaking), wpm_wall_clock=r2(wpm_wall))
    pace.fastest_run = _fastest_run(words)

    if duration_sec < MIN_DURATION_FOR_ROLLING:
        warnings.append(
            f"pace: clip shorter than {MIN_DURATION_FOR_ROLLING:.0f} s — "
            "rolling_wpm and pace_variance suppressed (insufficient windows)."
        )
        return pace

    # Rolling WPM: 15 s windows, 5 s hop. A word belongs to a window if its
    # midpoint falls inside it. Windows with no words report 0 WPM.
    starts = np.asarray([w.start for w in words])
    ends = np.asarray([w.end for w in words])
    mids = (starts + ends) / 2.0
    rolling = []
    t = 0.0
    while t + ROLLING_WINDOW_SEC <= duration_sec + 1e-9:
        c = int(np.sum((mids >= t) & (mids < t + ROLLING_WINDOW_SEC)))
        rolling.append({"t": r2(t), "wpm": r2(c / ROLLING_WINDOW_SEC * 60.0)})
        t += ROLLING_HOP_SEC
    if len(rolling) < 2:
        warnings.append("pace: fewer than 2 rolling windows — pace_variance suppressed.")
        pace.rolling_wpm = rolling
        return pace

    pace.rolling_wpm = rolling
    pace.pace_variance = r2(_stdev(r["wpm"] for r in rolling))

    # v2: 3 s windows, 1 s hop — the same word-midpoint rule as above.
    short = []
    t = 0.0
    while t + SHORT_WINDOW_SEC <= duration_sec + 1e-9:
        c = int(np.sum((mids >= t) & (mids < t + SHORT_WINDOW_SEC)))
        short.append({"t": r2(t), "wpm": r2(c / SHORT_WINDOW_SEC * 60.0)})
        t += SHORT_HOP_SEC
    if short:
        pace.rolling_wpm_3s = short
        top = max(short, key=lambda r: r["wpm"])    # first of equals: deterministic
        pace.peak_wpm_3s = {"t": top["t"], "wpm": top["wpm"]}
    return pace


def _fastest_run(words: list[Word]) -> Optional[dict]:
    """The fastest sustained stretch of speech.

    Slides a window of BURST_MIN_WORDS consecutive words over the transcript and
    keeps the one with the highest words / (first start → last end), then grows
    it word by word at either end while the rate stays at or above
    BURST_KEEP_FRACTION of that peak, so a burst reports its real extent. Pauses
    inside the window count as time, so a "burst" that is mostly silence cannot
    score high. Needs ≥ BURST_MIN_WORDS words and ≥ BURST_MIN_SEC seconds;
    returns None otherwise."""
    n = len(words)
    k = BURST_MIN_WORDS
    if n < k:
        return None
    best_i, best_wpm = None, 0.0
    for i in range(n - k + 1):
        span = words[i + k - 1].end - words[i].start
        if span < BURST_MIN_SEC:
            continue
        wpm = k / span * 60.0
        if wpm > best_wpm:                       # first of equals: deterministic
            best_i, best_wpm = i, wpm
    if best_i is None:
        return None
    lo, hi = best_i, best_i + k - 1
    floor_wpm = best_wpm * BURST_KEEP_FRACTION
    while True:
        grew = False
        for nlo, nhi in ((lo - 1, hi), (lo, hi + 1)):
            if nlo < 0 or nhi >= n:
                continue
            span = words[nhi].end - words[nlo].start
            if (nhi - nlo + 1) / span * 60.0 >= floor_wpm:
                lo, hi, grew = nlo, nhi, True
                break
        if not grew:
            break
    span = words[hi].end - words[lo].start
    return {"start": r3(words[lo].start), "end": r3(words[hi].end),
            "words": hi - lo + 1, "wpm": r2((hi - lo + 1) / span * 60.0)}


# =============================================================================
# fillers (§4.2)
# =============================================================================

_STRIP = re.compile(r"^[^\w]+|[^\w]+$")

# Primed Whisper writes the same sound several ways ("Umm,", "uhh", "hmmm").
# Fold them onto the lexicon so one filler is never missed or double counted.
_CANON = [
    (re.compile(r"^(?:u+m+|u+h+m+|e+h*m+|e+r+m+)$"), "um"),
    (re.compile(r"^u+h+$"), "uh"),
    (re.compile(r"^e+r+$"), "er"),
    (re.compile(r"^a+h+$"), "ah"),
    (re.compile(r"^h+m+$"), "hmm"),
    (re.compile(r"^m{2,}$"), "mm"),
]


def normalise_token(tok: str) -> str:
    """Lower-case, strip surrounding punctuation, fold disfluency spellings
    ("Umm," -> "um"). CrisperWhisper emits ``[UM]`` / ``[UH]`` — those
    normalise to ``um`` / ``uh`` naturally."""
    t = _STRIP.sub("", tok.lower())
    for pat, canon in _CANON:
        if pat.match(t):
            return canon
    return t


def _match_lexicon_idx(words: list[Word], lexicon: list[str]) -> list[tuple[str, int]]:
    """Word-boundary regex match over the normalised token stream. Multi-word
    entries match across adjacent tokens. Returns (entry, index of first token),
    longest entries first, then in stream order."""
    toks = [normalise_token(w.w) for w in words]
    text_parts, offsets = [], []
    pos = 0
    for i, t in enumerate(toks):
        offsets.append(pos)
        text_parts.append(t)
        pos += len(t) + 1
    text = " ".join(text_parts)
    starts_at = {o: i for i, o in enumerate(offsets)}
    hits: list[tuple[str, int]] = []
    # Longest entries first so "you know" is not shadowed by anything shorter.
    for entry in sorted(lexicon, key=len, reverse=True):
        pat = re.compile(r"\b" + re.escape(entry) + r"\b")
        for m in pat.finditer(text):
            idx = starts_at.get(m.start())
            if idx is None:      # matched mid-token; cannot happen with \b, guard anyway
                continue
            hits.append((entry, idx))
    return hits


def _match_lexicon(words: list[Word], lexicon: list[str]) -> tuple[dict[str, int], list[dict]]:
    """(by_token, occurrences) over every hit — the v1 contract, kept for callers."""
    hits = _match_lexicon_idx(words, lexicon)
    by_token = {tok: 0 for tok in lexicon}
    occurrences = []
    for entry, idx in hits:
        by_token[entry] += 1
        occurrences.append({"token": entry, "t": r3(words[idx].start)})
    occurrences.sort(key=lambda o: (o["t"], o["token"]))
    return {k: v for k, v in by_token.items() if v > 0}, occurrences


def _starts_unit(words: list[Word], idx: int) -> bool:
    """True if word idx opens a new sentence/unit: the first word, after terminal
    punctuation, after a real pause, or straight after a disfluency filler."""
    if idx == 0:
        return True
    prev = words[idx - 1]
    if SENTENCE_START_PUNCT.search(prev.w):
        return True
    if words[idx].start - prev.end >= DISCOURSE_PAUSE_BEFORE:
        return True
    return normalise_token(prev.w) in DISFLUENCY_TOKENS


def _is_discourse_use(words: list[Word], idx: int, token: str) -> bool:
    """Is an ambiguous word (so/like/right/okay) acting as a discourse marker?

    "so": only when it opens a unit. ", so the number was wrong" is a
    conjunction, and "say so" is a pronoun — neither is a filler.
    "like"/"right"/"okay": also when set off by a comma ("it was, like, huge")."""
    if token == "so" and idx > 0 and CLAUSE_BREAK_PUNCT.search(words[idx - 1].w) \
            and normalise_token(words[idx - 1].w) not in DISFLUENCY_TOKENS:
        return False          # "simple, [pause] so the whole…": a conjunction, however long the pause
    if _starts_unit(words, idx):
        return True
    if token == "so":
        return False
    prev_raw = words[idx - 1].w
    return bool(CLAUSE_BREAK_PUNCT.search(prev_raw) or CLAUSE_BREAK_PUNCT.search(words[idx].w))


# --- acoustic helpers for filler checks -------------------------------------

def _frame_db_10ms(y: np.ndarray) -> np.ndarray:
    """Mean-power dBFS per non-overlapping 10 ms frame (floored)."""
    n = int(SR * GAP_FRAME_SEC)
    nframes = len(y) // n
    if nframes == 0:
        return np.zeros(0)
    fr = y[: nframes * n].reshape(nframes, n).astype(np.float64)
    return np.maximum(10.0 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12), DB_FLOOR)


def _asr_filler_audible(db: np.ndarray, floor: float, w: Word) -> bool:
    """Does the audio show any activity where the ASR says a filler is? Whisper
    timestamps are loose, hence the padding. Guards against prompt-induced
    hallucination (a primed model can write an "um" over silence)."""
    a = max(0, int((w.start - ASR_FILLER_SUPPORT_PAD_SEC) / GAP_FRAME_SEC))
    b = min(db.size, int(np.ceil((w.end + ASR_FILLER_SUPPORT_PAD_SEC) / GAP_FRAME_SEC)))
    if b <= a:
        return False
    return bool(np.max(db[a:b]) > floor + ASR_FILLER_SUPPORT_MARGIN_DB)


def find_gap_filler_candidates(y: np.ndarray, words: list[Word],
                               f0: Optional[np.ndarray], f0_times: Optional[np.ndarray],
                               asr_filler_times: list[float]) -> list[dict]:
    """Voiced, level, sustained sounds inside inter-word gaps — fillers the ASR dropped.

    A candidate must (all measured): sit in a gap ≥ GAP_CAND_MIN_GAP between
    words; be audible (≥ 12 dB above the noise floor) for 0.20–0.80 s; hold a
    steady level (std ≤ 4 dB: a held "mmm/uhh", not a decaying word tail or a
    consonant burst); be at least ~speech level − 12 dB (so faint background
    speech is ignored); and be ≥ 70 % voiced per pyin (so breaths and clicks
    are ignored). It must not sit within 0.5 s of an ASR-reported filler.

    These are CANDIDATES, never added to the filler total: the interpreting model
    confirms them against the transcript. Precision was chosen over recall — see
    GAP_MIN_SEPARATION_SEC."""
    if y.size == 0 or len(words) < 2 or f0 is None or f0_times is None:
        return []
    db = _frame_db_10ms(y)
    if db.size == 0:
        return []
    floor = float(np.percentile(db, REFINE_FLOOR_PCTL))
    active_thr = floor + GAP_ACTIVE_ABOVE_FLOOR_DB
    inside = np.zeros(db.size, dtype=bool)
    for w in words:
        inside[max(0, int(w.start / GAP_FRAME_SEC)): min(db.size, int(np.ceil(w.end / GAP_FRAME_SEC)))] = True
    ref_frames = db[inside & (db > active_thr)]
    if ref_frames.size < 10:
        return []
    speech_ref = float(np.median(ref_frames))
    # 30 ms moving power mean: a 110 Hz voice is ~1 period per 10 ms frame, which
    # makes raw 10 ms levels flicker; smoothing measures the held level instead.
    lin = 10.0 ** (db / 10.0)
    kernel = np.ones(3) / 3.0
    smooth = 10.0 * np.log10(np.maximum(np.convolve(lin, kernel, mode="same"), 1e-12))
    voiced = np.isfinite(f0)

    out: list[dict] = []
    for i in range(len(words) - 1):
        a, b = words[i].end, words[i + 1].start
        if b - a < GAP_CAND_MIN_GAP:
            continue
        ia, ib = int(np.ceil(a / GAP_FRAME_SEC)), min(db.size, int(b / GAP_FRAME_SEC))
        if ib - ia < int(GAP_MIN_RUN_SEC / GAP_FRAME_SEC):
            continue
        act = db[ia:ib] > active_thr
        # runs of active frames, bridging dips shorter than GAP_MERGE_DIP_FRAMES
        runs, start, quiet = [], None, 0
        for k, v in enumerate(act):
            if v:
                if start is None:
                    start = k
                quiet = 0
            elif start is not None:
                quiet += 1
                if quiet > GAP_MERGE_DIP_FRAMES:
                    runs.append((start, k - quiet + 1))
                    start, quiet = None, 0
        if start is not None:
            runs.append((start, len(act) - quiet))
        for s0, e0 in runs:
            dur = (e0 - s0) * GAP_FRAME_SEC
            if dur < GAP_MIN_RUN_SEC or dur > GAP_MAX_RUN_SEC:
                continue
            if s0 * GAP_FRAME_SEC < GAP_MIN_SEPARATION_SEC \
                    or (len(act) - e0) * GAP_FRAME_SEC < GAP_MIN_SEPARATION_SEC:
                continue     # touches a neighbouring word: that word's tail/onset, not a filler
            seg = smooth[ia + s0: ia + e0]
            t0, t1 = (ia + s0) * GAP_FRAME_SEC, (ia + e0) * GAP_FRAME_SEC
            if float(np.std(seg)) > GAP_PLATEAU_STD_DB:
                continue
            mean_db = float(10.0 * np.log10(np.mean(10.0 ** (db[ia + s0: ia + e0] / 10.0))))
            if mean_db < speech_ref - GAP_REL_LEVEL_DB:
                continue
            sel = (f0_times >= t0) & (f0_times < t1)
            if not np.any(sel):
                continue
            vfrac = float(np.mean(voiced[sel]))
            if vfrac < GAP_MIN_VOICED:
                continue
            if any(abs(t - 0.5 * (t0 + t1)) <= GAP_NEAR_ASR_FILLER_SEC + dur / 2 for t in asr_filler_times):
                continue
            medium = (float(np.std(seg)) <= GAP_PLATEAU_STD_MEDIUM_DB
                      and vfrac >= GAP_MIN_VOICED_MEDIUM and dur >= 0.25)
            out.append({
                "t": r3(t0), "end": r3(t1), "duration": r2(dur),
                "mean_db": r2(mean_db), "voiced_fraction": r2(vfrac),
                "confidence": "medium" if medium else "low",
                "between": [words[i].w, words[i + 1].w],
            })
    return out


def compute_fillers(words: list[Word], duration_sec: float, language: Optional[str],
                    warnings: list[str], y: Optional[np.ndarray] = None,
                    f0: Optional[np.ndarray] = None,
                    f0_times: Optional[np.ndarray] = None) -> Fillers:
    """Disfluency and discourse-marker counts.

    Called with only the transcript (v1 signature) it counts lexicon hits. With
    the waveform (and pyin f0) it additionally (a) drops ASR-reported fillers
    that have no audible activity, and (b) lists acoustic gap candidates."""
    if language != "en":
        warnings.append(
            f"fillers: detected language '{language}' is not English — the filler "
            "lexicon is English-only, so filler counts are null."
        )
        return Fillers()
    if not words:
        warnings.append("fillers: no words — filler metrics not computed.")
        return Fillers()

    minutes = duration_sec / 60.0 if duration_sec > 0 else None

    def klass(by_token, occ, **extra):
        total = sum(by_token.values())
        return FillerClass(total=total,
                           per_minute=r2(total / minutes) if minutes else None,
                           by_token=by_token, occurrences=occ, **extra)

    # --- disfluency ---------------------------------------------------------
    hits = _match_lexicon_idx(words, DISFLUENCY_TOKENS)
    kept, unsupported = [], []
    db10 = floor = None
    if y is not None and y.size:
        db10 = _frame_db_10ms(y)
        if db10.size:
            floor = float(np.percentile(db10, REFINE_FLOOR_PCTL))
    for entry, idx in sorted(hits, key=lambda h: (words[h[1]].start, h[0])):
        ev = {"token": entry, "t": r3(words[idx].start)}
        if floor is not None and not _asr_filler_audible(db10, floor, words[idx]):
            unsupported.append(ev)
        else:
            kept.append(ev)
    by_token: dict[str, int] = {}
    for ev in kept:
        by_token[ev["token"]] = by_token.get(ev["token"], 0) + 1
    if unsupported:
        warnings.append(
            f"fillers: {len(unsupported)} ASR-reported filler(s) have no audible activity at "
            "their timestamps and were excluded (possible hallucination from prompt priming): "
            + ", ".join(f"{e['token']}@{e['t']}s" for e in unsupported))

    candidates = None
    if y is not None:
        candidates = find_gap_filler_candidates(y, words, f0, f0_times,
                                                [e["t"] for e in kept])
    disfluency = klass(by_token, kept, candidates=candidates,
                       unsupported_by_audio=unsupported if y is not None else None)

    # --- discourse markers ----------------------------------------------------
    dhits = _match_lexicon_idx(words, DISCOURSE_TOKENS)
    d_by: dict[str, int] = {}
    d_occ: list[dict] = []
    not_counted: dict[str, int] = {}
    for entry, idx in dhits:
        if entry in AMBIGUOUS_DISCOURSE and not _is_discourse_use(words, idx, entry):
            not_counted[entry] = not_counted.get(entry, 0) + 1
            continue
        d_by[entry] = d_by.get(entry, 0) + 1
        d_occ.append({"token": entry, "t": r3(words[idx].start)})
    d_occ.sort(key=lambda o: (o["t"], o["token"]))
    discourse = klass(d_by, d_occ, not_counted=not_counted)

    return Fillers(disfluency=disfluency, discourse_marker=discourse)


# =============================================================================
# restarts / repeats
# =============================================================================

def compute_restarts(words: list[Word], duration_sec: float, warnings: list[str]) -> Restarts:
    """Two measured classes of self-interruption, from the token stream:

    * ``repeat``  — an n-gram (1–3 tokens) said twice in immediate succession:
      "not not", "available available", "the plumber the plumber".
    * ``restart`` — X · Y · X with a single intervening token, where the
      second X begins after a pause of at least PAUSE_MIN: "that the … that".
      The pause is what separates an abandoned start from an idiom ("day by
      day" flows). X may not be an article/conjunction (RESTART_EXCLUDE).

    Whisper tends to de-duplicate repeats on its own, so these counts are a
    floor, like the filler counts."""
    if not words:
        warnings.append("restarts: no words — restart metrics not computed.")
        return Restarts()

    toks = [normalise_token(w.w) for w in words]
    n = len(toks)
    occ: list[dict] = []
    used = [False] * n     # tokens already inside a reported event

    # repeats: longest n-gram first so "the plumber the plumber" is one event
    for k in range(REPEAT_MAX_NGRAM, 0, -1):
        i = 0
        while i + 2 * k <= n:
            a, b = toks[i:i + k], toks[i + k:i + 2 * k]
            # v2: "…say so. So, the next…" is two sentences, not a repeat
            across_sentence = bool(SENTENCE_START_PUNCT.search(words[i + k - 1].w))
            if a == b and all(a) and not across_sentence and not any(used[i:i + 2 * k]):
                occ.append({"type": "repeat",
                            "text": " ".join(words[j].w for j in range(i, i + 2 * k)),
                            "t": r3(words[i].start)})
                for j in range(i, i + 2 * k):
                    used[j] = True
                i += 2 * k
            else:
                i += 1

    # restarts: X Y X with a real pause before the second X
    for i in range(n):
        if used[i] or not toks[i] or toks[i] in RESTART_EXCLUDE:
            continue
        for m in range(1, RESTART_MAX_INTERVENING + 1):
            j = i + m + 1
            if j >= n or used[j]:
                continue
            if toks[j] == toks[i] and toks[i] not in toks[i + 1:j]:
                gap = words[j].start - words[j - 1].end
                if gap >= RESTART_MIN_GAP:
                    occ.append({"type": "restart",
                                "text": " ".join(words[q].w for q in range(i, j + 1)),
                                "t": r3(words[i].start)})
                    for q in range(i, j + 1):
                        used[q] = True
                    break

    occ.sort(key=lambda o: o["t"])
    by_type = {"repeat": sum(o["type"] == "repeat" for o in occ),
               "restart": sum(o["type"] == "restart" for o in occ)}
    minutes = duration_sec / 60.0 if duration_sec > 0 else None
    return Restarts(total=len(occ),
                    per_minute=r2(len(occ) / minutes) if minutes else None,
                    by_type=by_type, occurrences=occ,
                    candidates=_restart_candidates(words, toks, used))


def _restart_candidates(words: list[Word], toks: list[str], used: list[bool]) -> list[dict]:
    """v2: self-corrections the counted classes cannot safely confirm.

    * ``determiner_repeat`` — "the benchmark, the test": DET · W · DET · W2.
      v1 skipped articles entirely because they sit on both sides of
      unpunctuated sentence boundaries. Enumerations ("the GPU, the driver, the
      precision and the path") have the same shape, so a determiner that recurs
      3+ times nearby, or sits next to and/or, is treated as a list and dropped,
      and so is one whose first noun ends a sentence (terminal punctuation).
    * ``word_swap`` — "uh this that is…": two different pronouns/demonstratives
      back to back, where the first was abandoned. Only reported with evidence:
      a disfluency filler right before, or a real pause between them.
    * ``fragment`` — a token the ASR itself marked as cut off ("th-", "this—").

    All are CANDIDATES with a confidence and a reason; none is counted in
    ``restarts.total``. The interpreting model confirms them against the quote."""
    n = len(toks)
    out: list[dict] = []

    def quote(i: int, j: int) -> str:
        return " ".join(words[q].w for q in range(i, j + 1))

    for i in range(n - 2):
        t = toks[i]
        j = i + 2
        if t in CAND_DETERMINERS and toks[j] == t and toks[i + 1] \
                and toks[i + 1] not in CAND_DETERMINERS and toks[i + 1] not in ("and", "or") \
                and not used[i] and not used[j] \
                and not SENTENCE_START_PUNCT.search(words[i + 1].w):
            lo, hi = max(0, i - CAND_LIST_WINDOW), min(n, j + CAND_LIST_WINDOW + 1)
            window = toks[lo:hi]
            if window.count(t) >= CAND_LIST_MIN_REPEATS or "and" in toks[j - 1:j + 3] or "or" in toks[j - 1:j + 3]:
                continue
            gap = words[j].start - words[i + 1].end
            filler_before = i > 0 and toks[i - 1] in DISFLUENCY_TOKENS
            out.append({
                "type": "determiner_repeat", "text": quote(i, j + 1 if j + 1 < n else j),
                "t": r3(words[i].start),
                "confidence": "medium" if (gap >= PAUSE_MIN or filler_before) else "low",
                "reason": f"'{t} {toks[i + 1]}' restarted as '{t} …'; not part of a list"
                          + (f" (pause {gap:.2f} s before the restart)" if gap >= PAUSE_MIN else ""),
            })

    for i in range(n - 1):
        a, b = toks[i], toks[i + 1]
        # "that" is only a swap target for "this" ("this … that"); after any other
        # pronoun it is the ordinary complementizer ("I told you that he left").
        if a in CAND_SWAP_FIRST and b in CAND_SWAP_SECOND and a != b \
                and (b != "that" or a == "this") \
                and (a, b) not in CAND_SWAP_FLUENT_PAIRS and not used[i] and not used[i + 1] \
                and not SENTENCE_START_PUNCT.search(words[i].w):
            filler_before = i > 0 and toks[i - 1] in DISFLUENCY_TOKENS
            gap = words[i + 1].start - words[i].end
            if not (filler_before or gap >= CAND_SWAP_MIN_GAP):
                continue
            out.append({
                "type": "word_swap", "text": quote(i, min(i + 2, n - 1)), "t": r3(words[i].start),
                "confidence": "medium" if filler_before else "low",
                "reason": f"'{a}' abandoned for '{b}'"
                          + (" right after a filler" if filler_before else f" after a {gap:.2f} s pause"),
            })

    for i in range(n - 1):
        raw = words[i].w
        if re.search(r"[A-Za-z][-–—]$", raw) and not used[i]:
            out.append({"type": "fragment", "text": quote(i, i + 1), "t": r3(words[i].start),
                        "confidence": "medium",
                        "reason": "ASR marked the word as cut off"})

    out.sort(key=lambda o: (o["t"], o["type"]))
    return out


# =============================================================================
# pitch (§4.3, §6.2, §6.4)
# =============================================================================

def compute_pitch(y: np.ndarray, warnings: list[str]) -> tuple[Pitch, Optional[np.ndarray], Optional[np.ndarray]]:
    """Returns (Pitch, f0_per_frame (nan when unvoiced), frame_times)."""
    import librosa

    if y.size < PITCH_FRAME:
        warnings.append("pitch: audio too short for a single analysis frame.")
        return Pitch(), None, None

    f0, voiced_flag, _ = librosa.pyin(
        y.astype(np.float32),
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=SR,
        frame_length=PITCH_FRAME,
        hop_length=PITCH_HOP,
        fill_na=np.nan,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=SR, hop_length=PITCH_HOP)
    voiced = f0[voiced_flag & np.isfinite(f0)]
    voiced_fraction = float(np.mean(voiced_flag)) if len(voiced_flag) else 0.0

    if voiced.size == 0:
        warnings.append("pitch: no voiced frames detected — f0 metrics are null.")
        return Pitch(voiced_fraction=r2(voiced_fraction)), f0, times

    if voiced_fraction < MIN_VOICED_FRACTION:
        warnings.append(
            f"pitch: voiced fraction is {voiced_fraction:.2f} (< {MIN_VOICED_FRACTION}) — "
            "music, heavy background noise or mostly silence; all metrics are unreliable."
        )

    st = hz_to_semitones(voiced)
    pitch = Pitch(
        f0_median_hz=r2(float(np.median(voiced))),
        f0_semitone_stdev=r2(_stdev(st)) if voiced.size >= 2 else None,
        voiced_fraction=r2(voiced_fraction),
    )
    return pitch, f0, times


def detect_multi_speaker(f0: Optional[np.ndarray], times: Optional[np.ndarray],
                         warnings: list[str]) -> bool:
    """Cheap heuristic (§6.4): median f0 per 5 s window; flag if the window
    medians split into two well-populated clusters > 4 semitones apart.

    Deterministic 2-means seeded at the 25th/75th percentiles."""
    if f0 is None or times is None or len(f0) == 0:
        return False
    total = float(times[-1]) if len(times) else 0.0
    medians = []
    t = 0.0
    while t + MULTI_SPK_WINDOW_SEC <= total + 1e-9:
        sel = (times >= t) & (times < t + MULTI_SPK_WINDOW_SEC) & np.isfinite(f0)
        if int(np.sum(sel)) >= MULTI_SPK_MIN_VOICED_FRAMES:
            medians.append(float(np.median(hz_to_semitones(f0[sel]))))
        t += MULTI_SPK_WINDOW_SEC
    if len(medians) < MULTI_SPK_MIN_WINDOWS:
        return False

    x = np.asarray(medians)
    c = np.array([np.percentile(x, 25), np.percentile(x, 75)])
    for _ in range(50):
        lab = np.abs(x[:, None] - c[None, :]).argmin(axis=1)
        new = np.array([x[lab == k].mean() if np.any(lab == k) else c[k] for k in (0, 1)])
        if np.allclose(new, c):
            break
        c = new
    lab = np.abs(x[:, None] - c[None, :]).argmin(axis=1)
    share = np.array([np.mean(lab == k) for k in (0, 1)])
    gap = abs(c[1] - c[0])
    spread = max(
        (np.std(x[lab == k]) if np.sum(lab == k) > 1 else 0.0) for k in (0, 1)
    )
    bimodal = (
        gap > MULTI_SPK_GAP_SEMITONES
        and share.min() >= MULTI_SPK_MIN_SHARE
        and spread < gap / 2.0
    )
    if bimodal:
        warnings.append(
            "Multiple speakers may be present — metrics assume a single speaker. "
            f"(5 s pitch medians split into two clusters {gap:.1f} semitones apart, "
            f"shares {share[0]:.0%}/{share[1]:.0%}.)"
        )
    return bool(bimodal)


# =============================================================================
# energy (§4.3)
# =============================================================================

def _frame_db(y: np.ndarray) -> np.ndarray:
    """RMS per non-overlapping 100 ms frame, in dBFS (floored)."""
    n = int(SR * ENERGY_FRAME_SEC)
    nframes = len(y) // n
    if nframes == 0:
        return np.zeros(0)
    frames = y[: nframes * n].reshape(nframes, n).astype(np.float64)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(rms)
    return np.maximum(db, DB_FLOOR)


def has_audible_content(y: np.ndarray) -> bool:
    """True if any 100 ms frame rises above the digital-silence floor."""
    db = _frame_db(y)
    return bool(db.size) and bool(np.any(db > SPEECH_MIN_DB))


def _speech_mask(db: np.ndarray, words: list[Word]) -> np.ndarray:
    """Boolean per 100 ms frame: overlaps a word span AND is not digital
    silence. Whisper word spans are coarse; without the level check, silent
    frames inside a span would dominate the speech-only statistics."""
    nframes = db.size
    mask = np.zeros(nframes, dtype=bool)
    for w in words:
        a = int(np.floor(w.start / ENERGY_FRAME_SEC))
        b = int(np.ceil(w.end / ENERGY_FRAME_SEC))
        mask[max(0, a): min(nframes, b)] = True
    return mask & (db > SPEECH_MIN_DB)


def compute_energy(y: np.ndarray, words: list[Word], sentences: list[Sentence],
                   warnings: list[str]) -> Energy:
    db = _frame_db(y)
    if db.size == 0:
        warnings.append("energy: audio too short for a single 100 ms frame.")
        return Energy()

    fps = int(round(1.0 / ENERGY_FRAME_SEC))  # frames per second = 10

    # 1 Hz series: average *power* per second, then convert to dB.
    lin = 10.0 ** (db / 20.0)
    nsec = int(np.ceil(db.size / fps))
    series = []
    for s in range(nsec):
        seg = lin[s * fps:(s + 1) * fps]
        series.append(r2(max(DB_FLOOR, 20.0 * np.log10(np.sqrt(np.mean(seg ** 2))))))

    energy = Energy(series_1hz=series)

    if not words:
        warnings.append("energy: no words — energy_stdev_db, loudest/quietest windows and "
                        "trailing-off are computed over speech only and are null.")
        return energy

    speech = _speech_mask(db, words)
    if speech.sum() >= 2:
        energy.energy_stdev_db = r2(_stdev(db[speech]))
    else:
        warnings.append("energy: fewer than 2 speech frames — energy_stdev_db null.")

    # Loudest / quietest 5 s window (1 s hop), ranked only among windows that
    # are at least 50 % speech so silences do not win "quietest".
    wlen = int(ENERGY_WINDOW_SEC * fps)
    best_q, best_l = None, None
    for start in range(0, db.size - wlen + 1, fps):
        seg = speech[start:start + wlen]
        if seg.mean() < ENERGY_WINDOW_MIN_SPEECH:
            continue
        m = float(np.mean(db[start:start + wlen][seg]))   # mean over speech frames
        entry = {"start": r2(start / fps), "end": r2((start + wlen) / fps), "mean_db": r2(m)}
        if best_q is None or m < best_q["mean_db"]:
            best_q = entry
        if best_l is None or m > best_l["mean_db"]:
            best_l = entry
    if best_q is None:
        warnings.append("energy: no 5 s window with ≥50 % speech — loudest/quietest windows null.")
    energy.quietest_window = best_q
    energy.loudest_window = best_l

    # Trailing-off: a sentence is flagged if EITHER the slope of dB over its final
    # 20 % is steeper than TRAILING_SLOPE_DB_PER_SEC (a sharp drop at the very end)
    # OR its last third is ≥ TRAILING_DROP_DB quieter than its first third (a
    # sustained fade, which the slope test misses: a 9 dB fade over 1 s is only
    # ~ -4.7 dB/s).
    considered, trailing = 0, 0
    floor100 = float(np.percentile(db, REFINE_FLOOR_PCTL))
    for si, s in enumerate(sentences):
        a = int(np.floor(s.start / ENERGY_FRAME_SEC))
        b = int(np.ceil(s.end / ENERGY_FRAME_SEC))
        if si == len(sentences) - 1:
            b = _extend_final_end(db, speech, b, floor100)
        tail_len = int(np.floor((b - a) * TRAILING_TAIL_FRACTION))
        if tail_len < TRAILING_MIN_TAIL_FRAMES:
            continue
        tail = db[max(0, b - tail_len): min(db.size, b)]
        if tail.size < TRAILING_MIN_TAIL_FRAMES:
            continue
        x = np.arange(tail.size) * ENERGY_FRAME_SEC
        slope = float(np.polyfit(x, tail, 1)[0])
        considered += 1
        third = _third_levels(db, speech, a, b)
        if slope < TRAILING_SLOPE_DB_PER_SEC or (third is not None and third[2] >= TRAILING_DROP_DB):
            trailing += 1
    if considered == 0:
        warnings.append("energy: no sentence long enough (≥ 2 s) to measure trailing-off.")
    else:
        energy.trailing_off_sentence_fraction = r2(trailing / considered)

    # Explicit closing-sentence fade: the last sentence, whatever its length
    # (as long as each third holds ≥ 0.3 s of speech).
    if sentences:
        last = sentences[-1]
        a = int(np.floor(last.start / ENERGY_FRAME_SEC))
        b = _extend_final_end(db, speech, int(np.ceil(last.end / ENERGY_FRAME_SEC)), floor100)
        third = _third_levels(db, speech, a, b)
        if third is None:
            warnings.append("energy: closing sentence too short or too quiet to compare its "
                            "first and last thirds — closing_sentence is null.")
        else:
            first_db, last_db, drop = third
            energy.closing_sentence = {
                "start": r2(last.start), "end": r2(b * ENERGY_FRAME_SEC),
                "first_third_db": r2(first_db), "last_third_db": r2(last_db),
                "drop_db": r2(drop), "trailing_off": bool(drop >= TRAILING_DROP_DB),
            }
    return energy


def _extend_final_end(db: np.ndarray, speech: np.ndarray, b: int, floor: float) -> int:
    """Extend the final sentence's end frame over audio that is still clearly above
    the noise floor (the ASR's last word end is early), marking those frames as
    speech so the fade comparison includes them. Capped; never past the file."""
    cap = int(TRAILING_EXTEND_MAX_SEC / ENERGY_FRAME_SEC)
    start = b
    while b < db.size and (b - start) < cap and db[b] > floor + TRAILING_EXTEND_ABOVE_FLOOR_DB:
        b += 1
    if b > start:
        speech[start:b] = db[start:b] > SPEECH_MIN_DB
    return b


def _third_levels(db: np.ndarray, speech: np.ndarray, a: int, b: int):
    """(first-third dB, last-third dB, drop) of frames [a, b), power-averaged over
    speech frames only, or None when either third has < TRAILING_MIN_THIRD_FRAMES."""
    a, b = max(0, a), min(db.size, b)
    n = b - a
    if n < 3 * TRAILING_MIN_THIRD_FRAMES:
        return None
    t1, t2 = a + n // 3, b - n // 3
    f = db[a:t1][speech[a:t1]]
    l = db[t2:b][speech[t2:b]]
    if f.size < TRAILING_MIN_THIRD_FRAMES or l.size < TRAILING_MIN_THIRD_FRAMES:
        return None

    def power_db(x: np.ndarray) -> float:
        return float(10.0 * np.log10(np.mean(10.0 ** (x / 10.0))))

    pf, pl = power_db(f), power_db(l)
    return pf, pl, pf - pl
