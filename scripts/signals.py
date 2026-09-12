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

# --- restarts ---------------------------------------------------------------
REPEAT_MAX_NGRAM = 3              # "not not", "the plumber the plumber", up to 3-grams
RESTART_MAX_INTERVENING = 1       # X [1 token] X
RESTART_MIN_GAP = PAUSE_MIN       # the re-attempt must come after a real pause
# Articles/conjunctions sit on both sides of unpunctuated sentence boundaries
# ("…the agent offered | the only signal…"); a restart on them is still caught
# by the immediate-repeat class ("the the").
RESTART_EXCLUDE = {"a", "an", "the", "and", "or", "of", "to"}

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
    return pace


# =============================================================================
# fillers (§4.2)
# =============================================================================

_STRIP = re.compile(r"^[^\w]+|[^\w]+$")


def normalise_token(tok: str) -> str:
    """Lower-case, strip surrounding punctuation. CrisperWhisper emits ``[UM]``
    / ``[UH]`` — those normalise to ``um`` / ``uh`` naturally."""
    return _STRIP.sub("", tok.lower())


def _match_lexicon(words: list[Word], lexicon: list[str]) -> tuple[dict[str, int], list[dict]]:
    """Word-boundary regex match over the normalised token stream. Multi-word
    entries match across adjacent tokens. Returns (by_token, occurrences)."""
    toks = [normalise_token(w.w) for w in words]
    # Build the joined text and a char-offset → token-index map.
    text_parts, offsets = [], []
    pos = 0
    for i, t in enumerate(toks):
        offsets.append(pos)
        text_parts.append(t)
        pos += len(t) + 1
    text = " ".join(text_parts)
    starts_at = {o: i for i, o in enumerate(offsets)}

    by_token = {tok: 0 for tok in lexicon}
    occurrences = []
    # Longest entries first so "you know" is not shadowed by anything shorter.
    for entry in sorted(lexicon, key=len, reverse=True):
        pat = re.compile(r"\b" + re.escape(entry) + r"\b")
        for m in pat.finditer(text):
            idx = starts_at.get(m.start())
            if idx is None:      # matched mid-token; cannot happen with \b, guard anyway
                continue
            by_token[entry] += 1
            occurrences.append({"token": entry, "t": r3(words[idx].start)})
    occurrences.sort(key=lambda o: (o["t"], o["token"]))
    by_token = {k: v for k, v in by_token.items() if v > 0}
    return by_token, occurrences


def compute_fillers(words: list[Word], duration_sec: float, language: Optional[str],
                    warnings: list[str]) -> Fillers:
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

    def build(lexicon):
        by_token, occ = _match_lexicon(words, lexicon)
        total = sum(by_token.values())
        return FillerClass(
            total=total,
            per_minute=r2(total / minutes) if minutes else None,
            by_token=by_token,
            occurrences=occ,
        )

    return Fillers(disfluency=build(DISFLUENCY_TOKENS),
                   discourse_marker=build(DISCOURSE_TOKENS))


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
            if a == b and all(a) and not any(used[i:i + 2 * k]):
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
                    by_type=by_type, occurrences=occ)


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

    # Trailing-off: slope of dB over the final 20 % of each sentence.
    considered, trailing = 0, 0
    for s in sentences:
        a = int(np.floor(s.start / ENERGY_FRAME_SEC))
        b = int(np.ceil(s.end / ENERGY_FRAME_SEC))
        tail_len = int(np.floor((b - a) * TRAILING_TAIL_FRACTION))
        if tail_len < TRAILING_MIN_TAIL_FRAMES:
            continue
        tail = db[max(0, b - tail_len): min(db.size, b)]
        if tail.size < TRAILING_MIN_TAIL_FRAMES:
            continue
        x = np.arange(tail.size) * ENERGY_FRAME_SEC
        slope = float(np.polyfit(x, tail, 1)[0])
        considered += 1
        if slope < TRAILING_SLOPE_DB_PER_SEC:
            trailing += 1
    if considered == 0:
        warnings.append("energy: no sentence long enough (≥ 2 s) to measure trailing-off.")
    else:
        energy.trailing_off_sentence_fraction = r2(trailing / considered)
    return energy
