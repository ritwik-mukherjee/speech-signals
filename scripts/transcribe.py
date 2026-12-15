"""Verbatim-leaning ASR with word timestamps (spec §3.1, §4.2).

Path A (default): faster-whisper large-v3 with settings chosen to *preserve*
disfluencies rather than smooth them. Licence MIT.

A verbatim path (CrisperWhisper, CC-BY-NC-4.0) is planned but not shipped —
see README → Roadmap. ``filler_detection_confidence`` is reserved to carry
``"verbatim"`` when it lands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from schema import Word, r3

PATH_A_LICENCE = "MIT"

# v2: disfluency priming. Whisper is trained toward *intended* text and drops
# "um"/"uh" unless the decoder has been shown that this speaker produces them.
# A short initial_prompt written in disfluent style is the standard remedy. It
# deliberately contains NO topic words (so it cannot bias content) and only the
# fillers we want kept. Measured on the benchmark clip: 3/6 -> 5/6 fillers
# (see runs/claude-ear-v2-results.md). Because a prompt can also induce
# hallucinated fillers, extract.py reports every ASR-reported filler together
# with whether the audio supports it (signals.compute_fillers).
DISFLUENT_PROMPT = "Umm, let me think. Hmm. Uh, okay, so, um, yeah."
PRIMING_NONE = "none"
PRIMING_DISFLUENT = "disfluent-v1"

# Whisper's own hallucination filter (same defaults as openai-whisper):
# a segment is discarded when the model itself says it is probably not speech
# AND its log-probability is poor, or when it is a repetition loop.
NO_SPEECH_THRESHOLD = 0.6
LOGPROB_THRESHOLD = -1.0
COMPRESSION_RATIO_THRESHOLD = 2.4
LOW_LANGUAGE_CONFIDENCE = 0.5


@dataclass
class ASRResult:
    words: list[Word]
    text: str
    language: Optional[str]
    model_name: str
    licence: str
    filler_detection_confidence: str  # "partial" | "verbatim"
    language_probability: Optional[float] = None
    warnings: list[str] = field(default_factory=list)
    priming: str = PRIMING_NONE          # which initial_prompt was used


def _pick_device() -> tuple[str, str]:
    """(device, compute_type). CUDA if ctranslate2 can see a GPU, else CPU int8."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


# =============================================================================
# Path A — faster-whisper
# =============================================================================

def transcribe_faster_whisper(wav_path: str, model_size: str = "large-v3",
                              log=print, prime: bool = True,
                              initial_prompt: Optional[str] = None) -> ASRResult:
    from faster_whisper import WhisperModel

    device, compute_type = _pick_device()
    log(f"[asr] loading faster-whisper {model_size} on {device} ({compute_type})…")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    if initial_prompt is not None:
        prompt, priming = initial_prompt, "custom"
    elif prime:
        prompt, priming = DISFLUENT_PROMPT, PRIMING_DISFLUENT
    else:
        prompt, priming = None, PRIMING_NONE

    segments, info = model.transcribe(
        wav_path,
        initial_prompt=prompt,              # v2: disfluency priming (None = v1 behaviour)
        word_timestamps=True,               # required — everything downstream needs these
        condition_on_previous_text=False,   # stops the clean-up cascade across segments
        temperature=0.0,                    # determinism
        vad_filter=False,                   # we do our own pause analysis; VAD eats the pauses
        beam_size=5,
        language=None,                      # autodetect, but record what it picked
    )

    words: list[Word] = []
    warnings: list[str] = []
    dropped = 0
    for seg in segments:                    # generator — iterating runs the decode
        suspect = seg.no_speech_prob > NO_SPEECH_THRESHOLD and seg.avg_logprob < LOGPROB_THRESHOLD
        if suspect or seg.compression_ratio > COMPRESSION_RATIO_THRESHOLD:
            dropped += 1
            continue
        for w in (seg.words or []):
            tok = w.word.strip()
            if not tok:
                continue
            words.append(Word(w=tok, start=r3(w.start), end=r3(w.end)))
    if dropped:
        warnings.append(
            f"asr: dropped {dropped} segment(s) the model flagged as non-speech or "
            "repetition (Whisper hallucination filter)."
        )
    if words and info.language_probability < LOW_LANGUAGE_CONFIDENCE:
        warnings.append(
            f"asr: language detection confidence is low ({info.language_probability:.2f}) — "
            "the audio may contain little clear speech; transcript may be unreliable."
        )
    log(f"[asr] {len(words)} words, language={info.language} (p={info.language_probability:.2f}), "
        f"{dropped} segment(s) dropped")

    return ASRResult(
        words=words,
        text=" ".join(w.w for w in words),
        language=info.language if words else None,
        model_name=f"faster-whisper-{model_size}",
        licence=PATH_A_LICENCE,
        filler_detection_confidence="partial",
        language_probability=float(info.language_probability),
        warnings=warnings,
        priming=priming,
    )


def transcribe(wav_path: str, model_size: str = "large-v3", log=print,
               prime: bool = True, initial_prompt: Optional[str] = None) -> ASRResult:
    return transcribe_faster_whisper(wav_path, model_size=model_size, log=log,
                                     prime=prime, initial_prompt=initial_prompt)
