#!/usr/bin/env python3
"""speech-signals — extract a verbatim timestamped transcript plus measured
acoustic signals from an audio/video file, as JSON (spec §5).

    python extract.py talk.mp4 --out talk.signals.json

Local only. No network calls in the analysis path (model weights are fetched
once by faster-whisper on first use and cached by it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Make sibling modules importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema import (  # noqa: E402
    Result, Source, ASR, Transcript, Signals, PIPELINE_VERSION, r2,
)
from transcribe import PRIMING_NONE  # noqa: E402

ACCEPTED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
MAX_DURATION_SEC = 90 * 60
WARN_DURATION_SEC = 30 * 60
CACHE_DIR = Path(os.environ.get("SPEECH_SIGNALS_CACHE", Path.home() / ".cache" / "speech-signals"))


# Windows consoles are not always UTF-8; never let a log line crash the run.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def die(msg: str, code: int = 2) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


# =============================================================================
# Phase 0 — environment
# =============================================================================

def ffmpeg_install_hint() -> str:
    system = platform.system()
    if system == "Windows":
        return "winget install --id Gyan.FFmpeg --exact   (then open a new terminal)"
    if system == "Darwin":
        return "brew install ffmpeg"
    return "sudo apt install ffmpeg   (or your distro's equivalent)"


def require_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        die("ffmpeg not found on PATH. Install it:\n  " + ffmpeg_install_hint())
    return exe


# =============================================================================
# Phase 1 — ingest + cache
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_key(file_hash: str, pipeline_tag: str) -> str:
    return hashlib.sha256((file_hash + "|" + pipeline_tag).encode()).hexdigest()


def normalise_audio(ffmpeg: str, src: Path, dst: Path) -> None:
    """Canonical intermediate: 16 kHz mono 16-bit PCM wav."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-y", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        die(f"ffmpeg failed to decode {src.name}:\n{proc.stderr.strip()}")


def wav_duration(path: Path) -> float:
    import soundfile as sf
    info = sf.info(str(path))
    return info.frames / info.samplerate


# =============================================================================
# main
# =============================================================================

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="extract.py",
        description="Extract transcript + measured delivery signals from a recording.",
    )
    p.add_argument("input", help="audio or video file (" + " ".join(sorted(ACCEPTED_EXT)) + ")")
    p.add_argument("--out", metavar="JSON", help="write JSON here (stdout otherwise)")
    p.add_argument("--no-cache", action="store_true", help="force recompute, ignore cache")
    p.add_argument("--model", default="large-v3",
                   help="faster-whisper model size for the default path (default: large-v3)")
    p.add_argument("--no-prime", action="store_true",
                   help="v1 behaviour: do not prime Whisper with a disfluent initial_prompt "
                        "(fewer fillers are recovered; useful as an A/B baseline)")
    p.add_argument("--initial-prompt", metavar="TEXT",
                   help="use this Whisper initial_prompt instead of the built-in disfluent one")
    p.add_argument("--cache-dir", default=str(CACHE_DIR), help=f"default: {CACHE_DIR}")
    p.add_argument("--label", help="name for this run in the history (default: file name)")
    p.add_argument("--no-history", action="store_true",
                   help="do not record this run in ~/.speech-signals/history")
    return p.parse_args(argv)


def empty_asr(args):
    from transcribe import ASRResult, PATH_A_LICENCE
    return ASRResult(words=[], text="", language=None,
                     model_name=f"faster-whisper-{args.model}", licence=PATH_A_LICENCE,
                     filler_detection_confidence="partial", priming=PRIMING_NONE)


def analyse(wav_path: Path, src: Path, file_hash: str, args) -> Result:
    import numpy as np
    import soundfile as sf
    import signals as S
    from transcribe import transcribe

    warnings: list[str] = []
    duration = wav_duration(wav_path)
    if duration > WARN_DURATION_SEC:
        log(f"[warn] {duration/60:.1f} min of audio — this will take a while.")

    # --- waveform ------------------------------------------------------------
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    assert sr == S.SR, f"expected {S.SR} Hz canonical wav, got {sr}"
    y = np.ascontiguousarray(y)

    # --- transcript ----------------------------------------------------------
    if not S.has_audible_content(y):
        # Digital silence: skip ASR entirely so Whisper cannot hallucinate.
        log("[asr] skipped — no frame above the silence floor")
        asr = empty_asr(args)
    else:
        t0 = time.time()
        asr = transcribe(str(wav_path), model_size=args.model, log=log,
                         prime=not args.no_prime, initial_prompt=args.initial_prompt)
        log(f"[asr] done in {time.time()-t0:.1f}s")
    warnings.extend(asr.warnings)
    # Whisper word spans are contiguous; tighten them to the audible region so
    # pauses are measurable (see signals.refine_word_boundaries).
    words = S.refine_word_boundaries(y, asr.words)
    sentences = S.segment_sentences(words)

    sig = Signals()
    if not words:
        warnings.append("No speech detected — transcript is empty and all signals are null.")
        filler_conf = asr.filler_detection_confidence
    else:
        t0 = time.time()
        sig.pauses = S.compute_pauses(words, warnings)
        sig.pace = S.compute_pace(words, duration, warnings)
        sig.pitch, f0, times = S.compute_pitch(y, warnings)   # before fillers: gap candidates need voicing
        sig.fillers = S.compute_fillers(words, duration, asr.language, warnings,
                                        y=y, f0=f0, f0_times=times)
        sig.restarts = S.compute_restarts(words, duration, warnings)
        S.detect_multi_speaker(f0, times, warnings)
        sig.energy = S.compute_energy(y, words, sentences, warnings)
        log(f"[signals] done in {time.time()-t0:.1f}s")
        filler_conf = (asr.filler_detection_confidence if asr.language == "en"
                       else "unsupported_language")

    # Multi-speaker warning goes first: every other metric is invalid if it fires.
    warnings.sort(key=lambda w: 0 if w.startswith("Multiple speakers") else 1)

    return Result(
        source=Source(path=str(src.resolve()), sha256=file_hash, duration_sec=r2(duration),
                      container=src.suffix.lstrip(".").lower(), sample_rate_analysed=S.SR),
        asr=ASR(model=asr.model_name, licence=asr.licence, language_detected=asr.language,
                filler_detection_confidence=filler_conf, priming=asr.priming),
        transcript=Transcript(text=" ".join(w.w for w in words), words=words, sentences=sentences),
        signals=sig,
        warnings=warnings,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    ffmpeg = require_ffmpeg()

    src = Path(args.input)
    if not src.is_file():
        die(f"no such file: {src}")
    if src.suffix.lower() not in ACCEPTED_EXT:
        die(f"unsupported extension '{src.suffix}'. Accepted: {' '.join(sorted(ACCEPTED_EXT))}")

    cache_dir = Path(args.cache_dir)
    file_hash = sha256_file(src)
    priming_tag = ("none" if args.no_prime else
                   ("custom:" + hashlib.sha256(args.initial_prompt.encode()).hexdigest()[:12]
                    if args.initial_prompt else "disfluent-v1"))
    pipeline_tag = f"{PIPELINE_VERSION}|whisper|{args.model}|prime={priming_tag}"
    key = cache_key(file_hash, pipeline_tag)
    wav_path = cache_dir / f"{key}.wav"
    json_path = cache_dir / f"{key}.json"

    if json_path.is_file() and not args.no_cache:
        log(f"[cache] hit {json_path}")
        out_text = json_path.read_text(encoding="utf-8")
    else:
        if not wav_path.is_file() or args.no_cache:
            log(f"[ingest] normalising {src.name} → 16 kHz mono wav")
            normalise_audio(ffmpeg, src, wav_path)
        duration = wav_duration(wav_path)
        if duration > MAX_DURATION_SEC:
            wav_path.unlink(missing_ok=True)
            die(f"{duration/60:.0f} min is over the 90-minute limit. "
                "Trim the segment you care about and re-run.")
        result = analyse(wav_path, src, file_hash, args)
        out_text = result.to_json()
        json_path.write_text(out_text, encoding="utf-8")
        log(f"[cache] wrote {json_path}")

    d = json.loads(out_text)
    if not args.no_history:
        import history
        try:
            history.record(d, label=args.label)
            log(f"[history] recorded ({len(history._load_index())} runs total)")
        except OSError as e:
            log(f"[history] could not record run: {e}")

    if args.out:
        Path(args.out).write_text(out_text, encoding="utf-8")
        n_words = len(d["transcript"]["words"])
        print(f"wrote {args.out}  ({d['source']['duration_sec']}s, {n_words} words, "
              f"{len(d['warnings'])} warning(s))")
    else:
        sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
