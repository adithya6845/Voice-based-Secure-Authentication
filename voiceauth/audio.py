"""Audio loading, conversion and preprocessing utilities."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

TARGET_SR = 16_000


class AudioError(ValueError):
    """Raised when an audio file cannot be used for enrolment or verification."""


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def to_wav(path: str | Path, out_path: str | Path, sample_rate: int = TARGET_SR) -> Path:
    """Convert any ffmpeg-readable file (webm, ogg, mp3, m4a, wav) to mono PCM wav."""
    if not ffmpeg_available():
        raise AudioError("ffmpeg is required to convert non-wav audio; install it with `sudo apt install ffmpeg`")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(sample_rate), "-f", "wav", str(out_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise AudioError(f"ffmpeg failed: {result.stderr.strip()[:200]}")
    return Path(out_path)


def load_audio(path: str | Path, sample_rate: int = TARGET_SR) -> np.ndarray:
    """Load a wav file as mono float32 in [-1, 1] resampled to ``sample_rate``."""
    path = Path(path)
    if not path.exists():
        raise AudioError(f"audio file not found: {path}")
    if path.suffix.lower() != ".wav":
        wav_path = path.with_suffix(".converted.wav")
        try:
            to_wav(path, wav_path, sample_rate)
            path = wav_path
        finally:
            wav_path.unlink(missing_ok=True)
    sr, data = wavfile.read(path)
    signal = _to_float_mono(data)
    if sr != sample_rate:
        gcd = np.gcd(sr, sample_rate)
        signal = resample_poly(signal, sample_rate // gcd, sr // gcd)
    return signal.astype(np.float32)


def _to_float_mono(data: np.ndarray) -> np.ndarray:
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    return data.astype(np.float32)


def trim_silence(signal: np.ndarray, frame: int = 400, threshold_db: float = -35.0) -> np.ndarray:
    """Remove leading and trailing silence using frame energy relative to the peak."""
    if signal.size == 0:
        return signal
    n_frames = len(signal) // frame
    if n_frames == 0:
        return signal
    frames = signal[: n_frames * frame].reshape(n_frames, frame)
    energy_db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-10)
    voiced = np.where(energy_db > threshold_db)[0]
    if voiced.size == 0:
        return signal
    start, end = voiced[0] * frame, (voiced[-1] + 1) * frame
    return signal[start:end]


def validate_utterance(signal: np.ndarray, min_seconds: float = 1.0, max_seconds: float = 10.0, sr: int = TARGET_SR) -> np.ndarray:
    """Trim silence and reject clips that are too short, too long or silent."""
    trimmed = trim_silence(signal)
    duration = len(trimmed) / sr
    if duration < min_seconds:
        raise AudioError(f"recording too short ({duration:.1f}s); speak for at least {min_seconds:.0f}s")
    if duration > max_seconds:
        raise AudioError(f"recording too long ({duration:.1f}s); keep it under {max_seconds:.0f}s")
    rms = float(np.sqrt((trimmed ** 2).mean()))
    if rms < 1e-4:
        raise AudioError("recording is silent")
    return trimmed


def pre_emphasis(signal: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])
