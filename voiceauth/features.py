"""MFCC feature extraction implemented with numpy and scipy.

A standard pipeline: pre-emphasis -> framing with Hamming window -> FFT power
spectrum -> mel filterbank -> log -> DCT. Static MFCCs are extended with delta
and delta-delta coefficients, and cepstral mean normalisation removes channel
(channel/microphone) effects between enrolment and verification.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct, rfft

from .audio import pre_emphasis

SAMPLE_RATE = 16_000
FRAME_LEN = 400      # 25 ms
HOP_LEN = 160        # 10 ms
N_FFT = 512
N_MELS = 26
N_MFCC = 13


def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """Triangular mel filterbank of shape (n_mels, n_fft // 2 + 1)."""

    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(20), hz_to_mel(sr / 2), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mel_points) / sr).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, centre):
            fbank[m - 1, k] = (k - left) / max(centre - left, 1)
        for k in range(centre, right):
            fbank[m - 1, k] = (right - k) / max(right - centre, 1)
    return fbank


def frame_signal(signal: np.ndarray, frame_len: int = FRAME_LEN, hop: int = HOP_LEN) -> np.ndarray:
    if len(signal) < frame_len:
        signal = np.pad(signal, (0, frame_len - len(signal)))
    n_frames = 1 + (len(signal) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    return signal[idx] * np.hamming(frame_len)


def delta(features: np.ndarray, width: int = 2) -> np.ndarray:
    """Standard regression delta (Dynamic feature computation)."""
    n = len(features)
    padded = np.pad(features, ((width, width), (0, 0)), mode="edge")
    denom = 2 * sum(i * i for i in range(1, width + 1))
    out = np.zeros_like(features)
    for t in range(n):
        acc = np.zeros(features.shape[1])
        for i in range(1, width + 1):
            acc += i * (padded[t + width + i] - padded[t + width - i])
        out[t] = acc / denom
    return out


def mfcc(signal: np.ndarray, sr: int = SAMPLE_RATE, with_deltas: bool = True, cmvn: bool = True) -> np.ndarray:
    """Compute an MFCC feature matrix (n_frames x n_dims)."""
    emphasised = pre_emphasis(np.asarray(signal, dtype=np.float64))
    frames = frame_signal(emphasised)
    spectrum = np.abs(rfft(frames, n=N_FFT, axis=1)) ** 2 / N_FFT
    mel_energy = spectrum @ mel_filterbank(sr).T
    log_mel = np.log(mel_energy + 1e-10)
    ceps = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    features = ceps
    if with_deltas:
        features = np.hstack([ceps, delta(ceps), delta(delta(ceps))])
    if cmvn and len(features):
        std = features.std(axis=0)
        std[std < 1e-8] = 1.0
        features = (features - features.mean(axis=0)) / std
    return features


def estimate_f0(signal: np.ndarray, sr: int = SAMPLE_RATE, fmin: int = 60, fmax: int = 400) -> np.ndarray:
    """Frame-wise pitch (Hz) by normalised autocorrelation over the voiced frames."""
    frame = sr // 100  # 10 ms
    n = len(signal) // frame
    if n < 2:
        return np.array([])
    frames = signal[: n * frame].reshape(n, frame)
    energy = np.sqrt((frames ** 2).mean(axis=1))
    frames = frames[energy > np.percentile(energy, 40)]
    lo, hi = sr // fmax, sr // fmin
    f0 = []
    for f in frames:
        f = f - f.mean()
        ac = np.correlate(f, f, mode="full")[len(f) - 1:]
        if ac[0] <= 0:
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.3:
            f0.append(sr / lag)
    return np.array(f0)


def utterance_vector(signal: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Fixed-length speaker embedding.

    Pitch statistics (mean F0 and its coefficient of variation) capture the
    vocal-tract length of the speaker; the remaining MFCC means (C1-C12,
    dropping C0 which mainly reflects loudness) describe their vocal-tract
    resonances.
    """
    frames = mfcc(signal, sr, with_deltas=False, cmvn=False)
    spectral = frames.mean(axis=0)[1:]
    f0 = estimate_f0(signal, sr)
    if f0.size:
        pitch = [f0.mean(), f0.std() / max(f0.mean(), 1.0)]
    else:
        pitch = [0.0, 0.0]
    return np.concatenate([spectral, pitch]).astype(np.float64)
