"""Synthetic 'speaker' generator for tests and demos.

Each synthetic speaker has its own pitch (F0), formant frequencies and speaking
rate. Utterances are harmonic-rich glottal pulses filtered through the
speaker's formants with an amplitude envelope, which gives MFCC features that
vary by speaker in the same way real speech does. This is only for testing the
pipeline; it does not replace evaluation on real recordings.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .features import SAMPLE_RATE


class SyntheticSpeaker:
    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        self.f0 = rng.uniform(90, 240)            # pitch in Hz
        self.formants = rng.uniform([300, 900, 2400], [900, 2100, 3400])
        self.rate = rng.uniform(3.0, 6.0)          # syllables per second

    def utterance(self, seconds: float = 2.0, noise: float = 0.0, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n = int(seconds * SAMPLE_RATE)
        t = np.arange(n) / SAMPLE_RATE
        pitch_curve = self.f0 * (1 + 0.05 * np.sin(2 * np.pi * 1.3 * t))
        phase = 2 * np.pi * np.cumsum(pitch_curve) / SAMPLE_RATE
        source = (np.sin(phase) > 0).astype(float) - 0.5          # pulse train
        out = np.zeros(n)
        for gain, (fc, bw) in zip([1.0, 0.6, 0.35], zip(self.formants, [80, 110, 160])):
            r = np.exp(-np.pi * bw / SAMPLE_RATE)
            out += gain * lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / SAMPLE_RATE), r * r], source)
        envelope = (np.sin(2 * np.pi * self.rate * t) > -0.2).astype(float)
        signal = out * envelope
        signal = signal / (np.abs(signal).max() + 1e-9) * 0.5
        if noise:
            signal = signal + rng.normal(0, noise, n)
        return signal.astype(np.float32)
