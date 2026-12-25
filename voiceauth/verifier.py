"""Speaker enrolment and verification.

Each user is enrolled from at least three utterances. Embeddings are
normalised with :class:`BackgroundStats` (a UBM), averaged into a user
centroid, and scored by cosine similarity. The threshold should be calibrated
on real recordings with :func:`calibrate`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import validate_utterance
from .features import SAMPLE_RATE, utterance_vector
from .ubm import BackgroundStats

MIN_ENROLMENT_SAMPLES = 3
DEFAULT_THRESHOLD = 0.65


@dataclass
class SpeakerModel:
    user_id: str
    centroid: np.ndarray          # raw (un-normalised) embedding
    intra_spread: float
    n_samples: int
    threshold: float = DEFAULT_THRESHOLD
    extras: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({
            "user_id": self.user_id,
            "centroid": self.centroid.tolist(),
            "intra_spread": self.intra_spread,
            "n_samples": self.n_samples,
            "threshold": self.threshold,
            "extras": self.extras,
        })

    @classmethod
    def from_json(cls, payload: str) -> "SpeakerModel":
        d = json.loads(payload)
        return cls(d["user_id"], np.array(d["centroid"]), d["intra_spread"], d["n_samples"], d["threshold"], d.get("extras", {}))

    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / f"{self.user_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SpeakerModel":
        return cls.from_json(Path(path).read_text())


def _embed(signal: np.ndarray, ubm: BackgroundStats | None) -> np.ndarray:
    raw = utterance_vector(validate_utterance(signal, sr=SAMPLE_RATE))
    return ubm.normalise(raw) if ubm else raw


def enrol(user_id: str, signals: list[np.ndarray], threshold: float = DEFAULT_THRESHOLD,
          ubm: BackgroundStats | None = None) -> SpeakerModel:
    """Build a speaker model from at least three clean utterances."""
    if len(signals) < MIN_ENROLMENT_SAMPLES:
        raise ValueError(f"need at least {MIN_ENROLMENT_SAMPLES} enrolment recordings, got {len(signals)}")
    raw = np.array([utterance_vector(validate_utterance(s, sr=SAMPLE_RATE)) for s in signals])
    centroid = raw.mean(axis=0)
    if ubm:
        vecs = np.array([ubm.normalise(r) for r in raw])
    else:
        vecs = raw
    cen = vecs.mean(axis=0)
    cen = cen / np.linalg.norm(cen) if np.linalg.norm(cen) else cen
    spread = float(np.mean([1.0 - float(v @ cen) for v in vecs]))
    return SpeakerModel(user_id, centroid, spread, len(raw), threshold)


def score(model: SpeakerModel, signal: np.ndarray, ubm: BackgroundStats | None = None) -> float:
    """Cosine similarity between an utterance and the enrolled speaker, in [-1, 1]."""
    if ubm is None:
        ubm = BackgroundStats.load()
    v = _embed(signal, ubm)
    c = ubm.normalise(model.centroid)
    return float(v @ c)


def verify(model: SpeakerModel, signal: np.ndarray, threshold: float | None = None,
           ubm: BackgroundStats | None = None) -> tuple[bool, float]:
    """Return (accepted, score). ``threshold`` overrides the model default."""
    s = score(model, signal, ubm)
    return s >= (threshold if threshold is not None else model.threshold), s


def calibrate(models: dict[str, SpeakerModel], samples: dict[str, list[np.ndarray]],
              ubm: BackgroundStats | None = None) -> dict:
    """Suggest a threshold at the equal-error rate.

    ``samples`` maps user id to held-out utterances of that user. Utterances of
    other users are used as impostors.
    """
    genuine, impostor = [], []
    for uid, clips in samples.items():
        for clip in clips:
            for other_uid, other_model in models.items():
                s = score(other_model, clip, ubm)
                (genuine if uid == other_uid else impostor).append(s)
    if not genuine or not impostor:
        raise ValueError("calibration needs both genuine and impostor samples")
    grid = np.linspace(0.0, 0.99, 100)
    fars = np.array([np.mean(np.array(impostor) >= t) for t in grid])
    frrs = np.array([np.mean(np.array(genuine) < t) for t in grid])
    idx = int(np.argmin(np.abs(fars - frrs)))
    return {"threshold": round(float(grid[idx]), 3), "far": round(float(fars[idx]), 4), "frr": round(float(frrs[idx]), 4)}
