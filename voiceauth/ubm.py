"""Universal background model (UBM) statistics.

Speaker embeddings share a large common component (average vocal tract,
recording conditions), so raw cosine similarity scores every pair of speakers
highly. Like classic GMM-UBM systems, we centre and scale embeddings with
statistics from a background set of *other* speakers before comparing them.

The bundled file ``data/ubm_synthetic.json`` was built from synthetic voices.
For real use, rebuild it from many short recordings of different people:

    python scripts/build_ubm.py --audio-dir recordings/ --out data/ubm.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_UBM = Path(__file__).resolve().parents[1] / "data" / "ubm_synthetic.json"


class BackgroundStats:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        if mean.shape != std.shape:
            raise ValueError("mean and std must have the same shape")
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.where(np.asarray(std) < 1e-8, 1.0, std)

    def normalise(self, vector: np.ndarray) -> np.ndarray:
        v = (np.asarray(vector, dtype=np.float64) - self.mean) / self.std
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    @classmethod
    def fit(cls, vectors: np.ndarray) -> "BackgroundStats":
        v = np.atleast_2d(vectors)
        return cls(v.mean(axis=0), v.std(axis=0))

    def to_json(self) -> str:
        return json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist()})

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_UBM) -> "BackgroundStats":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["mean"]), np.array(d["std"]))
