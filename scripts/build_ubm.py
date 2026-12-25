"""Build background (UBM) statistics for embedding normalisation.

Default source is synthetic voices (for tests and demos). For real use:

    python scripts/build_ubm.py --audio-dir recordings/ --out data/ubm.json

``recordings/`` should contain one sub-folder per person, each with one or more
wav files (16 kHz or any rate supported by ffmpeg if installed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from voiceauth.audio import load_audio, validate_utterance
from voiceauth.features import utterance_vector
from voiceauth.synth import SyntheticSpeaker
from voiceauth.ubm import BackgroundStats


def synthetic_vectors(n_speakers: int, clips_per_speaker: int) -> np.ndarray:
    vectors = []
    for i in range(n_speakers):
        speaker = SyntheticSpeaker(seed=1000 + i)
        for j in range(clips_per_speaker):
            vectors.append(utterance_vector(validate_utterance(speaker.utterance(2.0, seed=j, noise=0.003))))
    return np.array(vectors)


def real_vectors(audio_dir: Path) -> np.ndarray:
    vectors = []
    for person in sorted(p for p in audio_dir.iterdir() if p.is_dir()):
        for clip in sorted(person.glob("*.wav")):
            vectors.append(utterance_vector(validate_utterance(load_audio(clip))))
    if len(vectors) < 20:
        raise SystemExit("need at least 20 clips from many speakers to build a stable UBM")
    return np.array(vectors)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir")
    parser.add_argument("--out", default="data/ubm.json")
    parser.add_argument("--speakers", type=int, default=40)
    parser.add_argument("--clips", type=int, default=3)
    args = parser.parse_args()

    vectors = real_vectors(Path(args.audio_dir)) if args.audio_dir else synthetic_vectors(args.speakers, args.clips)
    stats = BackgroundStats.fit(vectors)
    path = stats.save(args.out)
    print(f"Built UBM from {len(vectors)} embeddings ({len(stats.mean)} dims) -> {path}")


if __name__ == "__main__":
    main()
