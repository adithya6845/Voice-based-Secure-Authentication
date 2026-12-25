"""Command-line interface.

  python -m voiceauth.cli enrol --user alice --audio a1.wav a2.wav a3.wav --out models/
  python -m voiceauth.cli verify --user alice --audio test.wav --models models/
  python -m voiceauth.cli demo                      # synthetic speakers, shows FAR/FRR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .audio import load_audio
from .synth import SyntheticSpeaker
from .verifier import SpeakerModel, calibrate, enrol, verify


def cmd_enrol(args) -> int:
    model = enrol(args.user, [load_audio(p) for p in args.audio])
    path = model.save(args.out)
    print(f"Enrolled {args.user} from {model.n_samples} clips -> {path}")
    return 0


def cmd_verify(args) -> int:
    model = SpeakerModel.load(Path(args.models) / f"{args.user}.json")
    accepted, score = verify(model, load_audio(args.audio), args.threshold)
    print(f"{'ACCEPTED' if accepted else 'REJECTED'}  score={score:.4f}  threshold={args.threshold or model.threshold}")
    return 0 if accepted else 1


def cmd_demo(args) -> int:
    rng = np.random.default_rng(7)
    speakers = {f"speaker{i}": SyntheticSpeaker(seed=i) for i in range(args.speakers)}
    models = {uid: enrol(uid, [sp.utterance(seed=int(rng.integers(1e6))) for _ in range(5)]) for uid, sp in speakers.items()}
    samples = {uid: [sp.utterance(seed=int(rng.integers(1e6)), noise=0.001) for _ in range(5)] for uid, sp in speakers.items()}
    result = calibrate(models, samples)
    print(f"Synthetic demo: EER threshold={result['threshold']}  FAR={result['far']:.1%}  FRR={result['frr']:.1%}")
    print("Reminder: synthetic voices are not real speech; "
          "run calibration on real recordings before trusting a threshold.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="voiceauth")
    sub = parser.add_subparsers(required=True)

    e = sub.add_parser("enrol")
    e.add_argument("--user", required=True)
    e.add_argument("--audio", nargs="+", required=True)
    e.add_argument("--out", default="models")
    e.set_defaults(func=cmd_enrol)

    v = sub.add_parser("verify")
    v.add_argument("--user", required=True)
    v.add_argument("--audio", required=True)
    v.add_argument("--models", default="models")
    v.add_argument("--threshold", type=float)
    v.set_defaults(func=cmd_verify)

    d = sub.add_parser("demo")
    d.add_argument("--speakers", type=int, default=6)
    d.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
