# Voice-based Secure Authentication

Log in by speaking instead of typing a password. A user enrols their voice from three short recordings; afterwards, a login attempt is accepted only if the new recording comes from the same speaker.

The whole pipeline (audio handling, MFCC, pitch tracking, scoring, web app) is implemented with numpy, scipy and Flask. No speech-recognition APIs are used, so it runs fully offline.

## How it works

```
microphone ─► trim silence ─► MFCC + pitch ─► UBM normalisation ─► cosine score ─► accept / reject
```

1. **Preprocessing** (`voiceauth/audio.py`): convert any browser format with ffmpeg, downmix to mono 16 kHz, trim silence, and reject clips under 1 s or silent.
2. **Features** (`voiceauth/features.py`): 25 ms Hamming-windowed frames, FFT power spectrum, 26-channel mel filterbank, DCT to 13 MFCCs. The embedding keeps MFCC C1–C12 means (vocal-tract resonances) plus pitch statistics: mean F0 and its coefficient of variation, estimated by autocorrelation.
3. **Background normalisation** (`voiceauth/ubm.py`): raw embeddings of different speakers are all very similar, so they are centred and scaled with statistics from a background set, following the classic GMM-UBM idea.
4. **Scoring** (`voiceauth/verifier.py`): cosine similarity to the user's enrolment centroid, compared against a threshold calibrated at the equal-error rate.

## Quick start (web)

```bash
pip install -r requirements.txt      # numpy, scipy, flask; ffmpeg for non-wav audio
python -m voiceauth.server           # http://localhost:5000
```

Type a username, click **Enrol voice** three times, then click **Log in with voice**.

## Quick start (command line)

```bash
python -m voiceauth.cli enrol  --user alice --audio a1.wav a2.wav a3.wav --out models/
python -m voiceauth.cli verify --user alice --audio test.wav --models models/
python -m voiceauth.cli demo   # synthetic speakers: calibrate and report FAR/FRR
```

## Python API

```python
from voiceauth import enrol, verify, load_audio

model = enrol("alice", [load_audio(p) for p in ["a1.wav", "a2.wav", "a3.wav"]])
accepted, score = verify(model, load_audio("login.wav"))
```

## Calibrating the threshold on real recordings

The bundled UBM (`data/ubm_synthetic.json`) and the default threshold (0.65) come from **synthetic** voices and exist to make tests deterministic. Accuracy on real speech has not been measured yet. To use it for real:

```bash
# recordings/<person>/<clip>.wav  – at least 20 clips from many different people
python scripts/build_ubm.py --audio-dir recordings/ --out data/ubm.json
```

Then use `voiceauth.verifier.calibrate()` with held-out genuine and impostor recordings to pick a threshold.

## Security notes

- This is a **text-independent speaker verification demo**, not a production login. Replay attacks (a recording of the user's voice) are **not** detected. Production systems add a challenge phrase that changes every attempt plus anti-spoofing.
- Recordings are converted in a temporary file and are not stored; only the speaker model is saved.

## Project layout

```
voiceauth/
  audio.py      # loading, conversion, silence trimming
  features.py   # MFCC, deltas, pitch estimation, embeddings
  ubm.py        # background statistics
  verifier.py   # enrolment, scoring, calibration
  synth.py      # synthetic speakers for tests/demos
  server.py     # Flask web app + templates/static
  cli.py        # enrol / verify / demo commands
scripts/build_ubm.py
tests/          # 12 pytest tests
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Roadmap

- [ ] Evaluate on real speakers and publish FAR/FRR at the chosen threshold
- [ ] Challenge phrase per attempt to resist replay attacks
- [ ] Optional x-vector / ECAPA-TDNN embedding backend
- [ ] Rate limiting and lockout after repeated failed attempts
