import numpy as np
import pytest

from voiceauth.audio import AudioError, trim_silence, validate_utterance
from voiceauth.features import N_MFCC, mfcc, mel_filterbank, utterance_vector
from voiceauth.server import create_app
from voiceauth.synth import SyntheticSpeaker
from voiceauth.verifier import SpeakerModel, calibrate, enrol, score, verify


@pytest.fixture
def alice():
    return SyntheticSpeaker(seed=1)


@pytest.fixture
def bob():
    return SyntheticSpeaker(seed=2)


def test_mel_filterbank_shape():
    fb = mel_filterbank()
    assert fb.shape == (26, 257)
    assert (fb >= 0).all()


def test_mfcc_shape(alice):
    frames = mfcc(alice.utterance(1.0))
    assert frames.shape[1] == N_MFCC * 3


def test_trim_silence_removes_padding(alice):
    clip = alice.utterance(1.5)
    padded = np.concatenate([np.zeros(8000, np.float32), clip, np.zeros(8000, np.float32)])
    assert abs(len(trim_silence(padded)) - len(clip)) < 2000


def test_validate_rejects_short_clip(alice):
    with pytest.raises(AudioError):
        validate_utterance(alice.utterance(0.3))


def test_validate_rejects_silence():
    with pytest.raises(AudioError):
        validate_utterance(np.zeros(32000, np.float32))


def test_enrol_needs_three_samples(alice):
    with pytest.raises(ValueError):
        enrol("alice", [alice.utterance()])


def test_verifier_separates_speakers(alice, bob):
    model = enrol("alice", [alice.utterance(seed=i) for i in range(5)])
    _, genuine_score = verify(model, alice.utterance(seed=99, noise=0.001))
    _, impostor_score = verify(model, bob.utterance(seed=5, noise=0.001))
    assert genuine_score > impostor_score + 0.2


def test_calibrated_threshold_accepts_genuine(alice, bob):
    from voiceauth.verifier import calibrate

    models = {uid: enrol(uid, [sp.utterance(seed=i) for i in range(5)]) for uid, sp in {"a": alice, "b": bob}.items()}
    samples = {"a": [alice.utterance(seed=70)], "b": [bob.utterance(seed=71)]}
    t = calibrate(models, samples)["threshold"]
    assert verify(models["a"], alice.utterance(seed=99, noise=0.001), threshold=t)[0]


def test_model_roundtrip(tmp_path, alice):
    model = enrol("alice", [alice.utterance(seed=i) for i in range(3)])
    path = model.save(tmp_path)
    assert np.allclose(SpeakerModel.load(path).centroid, model.centroid)


def test_calibration_low_error(alice, bob):
    models = {uid: enrol(uid, [sp.utterance(seed=i) for i in range(5)]) for uid, sp in {"a": alice, "b": bob}.items()}
    samples = {"a": [alice.utterance(seed=50)], "b": [bob.utterance(seed=51)]}
    result = calibrate(models, samples)
    assert result["far"] <= 0.2 and result["frr"] <= 0.2


def test_web_flow_enrol_then_verify(tmp_path, alice, monkeypatch):
    import io
    from scipy.io import wavfile

    monkeypatch.chdir(tmp_path)  # ffmpeg output goes next to the input file
    app = create_app(tmp_path / "models")
    client = app.test_client()

    def wav_upload(clip):
        buf = io.BytesIO()
        wavfile.write(buf, 16000, (clip * 32767).astype(np.int16))
        buf.seek(0)
        return {"audio": (buf, "clip.wav")}

    assert client.get("/").status_code == 200
    for i in range(3):
        r = client.post("/api/enrol", data={"username": "alice", **wav_upload(alice.utterance(seed=i))}, content_type="multipart/form-data")
        assert r.status_code == 200
    assert r.get_json()["done"] is True
    r = client.post("/api/verify", data={"username": "alice", **wav_upload(alice.utterance(seed=42))}, content_type="multipart/form-data")
    assert r.status_code == 200 and r.get_json()["accepted"]
    r = client.post("/api/verify", data={"username": "bob", **wav_upload(alice.utterance())}, content_type="multipart/form-data")
    assert r.status_code == 404


def test_web_rejects_bad_username(tmp_path):
    client = create_app(tmp_path).test_client()
    assert client.post("/api/enrol", data={"username": "x"}).status_code == 400
