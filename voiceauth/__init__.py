"""Voice-based secure authentication: enrol and verify users by voice."""

from .audio import load_audio, validate_utterance
from .features import mfcc, utterance_vector
from .verifier import SpeakerModel, calibrate, enrol, verify

__version__ = "0.1.0"
__all__ = ["load_audio", "validate_utterance", "mfcc", "utterance_vector", "SpeakerModel", "calibrate", "enrol", "verify"]
