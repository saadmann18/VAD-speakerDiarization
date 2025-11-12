"""
Real-Time VAD + Speaker Diarization System
Production-ready pipeline for voice activity detection and speaker identification
"""

from .vad import SileroVAD
from .diarization import SpeakerDiarization
from .pipeline import VADDiarizationPipeline
from . import utils

__version__ = "1.0.0"
__all__ = [
    'SileroVAD',
    'SpeakerDiarization', 
    'VADDiarizationPipeline',
    'utils'
]
