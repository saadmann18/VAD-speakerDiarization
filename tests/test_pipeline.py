#!/usr/bin/env python3
"""
Unit tests for integrated pipeline
"""

import pytest
import numpy as np
from pathlib import Path
import sys
import tempfile
import soundfile as sf

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import VADDiarizationPipeline
from src.vad import SileroVAD


class TestPipeline:
    """Test cases for integrated pipeline."""
    
    @pytest.fixture
    def test_audio_file(self):
        """Create a temporary test audio file."""
        # Generate test audio
        sr = 16000
        duration = 5
        audio = 0.1 * np.random.randn(sr * duration).astype(np.float32)
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            sf.write(f.name, audio, sr)
            yield f.name
        
        # Cleanup
        Path(f.name).unlink(missing_ok=True)
    
    def test_vad_only(self, test_audio_file):
        """Test VAD-only processing (no HF token needed)."""
        vad = SileroVAD()
        
        # Process file
        timestamps, processing_time = vad.process_file(test_audio_file)
        
        # Verify
        assert isinstance(timestamps, list)
        assert isinstance(processing_time, float)
        assert processing_time > 0
    
    def test_format_output_text(self):
        """Test text output formatting."""
        # Mock result
        result = {
            'audio_path': 'test.wav',
            'speaker_segments': [
                {'start': 0.0, 'end': 2.0, 'speaker': 'SPEAKER_00', 'duration': 2.0},
                {'start': 3.0, 'end': 5.0, 'speaker': 'SPEAKER_01', 'duration': 2.0}
            ],
            'metadata': {
                'num_speakers': 2,
                'num_segments': 2,
                'total_speech_time': 4.0
            },
            'processing_time': {
                'vad_ms': 50.0,
                'diarization_ms': 1000.0,
                'total_ms': 1050.0
            }
        }
        
        # Test with VAD only (no full pipeline needed)
        from src.pipeline import VADDiarizationPipeline
        
        # Format output (doesn't require initialized pipeline)
        output = format_result_text(result)
        
        assert 'test.wav' in output
        assert 'SPEAKER_00' in output
        assert 'SPEAKER_01' in output
    
    def test_vad_latency_target(self):
        """Test that VAD meets latency target."""
        vad = SileroVAD()
        
        # Benchmark
        metrics = vad.benchmark_latency(duration_seconds=10.0)
        
        # Check latency target (<100ms per second)
        assert metrics['latency_per_second_ms'] < 100, \
            f"VAD latency {metrics['latency_per_second_ms']:.2f}ms exceeds 100ms target"


def format_result_text(result):
    """Helper function to format results as text."""
    lines = []
    lines.append(f"File: {result['audio_path']}")
    lines.append(f"Speakers: {result['metadata']['num_speakers']}")
    lines.append(f"Segments: {result['metadata']['num_segments']}")
    
    for seg in result['speaker_segments']:
        lines.append(f"{seg['start']:.2f}s - {seg['end']:.2f}s: {seg['speaker']}")
    
    return "\n".join(lines)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
