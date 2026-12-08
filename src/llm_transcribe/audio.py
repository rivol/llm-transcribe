"""Audio processing using pydub."""

import logging
from io import BytesIO
from pathlib import Path
from typing import List

from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

from . import defaults
from .models import ChunkData, Config

logger = logging.getLogger(__name__)


def chunk_bounds_ms(total_ms: int, chunk_ms: int, overlap_ms: int) -> List[tuple]:
    """(start, end) in ms of each chunk: fixed-length windows stepping by chunk - overlap."""
    bounds = []
    start = 0
    while start < total_ms:
        end = min(start + chunk_ms, total_ms)
        bounds.append((start, end))
        if end >= total_ms:
            break
        start += chunk_ms - overlap_ms
    return bounds


class UploadTooLargeError(ValueError):
    """A chunk cannot be encoded small enough for an inline upload."""


def base64_size(data: bytes) -> int:
    return 4 * ((len(data) + 2) // 3)


class AudioProcessor:
    """Handles audio file processing and chunking."""
    
    def __init__(self, config: Config):
        self.config = config
    
    def load_audio(self, file_path: Path) -> AudioSegment:
        """Load audio file and return AudioSegment.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            AudioSegment object
            
        Raises:
            FileNotFoundError: If file doesn't exist
            CouldntDecodeError: If file can't be decoded
            ValueError: If file format is not supported
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # Check if file extension is supported
        file_extension = file_path.suffix.lower().lstrip('.')
        if file_extension not in self.config.supported_formats:
            raise ValueError(
                f"Unsupported audio format: {file_extension}. "
                f"Supported formats: {', '.join(self.config.supported_formats)}"
            )
        
        try:
            logger.info(f"Loading audio file: {file_path}")
            audio = AudioSegment.from_file(str(file_path))
            logger.info(f"Audio loaded: {len(audio) / 1000:.2f}s duration, {audio.frame_rate}Hz sample rate")
            return audio
        except CouldntDecodeError as e:
            raise CouldntDecodeError(f"Could not decode audio file {file_path}: {e}")
    
    def create_chunks(self, audio: AudioSegment) -> List[ChunkData]:
        """Split audio into overlapping chunks.
        
        Args:
            audio: AudioSegment to split
            
        Returns:
            List of ChunkData objects
        """
        chunks = []
        
        # Convert durations to milliseconds
        chunk_duration_ms = self.config.chunk_duration_minutes * 60 * 1000
        overlap_duration_ms = self.config.overlap_duration_minutes * 60 * 1000
        step_size_ms = chunk_duration_ms - overlap_duration_ms
        
        total_duration_ms = len(audio)
        
        logger.info(f"Creating chunks: {chunk_duration_ms / 1000:.0f}s chunks with {overlap_duration_ms / 1000:.0f}s overlap")
        
        for chunk_index, (start_time_ms, end_time_ms) in enumerate(
            chunk_bounds_ms(total_duration_ms, chunk_duration_ms, overlap_duration_ms)
        ):
            chunk_data = ChunkData(
                start_time_seconds=start_time_ms / 1000,
                end_time_seconds=end_time_ms / 1000,
                chunk_index=chunk_index,
                audio_segment=audio[start_time_ms:end_time_ms]
            )
            chunks.append(chunk_data)
            logger.debug(f"Created chunk {chunk_index}: {chunk_data.start_time_seconds:.1f}s - {chunk_data.end_time_seconds:.1f}s")
        
        logger.info(f"Created {len(chunks)} chunks from {total_duration_ms / 1000:.2f}s audio")
        return chunks
    
    def export_chunk_to_bytes(self, chunk: ChunkData, format: str = "wav") -> bytes:
        """Export audio chunk to bytes.
        
        Args:
            chunk: ChunkData with audio segment
            format: Audio format for export
            
        Returns:
            Audio data as bytes
        """
        if chunk.audio_segment is None:
            raise ValueError("ChunkData has no audio segment")
        
        # Export to bytes
        from io import BytesIO
        buffer = BytesIO()
        chunk.audio_segment.export(buffer, format=format)
        return buffer.getvalue()
    
    @staticmethod
    def _encode_flac(segment: AudioSegment, rate: int) -> bytes:
        """FLAC, mono, 16-bit at ``rate``; ffmpeg does the downmix and resampling (with filtering)."""
        buffer = BytesIO()
        segment.export(buffer, format="flac", parameters=["-ac", "1", "-ar", str(rate), "-sample_fmt", "s16"])
        return buffer.getvalue()
    
    def export_chunk_for_upload(self, chunk: ChunkData, upload_format: str = None) -> tuple[bytes, str]:
        """Encode a chunk for sending to the LLM (inline, base64).
        
        FLAC: mono, 16-bit, sample rate capped at 16 kHz (kept if the source is lower).
        WAV: the chunk as-is (previous behaviour).
        If the base64 payload would exceed ``MAX_INLINE_UPLOAD_BYTES`` (Gemini's inline request
        limit is ~20 MB), fall back to FLAC at 16 kHz, then 8 kHz; if that is still too big,
        raise UploadTooLargeError.
        
        Args:
            chunk: ChunkData with audio segment
            upload_format: "flac" or "wav" (default: config.upload_format)
            
        Returns:
            Tuple of (audio bytes, MIME type)
        """
        upload_format = upload_format or self.config.upload_format
        if upload_format not in defaults.UPLOAD_FORMATS:
            raise ValueError(f"Unsupported upload format: {upload_format}")
        if chunk.audio_segment is None:
            raise ValueError("ChunkData has no audio segment")
        
        segment = chunk.audio_segment
        candidates = []
        if upload_format == "wav":
            candidates.append(("wav", None))
        for rate in (defaults.FLAC_MAX_SAMPLE_RATE, defaults.FLAC_FALLBACK_SAMPLE_RATE):
            rate = min(rate, segment.frame_rate)
            if ("flac", rate) not in candidates:
                candidates.append(("flac", rate))
        
        size = 0
        for i, (fmt, rate) in enumerate(candidates):
            if fmt == "wav":
                data, mime = self.export_chunk_to_bytes(chunk, "wav"), "audio/wav"
            else:
                data, mime = self._encode_flac(segment, rate), "audio/flac"
            size = base64_size(data)
            if size <= defaults.MAX_INLINE_UPLOAD_BYTES:
                if i > 0:
                    logger.warning(
                        f"Chunk {chunk.chunk_index}: upload too large in the requested format; "
                        f"sending {fmt}{f' at {rate} Hz' if rate else ''} ({size / 1e6:.1f} MB base64)"
                    )
                return data, mime
        raise UploadTooLargeError(
            f"Chunk {chunk.chunk_index} is {size / 1e6:.1f} MB base64 even as 8 kHz FLAC "
            f"(limit {defaults.MAX_INLINE_UPLOAD_BYTES / 1e6:.0f} MB); use a smaller --chunk-duration"
        )
    
    def get_audio_info(self, audio: AudioSegment) -> dict:
        """Get information about audio file.
        
        Args:
            audio: AudioSegment to analyze
            
        Returns:
            Dictionary with audio information
        """
        return {
            "duration_seconds": len(audio) / 1000,
            "sample_rate": audio.frame_rate,
            "channels": audio.channels,
            "sample_width": audio.sample_width,
            "frame_count": audio.frame_count(),
            "max_possible_amplitude": audio.max_possible_amplitude
        }
    
    def process_file(self, file_path: Path) -> tuple[AudioSegment, List[ChunkData]]:
        """Process audio file and return audio and chunks.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Tuple of (AudioSegment, List[ChunkData])
        """
        # Load audio
        audio = self.load_audio(file_path)
        
        # Create chunks
        chunks = self.create_chunks(audio)
        
        # Log summary
        info = self.get_audio_info(audio)
        logger.info(f"Processed audio file: {info['duration_seconds']:.2f}s, {len(chunks)} chunks")
        
        return audio, chunks