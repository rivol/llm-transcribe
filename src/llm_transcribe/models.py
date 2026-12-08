"""Pydantic models for transcriber."""

from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple

from pydantic import BaseModel, Field, validator
from .timestamp_utils import format_timestamp, parse_timestamp
from . import defaults
from pydub import AudioSegment


class Config(BaseModel):
    """Application configuration."""
    
    chunk_duration_minutes: int = Field(default=defaults.DEFAULT_CHUNK_DURATION_MINUTES, description="Duration of each audio chunk in minutes")
    overlap_duration_minutes: int = Field(default=defaults.DEFAULT_OVERLAP_DURATION_MINUTES, description="Overlap duration between chunks in minutes")
    default_model: str = Field(default=defaults.DEFAULT_MODEL, description="Default LLM model to use")
    upload_format: str = Field(default=defaults.DEFAULT_UPLOAD_FORMAT, description="Audio format sent to the LLM: flac | wav")
    supported_formats: List[str] = Field(
        default=["wav", "mp3", "m4a", "flac", "ogg", "aac", "mp4", "mkv"],
        description="Supported audio formats"
    )
    
    @validator('upload_format')
    def validate_upload_format(cls, v):
        if v not in defaults.UPLOAD_FORMATS:
            raise ValueError(f"Upload format must be one of {', '.join(defaults.UPLOAD_FORMATS)}")
        return v
    
    @validator('chunk_duration_minutes')
    def validate_chunk_duration(cls, v):
        if v <= 0:
            raise ValueError("Chunk duration must be positive")
        return v
    
    @validator('overlap_duration_minutes')
    def validate_overlap_duration(cls, v):
        if v < 0:
            raise ValueError("Overlap duration must be non-negative")
        return v


class ChunkData(BaseModel):
    """Audio chunk metadata."""
    
    start_time_seconds: float = Field(description="Start time of chunk in seconds")
    end_time_seconds: float = Field(description="End time of chunk in seconds")
    chunk_index: int = Field(description="Index of this chunk (0-based)")
    audio_segment: Optional[AudioSegment] = Field(default=None, description="Audio segment data")
    
    class Config:
        arbitrary_types_allowed = True  # Allow AudioSegment
    
    @validator('start_time_seconds')
    def validate_start_time(cls, v):
        if v < 0:
            raise ValueError("Start time must be non-negative")
        return v
    
    @validator('end_time_seconds')
    def validate_end_time(cls, v, values):
        if v < 0:
            raise ValueError("End time must be non-negative")
        if 'start_time_seconds' in values and v <= values['start_time_seconds']:
            raise ValueError("End time must be greater than start time")
        return v


class TranscriptionLine(BaseModel):
    """A single line of transcription."""
    
    timestamp: float = Field(description="Timestamp in seconds from start of audio")
    speaker: str = Field(description="Speaker name or identifier")
    text: str = Field(description="Transcribed text")
    timestamp_guessed: bool = Field(
        default=False, description="Timestamp was garbled/out of range and copied from the previous line"
    )
    
    @validator('timestamp')
    def validate_timestamp(cls, v):
        if v < 0:
            raise ValueError("Timestamp must be non-negative")
        return v
    
    @property
    def formatted_timestamp(self) -> str:
        """Get timestamp formatted as [HH:MM:SS]."""
        return format_timestamp(self.timestamp)
    
    def __str__(self) -> str:
        return f"{self.formatted_timestamp} {self.speaker}: {self.text}"


class ParseStats(BaseModel):
    """How one LLM response was parsed.

    Every non-empty line falls into exactly one of parsed / salvaged / continuation /
    dropped. ``bad_timestamp`` is the subset of salvaged lines whose timestamp was
    invalid or outside the chunk and was replaced by the previous line's time.
    """

    total: int = 0
    parsed: int = 0  # strict "[MM:SS] Speaker: text"
    salvaged: int = 0  # lenient format: missing/garbled bracket, bold, [HH:MM:SS], no speaker, bad timestamp
    continuation: int = 0  # line without timestamp, appended to the previous line
    bad_timestamp: int = 0
    absolute_timestamp: int = 0  # salvaged: out of relative range but valid as absolute time
    dropped: int = 0

    @property
    def unparsed_ratio(self) -> float:
        """Share of lines that could not be placed in time reliably."""
        if not self.total:
            return 0.0
        return (self.bad_timestamp + self.continuation + self.dropped) / self.total

    def add(self, other: "ParseStats") -> None:
        for field in ("total", "parsed", "salvaged", "continuation", "bad_timestamp", "absolute_timestamp", "dropped"):
            setattr(self, field, getattr(self, field) + getattr(other, field))


class ChunkAttempt(BaseModel):
    """One LLM call for a chunk (kept for the raw audit sidecar)."""

    attempt: int = Field(description="1-based attempt number")
    raw_response: str = Field(default="", description="Raw LLM response text")
    reasoning_content: Optional[str] = Field(default=None, description="Thought summary returned by the model, if any")
    finish_reason: Optional[str] = Field(default=None, description="finish_reason reported by the provider")
    usage: dict = Field(default_factory=dict, description="Token usage reported by the provider")
    cost: Optional[float] = Field(default=None, description="Cost of the call in USD, if known")
    parse_stats: Optional["ParseStats"] = Field(default=None)
    line_count: int = Field(default=0)
    last_timestamp: Optional[float] = Field(default=None, description="Latest absolute timestamp parsed")
    problems: List[str] = Field(default_factory=list, description="Why this attempt was not accepted as clean")
    error: Optional[str] = Field(default=None, description="Exception (type: message) if the call failed")
    retryable: Optional[bool] = Field(default=None, description="Whether the error was considered transient")
    processing_time_seconds: float = Field(default=0.0)


class TranscriptionResult(BaseModel):
    """Result of transcribing a single chunk."""
    
    chunk_index: int = Field(description="Index of the chunk that was transcribed")
    lines: List[TranscriptionLine] = Field(description="Transcription lines")
    raw_response: str = Field(description="Raw LLM response")
    model_used: str = Field(description="LLM model that was used")
    processing_time_seconds: float = Field(description="Time taken to process this chunk")
    parse_stats: Optional[ParseStats] = Field(default=None, description="Parse statistics for raw_response")
    status: str = Field(default="ok", description="ok | degraded | truncated | failed | silent")
    finish_reason: Optional[str] = Field(default=None, description="finish_reason of the selected attempt")
    problems: List[str] = Field(default_factory=list, description="Problems remaining in the selected attempt")
    attempts: List[ChunkAttempt] = Field(default_factory=list, description="All LLM attempts for this chunk")
    selected_attempt: Optional[int] = Field(default=None, description="Attempt number whose output is used")
    context_sent: Optional[str] = Field(default=None, description="Previous-chunk context passed in (absolute times)")
    reused: bool = Field(default=False, description="Taken from an earlier run's sidecar (--resume / --from-sidecar)")
    upload_mime_type: Optional[str] = Field(default=None, description="MIME type of the uploaded chunk audio")
    upload_bytes: Optional[int] = Field(default=None, description="Size of the uploaded chunk audio (before base64)")
    chunk_start_seconds: Optional[float] = Field(default=None)
    chunk_end_seconds: Optional[float] = Field(default=None)
    
    @validator('processing_time_seconds')
    def validate_processing_time(cls, v):
        if v < 0:
            raise ValueError("Processing time must be non-negative")
        return v
    
    @property
    def text(self) -> str:
        """Get the full transcription text."""
        return "\n".join(str(line) for line in self.lines)
    
    def get_last_minute_context(self, chunk_duration_minutes: int = 10, overlap_duration_minutes: int = 1) -> str:
        """Extract the overlap (last ``overlap_duration_minutes``) of transcription for context."""
        if not self.lines:
            return ""
        
        # Start of the overlap with the next chunk = start of the next chunk
        step_minutes = chunk_duration_minutes - overlap_duration_minutes
        last_minute_start_seconds = (self.chunk_index + 1) * step_minutes * 60
        
        # Find lines from the last minute (timestamps are already in seconds)
        context_lines = []
        for line in self.lines:
            if line.timestamp >= last_minute_start_seconds:
                context_lines.append(line)
        
        return "\n".join(str(line) for line in context_lines)


class TranscriptionJob(BaseModel):
    """Complete transcription job information."""
    
    input_file: Path = Field(description="Input audio file path")
    output_file: Path = Field(description="Output transcription file path")
    model: str = Field(description="LLM model to use")
    config: Config = Field(description="Configuration for this job")
    context: Optional[str] = Field(default=None, description="Extra context about the meeting for better transcription")
    chunks: List[ChunkData] = Field(default_factory=list, description="Audio chunks")
    results: List[TranscriptionResult] = Field(default_factory=list, description="Transcription results")
    loudness: Optional[List[Optional[float]]] = Field(
        default=None, description="Per-second RMS level of the recording in dBFS (None = digital silence)"
    )
    started_at: Optional[datetime] = Field(default=None, description="When the job started")
    completed_at: Optional[datetime] = Field(default=None, description="When the job completed")
    
    def silence_map(self):
        """SilenceMap for this recording, or None without loudness data."""
        if not self.loudness:
            return None
        from .silence import SilenceMap

        return SilenceMap(self.loudness)

    @property
    def is_completed(self) -> bool:
        """Check if the job is completed."""
        return self.completed_at is not None
    
    @property
    def total_duration_seconds(self) -> float:
        """Get total processing time."""
        if not self.is_completed or not self.started_at:
            return 0.0
        return (self.completed_at - self.started_at).total_seconds()
    
    def missing_ranges(self, min_gap_seconds: float = 1.0) -> List[Tuple[float, float]]:
        """Time ranges of the audio that no chunk transcribed.

        - ok: covers the whole chunk; silent: too (there is nothing to transcribe);
        - truncated / degraded: only up to its last line with a real timestamp (except a
          degraded chunk that finished normally and only has giant lines);
        - failed, or no result: nothing.
        The overlap with neighbouring chunks may fill the gap.
        """
        if not self.chunks:
            return []
        by_index = {r.chunk_index: r for r in self.results}
        covered: List[Tuple[float, float]] = []
        for chunk in self.chunks:
            result = by_index.get(chunk.chunk_index)
            if result is None:
                continue
            if result.status == "silent":
                covered.append((chunk.start_time_seconds, chunk.end_time_seconds))
                continue
            if result.status == "failed" or not result.lines:
                continue
            end = chunk.end_time_seconds
            only_long_lines = result.problems and all(p.startswith("long lines") for p in result.problems)
            if result.status == "degraded" and result.finish_reason in (None, "stop") and only_long_lines:
                # Complete output, just coarse lines: the audio is covered (long_lines is reported)
                pass
            elif result.status in ("truncated", "degraded"):
                timed = [line.timestamp for line in result.lines if not line.timestamp_guessed]
                if not timed:
                    continue
                end = max(timed)
            covered.append((chunk.start_time_seconds, end))
        covered.sort()

        total_start = min(c.start_time_seconds for c in self.chunks)
        total_end = max(c.end_time_seconds for c in self.chunks)
        missing: List[Tuple[float, float]] = []
        cursor = total_start
        for start, end in covered:
            if start - cursor >= min_gap_seconds:
                missing.append((cursor, start))
            cursor = max(cursor, end)
        if total_end - cursor >= min_gap_seconds:
            missing.append((cursor, total_end))
        return missing

    @property
    def final_transcription(self) -> str:
        """Get the final merged transcription."""
        if not self.results:
            return ""
        
        # Sort results by chunk index
        sorted_results = sorted(self.results, key=lambda r: r.chunk_index)
        
        # Combine all transcriptions
        all_lines = []
        for result in sorted_results:
            all_lines.extend(result.lines)
        
        return "\n".join(str(line) for line in all_lines)