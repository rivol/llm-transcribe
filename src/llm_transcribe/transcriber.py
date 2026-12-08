"""Core transcription engine."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import defaults
from .audio import AudioProcessor, UploadTooLargeError
from .silence import loudness_per_second
from .llm_client import LLMClient
from .models import ChunkData, Config, TranscriptionJob, TranscriptionResult

logger = logging.getLogger(__name__)


class TranscriptionEngine:
    """Core engine for orchestrating transcription process."""
    
    def __init__(
        self,
        config: Config,
        model: str = defaults.DEFAULT_MODEL,
        reasoning_effort: str = defaults.DEFAULT_EFFORT,
        max_tokens: int = defaults.DEFAULT_MAX_TOKENS,
        temperature: Optional[float] = defaults.DEFAULT_TEMPERATURE,
        chunk_retries: int = defaults.DEFAULT_CHUNK_RETRIES,
        timeout: float = defaults.DEFAULT_TIMEOUT_SECONDS,
    ):
        self.config = config
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.audio_processor = AudioProcessor(config)
        self.llm_client = LLMClient(
            model,
            reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            chunk_retries=chunk_retries,
            timeout=timeout,
        )
    
    def create_job(self, input_file: Path, output_file: Path, model: Optional[str] = None, context: Optional[str] = None) -> TranscriptionJob:
        """Create a new transcription job.
        
        Args:
            input_file: Path to input audio file
            output_file: Path to output transcription file
            model: Optional model override
            context: Optional context about the meeting for better transcription
            
        Returns:
            TranscriptionJob object
        """
        job_model = model or self.model
        
        job = TranscriptionJob(
            input_file=input_file,
            output_file=output_file,
            model=job_model,
            config=self.config,
            context=context
        )
        
        return job
    
    def prepare_job(self, job: TranscriptionJob) -> TranscriptionJob:
        """Prepare job by processing audio and creating chunks.
        
        Args:
            job: TranscriptionJob to prepare
            
        Returns:
            Updated TranscriptionJob with chunks
        """
        logger.info(f"Preparing transcription job for {job.input_file}")
        
        # Process audio file
        audio, chunks = self.audio_processor.process_file(job.input_file)
        
        # Update job with chunks
        job.chunks = chunks
        job.loudness = loudness_per_second(audio)
        silence = job.silence_map()
        if silence is not None:
            logger.info(
                f"Loudness: speech level {silence.speech_level} dBFS, silence below {silence.threshold:.1f} dBFS"
            )
        
        logger.info(f"Job prepared: {len(chunks)} chunks to process")
        return job
    
    def extract_context(self, previous_result: TranscriptionResult, chunk_start_seconds: Optional[float] = None) -> str:
        """Extract context from previous transcription result.
        
        The context is the previous chunk's lines inside the overlap, i.e. at or after the
        start of the chunk being transcribed. If there are none (e.g. the previous chunk was
        truncated or its timestamps were garbled), no context is sent: lines from before the
        chunk start would have to be clamped to [00:00], and the model echoes them back.
        
        Args:
            previous_result: Previous chunk's transcription result
            chunk_start_seconds: Start of the chunk the context is for (default: derived from config)
            
        Returns:
            Context string for next chunk ("" for no context)
        """
        if not previous_result.lines:
            return ""
        
        if chunk_start_seconds is None:
            context = previous_result.get_last_minute_context(
                self.config.chunk_duration_minutes, self.config.overlap_duration_minutes
            )
        else:
            context = "\n".join(
                str(line) for line in previous_result.lines if line.timestamp >= chunk_start_seconds
            )
        
        if context:
            logger.debug(f"Extracted context: {len(context)} characters")
        else:
            logger.warning(
                f"No lines from chunk {previous_result.chunk_index} in the overlap; "
                f"transcribing chunk {previous_result.chunk_index + 1} without context"
            )
        return context
    
    
    def process_chunk(self, job: TranscriptionJob, chunk_index: int, progress_callback: Optional[Callable] = None) -> TranscriptionResult:
        """Process a single chunk.
        
        Args:
            job: TranscriptionJob being processed
            chunk_index: Index of chunk to process
            progress_callback: Optional callback for progress updates
            
        Returns:
            TranscriptionResult for the chunk
        """
        if chunk_index >= len(job.chunks):
            raise ValueError(f"Chunk index {chunk_index} out of range")
        
        chunk = job.chunks[chunk_index]
        
        silence = job.silence_map()
        if silence is not None and silence.is_silent(chunk.start_time_seconds, chunk.end_time_seconds):
            # Never send silence: the model invents speech for it (seen on argon)
            sound = silence.sound_seconds(chunk.start_time_seconds, chunk.end_time_seconds)
            logger.info(f"Chunk {chunk_index} is silent ({sound}s above {silence.threshold:.1f} dBFS); not sent")
            if progress_callback:
                progress_callback(chunk_index, len(job.chunks), f"Chunk {chunk_index + 1}/{len(job.chunks)} silent")
            return TranscriptionResult(
                chunk_index=chunk_index, lines=[], raw_response="", model_used=self.llm_client.model,
                processing_time_seconds=0.0, status="silent", problems=[],
                chunk_start_seconds=chunk.start_time_seconds, chunk_end_seconds=chunk.end_time_seconds,
            )
        
        # Extract context from previous chunk if available
        context = None
        if chunk_index > 0 and job.results:
            # Find the previous result
            previous_results = [r for r in job.results if r.chunk_index == chunk_index - 1]
            if previous_results:
                context = self.extract_context(previous_results[0], chunk.start_time_seconds) or None
        
        # Convert audio to bytes
        try:
            audio_bytes, mime_type = self.audio_processor.export_chunk_for_upload(chunk)
        except UploadTooLargeError as e:
            logger.error(str(e))
            return TranscriptionResult(
                chunk_index=chunk_index, lines=[], raw_response=f"Error: {e}", model_used=self.llm_client.model,
                processing_time_seconds=0.0, status="failed", problems=[f"upload too large: {e}"],
                chunk_start_seconds=chunk.start_time_seconds, chunk_end_seconds=chunk.end_time_seconds,
            )
        logger.info(
            f"Chunk {chunk_index} upload: {len(audio_bytes) / 1e6:.2f} MB {mime_type} "
            f"({len(audio_bytes) * 4 / 3 / 1e6:.2f} MB base64)"
        )
        
        # Call progress callback if provided
        if progress_callback:
            progress_callback(chunk_index, len(job.chunks), f"Processing chunk {chunk_index + 1}/{len(job.chunks)}")
        
        # Transcribe chunk (pass job context and chunk context)
        result = self.llm_client.transcribe_chunk(chunk, audio_bytes, context, job.context, mime_type=mime_type)
        result.context_sent = context
        result.upload_mime_type = mime_type
        result.upload_bytes = len(audio_bytes)
        
        # Timestamps are already absolute from llm_client.parse_transcription_response
        return result
    
    def process_job(self, job: TranscriptionJob, progress_callback: Optional[Callable] = None,
                    result_callback: Optional[Callable[[ChunkData, TranscriptionResult], None]] = None,
                    reuse: Optional[Dict[int, TranscriptionResult]] = None) -> TranscriptionJob:
        """Process entire transcription job.
        
        Args:
            job: TranscriptionJob to process
            progress_callback: Optional callback for progress updates
            result_callback: Optional callback(chunk, result) after each chunk (e.g. raw sidecar)
            reuse: Results of an earlier run to use instead of calling the API (--resume)
            
        Returns:
            Completed TranscriptionJob
        """
        logger.info(f"Starting transcription job: {len(job.chunks)} chunks")
        
        job.started_at = datetime.now()
        
        try:
            # Process each chunk
            for chunk_index in range(len(job.chunks)):
                logger.info(f"Processing chunk {chunk_index + 1}/{len(job.chunks)}")
                
                if reuse and chunk_index in reuse:
                    result = reuse[chunk_index]
                    logger.info(f"Chunk {chunk_index}: reusing {result.status} result from the earlier run")
                    if progress_callback:
                        progress_callback(chunk_index, len(job.chunks), f"Chunk {chunk_index + 1}/{len(job.chunks)} reused")
                else:
                    result = self.process_chunk(job, chunk_index, progress_callback)
                job.results.append(result)
                if result_callback:
                    result_callback(job.chunks[chunk_index], result)
                
                # Log progress
                if result.status == "failed":
                    logger.error(f"Chunk {chunk_index + 1} failed: no transcription")
                else:
                    logger.info(f"Chunk {chunk_index + 1} completed: {len(result.lines)} lines ({result.status})")
            
            job.completed_at = datetime.now()
            logger.info(f"Transcription job completed in {job.total_duration_seconds:.2f}s")
            
        except Exception as e:
            logger.error(f"Error processing job: {e}")
            job.completed_at = datetime.now()
            raise
        
        return job
    
    def transcribe_file(self, 
                       input_file: Path, 
                       output_file: Path, 
                       model: Optional[str] = None,
                       context: Optional[str] = None,
                       progress_callback: Optional[Callable] = None) -> TranscriptionJob:
        """Transcribe an audio file from start to finish.
        
        Args:
            input_file: Path to input audio file
            output_file: Path to output transcription file
            model: Optional model override
            context: Optional context about the meeting for better transcription
            progress_callback: Optional callback for progress updates
            
        Returns:
            Completed TranscriptionJob
        """
        logger.info(f"Starting transcription: {input_file} -> {output_file}")
        
        # Create and prepare job
        job = self.create_job(input_file, output_file, model, context)
        job = self.prepare_job(job)
        
        # Process job
        job = self.process_job(job, progress_callback)
        
        return job
    
    def test_setup(self) -> bool:
        """Test that the transcription engine is properly configured.
        
        Returns:
            True if setup is valid, False otherwise
        """
        try:
            # Test LLM connection
            if not self.llm_client.test_connection():
                logger.error("LLM client connection test failed")
                return False
            
            logger.info("Transcription engine setup test passed")
            return True
            
        except Exception as e:
            logger.error(f"Setup test failed: {e}")
            return False