"""Output handling and formatting."""

import logging
import os
import re
import shutil
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Optional, Tuple

from .models import TranscriptionJob, TranscriptionLine, TranscriptionResult

logger = logging.getLogger(__name__)

# Overlap merge tuning
ECHO_TIME_TOLERANCE_S = 10.0  # echoed context line may drift this much from the original
HANDOVER_SLACK_S = 5.0  # lines this close to the previous chunk's last line count as new
ECHO_SIMILARITY = 0.85  # fuzzy text match threshold for longer lines
ECHO_FUZZY_MIN_CHARS = 20
SHORT_LINE_WORDS = 4  # short lines ("Yeah.") must also match the speaker to count as echo


@dataclass
class MergeStats:
    """What the overlap merge did to one chunk."""

    chunk_index: int = 0
    input_lines: int = 0
    kept: int = 0
    echo_dropped: int = 0
    covered_dropped: int = 0


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _is_echo(line: TranscriptionLine, original: TranscriptionLine) -> bool:
    """Whether ``line`` is the model's echo of ``original`` (a previous-chunk line)."""
    if abs(line.timestamp - original.timestamp) > ECHO_TIME_TOLERANCE_S:
        return False
    a, b = _normalize_text(line.text), _normalize_text(original.text)
    if not a or not b:
        return False
    if a == b:
        text_match = True
    elif min(len(a), len(b)) >= ECHO_FUZZY_MIN_CHARS:
        text_match = SequenceMatcher(None, a, b).ratio() >= ECHO_SIMILARITY
    else:
        text_match = False
    if not text_match:
        return False
    if len(a.split()) < SHORT_LINE_WORDS:
        return _normalize_text(line.speaker) == _normalize_text(original.speaker)
    return True


def merge_chunk_lines(
    prev_lines: List[TranscriptionLine],
    cur_lines: List[TranscriptionLine],
) -> Tuple[List[TranscriptionLine], MergeStats]:
    """Return the lines of the current chunk to keep, given the previous chunk's lines.

    See ``OutputHandler.merge_results`` for the rules.
    """
    stats = MergeStats(input_lines=len(cur_lines))
    if not prev_lines:
        stats.kept = len(cur_lines)
        return list(cur_lines), stats

    # The previous chunk's last line (model order), not the max: one stray late timestamp in a
    # chunk that stopped early must not make the next chunk's genuine overlap lines "covered".
    timed = [line for line in prev_lines if not line.timestamp_guessed]
    prev_last = (timed or prev_lines)[-1].timestamp
    # Only lines near the previous chunk's end can be echoed; the time tolerance in
    # _is_echo restricts matches to those.
    candidates = list(prev_lines)
    consumed = [False] * len(candidates)

    kept: List[TranscriptionLine] = []
    handed_over = False
    for line in cur_lines:
        if line.timestamp <= prev_last + ECHO_TIME_TOLERANCE_S:
            match_idx = next(
                (i for i, orig in enumerate(candidates) if not consumed[i] and _is_echo(line, orig)),
                None,
            )
            if match_idx is not None:
                consumed[match_idx] = True
                stats.echo_dropped += 1
                continue
        if not handed_over:
            if line.timestamp < prev_last - HANDOVER_SLACK_S and not line.timestamp_guessed:
                stats.covered_dropped += 1
                continue
            handed_over = True
        kept.append(line)

    stats.kept = len(kept)
    return kept, stats


def backup_path(path: Path) -> Path:
    """meeting.txt -> meeting.txt.bak"""
    return path.with_name(path.name + ".bak")


def atomic_write(path: Path, content: str, backup: bool = True) -> None:
    """Write via a temp file + rename; keep an existing file as ``<name>.bak``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if backup and path.exists():
            shutil.copy2(path, backup_path(path))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class OutputHandler:
    """Handles formatting and writing transcription outputs."""
    
    def __init__(self):
        pass
    
    def format_transcription(self, job: TranscriptionJob) -> str:
        """Format transcription job results into final output.
        
        Args:
            job: Completed TranscriptionJob
            
        Returns:
            Formatted transcription text
        """
        if not job.results:
            return ""
        
        # Sort results by chunk index to ensure proper order
        sorted_results = sorted(job.results, key=lambda r: r.chunk_index)
        
        # Collect all lines from all chunks
        all_lines = []
        for result in sorted_results:
            all_lines.extend(result.lines)
        
        # Format each line
        formatted_lines = []
        for line in all_lines:
            formatted_lines.append(str(line))
        
        return "\n".join(formatted_lines)
    
    def merge_results(self, job: TranscriptionJob) -> Tuple[List[TranscriptionLine], List[MergeStats]]:
        """Merge chunk results into one list of lines, removing overlap duplicates.

        Only the overlap at the start of each chunk is deduplicated. Everything else is
        kept in the order the model produced it, including lines with equal or slightly
        out-of-order timestamps (e.g. a backchannel and the reply in the same second).

        For chunk N > 0, with ``prev_last`` = timestamp of chunk N-1's last (timed) line:
        - Echo: a line at or before ``prev_last`` (+ tolerance) whose text matches one of
          chunk N-1's lines in the overlap (normalized text, timestamp within
          ``ECHO_TIME_TOLERANCE_S``) is the echoed context and is dropped. Each chunk N-1
          line absorbs at most one echo, so genuine repeats ("Yeah." "Yeah.") survive.
        - Covered: until the first kept line of chunk N, lines clearly before
          ``prev_last`` (by more than ``HANDOVER_SLACK_S``) re-transcribe audio that
          chunk N-1 already covered, and are dropped. Lines whose timestamp was guessed
          (garbled) are never dropped this way.
        - Everything from the first kept line on is kept (except later echo matches).

        Args:
            job: TranscriptionJob with results

        Returns:
            Tuple of (merged lines, per-chunk merge stats)
        """
        if not job.results:
            return [], []

        sorted_results = sorted(job.results, key=lambda r: r.chunk_index)

        merged: List[TranscriptionLine] = []
        stats: List[MergeStats] = []
        prev_lines: List[TranscriptionLine] = []

        for result in sorted_results:
            kept, chunk_stats = merge_chunk_lines(prev_lines, result.lines)
            chunk_stats.chunk_index = result.chunk_index
            if chunk_stats.echo_dropped or chunk_stats.covered_dropped:
                logger.debug(
                    f"Chunk {result.chunk_index} merge: dropped {chunk_stats.echo_dropped} echoed context "
                    f"lines and {chunk_stats.covered_dropped} lines already covered by previous chunk"
                )
            merged.extend(kept)
            stats.append(chunk_stats)
            prev_lines = result.lines

        return merged, stats

    def deduplicate_overlapping_content(self, job: TranscriptionJob) -> List[str]:
        """Remove duplicate content from overlapping chunks.

        Args:
            job: TranscriptionJob with results

        Returns:
            List of formatted lines with duplicates removed
        """
        lines, _ = self.merge_results(job)
        return [str(line) for line in lines]

    def write_transcription_file(self, job: TranscriptionJob, deduplicate: bool = True) -> None:
        """Write transcription to output file.
        
        Args:
            job: Completed TranscriptionJob
            deduplicate: Whether to remove duplicate content from overlaps
        """
        if not job.results:
            logger.warning("No results to write")
            return
        
        logger.info(f"Writing transcription to {job.output_file}")
        
        # Format content
        if deduplicate:
            lines = self.deduplicate_overlapping_content(job)
            content = "\n".join(lines)
        else:
            content = self.format_transcription(job)
        
        atomic_write(job.output_file, content)
        logger.info(f"Transcription written: {len(content)} characters")
    
    def create_summary_report(self, job: TranscriptionJob) -> str:
        """Create a summary report of the transcription job.
        
        Args:
            job: Completed TranscriptionJob
            
        Returns:
            Summary report as string
        """
        if not job.is_completed:
            return "Job not completed"
        
        # Calculate statistics
        total_lines = sum(len(result.lines) for result in job.results)
        total_processing_time = sum(result.processing_time_seconds for result in job.results)
        avg_processing_time = total_processing_time / len(job.results) if job.results else 0
        
        # Count successful chunks
        successful_chunks = sum(1 for result in job.results if result.lines)
        failed_chunks = len(job.results) - successful_chunks
        
        # Get audio duration if available
        audio_duration = 0
        if job.chunks:
            audio_duration = job.chunks[-1].end_time_seconds
        
        report = f"""Transcription Summary Report
{'=' * 50}

Input File: {job.input_file}
Output File: {job.output_file}
Model Used: {job.model}

Audio Information:
- Duration: {audio_duration:.2f} seconds ({audio_duration/60:.2f} minutes)
- Total Chunks: {len(job.chunks)}
- Chunk Duration: {job.config.chunk_duration_minutes} minutes
- Overlap Duration: {job.config.overlap_duration_minutes} minutes

Processing Results:
- Successful Chunks: {successful_chunks}
- Failed Chunks: {failed_chunks}
- Total Lines: {total_lines}
- Total Processing Time: {total_processing_time:.2f} seconds
- Average Time per Chunk: {avg_processing_time:.2f} seconds
- Job Duration: {job.total_duration_seconds:.2f} seconds

Performance:
- Audio/Processing Ratio: {audio_duration/total_processing_time:.2f}x
- Real-time Factor: {total_processing_time/audio_duration:.2f}
"""
        
        return report
    
    def write_summary_report(self, job: TranscriptionJob, report_file: Optional[Path] = None) -> None:
        """Write summary report to file.
        
        Args:
            job: Completed TranscriptionJob
            report_file: Optional path for report file (defaults to output_file.report.txt)
        """
        if report_file is None:
            report_file = job.output_file.with_suffix('.report.txt')
        
        report = self.create_summary_report(job)
        
        logger.info(f"Writing summary report to {report_file}")
        
        # Ensure output directory exists
        report_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"Summary report written: {report_file}")
    
    def format_for_json(self, job: TranscriptionJob) -> dict:
        """Format transcription job as JSON-serializable dictionary.
        
        Args:
            job: TranscriptionJob to format
            
        Returns:
            Dictionary representation
        """
        return {
            "input_file": str(job.input_file),
            "output_file": str(job.output_file),
            "model": job.model,
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
            "total_duration_seconds": job.total_duration_seconds,
            "chunks": [
                {
                    "chunk_index": chunk.chunk_index,
                    "start_time_seconds": chunk.start_time_seconds,
                    "end_time_seconds": chunk.end_time_seconds,
                }
                for chunk in job.chunks
            ],
            "results": [
                {
                    "chunk_index": result.chunk_index,
                    "lines": [
                        {
                            "timestamp": line.formatted_timestamp,
                            "speaker": line.speaker,
                            "text": line.text
                        }
                        for line in result.lines
                    ],
                    "model_used": result.model_used,
                    "processing_time_seconds": result.processing_time_seconds,
                    "status": result.status,
                    "finish_reason": result.finish_reason,
                    "problems": result.problems,
                    "parse_stats": result.parse_stats.model_dump() if result.parse_stats else None,
                    "attempts": len(result.attempts),
                    "raw_response": result.raw_response,
                }
                for result in job.results
            ],
            "final_transcription": job.final_transcription
        }
    
    def export_job_results(self, job: TranscriptionJob, export_formats: List[str] = None) -> None:
        """Export job results in multiple formats.
        
        Args:
            job: Completed TranscriptionJob
            export_formats: List of formats to export ('txt', 'json', 'report')
        """
        if export_formats is None:
            export_formats = ['txt']
        
        for format_type in export_formats:
            if format_type == 'txt':
                self.write_transcription_file(job)
            elif format_type == 'json':
                import json
                json_file = job.output_file.with_suffix('.json')
                data = self.format_for_json(job)
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                logger.info(f"JSON export written: {json_file}")
            elif format_type == 'report':
                self.write_summary_report(job)
            else:
                logger.warning(f"Unknown export format: {format_type}")