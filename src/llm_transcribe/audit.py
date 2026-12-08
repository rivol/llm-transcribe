"""Raw audit sidecar (OUT.raw.jsonl) and run provenance.

The sidecar keeps everything needed to audit a transcript afterwards without paying
for the LLM calls again: one JSON object per line.

- ``{"type": "provenance", ...}``: model, effort, effective litellm params, versions,
  prompt hash, chunking settings. Written when the run starts.
- ``{"type": "chunk", ...}``: one per chunk, written as soon as the chunk is done:
  index, start/end seconds, status, the selected attempt's finish_reason / usage /
  parse stats / raw text, and every attempt (retries included).
- ``{"type": "summary", ...}``: totals, missing ranges, cost, exit code. Written at
  the end (absent if the run crashed or was interrupted).
"""

import importlib.metadata
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from . import __version__, defaults
from .models import ChunkData, TranscriptionJob, TranscriptionResult

logger = logging.getLogger(__name__)

SIDECAR_SUFFIX = ".raw.jsonl"


def sidecar_path(output_file: Path) -> Path:
    """OUT.txt -> OUT.raw.jsonl"""
    return output_file.with_suffix(SIDECAR_SUFFIX)


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cost_map_source() -> Optional[dict]:
    """Where litellm's price map (used for cost) came from: bundled or fetched remotely."""
    try:
        from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_source_info

        return get_model_cost_map_source_info()
    except Exception:
        return None


def tool_git_sha() -> Optional[str]:
    """Git commit of the llm-transcribe source tree (with '-dirty' if modified), if available."""
    src_dir = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "-C", str(src_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(src_dir), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return None


def build_provenance(engine, job: TranscriptionJob, argv: Optional[List[str]] = None) -> dict:
    """Provenance block describing how a transcript was produced."""
    client = engine.llm_client
    return {
        "type": "provenance",
        "created_at": datetime.now().isoformat(),
        "tool": "llm-transcribe",
        "tool_version": __version__,
        "tool_git_sha": tool_git_sha(),
        "litellm_version": _package_version("litellm"),
        "litellm_cost_map": _cost_map_source(),
        "python_version": platform.python_version(),
        "argv": list(sys.argv if argv is None else argv),
        "input_file": str(job.input_file),
        "output_file": str(job.output_file),
        "model": client.model,
        "effort": client.reasoning_effort,
        "request_params": client.request_params(),
        "effective_params": client.effective_request_params(),
        "safety_settings": client.request_params().get("safety_settings"),
        "chunk_retries": client.chunk_retries,
        "retry_backoff_seconds": list(client.retry_backoff_seconds),
        "timeout_seconds": client.timeout,
        "prompt_sha256": client.prompt_sha256,
        "meeting_context": job.context,
        "silence": job.silence_map().info() if job.loudness else None,
        "loudness_dbfs": job.loudness,
        "upload_format": job.config.upload_format,
        "flac_max_sample_rate": defaults.FLAC_MAX_SAMPLE_RATE,
        "chunk_duration_minutes": job.config.chunk_duration_minutes,
        "overlap_duration_minutes": job.config.overlap_duration_minutes,
        "chunks": len(job.chunks),
        "audio_duration_seconds": job.chunks[-1].end_time_seconds if job.chunks else 0.0,
    }


def chunk_record(chunk: Optional[ChunkData], result: TranscriptionResult, model: str, request_params: dict) -> dict:
    """Sidecar record for one chunk."""
    selected = next((a for a in result.attempts if a.attempt == result.selected_attempt), None)
    return {
        "type": "chunk",
        "chunk_index": result.chunk_index,
        "start_seconds": chunk.start_time_seconds if chunk else result.chunk_start_seconds,
        "end_seconds": chunk.end_time_seconds if chunk else result.chunk_end_seconds,
        "model": model,
        "request_params": request_params,
        "status": result.status,
        "problems": result.problems,
        "selected_attempt": selected.attempt if selected else None,
        "finish_reason": result.finish_reason,
        "usage": selected.usage if selected else {},
        "cost": selected.cost if selected else None,
        "parse_stats": result.parse_stats.model_dump() if result.parse_stats else None,
        "line_count": len(result.lines),
        "processing_time_seconds": result.processing_time_seconds,
        "context_sent": result.context_sent,
        "reused": result.reused,
        "upload_mime_type": result.upload_mime_type,
        "upload_bytes": result.upload_bytes,
        "raw_text": result.raw_response,
        "attempts": [a.model_dump() for a in result.attempts],
    }


class RawSidecar:
    """Append-only writer for OUT.raw.jsonl."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size:
            # Keep the previous run's audit trail (it may be the only record of a better run)
            self.path.replace(self.path.with_name(self.path.name + ".bak"))
        self.path.write_text("", encoding="utf-8")

    def write(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def write_chunk(self, chunk: Optional[ChunkData], result: TranscriptionResult, model: str, request_params: dict) -> None:
        self.write(chunk_record(chunk, result, model, request_params))


def read_sidecar(path: Path) -> List[dict]:
    """Records of a sidecar; a partial last line (killed mid-write) is skipped."""
    records = []
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                logger.warning(f"Ignoring incomplete last record in {path}")
            else:
                raise
    return records


def format_ranges(ranges: List[Tuple[float, float]]) -> List[str]:
    from .timestamp_utils import format_timestamp

    return [f"{format_timestamp(a).strip('[]')}-{format_timestamp(b).strip('[]')}" for a, b in ranges]


def build_run_summary(job: TranscriptionJob, merge_stats, client, exit_code: int, problems: Optional[List[dict]] = None) -> dict:
    """End-of-run totals (also the sidecar's final record)."""
    from .models import ParseStats

    totals = ParseStats()
    for result in job.results:
        if result.parse_stats:
            totals.add(result.parse_stats)
    statuses = [r.status for r in job.results]
    missing = job.missing_ranges()
    # Chunks that never produced a result (e.g. interrupted) count as failed
    never_ran = max(0, len(job.chunks) - len(job.results))
    return {
        "type": "summary",
        "finished_at": datetime.now().isoformat(),
        "chunks": {
            "total": len(job.chunks) or len(job.results),
            "ok": statuses.count("ok"),
            "degraded": statuses.count("degraded"),
            "truncated": statuses.count("truncated"),
            "failed": statuses.count("failed") + never_ran,
            "silent": statuses.count("silent"),
            "retried": sum(1 for r in job.results if len(r.attempts) > 1),
        },
        "lines": {
            "parsed": totals.parsed,
            "salvaged": totals.salvaged,
            "bad_timestamp": totals.bad_timestamp,
            "absolute_timestamp": totals.absolute_timestamp,
            "continuation": totals.continuation,
            "dropped": totals.dropped,
            "overlap_echo_removed": sum(m.echo_dropped for m in merge_stats),
            "overlap_retranscribed_removed": sum(m.covered_dropped for m in merge_stats),
            "written": sum(m.kept for m in merge_stats),
        },
        "problems": problems or [],
        "missing_ranges": format_ranges(missing),
        "missing_ranges_seconds": [[a, b] for a, b in missing],
        "total_cost": client.total_cost,
        "requests": client.request_count,
        "processing_seconds": job.total_duration_seconds,
        "exit_code": exit_code,
    }
