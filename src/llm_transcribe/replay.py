"""Rebuild results from a raw sidecar (--from-sidecar) and reuse finished chunks (--resume).

Stored raw responses are re-parsed, re-checked and re-merged with the current code, so parser
and merge fixes apply to old runs without API calls.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import defaults
from .audio import chunk_bounds_ms
from .audit import read_sidecar
from .llm_client import LLMClient
from .models import ChunkAttempt, ChunkData, Config, TranscriptionJob, TranscriptionResult

logger = logging.getLogger(__name__)

# Provenance fields that must match for --resume to reuse chunks
RESUME_KEYS = (
    "model",
    "effort",
    "request_params",
    "prompt_sha256",
    "meeting_context",
    "chunk_duration_minutes",
    "overlap_duration_minutes",
    "upload_format",
    "chunks",
)


class SidecarError(ValueError):
    pass


def load_sidecar(path: Path) -> Tuple[dict, Dict[int, dict]]:
    """(provenance, {chunk_index: chunk record}); the last record per chunk wins."""
    records = read_sidecar(path)
    if not records or records[0].get("type") != "provenance":
        raise SidecarError(f"{path} does not start with a provenance record")
    chunks = {r["chunk_index"]: r for r in records if r.get("type") == "chunk"}
    return records[0], chunks


def chunks_from_provenance(provenance: dict) -> List[ChunkData]:
    """The chunk layout of the original run (no audio)."""
    total_ms = int(round(provenance["audio_duration_seconds"] * 1000))
    chunk_ms = provenance["chunk_duration_minutes"] * 60 * 1000
    overlap_ms = provenance["overlap_duration_minutes"] * 60 * 1000
    return [
        ChunkData(chunk_index=i, start_time_seconds=a / 1000, end_time_seconds=b / 1000)
        for i, (a, b) in enumerate(chunk_bounds_ms(total_ms, chunk_ms, overlap_ms))
    ]


def result_from_record(record: dict, chunk: ChunkData, client: LLMClient) -> TranscriptionResult:
    """Re-evaluate a stored chunk with the current parser and checks."""
    if record.get("status") == "silent":
        result = TranscriptionResult(
            chunk_index=chunk.chunk_index, lines=[], raw_response="", model_used=record.get("model") or client.model,
            processing_time_seconds=0.0, status="silent",
            chunk_start_seconds=chunk.start_time_seconds, chunk_end_seconds=chunk.end_time_seconds,
        )
    else:
        attempts = []
        for raw in record.get("attempts") or []:
            fields = {k: v for k, v in raw.items() if k in ChunkAttempt.model_fields}
            fields["problems"] = []
            attempts.append(ChunkAttempt(**fields))
        if not attempts:
            # Very old record without attempts: use the selected raw text
            attempts = [ChunkAttempt(attempt=1, raw_response=record.get("raw_text") or "",
                                     finish_reason=record.get("finish_reason"))]
        result = client.reevaluate_attempts(chunk, attempts, record.get("processing_time_seconds") or 0.0)
    result.reused = True
    result.context_sent = record.get("context_sent")
    result.upload_mime_type = record.get("upload_mime_type")
    result.upload_bytes = record.get("upload_bytes")
    return result


def _client_for(provenance: dict) -> LLMClient:
    params = provenance.get("request_params") or {}
    return LLMClient(
        provenance.get("model") or "unknown",
        provenance.get("effort") or "low",
        max_tokens=params.get("max_tokens") or defaults.DEFAULT_MAX_TOKENS,
        temperature=params.get("temperature"),
    )


def job_from_sidecar(path: Path, output_file: Path) -> Tuple[TranscriptionJob, LLMClient]:
    """A finished job rebuilt from a sidecar, for --from-sidecar. Chunks absent from the
    sidecar (a killed run) have no result and show up as missing audio."""
    provenance, records = load_sidecar(path)
    client = _client_for(provenance)
    chunks = chunks_from_provenance(provenance)
    results = []
    for chunk in chunks:
        record = records.get(chunk.chunk_index)
        if record is None:
            logger.warning(f"Chunk {chunk.chunk_index} is not in the sidecar (run interrupted?)")
            continue
        result = result_from_record(record, chunk, client)
        results.append(result)
        for attempt in result.attempts:
            client.request_count += 1
            client.total_cost += attempt.cost or 0.0
    config = Config(
        chunk_duration_minutes=provenance["chunk_duration_minutes"],
        overlap_duration_minutes=provenance["overlap_duration_minutes"],
        upload_format=provenance.get("upload_format") or "wav",
    )
    from datetime import datetime

    now = datetime.now()
    job = TranscriptionJob(
        input_file=Path(provenance.get("input_file") or path),
        output_file=output_file,
        model=client.model,
        config=config,
        context=provenance.get("meeting_context"),
        chunks=chunks,
        results=results,
        loudness=provenance.get("loudness_dbfs"),
        started_at=now,
        completed_at=now,
    )
    return job, client


def _normalized(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def resume_results(path: Path, current_provenance: dict, job: TranscriptionJob, client: LLMClient) -> Dict[int, TranscriptionResult]:
    """Chunks of an earlier run of the same job that can be reused (ok or silent after
    re-checking with the current code). Raises SidecarError if the run does not match."""
    provenance, records = load_sidecar(path)
    mismatched = [
        key for key in RESUME_KEYS
        if _normalized(provenance.get(key)) != _normalized(current_provenance.get(key))
    ]
    if Path(provenance.get("input_file") or "").resolve() != Path(current_provenance["input_file"]).resolve():
        mismatched.insert(0, "input_file")
    if abs((provenance.get("audio_duration_seconds") or 0) - current_provenance["audio_duration_seconds"]) > 0.5:
        mismatched.append("audio_duration_seconds")
    if mismatched:
        raise SidecarError(
            f"{path} is from a different run ({', '.join(mismatched)} differ); "
            f"remove it or run without --resume"
        )
    reuse: Dict[int, TranscriptionResult] = {}
    for chunk in job.chunks:
        record = records.get(chunk.chunk_index)
        if record is None:
            continue
        if abs(record.get("start_seconds", -1) - chunk.start_time_seconds) > 0.01:
            continue
        result = result_from_record(record, chunk, client)
        if result.status in ("ok", "silent"):
            reuse[chunk.chunk_index] = result
    return reuse
