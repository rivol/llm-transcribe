"""LLM client using LiteLLM."""

import base64
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import litellm
from litellm import completion, completion_cost

from . import defaults
from .quality import find_long_lines, find_repetition
from .models import ChunkAttempt, ChunkData, ParseStats, TranscriptionLine, TranscriptionResult
from .timestamp_utils import format_timestamp, parse_timestamp_from_text

logger = logging.getLogger(__name__)

@dataclass
class LLMCall:
    """Outcome of one successful completion() call."""

    text: str
    finish_reason: Optional[str] = None
    usage: dict = field(default_factory=dict)
    cost: Optional[float] = None
    reasoning_content: Optional[str] = None


# Indirection so tests can skip the retry backoff
_sleep = time.sleep


class EmptyResponseError(ValueError):
    """The model returned no text (e.g. blocked: finish_reason=content_filter)."""

    def __init__(self, finish_reason: Optional[str], usage: Optional[dict] = None, cost: Optional[float] = None):
        super().__init__(f"Empty response from LLM (finish_reason={finish_reason})")
        self.finish_reason = finish_reason
        self.usage = usage or {}
        self.cost = cost


# Never worth retrying: bad request, auth, missing model / permission
_NON_RETRYABLE_ERRORS = (
    litellm.AuthenticationError,
    litellm.BadRequestError,
    litellm.NotFoundError,
    litellm.PermissionDeniedError,
)
# Transient: timeouts, connection problems, rate limits, 5xx, empty/blocked responses
_RETRYABLE_ERRORS = (
    litellm.Timeout,
    litellm.APIConnectionError,
    litellm.RateLimitError,
    litellm.ServiceUnavailableError,
    litellm.InternalServerError,
    litellm.BadGatewayError,
    EmptyResponseError,
)


def is_retryable_error(error: Exception) -> bool:
    """Whether a failed chunk request is worth retrying."""
    if isinstance(error, _NON_RETRYABLE_ERRORS):
        return False
    if isinstance(error, _RETRYABLE_ERRORS):
        return True
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    return False


def _provider(model: str) -> Optional[str]:
    try:
        return litellm.get_llm_provider(model)[1]
    except Exception:
        return None


def is_gemini_model(model: str) -> bool:
    """Gemini via Google AI Studio (gemini/...) or Vertex AI."""
    return "gemini" in model.split("/")[-1].lower() and _provider(model) in ("gemini", "vertex_ai", "vertex_ai_beta")


def ignores_sampling_params(model: str) -> bool:
    """Models that ignore temperature/top_p/top_k (Google: remove them for gemini-4)."""
    return model.split("/")[-1].lower().startswith("gemini-4")


def gemini_safety_settings() -> List[dict]:
    """litellm `safety_settings` (sent as Gemini safetySettings) with every category at BLOCK_NONE."""
    return [
        {"category": category, "threshold": defaults.GEMINI_SAFETY_THRESHOLD}
        for category in defaults.GEMINI_SAFETY_CATEGORIES
    ]


def _usage_dict(response) -> dict:
    """Token usage of a litellm response as a plain JSON-serializable dict."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    try:
        return usage.model_dump(exclude_none=True)
    except Exception:
        try:
            return dict(usage)
        except Exception:
            return {}


CONTEXT_PROMPT_TEMPLATE = """Context from previous chunk:
{context}

IMPORTANT INSTRUCTIONS:
1. First, output the context above EXACTLY as shown (verbatim)
2. Then, continue transcribing from where the context ends
3. Maintain speaker consistency throughout
4. The context helps you understand the conversation flow and speaker identities

Start your output by repeating the context lines exactly, then add new transcription."""

NO_CONTEXT_PROMPT = "Please transcribe this audio chunk. Start timestamps from [00:00], use [MM:SS] format, and increment naturally."

MEETING_CONTEXT_TEMPLATE = "\n\nAdditional context for this meeting:\n{meeting_context}\n\nUse this context to better understand the conversation and improve transcription accuracy."


# A relative timestamp may exceed the chunk length by this much before it's treated as garbled
TIMESTAMP_RANGE_SLACK_S = 30.0
MAX_SPEAKER_CHARS = 40
MAX_SPEAKER_WORDS = 6

# Timestamp at line start: "[MM:SS]", "[M:SS]", "[HH:MM:SS]", also with a missing or garbled
# closing bracket ("[05:37: Speaker 1: ...", "[05:37 Speaker 1: ...").
_TS_PART = r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?"
_TS_RE = re.compile(
    r"^[\[(]\s*(?P<ts>" + _TS_PART + r")"
    r"(?:\s*[-–]\s*" + _TS_PART + r")?"  # "[05:37 - 05:45]": a range, use its start
    r"\s*(?P<close>\]|\)|:(?!\d)|(?=\s)|$)\s*(?P<rest>.*)$"
)
_STRICT_RE = re.compile(r"^\[\d{1,2}:\d{2}\]\s*[^:]+:\s")
# "Speaker: text" - the colon must not be followed by a digit, so "12:30 PM" is not a speaker
_SPEAKER_RE = re.compile(r"^(?P<speaker>[^:]+?)\s*:(?!\d)\s*(?P<text>.*)$")


def _timestamp_to_seconds(ts: str) -> Optional[float]:
    ts, _, fraction = ts.replace(",", ".").partition(".")
    parts = [int(p) for p in ts.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        hours = 0
    else:
        hours, minutes, seconds = parts
        if minutes >= 60:
            return None
    if seconds >= 60:
        return None
    return float(hours * 3600 + minutes * 60 + seconds) + (float(f"0.{fraction}") if fraction else 0.0)


def _split_speaker(rest: str) -> tuple[Optional[str], str]:
    """Split "Speaker: text" into (speaker, text); (None, rest) if there is no valid speaker."""
    m = _SPEAKER_RE.match(rest)
    if not m:
        return None, rest
    speaker = m.group("speaker").strip(" *_-\t")
    if not speaker or len(speaker) > MAX_SPEAKER_CHARS or len(speaker.split()) > MAX_SPEAKER_WORDS:
        return None, rest
    return speaker, m.group("text").strip()


def parse_transcript_text(
    response_text: str,
    chunk_start_seconds: float,
    chunk_duration_seconds: Optional[float] = None,
) -> tuple[List[TranscriptionLine], ParseStats]:
    """Parse an LLM response into lines with absolute timestamps, plus parse stats.

    Accepts ``[MM:SS]``, ``[M:SS]`` and ``[HH:MM:SS]`` (relative to the chunk), optionally with
    milliseconds (``[00:05:37.250]``), ranges (``[05:37 - 05:45]``, start is used), round
    brackets (``(05:37)``), a missing or garbled closing bracket, and markdown bold. A timestamp outside the chunk
    (0 .. duration + slack) or with invalid values is treated as garbled and gets the
    previous line's time (flagged ``timestamp_guessed``), unless it is in range as an absolute
    time, i.e. ``ts - chunk_start`` is inside the chunk. A line without a timestamp is appended to the previous line.
    A "speaker" longer than ~40 chars / 6 words is treated as text (speaker "Unknown").
    """
    stats = ParseStats()
    lines: List[TranscriptionLine] = []
    strict_flags: List[bool] = []  # parallel to lines: strict format (parsed) vs salvaged
    max_relative = None
    if chunk_duration_seconds is not None:
        max_relative = chunk_duration_seconds + TIMESTAMP_RANGE_SLACK_S

    for raw_line in response_text.strip().split("\n"):
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        stats.total += 1
        clean = line.replace("**", "").strip()
        clean = re.sub(r"^[-*+]\s+(?=\[)", "", clean)

        m = _TS_RE.match(clean)
        if not m:
            if lines:
                prev = lines[-1]
                prev.text = f"{prev.text} {clean}".strip() if prev.text else clean
                stats.continuation += 1
                logger.debug(f"Continuation line appended to previous: {line}")
            else:
                stats.dropped += 1
                logger.warning(f"Could not parse line: {line}")
            continue

        strict = clean == line and bool(_STRICT_RE.match(line))
        rest = m.group("rest").lstrip(":-– \t")
        speaker, text = _split_speaker(rest)
        if speaker is None:
            speaker, strict = "Unknown", False

        relative = _timestamp_to_seconds(m.group("ts"))
        bad_ts = relative is None or relative < 0 or (max_relative is not None and relative > max_relative)
        absolute = (
            bad_ts
            and relative is not None
            and max_relative is not None
            and chunk_start_seconds > 0
            and 0 <= relative - chunk_start_seconds <= max_relative
        )
        if absolute:
            # The model wrote absolute time (e.g. [45:10] in the chunk starting at 45:00)
            timestamp = relative
            bad_ts = False
            stats.absolute_timestamp += 1
            logger.debug(f"Absolute timestamp in chunk at {chunk_start_seconds:.0f}s: {line}")
        elif bad_ts:
            timestamp = lines[-1].timestamp if lines else chunk_start_seconds
            stats.bad_timestamp += 1
            logger.debug(f"Garbled/out-of-range timestamp, using previous line's time: {line}")
        else:
            timestamp = chunk_start_seconds + relative

        clean_line = strict and not bad_ts and not absolute
        if not clean_line:
            logger.debug(f"Salvaged line: {line}")
        lines.append(TranscriptionLine(timestamp=timestamp, speaker=speaker, text=text, timestamp_guessed=bad_ts))
        strict_flags.append(clean_line)

    # A timestamp+speaker line whose text never arrived (no continuation) carries nothing
    kept: List[TranscriptionLine] = []
    for ln, is_strict in zip(lines, strict_flags):
        if not ln.text.strip():
            stats.dropped += 1
            logger.warning(f"Dropping line without text: {ln}")
        elif is_strict:
            stats.parsed += 1
            kept.append(ln)
        else:
            stats.salvaged += 1
            kept.append(ln)

    return kept, stats


class LLMClient:
    """Client for interacting with LLMs via LiteLLM."""
    
    def __init__(
        self,
        model: str = defaults.DEFAULT_MODEL,
        reasoning_effort: str = defaults.DEFAULT_EFFORT,
        max_tokens: int = defaults.DEFAULT_MAX_TOKENS,
        temperature: Optional[float] = defaults.DEFAULT_TEMPERATURE,
        chunk_retries: int = defaults.DEFAULT_CHUNK_RETRIES,
        retry_backoff_seconds: Sequence[float] = defaults.RETRY_BACKOFF_SECONDS,
        timeout: float = defaults.DEFAULT_TIMEOUT_SECONDS,
    ):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.chunk_retries = chunk_retries
        self.retry_backoff_seconds = tuple(retry_backoff_seconds)
        self.timeout = timeout
        self.total_cost = 0.0
        self.request_count = 0
        self._cost_warning_logged = False
        self._effective_params_logged = False
        self._temperature_note_logged = False
        
        # System message for transcription
        self.system_message = """You are a professional transcriptionist. Your task is to transcribe audio content with high accuracy, including both verbal speech and non-verbal clues.

Instructions:
1. Listen to the audio carefully and transcribe all speech
2. Include timestamps for each speaker turn in the format [MM:SS]
3. IMPORTANT: Use timestamps relative to this audio chunk, starting from [00:00]
4. The first speaker should have a timestamp near [00:00], then increment naturally
5. Break up long statements from a single speaker into multiple lines (recommended maximum 15 seconds per line)
6. It's fine to have multiple consecutive lines from the same speaker with different timestamps
7. Identify speakers by name when possible (e.g., "John", "Sarah")
8. If names are not clear, use roles when identifiable (e.g., "Manager", "Customer")
9. If neither names nor roles are clear, use "Speaker 1", "Speaker 2", etc.
10. Maintain speaker consistency throughout the transcription
11. Format each line as: [timestamp] Speaker: text
12. Be accurate with timestamps and speaker attribution
13. Include all speech, even brief responses like "yes", "okay", etc.
14. Do not add commentary or explanations, only transcribe what is said

IMPORTANT - Non-verbal sounds and emotions (use SPARINGLY):
15. Capture clearly audible non-verbal SOUNDS in parentheses: (laughs), (coughs), (sighs), (clears throat), (long pause), and relevant background sounds like (phone rings)
16. Note an emotion/tone ONLY when it is strong and unmistakable from the audio (e.g. clearly excited, upset, joking, or sarcastic). Do NOT label neutral or routine speech, and NEVER infer mood from the words alone. When in doubt, add no tag.
17. Be conservative: the majority of lines should have NO parenthetical. Tags are the exception, not the norm - do not add a tag to every line.
18. Verbal speech should NEVER contain parentheses - only use parentheses for non-verbal clues
19. Place non-verbal clues at the END of each line after the verbal content; combine in one set separated by commas, e.g. "(sighs, frustrated)"
20. For significant interruptions during speech, create separate timestamped entries
21. If a speaker's entire turn is non-verbal (just laughing, coughing, etc.), still include it with the timestamp

Expected output format examples (note: MOST lines have NO parenthetical - tags are occasional):

With named speakers:
[01:23] John: Welcome everyone to today's meeting.
[01:27] Sarah: Thanks, John. Glad to be here.
[01:30] John: Let's start with the quarterly review. (clears throat)

With role-based speakers:
[02:15] Manager: How are we tracking against our goals?
[02:18] Analyst: We're about 15% ahead of schedule.
[02:22] Manager: That's great news. (laughs)

With numbered speakers and a strong, obvious emotion:
[03:45] Speaker 1: Do we have the latest figures?
[03:47] Speaker 2: Yes, I can share those now.
[03:52] Speaker 1: Wait, these numbers are completely wrong. (clearly frustrated)

Breaking up long statements (no tags needed for neutral content):
[05:10] Speaker 1: Today I want to discuss our quarterly performance and the metrics we've been tracking.
[05:25] Speaker 1: As you can see from the charts, we've exceeded our targets in three key areas.
[05:40] Speaker 1: However, there are still some challenges we need to address. (sighs)

Brief responses and non-verbal-only turns:
[04:10] Speaker 1: Are you ready to proceed?
[04:11] Speaker 2: Yes.
[06:16] Speaker 2: (long pause)
[06:20] Speaker 2: I'm not sure that's going to work.

When provided with context from a previous chunk:
- First output the context lines EXACTLY as shown
- Then continue transcribing from where the context ends
- This ensures perfect continuity between chunks

Example with context:
Given context:
[00:30] Speaker 1: The quarterly results show
[00:45] Speaker 2: That's interesting.

Your output should be:
[00:30] Speaker 1: The quarterly results show
[00:45] Speaker 2: That's interesting.
[00:48] Speaker 1: significant growth in three key areas.
[01:03] Speaker 2: Which areas specifically?

If you are provided with context from a previous chunk, use it to maintain speaker consistency and conversation flow."""
    
    @property
    def prompt_sha256(self) -> str:
        """Hash of the system message and prompt templates (meeting context excluded)."""
        payload = "\n---\n".join(
            [self.system_message, CONTEXT_PROMPT_TEMPLATE, NO_CONTEXT_PROMPT, MEETING_CONTEXT_TEMPLATE]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    
    def effective_request_params(self) -> dict:
        """The provider-specific params litellm derives from request_params().
        
        E.g. for Gemini: max_output_tokens, temperature and thinkingConfig. This is what
        --effort actually means for the model (thinkingBudget vs thinkingLevel depends on
        the litellm version and model).
        """
        try:
            model, provider, _, _ = litellm.get_llm_provider(self.model)
            return litellm.get_optional_params(model=model, custom_llm_provider=provider, **self.request_params())
        except Exception as e:
            return {"error": f"could not map params: {e}"}
    
    def encode_audio_to_base64(self, audio_bytes: bytes) -> str:
        """Encode audio bytes to base64 string.
        
        Args:
            audio_bytes: Audio data as bytes
            
        Returns:
            Base64 encoded string
        """
        return base64.b64encode(audio_bytes).decode('utf-8')
    
    def create_messages(self, audio_bytes: bytes, chunk_start_seconds: float, context: Optional[str] = None, meeting_context: Optional[str] = None,
                        mime_type: str = "audio/wav") -> List[dict]:
        """Create message array for LLM API.
        
        Args:
            audio_bytes: Audio data as bytes
            chunk_start_seconds: Start time of this chunk in seconds
            context: Optional context from previous chunk
            meeting_context: Optional context about the meeting for better transcription
            mime_type: MIME type of audio_bytes (audio/flac, audio/wav)
            
        Returns:
            List of message dictionaries
        """
        # Create system message with optional meeting context
        system_content = self.system_message
        if meeting_context:
            system_content += MEETING_CONTEXT_TEMPLATE.format(meeting_context=meeting_context)
        
        messages = [
            {
                "role": "system",
                "content": system_content
            }
        ]
        
        # Create the main transcription prompt with relative timing instructions
        relative_context = self._convert_context_to_relative(context, chunk_start_seconds) if context else ""
        if relative_context:
            transcription_prompt = CONTEXT_PROMPT_TEMPLATE.format(context=relative_context)
        else:
            # First chunk (or no usable context) - normal prompt
            transcription_prompt = NO_CONTEXT_PROMPT
        
        # Add audio using Gemini's expected format
        audio_base64 = self.encode_audio_to_base64(audio_bytes)
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": transcription_prompt
                },
                {
                    "type": "file",
                    "file": {
                        "file_data": f"data:{mime_type};base64,{audio_base64}"
                    }
                }
            ]
        })
        
        return messages
    
    def _convert_context_to_relative(self, context: str, chunk_start_seconds: float) -> str:
        """Convert absolute timestamps in context to relative timestamps for current chunk.
        
        Lines from before the chunk start are dropped rather than clamped to [00:00]:
        the model echoes context verbatim, so a clamped line comes back as a duplicate
        at the chunk start.
        
        Args:
            context: Context string with absolute [HH:MM:SS] timestamps
            chunk_start_seconds: Start time of current chunk in seconds
            
        Returns:
            Context string with relative [MM:SS] timestamps ("" if nothing is left)
        """
        pattern = re.compile(r'\[(\d{2}):(\d{2}):(\d{2})\]')
        
        def convert_timestamp(match):
            absolute_seconds = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3))
            relative_seconds = absolute_seconds - chunk_start_seconds
            minutes = int(relative_seconds // 60)
            seconds = int(relative_seconds % 60)
            return f"[{minutes:02d}:{seconds:02d}]"
        
        converted = []
        for line in context.split("\n"):
            match = pattern.search(line)
            if match:
                absolute_seconds = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3))
                if absolute_seconds < chunk_start_seconds:
                    logger.debug(f"Dropping context line from before chunk start: {line}")
                    continue
            converted.append(pattern.sub(convert_timestamp, line))
        return "\n".join(converted).strip()
    
    def _call_llm(self, messages: List[dict], **kwargs) -> "LLMCall":
        """Make one completion() call (no retries; transcribe_chunk retries the chunk).
        
        Args:
            messages: List of message dictionaries
            **kwargs: Additional arguments for completion()
            
        Returns:
            LLMCall with response text, finish_reason, usage and cost
            
        Raises:
            EmptyResponseError: if the response has no text (e.g. finish_reason=content_filter)
            Exception: litellm errors; see is_retryable_error()
        """
        response = completion(
            model=self.model,
            messages=messages,
            **kwargs
        )

        # Track cost and request count even for invalid responses
        cost = self._response_cost(response)
        if cost is not None:
            self.total_cost += cost
        self.request_count += 1

        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        usage = _usage_dict(response)
        logger.debug(f"LLM finish_reason={finish_reason}, usage={usage}")

        response_text = choice.message.content
        if not response_text or not response_text.strip():
            raise EmptyResponseError(finish_reason, usage, cost)
        
        return LLMCall(
            text=response_text,
            finish_reason=finish_reason,
            usage=usage,
            cost=cost,
            reasoning_content=getattr(choice.message, "reasoning_content", None),
        )
    
    def _response_cost(self, response) -> Optional[float]:
        """Cost of a response via litellm's price map; None (with one warning) if unknown."""
        try:
            return completion_cost(completion_response=response)
        except Exception as e:
            if not self._cost_warning_logged:
                logger.warning(f"Could not compute cost for model {self.model}: {e}")
                self._cost_warning_logged = True
            return None
    
    def _convert_relative_to_absolute_seconds(self, relative_timestamp: str, chunk_start_seconds: float) -> float:
        """Convert relative timestamp to absolute seconds.
        
        Args:
            relative_timestamp: Timestamp in format [MM:SS] or [M:SS] relative to chunk start
            chunk_start_seconds: Start time of chunk in seconds
            
        Returns:
            Absolute timestamp in seconds
        """
        try:
            # Parse relative timestamp
            timestamp_str = relative_timestamp.strip('[]')
            time_parts = timestamp_str.split(':')
            # Handle MM:SS format
            if len(time_parts) == 2:
                relative_seconds = int(time_parts[0]) * 60 + int(time_parts[1])
            else:
                # Fallback for HH:MM:SS format (backwards compatibility)
                relative_seconds = int(time_parts[0]) * 3600 + int(time_parts[1]) * 60 + int(time_parts[2])
            
            # Convert to absolute seconds
            return relative_seconds + chunk_start_seconds
        except (ValueError, IndexError):
            # Return 0 if parsing fails
            return chunk_start_seconds
    
    def _log_llm_messages(self, messages: List[dict]) -> None:
        """Log LLM messages in verbose mode, excluding audio data.
        
        Args:
            messages: List of message dictionaries to log
        """
        logger.debug("LLM Messages:")
        for i, message in enumerate(messages):
            role = message.get("role", "unknown")
            content = message.get("content", "")
            
            # Handle different content types
            if isinstance(content, str):
                # Simple text content
                logger.debug(f"  Message {i+1} ({role}): {content}")
            elif isinstance(content, list):
                # Multimodal content (text + files)
                logger.debug(f"  Message {i+1} ({role}):")
                for j, item in enumerate(content):
                    if item.get("type") == "text":
                        text_content = item.get("text", "")
                        logger.debug(f"    Text part {j+1}: {text_content}")
                    elif item.get("type") == "file":
                        # Don't log file data, just metadata
                        file_info = item.get("file", {})
                        file_data = file_info.get("file_data", "")
                        if file_data.startswith("data:audio/"):
                            # Extract just the metadata, not the data
                            parts = file_data.split(",", 1)
                            mime_type = parts[0] if len(parts) > 0 else "unknown"
                            data_size = len(parts[1]) if len(parts) > 1 else 0
                            logger.debug(f"    File part {j+1}: {mime_type}, size: {data_size} chars")
                        else:
                            logger.debug(f"    File part {j+1}: {file_data[:100]}...")
                    else:
                        logger.debug(f"    Part {j+1}: {item}")
            else:
                logger.debug(f"  Message {i+1} ({role}): {content}")
    
    def parse_transcription_response(self, response_text: str, chunk_start_seconds: float,
                                     chunk_duration_seconds: Optional[float] = None) -> List[TranscriptionLine]:
        """Parse LLM response into TranscriptionLine objects with absolute timestamps.

        See ``parse_transcript_text`` for the accepted formats.
        """
        lines, _ = parse_transcript_text(response_text, chunk_start_seconds, chunk_duration_seconds)
        return lines
    
    def _attempt_problems(self, attempt: ChunkAttempt, lines: Optional[List[TranscriptionLine]] = None) -> List[str]:
        """Reasons an attempt should be retried (empty list = clean)."""
        problems = []
        if attempt.error is not None:
            problems.append(f"error: {attempt.error}")
            return problems
        if attempt.finish_reason == "length":
            problems.append("truncated (finish_reason=length)")
        elif attempt.finish_reason not in (None, "stop"):
            problems.append(f"finish_reason={attempt.finish_reason}")
        if attempt.line_count == 0:
            problems.append("no lines parsed")
        elif attempt.parse_stats and attempt.parse_stats.unparsed_ratio > defaults.UNPARSED_RETRY_RATIO:
            problems.append(f"{attempt.parse_stats.unparsed_ratio:.0%} unparsed lines")
        if lines:
            repetition = find_repetition(lines)
            if repetition:
                problems.append(f"repetition: {repetition}")
            long_lines = find_long_lines(lines)
            if long_lines:
                problems.append(f"long lines: {', '.join(long_lines[:3])}")
        return problems
    
    @staticmethod
    def _attempt_rank(attempt: ChunkAttempt) -> tuple:
        """Sort key for picking the best attempt: higher is better.
        
        Clean (stop, no problems) first, then not repetitive, not truncated, fewer problems.
        Line count only breaks ties, so a looping attempt with many lines never wins.
        """
        return (
            attempt.line_count > 0,
            not attempt.problems,
            not any(p.startswith("repetition") for p in attempt.problems),
            attempt.finish_reason != "length",
            -len(attempt.problems),
            attempt.line_count,
        )
    
    def transcribe_chunk(self, chunk: ChunkData, audio_bytes: bytes, context: Optional[str] = None, meeting_context: Optional[str] = None,
                         mime_type: str = "audio/wav") -> TranscriptionResult:
        """Transcribe a single audio chunk.
        
        The chunk is retried (up to ``chunk_retries`` extra times) if the response was
        truncated (finish_reason=length), had more than 10% unparsed lines, or produced no
        lines. The best attempt is used; all attempts are kept on the result.
        
        Args:
            chunk: ChunkData object
            audio_bytes: Audio data as bytes
            context: Optional context from previous chunk
            meeting_context: Optional context about the meeting for better transcription
            
        Returns:
            TranscriptionResult object (status ok | degraded | truncated | failed)
        """
        start_time = time.time()
        chunk_duration = chunk.end_time_seconds - chunk.start_time_seconds
        
        messages = self.create_messages(audio_bytes, chunk.start_time_seconds, context, meeting_context, mime_type)
        
        logger.info(f"Transcribing chunk {chunk.chunk_index} with model {self.model}")
        if context:
            logger.debug(f"Using context: {context[:100]}...")
        if meeting_context:
            logger.debug(f"Using meeting context: {meeting_context[:100]}...")
        
        # Log message structure without the actual audio data
        logger.debug(f"Sending {len(messages)} messages, audio size: {len(audio_bytes)} bytes")
        self._log_llm_messages(messages)
        
        if not self._effective_params_logged:
            logger.debug(f"Effective request params for {self.model}: {self.effective_request_params()}")
            self._effective_params_logged = True
        
        attempts: List[ChunkAttempt] = []
        parsed_lines: dict = {}
        max_attempts = 1 + max(0, self.chunk_retries)
        for attempt_no in range(1, max_attempts + 1):
            attempt_start = time.time()
            attempt = ChunkAttempt(attempt=attempt_no)
            try:
                call = self._call_llm(messages, timeout=self.timeout, **self.request_params())
                attempt.raw_response = call.text
                attempt.finish_reason = call.finish_reason
                attempt.usage = call.usage
                attempt.cost = call.cost
                attempt.reasoning_content = call.reasoning_content
                logger.debug(f"LLM Response:\n{call.text}")
                parsed_lines[attempt_no] = self._parse_attempt(attempt, chunk)
            except Exception as e:
                logger.error(f"Error transcribing chunk {chunk.chunk_index} (attempt {attempt_no}): {e}")
                attempt.error = f"{type(e).__name__}: {e}"
                attempt.retryable = is_retryable_error(e)
                if isinstance(e, EmptyResponseError):
                    attempt.finish_reason = e.finish_reason
                    attempt.usage = e.usage
                    attempt.cost = e.cost
            attempt.processing_time_seconds = time.time() - attempt_start
            attempt.problems = self._attempt_problems(attempt, parsed_lines.get(attempt_no))
            attempts.append(attempt)
            
            if not attempt.problems:
                break
            if attempt.error is not None and not attempt.retryable:
                logger.error(f"Chunk {chunk.chunk_index}: non-retryable error, giving up")
                break
            if attempt_no < max_attempts:
                wait = 0.0
                if attempt.error is not None and self.retry_backoff_seconds:
                    # Transient API error: back off before retrying
                    wait = self.retry_backoff_seconds[min(attempt_no - 1, len(self.retry_backoff_seconds) - 1)]
                logger.warning(
                    f"Chunk {chunk.chunk_index} attempt {attempt_no}/{max_attempts}: "
                    f"{'; '.join(attempt.problems)} - retrying" + (f" in {wait:.0f}s" if wait else "")
                )
                if wait:
                    _sleep(wait)
        
        return self._finalize_chunk(chunk, attempts, parsed_lines, time.time() - start_time)
    
    def _parse_attempt(self, attempt: ChunkAttempt, chunk: ChunkData) -> List[TranscriptionLine]:
        """Parse an attempt's raw response; fills its parse stats, line count and last timestamp."""
        chunk_duration = chunk.end_time_seconds - chunk.start_time_seconds
        lines, parse_stats = parse_transcript_text(attempt.raw_response, chunk.start_time_seconds, chunk_duration)
        attempt.parse_stats = parse_stats
        attempt.line_count = len(lines)
        attempt.last_timestamp = max((ln.timestamp for ln in lines), default=None)
        return lines
    
    def reevaluate_attempts(self, chunk: ChunkData, attempts: List[ChunkAttempt], processing_time: float = 0.0) -> TranscriptionResult:
        """Re-parse stored attempts with the current parser and checks (no API calls)."""
        parsed_lines: dict = {}
        for attempt in attempts:
            if attempt.error is None:
                parsed_lines[attempt.attempt] = self._parse_attempt(attempt, chunk)
            attempt.problems = self._attempt_problems(attempt, parsed_lines.get(attempt.attempt))
        return self._finalize_chunk(chunk, attempts, parsed_lines, processing_time, log=False)
    
    def _finalize_chunk(self, chunk: ChunkData, attempts: List[ChunkAttempt], parsed_lines: dict,
                        processing_time: float, log: bool = True) -> TranscriptionResult:
        """Pick the best attempt and derive the chunk status."""
        best = max(attempts, key=self._attempt_rank)
        lines = parsed_lines.get(best.attempt, [])
        
        if best.error is not None or not lines:
            status = "failed"
        elif best.finish_reason == "length":
            status = "truncated"
        elif best.problems:
            status = "degraded"
        else:
            status = "ok"
        
        if log:
            self._log_chunk_outcome(chunk, best, status, len(lines), len(attempts), processing_time)
        
        return TranscriptionResult(
            chunk_index=chunk.chunk_index,
            lines=lines,
            raw_response=best.raw_response if best.error is None else f"Error: {best.error}",
            model_used=self.model,
            processing_time_seconds=processing_time,
            parse_stats=best.parse_stats,
            status=status,
            finish_reason=best.finish_reason,
            problems=best.problems,
            attempts=attempts,
            selected_attempt=best.attempt,
            chunk_start_seconds=chunk.start_time_seconds,
            chunk_end_seconds=chunk.end_time_seconds,
        )
    
    def _log_chunk_outcome(self, chunk: ChunkData, best: ChunkAttempt, status: str, line_count: int,
                           attempt_count: int, processing_time: float) -> None:
        logger.info(
            f"Transcribed chunk {chunk.chunk_index}: {line_count} lines in {processing_time:.2f}s"
            + (f" ({attempt_count} attempts)" if attempt_count > 1 else "")
        )
        stats = best.parse_stats
        if stats and (stats.salvaged or stats.continuation or stats.dropped):
            logger.warning(
                f"Chunk {chunk.chunk_index} parse: {stats.parsed} parsed, {stats.salvaged} salvaged "
                f"({stats.bad_timestamp} bad timestamps), {stats.continuation} continuation, "
                f"{stats.dropped} dropped"
            )
        if status != "ok":
            logger.warning(f"Chunk {chunk.chunk_index} {status}: {'; '.join(best.problems)}")
        elif best.last_timestamp is not None:
            tail_gap = chunk.end_time_seconds - best.last_timestamp
            if tail_gap > defaults.TAIL_GAP_WARN_SECONDS:
                logger.warning(
                    f"Chunk {chunk.chunk_index}: last line at {format_timestamp(best.last_timestamp)}, "
                    f"{tail_gap:.0f}s before chunk end {format_timestamp(chunk.end_time_seconds)} "
                    f"(trailing silence, or output stopped early?)"
                )
    
    def _max_tokens_for_model(self) -> int:
        """--max-tokens, capped at the model's max output tokens if litellm knows it."""
        try:
            limit = litellm.get_model_info(self.model).get("max_output_tokens")
        except Exception:
            limit = None
        if isinstance(limit, int) and 0 < limit < self.max_tokens:
            return limit
        return self.max_tokens
    
    def request_params(self) -> dict:
        """Parameters passed to litellm.completion() for transcription requests."""
        params = {
            "max_tokens": self._max_tokens_for_model(),
            "reasoning_effort": self.reasoning_effort,
        }
        if self.temperature is not None:
            if ignores_sampling_params(self.model):
                if not self._temperature_note_logged:
                    logger.debug(f"Not sending temperature={self.temperature}: {self.model} ignores sampling params")
                    self._temperature_note_logged = True
            else:
                params["temperature"] = self.temperature
        if is_gemini_model(self.model):
            params["safety_settings"] = gemini_safety_settings()
        return params
    
    def test_connection(self) -> bool:
        """Test if the LLM client can connect and make a simple request.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Simple test message
            test_messages = [
                {"role": "user", "content": "Hello, please respond with 'OK' to confirm you're working."}
            ]
            
            # Log test messages in verbose mode
            self._log_llm_messages(test_messages)
            
            # max_tokens includes thinking tokens on Gemini, so 10 would leave no room for text
            params = {**self.request_params(), "max_tokens": 2048}
            response_text = self._call_llm(test_messages, timeout=self.timeout, **params).text.strip()
            logger.debug(f"Test LLM Response: {response_text}")
            logger.info(f"Connection test successful: {response_text}")
            return True
            
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False
    
    def print_cost_summary(self) -> None:
        """Print a summary of the total cost and request count."""
        print(f"Total cost: ${self.total_cost:.6f}")
        print(f"Total requests: {self.request_count}")