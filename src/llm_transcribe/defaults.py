"""Single source of truth for default settings.

Every other module (CLI options, Config, LLMClient, TranscriptionEngine) and the
README refer to these values instead of repeating literals.
"""

# Model / request parameters
# Chosen after comparing models and effort levels on real meeting recordings: argon at low effort.
# On Gemini 3+ --effort is the thinkingLevel (Google's default for argon would be medium).
DEFAULT_MODEL = "gemini/gemini-4-argon"
DEFAULT_EFFORT = "low"
# None = don't send (provider default). Gemini 4 ignores sampling params and Google says to remove
# them; litellm warns that temperature < 1.0 can cause loops on Gemini 3+.
DEFAULT_TEMPERATURE = None
# max_output_tokens caps thinking + transcript on Gemini. Sent explicitly (= Google's gemini-4
# default) so the sidecar records it; clamped to the model's limit from litellm's model map.
DEFAULT_MAX_TOKENS = 65536
# HTTP timeout per request; Google recommends >= 15 min for gemini-4 (large audio uploads, long thinking)
DEFAULT_TIMEOUT_SECONDS = 900.0

# Audio upload: FLAC is lossless and ~10x smaller than the WAV it replaces (WAV chunks were ~19 MB
# base64 and timed out under concurrency). Speech needs no more than 16 kHz mono.
UPLOAD_FORMATS = ("flac", "wav")
DEFAULT_UPLOAD_FORMAT = "flac"
FLAC_MAX_SAMPLE_RATE = 16000

# Chunking
DEFAULT_CHUNK_DURATION_MINUTES = 10
DEFAULT_OVERLAP_DURATION_MINUTES = 1

# Chunk quality checks
DEFAULT_CHUNK_RETRIES = 2  # extra attempts on API errors, blocked/empty/truncated output, >10% unparsed lines
RETRY_BACKOFF_SECONDS = (15.0, 60.0)  # wait before retry 1, 2, ... after a transient API error
UNPARSED_RETRY_RATIO = 0.10
TAIL_GAP_WARN_SECONDS = 90.0  # warn if the last line is this far before the chunk end

# Gemini safety filters off for transcription: meetings contain swearing etc., and a blocked chunk
# is lost audio. HARM_CATEGORY_CIVIC_INTEGRITY is left out: litellm 1.109.1's HarmCategory type does
# not list it and Google has deprecated it. Non-configurable blocks (PROHIBITED_CONTENT, RECITATION)
# still happen and are retried.
GEMINI_SAFETY_CATEGORIES = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
)
GEMINI_SAFETY_THRESHOLD = "BLOCK_NONE"
