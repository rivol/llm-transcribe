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
# max_output_tokens caps thinking + transcript on Gemini; clamped to the model's limit from
# litellm's model map. Real chunks used <= 4.1k output tokens at low and 11.8k at high, so 24k is
# ample while capping what a looping attempt can cost (3 attempts x 65k tokens was ~$3.90/chunk).
DEFAULT_MAX_TOKENS = 24576
# HTTP timeout per request; Google recommends >= 15 min for gemini-4 (large audio uploads, long thinking)
DEFAULT_TIMEOUT_SECONDS = 900.0

# Audio upload: FLAC is lossless and ~10x smaller than the WAV it replaces (WAV chunks were ~19 MB
# base64 and timed out under concurrency). Speech needs no more than 16 kHz mono.
UPLOAD_FORMATS = ("flac", "wav")
DEFAULT_UPLOAD_FORMAT = "flac"
FLAC_MAX_SAMPLE_RATE = 16000
FLAC_FALLBACK_SAMPLE_RATE = 8000  # only if a chunk would exceed the inline upload limit
# Gemini rejects inline requests over ~20 MB; base64 audio must stay well below that
MAX_INLINE_UPLOAD_BYTES = 15_000_000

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

# Output quality (see quality.py; calibrated on real meeting transcripts, where normal lines
# reach ~110 words, so a lower limit would flag many good runs)
LONG_LINE_WORDS = 150
REPEAT_RUN_LINES = 3  # consecutive near-identical lines from one speaker (>= 3 words)
REPEAT_RUN_SHORT_LINES = 5  # same, for lines under 3 words ("Yeah.")
REPEAT_NGRAM_COUNT = 5  # a 4-word sequence this often within one line

# Silence (see silence.py). Calibrated on real recordings: a quiet laptop mic (speech around
# -46 dBFS, quiet passages ~-50) and a loud call recording (speech -16..-23 dBFS).
SILENCE_FLOOR_DBFS = -55.0  # a second at or below this is silent
SILENCE_REL_DB = 35.0  # ...or more than this far below the recording's speech level
SILENT_MAX_SOUND_SECONDS = 3  # a span with fewer sound seconds is silent (chunk not sent)
SILENT_STRETCH_SECONDS = 20  # lines starting inside silent runs this long are flagged
SILENT_STRETCH_MARGIN_SECONDS = 3.0  # timestamp drift allowed at the edges of a silent run
TAIL_SILENCE_SKIP_SECONDS = 15.0  # the last line's own speech may run this long into the tail

# Observed runtime with argon low + FLAC (a 20-min meeting took ~2 min)
SECONDS_PER_AUDIO_MINUTE = 4.0
