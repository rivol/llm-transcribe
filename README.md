# LLM Transcribe

LLM Transcribe is a Python CLI tool that leverages state-of-the-art Large Language Models
to convert audio files into richly annotated transcriptions with timestamps,
speaker identification, and emotional context.

Built for developers and technical users who need high-quality transcription with minimal setup,
it supports all major LLM providers (Google Gemini, OpenAI, Anthropic) through a single interface,
handles arbitrarily long audio files—from quick voice notes to multi-hour meetings—and
produces structured output that captures not just what was said but how it was said,
including non-verbal cues like laughter, hesitation, or frustration.

## Installation

We recommend using [uv](https://docs.astral.sh/uv/)
```sh
uv tool install llm-transcribe
```

After installation, the `llm-transcribe` command will be available in your PATH.

## Usage

```sh
# Simplest way, result will be in audio.txt (defaults: gemini/gemini-4-argon, --effort low)
llm-transcribe audio.wav

# Recommended for meetings: name the participants and key terms
llm-transcribe -m gemini/gemini-4-argon --effort low \
  -c "Participants: Alice Smith, Bob Jones. Terms: Kubernetes, Terraform, PostgreSQL" \
  -o meeting.transcript.txt meeting.mkv

# Fallback model (untuned on litellm 1.109.1: thinkingLevel medium)
llm-transcribe -m gemini/gemini-3.1-pro-preview --effort medium -o meeting.transcript.txt meeting.mkv

# Test setup without processing audio
llm-transcribe audio.wav --test

# Get help
llm-transcribe --help
```

`gemini-4-argon` is not available on the Gemini API free tier: you need a paid API key. At low effort it costs
roughly $0.90 per audio hour (December 2026 prices). `gemini/gemini-3.1-pro-preview` works as a fallback.

`-c` matters: without it the model labels people "Speaker 1", "Speaker 2"; with the participants' names
(e.g. from the calendar invite) and a short terminology list it uses real speaker names and spells
project/product terms correctly.

Defaults (model, effort, `max_tokens`, timeout, upload format, chunk/overlap durations, retries, Gemini safety
settings) are defined in one place, `src/llm_transcribe/defaults.py`; `llm-transcribe --help` shows the CLI defaults.

### Request settings

- **Model / effort**: `gemini/gemini-4-argon` at `--effort low` (thinkingLevel low; Google's own default is medium).
- **`--max-tokens`**: 24576, capped at the model's limit from litellm's model map. On Gemini it covers thinking
  *and* transcript. Real chunks used at most ~4k output tokens at low and ~12k at high; the cap limits what a
  looping attempt can cost. Raise it for `--effort high` on long chunks if you see `chunk_truncated`.
- **Temperature**: not sent by default. `--temperature` is passed to models that use it, but dropped for
  `gemini-4*` (Google: sampling params are ignored and should be removed).
- **`--timeout`**: 900 s per request (Google recommends >= 15 min for gemini-4).
- **`--upload-format`**: `flac` (default; mono, <= 16 kHz via ffmpeg, lossless, ~10x smaller than WAV) or `wav`
  (as decoded). A chunk over 15 MB base64 falls back to 16 kHz / 8 kHz FLAC, or fails with a hint to use a
  smaller `--chunk-duration` (Gemini's inline request limit is ~20 MB).
- **Safety**: for Gemini models all configurable harm categories (harassment, hate speech, sexually explicit,
  dangerous content) are set to `BLOCK_NONE`, so swearing doesn't get a chunk blocked.

### Effort and litellm version

litellm is pinned (`litellm==1.109.1`) because minor litellm releases have changed what `--effort` sends:

- **Gemini 3+** (e.g. `gemini-3.1-pro-preview`, `gemini-4-argon`): `--effort` maps to `thinkingLevel`
  (`minimal`/`low`/`medium`/`high`).
- **Gemini 2.5**: `--effort` maps to a `thinkingBudget` (low 1024, medium 2048, high 4096 tokens).
- litellm 1.73.6 (llm-transcribe v0.1.1) mapped `--effort` to `thinkingBudget` for *all* Gemini models,
  so e.g. `gemini-3.1-pro-preview --effort medium` meant a 2048-token budget there, but `thinkingLevel: medium` now.

The effective params litellm derives (incl. `thinkingConfig`) are logged with `-v` and recorded in the raw sidecar.
On Gemini, thinking tokens count against `--max-tokens` (default 24576).

### Runtime

About 4 s per audio minute at `--effort low` with FLAC (a 34-min meeting took ~2 min); `--effort high` is
several times slower (~15 s per audio minute in testing, under concurrent load), and retries add
15 s / 60 s of backoff per failing chunk (worst case per chunk: 3 x the 900 s timeout). Run anything over ~20 min
in the background (or with a 10+ min timeout) when driving the tool from an agent or script.

### Exit codes

| code | meaning | what to do |
|---|---|---|
| `0` | clean: complete transcript, no problems | use it |
| `1` | error, or no usable transcript (every chunk failed, e.g. bad API key; or the audio is silent). **Nothing is written**; an existing transcript is left untouched | fix the cause (key, file, network) and re-run |
| `2` | transcript written, but incomplete or with problems: see `Problems:` on stderr and the sidecar `summary` | read the problems; for failed/missing chunks re-run with `--resume` (only those chunks are re-sent); for quality problems use the transcript with care |
| `3` | the output exists and was not replaced (no `-y`, and stdin is not a terminal, or the prompt was declined) | pass `-y` (the old file is kept as `<name>.bak`) or `--resume` |

Problems reported (each makes the exit code 2):

- `missing_audio`: time ranges no chunk transcribed (failed, truncated, or degraded chunks).
- `chunk_failed` / `chunk_truncated` / `chunk_degraded`: a chunk that did not end `ok` after retries
  (degraded: e.g. partial output with `finish_reason=content_filter`, >10% unparsed lines, a repetition loop, giant lines).
- `tail_gap`: a chunk (not the last) stops more than 90 s before its end and that audio is not silent.
- `lines_dropped`: more than 2 lines dropped by the parser or as already-covered overlap.
- `long_lines`: lines over 150 words (the model ignored the ~15 s per line rule; timestamps are coarse there).
- `repetition`: a repetition loop (3+ near-identical lines in a row from one speaker, or a phrase repeated 5+ times in a line).
- `lines_in_silence`: lines that start inside 20+ s of silence (measured locally): very likely invented.

Chunks are retried (`--chunk-retries`, default 2) on transient API errors (timeouts, connection errors, 429,
5xx; with 15 s / 60 s backoff), on empty or blocked responses (`finish_reason=content_filter`), when the output
was truncated (`finish_reason=length`), when more than 10% of its lines could not be placed in time, on a
repetition loop or giant lines, or when no lines were parsed. Auth and bad-request errors fail immediately.

### Silence

Each second's loudness is measured locally. A chunk with fewer than 3 s of sound (above
max(-55 dBFS, speech level - 35 dB)) is **not sent** (status `silent`): the model invents speech for silence.
Lines that still land in 20+ s of silence are reported as `lines_in_silence`, not deleted.

### Rebuild and resume

```sh
# Rebuild a transcript from its sidecar with the current parser/merge (no API calls)
llm-transcribe --from-sidecar meeting.transcript.raw.jsonl -o meeting.transcript.txt -y

# After exit 2 (or a killed run): re-send only the chunks that are not ok; implies -y
llm-transcribe -m gemini/gemini-4-argon --effort low -c "..." -o meeting.transcript.txt --resume meeting.mkv
```

`--resume` needs the same input, model, effort, request params, prompt, chunking, upload format and `-c`
context as the run that wrote the sidecar; otherwise it exits 1. Replacing a transcript keeps the old one as
`<name>.bak` (and the old sidecar as `<name>.raw.jsonl.bak`).

### Raw sidecar

Every run writes `OUT.raw.jsonl` next to the transcript (`meeting.txt` -> `meeting.raw.jsonl`), one JSON object
per line: a `provenance` record (model, effort, effective litellm params, litellm/tool versions, git sha, prompt
sha256, chunking), one `chunk` record per chunk (start/end, status, finish_reason, token usage, cost, parse stats,
context sent, raw model output, and every retry attempt), and a final `summary` record (also printed on stderr).
The transcript itself keeps the `[HH:MM:SS] Speaker: text` format.

## How it Works

1. **Audio Processing**: Audio file is split into 10-minute chunks with 1-minute overlap using a sliding-window approach.
   - Chunks are technically up to 11 minutes long for context preservation
   - Timing: [0:00-10:00], [9:00-20:00], [19:00-30:00], etc.
   - Supports all common audio formats (WAV, MP3, M4A, etc.)

2. **LLM Transcription**: Each chunk is transcribed using modern LLMs instead of traditional speech-to-text methods.
   - Audio converted to base64 and sent with carefully crafted prompts
   - Context from previous chunk's final minute maintains speaker consistency
   - Superior accuracy through understanding context and capturing emotional nuances
   - Output format: timestamped lines with speaker identification and non-verbal cues

3. **Context Management**: Maintains conversation flow across chunks.
   - Previous chunk's final minute provides context for the next chunk
   - Speaker names and roles preserved throughout entire transcription
   - Handles complex timestamp arithmetic (chunk-relative to absolute time)

4. **Production Ready**: Built on modern Python stack with robust error handling.
   - Retry logic for API failures and rate limiting
   - Cost tracking and provider abstraction via LiteLLM
   - Supports all major LLM providers through unified interface

## Output Format

The transcription output includes timestamps and speaker identification:

```
[01:23:45] John: We should start the meeting now.
[01:23:52] Sarah: I agree. Let me pull up the agenda.
[01:24:05] Speaker 1: Can everyone hear me clearly?
[01:24:08] John: Yes, you're coming through fine.
```

### Speaker Identification Priority

1. **Named speakers**: When identifiable by name (John, Sarah, etc.)
2. **Role-based**: When identifiable by role (Manager, Salesperson, etc.)
3. **Numerical fallback**: Unknown speakers labeled as "Speaker 1", "Speaker 2", etc.

## Supported Models

Works with any LLM provider supported by LiteLLM:
- **Gemini**: `gemini/gemini-4-argon` (default), `gemini/gemini-3.1-pro-preview`, `gemini/gemini-2.5-flash`
- **OpenAI**: `gpt-4o`, `gpt-4o-mini`
- **Anthropic**: `claude-3-5-sonnet`, `claude-3-5-haiku`
- **And many more**: See [LiteLLM documentation](https://docs.litellm.ai/docs/providers)

## Requirements

- Python 3.13
- FFmpeg (for audio processing)
- API key for your chosen LLM provider

## Configuration

Set your API key as an environment variable:

```sh
# For Gemini (gemini/... models via Google AI Studio)
export GEMINI_API_KEY=your_api_key_here  # or GOOGLE_API_KEY

# For OpenAI
export OPENAI_API_KEY=your_api_key_here

# For Anthropic
export ANTHROPIC_API_KEY=your_api_key_here
```
