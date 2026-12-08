"""Command line interface for llm-transcribe."""

import logging
import sys
from pathlib import Path
from typing import Optional

# Disable LiteLLM logging to prevent audio data leakage in verbose mode
import litellm
litellm.set_verbose = False

# Disable the main LiteLLM logger that outputs sensitive data
logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.prompt import Confirm

from . import defaults
from .audit import RawSidecar, build_provenance, build_run_summary, sidecar_path
from .models import Config
from .output import OutputHandler, backup_path
from .problems import find_problems
from .replay import SidecarError, job_from_sidecar, resume_results
from .transcriber import TranscriptionEngine

# Create console for rich output
console = Console()
err_console = Console(stderr=True, soft_wrap=True)  # no hard wraps: summary lines are grep-able

# Exit codes
EXIT_ERROR = 1  # error, or no usable transcript (nothing written)
EXIT_INCOMPLETE = 2  # transcript written, but incomplete or with problems (see summary)
EXIT_REFUSED = 3  # output exists and overwrite was not confirmed (no -y)

# Create Typer app
app = typer.Typer(
    name="llm-transcribe",
    help="Audio transcription using Large Language Models",
    add_completion=False,
)

# Global variables
config = Config()
output_handler = OutputHandler()


def setup_logging(verbose: bool = False):
    """Setup logging with rich handler."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False)]
    )
    
    # Prevent LiteLLM from logging sensitive audio data in verbose mode
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    
    # Reduce noise from other external libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("pydub").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("google").setLevel(logging.WARNING)


def progress_callback(current: int, total: int, message: str):
    """Callback for progress updates."""
    # This will be used by the progress bar context
    pass


@app.command()
def main(
    audio_file: Optional[Path] = typer.Argument(
        None,
        help="Path to the audio file to transcribe (not needed with --from-sidecar)",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
    ),
    model: str = typer.Option(
        defaults.DEFAULT_MODEL,
        "-m", "--model",
        help="LLM model (litellm name). Recommended: gemini/gemini-4-argon; fallback: gemini/gemini-3.1-pro-preview --effort medium"
    ),
    effort: str = typer.Option(
        defaults.DEFAULT_EFFORT,
        "--effort",
        help="Reasoning/thinking effort: low, medium, high (Gemini 3+ thinkingLevel; a thinkingBudget on Gemini 2.5)"
    ),
    output: Optional[Path] = typer.Option(
        None,
        "-o", "--output",
        help="Output file path (default: input_file.txt)"
    ),
    chunk_duration: int = typer.Option(
        defaults.DEFAULT_CHUNK_DURATION_MINUTES,
        "--chunk-duration",
        help="Duration of each audio chunk in minutes"
    ),
    overlap_duration: int = typer.Option(
        defaults.DEFAULT_OVERLAP_DURATION_MINUTES,
        "--overlap-duration",
        help="Overlap duration between chunks in minutes"
    ),
    export_formats: Optional[str] = typer.Option(
        None,
        "--export",
        help="Export formats: txt,json,report (comma-separated)"
    ),
    verbose: bool = typer.Option(
        False,
        "-v", "--verbose",
        help="Enable verbose logging"
    ),
    test: bool = typer.Option(
        False,
        "--test",
        help="Test setup and exit"
    ),
    yes: bool = typer.Option(
        False,
        "-y", "--yes",
        help="Skip confirmation prompts"
    ),
    max_tokens: int = typer.Option(
        defaults.DEFAULT_MAX_TOKENS,
        "--max-tokens",
        help="Max output tokens per chunk request (on Gemini this includes thinking tokens)"
    ),
    temperature: Optional[float] = typer.Option(
        defaults.DEFAULT_TEMPERATURE,
        "--temperature",
        help="Sampling temperature (default: not sent, provider default; ignored for gemini-4* models)"
    ),
    chunk_retries: int = typer.Option(
        defaults.DEFAULT_CHUNK_RETRIES,
        "--chunk-retries",
        help="Extra attempts per chunk on truncated output, >10% unparsed lines, or no lines"
    ),
    upload_format: str = typer.Option(
        defaults.DEFAULT_UPLOAD_FORMAT,
        "--upload-format",
        help="Audio format sent to the LLM: flac (mono, <=16 kHz, lossless) or wav (as decoded)"
    ),
    timeout: float = typer.Option(
        defaults.DEFAULT_TIMEOUT_SECONDS,
        "--timeout",
        help="HTTP timeout per chunk request in seconds"
    ),
    context: Optional[str] = typer.Option(
        None,
        "-c", "--context",
        help="Extra context about the meeting: participants and terminology give real speaker names and correct terms (e.g. 'Participants: Alice Smith, Bob Jones. Terms: Kubernetes, Terraform')"
    ),
    from_sidecar: Optional[Path] = typer.Option(
        None,
        "--from-sidecar",
        help="Rebuild the transcript from a raw sidecar (OUT.raw.jsonl) with the current parser and merge; "
             "no API calls. Output defaults to the sidecar name with .txt",
        exists=True, file_okay=True, dir_okay=False, readable=True,
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Reuse ok/silent chunks from the existing sidecar of the same run (same input, model, effort, "
             "params, prompt, chunking, context) and only call the API for the rest. Implies -y.",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        help="Show version information"
    )
):
    """Transcribe audio files using Large Language Models.

    Writes OUT.txt ([HH:MM:SS] Speaker: text) and OUT.raw.jsonl (audit sidecar). About 4 s per
    audio minute at --effort low: run long meetings in the background.

    Exit codes: 0 clean; 1 error or no usable transcript (nothing written); 2 transcript written
    but incomplete or with problems (see "Problems:" on stderr; re-run with --resume to re-send
    only failed chunks); 3 output exists and was not replaced (pass -y or --resume).
    """
    
    # Handle version flag
    if version:
        from . import __version__
        console.print(f"llm-transcribe v{__version__}")
        raise typer.Exit()
    
    # Setup logging
    setup_logging(verbose)
    
    if from_sidecar is not None:
        rebuild_from_sidecar(from_sidecar, output, yes, export_formats)
        return
    if audio_file is None:
        console.print("[red]Error:[/red] AUDIO_FILE is required (unless --from-sidecar is given)")
        raise typer.Exit(EXIT_ERROR)
    if not audio_file.is_file():
        console.print(f"[red]Error:[/red] audio file not found: {audio_file}")
        raise typer.Exit(EXIT_ERROR)
    if resume:
        yes = True
    
    # Update config with command line options
    config.chunk_duration_minutes = chunk_duration
    config.overlap_duration_minutes = overlap_duration
    if upload_format not in defaults.UPLOAD_FORMATS:
        console.print(f"[red]Error:[/red] --upload-format must be one of: {', '.join(defaults.UPLOAD_FORMATS)}")
        raise typer.Exit(1)
    config.upload_format = upload_format
    
    # Determine output file
    if output is None:
        output = audio_file.with_suffix('.txt')
    
    # Validate audio file extension
    file_extension = audio_file.suffix.lower().lstrip('.')
    if file_extension not in config.supported_formats:
        console.print(f"[red]Error:[/red] Unsupported audio format: {file_extension}")
        console.print(f"Supported formats: {', '.join(config.supported_formats)}")
        raise typer.Exit(1)
    
    # Parse export formats
    export_format_list = ['txt']  # Default
    if export_formats:
        export_format_list = [fmt.strip() for fmt in export_formats.split(',')]
    
    # Show configuration
    console.print(f"[blue]Input:[/blue] {audio_file}")
    console.print(f"[blue]Output:[/blue] {output}")
    console.print(f"[blue]Model:[/blue] {model}")
    console.print(f"[blue]Effort:[/blue] {effort}")
    console.print(f"[blue]Max tokens:[/blue] {max_tokens}, [blue]temperature:[/blue] {'provider default' if temperature is None else temperature}")
    console.print(f"[blue]Chunk Duration:[/blue] {chunk_duration} minutes")
    console.print(f"[blue]Overlap Duration:[/blue] {overlap_duration} minutes")
    console.print(f"[blue]Export Formats:[/blue] {', '.join(export_format_list)}")
    if context:
        console.print(f"[blue]Context:[/blue] {context}")
    
    # Create transcription engine
    try:
        engine = TranscriptionEngine(
            config, model, effort,
            max_tokens=max_tokens, temperature=temperature, chunk_retries=chunk_retries,
            timeout=timeout,
        )
    except Exception as e:
        console.print(f"[red]Error creating transcription engine:[/red] {e}")
        raise typer.Exit(1)
    
    # Test setup if requested
    if test:
        console.print("[yellow]Testing setup...[/yellow]")
        if engine.test_setup():
            console.print("[green]Setup test passed![/green]")
            raise typer.Exit(0)
        else:
            console.print("[red]Setup test failed![/red]")
            raise typer.Exit(1)
    
    check_overwrite(output, yes)
    
    # Create and prepare job
    try:
        console.print("[yellow]Preparing transcription job...[/yellow]")
        job = engine.create_job(audio_file, output, model, context)
        job = engine.prepare_job(job)
        
        console.print(f"[green]Job prepared:[/green] {len(job.chunks)} chunks to process")
        
        audio_duration = job.chunks[-1].end_time_seconds if job.chunks else 0
        console.print(
            f"[blue]Expected processing time:[/blue] ~{audio_duration / 60 * defaults.SECONDS_PER_AUDIO_MINUTE:.0f} s "
            f"(~{defaults.SECONDS_PER_AUDIO_MINUTE:.0f} s per audio minute at low effort)"
        )
        
        provenance = build_provenance(engine, job)
        reuse = {}
        previous_sidecar = sidecar_path(output)
        if resume and previous_sidecar.exists():
            try:
                reuse = resume_results(previous_sidecar, provenance, job, engine.llm_client)
            except SidecarError as e:
                console.print(f"[red]Cannot resume:[/red] {e}")
                raise typer.Exit(EXIT_ERROR)
            provenance["resumed_from"] = {"sidecar": str(previous_sidecar) + ".bak", "reused_chunks": sorted(reuse)}
            console.print(f"[blue]Resuming:[/blue] reusing {len(reuse)}/{len(job.chunks)} chunks from {previous_sidecar}")
        elif resume:
            console.print(f"[yellow]Nothing to resume[/yellow] ({previous_sidecar} not found); transcribing everything")
        
        sidecar = RawSidecar(previous_sidecar)
        sidecar.write(provenance)
        console.print(f"[blue]Raw sidecar:[/blue] {sidecar.path}")
        
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Error preparing job:[/red] {e}")
        raise typer.Exit(EXIT_ERROR)
    
    # Process job with progress bar
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            "[progress.percentage]{task.percentage:>3.0f}%",
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            
            task = progress.add_task("Transcribing...", total=len(job.chunks))
            
            def update_progress(current: int, total: int, message: str):
                progress.update(task, completed=current, description=message)
            
            def write_raw(chunk, result):
                try:
                    sidecar.write_chunk(chunk, result, engine.llm_client.model, engine.llm_client.request_params())
                except Exception as e:  # never lose the transcript over the audit file
                    console.print(f"[yellow]Could not write raw sidecar:[/yellow] {e}")
            
            # Process the job
            job = engine.process_job(job, update_progress, write_raw, reuse=reuse)
            
            # Complete the progress bar
            progress.update(task, completed=len(job.chunks), description="Transcription complete!")
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Transcription interrupted by user.[/yellow] The sidecar keeps finished chunks.")
        raise typer.Exit(EXIT_ERROR)
    except Exception as e:
        console.print(f"\n[red]Error during transcription:[/red] {e}")
        raise typer.Exit(EXIT_ERROR)
    
    exit_code = finish_run(job, engine.llm_client, export_format_list, sidecar)
    if exit_code:
        raise typer.Exit(exit_code)


def rebuild_from_sidecar(path: Path, output: Optional[Path], yes: bool, export_formats: Optional[str]) -> None:
    """--from-sidecar: re-parse and re-merge stored responses; exits like a normal run."""
    if output is None:
        name = path.name[: -len(".raw.jsonl")] if path.name.endswith(".raw.jsonl") else path.stem
        output = path.with_name(name + ".txt")
    if output.resolve() == path.resolve():
        console.print("[red]Error:[/red] output would overwrite the sidecar")
        raise typer.Exit(EXIT_ERROR)
    check_overwrite(output, yes)
    try:
        job, client = job_from_sidecar(path, output)
    except (SidecarError, KeyError, ValueError) as e:
        console.print(f"[red]Cannot read sidecar:[/red] {e}")
        raise typer.Exit(EXIT_ERROR)
    console.print(f"[blue]Rebuilding[/blue] {output} from {path} ({len(job.results)}/{len(job.chunks)} chunks)")
    formats = [fmt.strip() for fmt in export_formats.split(",")] if export_formats else ["txt"]
    exit_code = finish_run(job, client, formats, sidecar=None)
    if exit_code:
        raise typer.Exit(exit_code)


def _stdin_is_tty() -> bool:
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def check_overwrite(output: Path, yes: bool) -> None:
    """Refuse (exit 3) to replace an existing transcript unless -y or the user confirms."""
    if not output.exists() or yes:
        return
    if not _stdin_is_tty():
        err_console.print(
            f"[red]Refusing to overwrite[/red] {output}: it exists and stdin is not a terminal. "
            f"Pass -y to replace it (the old file is kept as {output.name}.bak)."
        )
        raise typer.Exit(EXIT_REFUSED)
    try:
        confirmed = Confirm.ask(f"Output file {output} already exists. Overwrite?")
    except (EOFError, KeyboardInterrupt):
        confirmed = False
    if not confirmed:
        console.print("[yellow]Aborted; existing transcript left untouched.[/yellow]")
        raise typer.Exit(EXIT_REFUSED)


def finish_run(job, client, export_format_list, sidecar: Optional[RawSidecar]) -> int:
    """Merge, check for problems, write outputs (unless there is nothing usable), print summary.

    Returns the exit code: 0 clean, 1 no usable transcript (nothing written), 2 problems.
    """
    merged_lines, merge_stats = output_handler.merge_results(job)
    problems = find_problems(job, merged_lines, merge_stats)
    output = job.output_file
    
    if not merged_lines:
        exit_code = EXIT_ERROR
        all_silent = job.results and all(r.status == "silent" for r in job.results)
        reason = "the audio is silent" if all_silent else "no chunk produced usable lines"
        err_console.print(
            f"[red]No transcript written:[/red] {reason}. "
            + (f"Existing {output} left untouched." if output.exists() else "")
        )
    else:
        exit_code = EXIT_INCOMPLETE if problems else 0
        try:
            console.print("[yellow]Exporting results...[/yellow]")
            output_handler.export_job_results(job, export_format_list)
        except Exception as e:
            console.print(f"[red]Error exporting results:[/red] {e}")
            exit_code = EXIT_ERROR
        else:
            if problems:
                console.print("[red]Transcription finished with problems (see summary)![/red]")
            else:
                console.print("[green]Transcription completed successfully![/green]")
            console.print(f"[blue]Output written to:[/blue] {output}")
            if backup_path(output).exists():
                console.print(f"[blue]Previous transcript kept as:[/blue] {backup_path(output)}")
            console.print(f"[blue]Processing time:[/blue] {job.total_duration_seconds:.2f} seconds")
            if 'report' in export_format_list:
                console.print(f"[blue]Summary report:[/blue] {output.with_suffix('.report.txt')}")
    
    summary = build_run_summary(job, merge_stats, client, exit_code, problems)
    if sidecar is not None:
        try:
            sidecar.write(summary)
        except Exception as e:
            console.print(f"[yellow]Could not write raw sidecar summary:[/yellow] {e}")
    print_run_summary(summary)
    return exit_code


def print_run_summary(summary: dict) -> None:
    """End-of-run summary on stderr."""
    c, ln = summary["chunks"], summary["lines"]
    status_parts = [f"{c[k]} {k}" for k in ("ok", "silent", "degraded", "truncated", "failed") if c.get(k)]
    err_console.print(
        f"[bold]Summary:[/bold] {c['total']} chunks ({', '.join(status_parts) or 'none'}); "
        f"{c['retried']} retried, {c['failed']} failed"
    )
    err_console.print(
        f"Lines: {ln['parsed']} parsed, {ln['salvaged']} salvaged ({ln['bad_timestamp']} bad timestamps), "
        f"{ln['continuation']} continuation, {ln['dropped']} dropped; "
        f"{ln['written']} written ({ln['overlap_echo_removed']} overlap echo + "
        f"{ln['overlap_retranscribed_removed']} re-transcribed overlap removed)"
    )
    if summary["missing_ranges"]:
        err_console.print(
            f"[red]Missing time ranges (failed or truncated chunks):[/red] {', '.join(summary['missing_ranges'])}"
        )
    else:
        err_console.print("Missing time ranges: none")
    problems = summary.get("problems") or []
    if problems:
        err_console.print(f"[red]Problems ({len(problems)}):[/red]")
        for p in problems:
            where = f" chunk {p['chunk_index']}" if "chunk_index" in p else ""
            err_console.print(f"  - {p['code']}{where}: {p['detail']}", markup=False, highlight=False)
    else:
        err_console.print("Problems: none")
    cost = summary["total_cost"]
    err_console.print(f"Total cost: ${cost:.6f}", highlight=False)
    err_console.print(f"Total requests: {summary['requests']}", highlight=False)


if __name__ == "__main__":
    app()