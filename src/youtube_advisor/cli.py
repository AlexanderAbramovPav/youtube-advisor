from __future__ import annotations
import click

from . import bootstrap as bs_mod
from .filters import format_duration, parse_duration


class _DurationParamType(click.ParamType):
    name = "duration"

    def convert(self, value, param, ctx):
        if value is None or (isinstance(value, int) and not isinstance(value, bool)):
            return value
        try:
            return parse_duration(str(value))
        except ValueError as e:
            self.fail(str(e), param, ctx)


DURATION = _DurationParamType()


@click.group()
def main():
    """youtube-advisor: build & update Claude Code advisor skills from YouTube channels."""


def _exit_if_blocked(result: dict) -> None:
    """Exit 1 when ingest stopped on a YouTube block (the guide already says why)."""
    if (result.get("summary") or {}).get("blocked"):
        raise click.ClickException(
            "ingest stopped: YouTube blocked requests; see the retry command above."
        )


@main.command()
@click.option("--channel", "channels", multiple=True, required=True,
              help="Channel URL or @handle (repeatable).")
@click.option("--since", type=click.DateTime(["%Y-%m-%d"]), default=None,
              help="Only include videos published on/after this date (YYYY-MM-DD).")
@click.option("--until", type=click.DateTime(["%Y-%m-%d"]), default=None,
              help="Only include videos published on/before this date (YYYY-MM-DD).")
@click.option("--max", "max_n", type=int, default=500,
              help="Maximum number of videos to ingest (most recent first).")
@click.option("--playlist", "playlists", multiple=True,
              help="Playlist URL to also include (repeatable).")
@click.option("--title-include", default=None,
              help="Regex; only keep videos whose title matches.")
@click.option("--title-exclude", default=r"#?shorts\b",
              help="Regex; drop videos whose title matches (defaults to shorts).")
@click.option("--min-duration", type=DURATION, default=None,
              help="Minimum video length (inclusive): seconds, 90m, 2h, 1h30m, MM:SS, or H:MM:SS.")
@click.option("--max-duration", type=DURATION, default=None,
              help="Maximum video length (inclusive): seconds, 90m, 2h, 1h30m, MM:SS, or H:MM:SS.")
@click.option("--ids", type=click.Path(exists=True), default=None,
              help="Path to a file with extra video IDs (one per line) to always include.")
@click.option("--out", "out_dir", type=click.Path(), required=True,
              help="Output advisor directory.")
@click.option("--whisper-skip-if-no-captions", is_flag=True,
              help="Skip Whisper fallback for videos without captions.")
@click.option("--multilingual", is_flag=True,
              help="Use BAAI/bge-m3 multilingual embeddings (1024-d).")
@click.option("--vendor", is_flag=True,
              help="Copy youtube_advisor pkg into <out>/scripts/_lib instead of symlinking.")
@click.option("--no-evals", is_flag=True,
              help="Skip benchmark generation and eval run.")
@click.option("--from-natural-language", is_flag=True,
              help="Skip interactive confirm (the calling agent confirmed in chat).")
@click.option("--intent", default=None,
              help="Free-text intent passed to the SKILL.md drafter.")
@click.option("--answer-language", type=click.Choice(["auto", "en", "ru"]), default="auto")
@click.option("--quote-style", type=click.Choice(["auto", "translation-first", "quote-only"]), default="auto")
@click.option("--no-llm", is_flag=True, default=None,
              help="Skip LLM steps (SKILL.md drafting + eval generation). "
                   "Auto-detected when ANTHROPIC_API_KEY is unset. The calling "
                   "Claude Code agent drafts SKILL.md itself via the "
                   ".pending-llm-draft.json hand-off file.")
@click.option("--cookies-from-browser", "cookies_from_browser", default=None,
              help="Use cookies from a logged-in browser (chrome/firefox/safari/...). "
                   "Bypasses YT anti-bot on blocked IPs.")
@click.option("--cookies", "cookies_file", type=click.Path(), default=None,
              help="Path to a Netscape-format cookies.txt. Alternative to "
                   "--cookies-from-browser.")
@click.option("--yes", is_flag=True, help="Skip all confirmation prompts.")
def bootstrap(**kw):
    """Create a new advisor skill from a YouTube channel."""
    min_d = kw.get("min_duration")
    max_d = kw.get("max_duration")
    if max_d == 0:
        raise click.UsageError("--max-duration must be greater than 0.")
    if min_d is not None and max_d is not None and min_d > max_d:
        raise click.UsageError(
            f"--min-duration ({format_duration(min_d)}) cannot be greater than "
            f"--max-duration ({format_duration(max_d)})."
        )
    out = bs_mod.run(**kw)
    click.echo(out["guide"])
    _exit_if_blocked(out)


@main.command()
@click.option("--advisor", "advisor_dir", type=click.Path(exists=True), required=True)
@click.option("--since", type=click.DateTime(["%Y-%m-%d"]), default=None)
@click.option("--max", "max_n", type=int, default=None)
@click.option("--ids", type=click.Path(exists=True), default=None)
@click.option("--reindex-only", is_flag=True)
@click.option("--regen-skill-md", is_flag=True)
@click.option("--run-evals", "run_evals_", is_flag=True)
@click.option("--prune", is_flag=True)
@click.option("--no-llm", is_flag=True, default=None,
              help="Skip LLM steps (SKILL.md re-draft + evals). "
                   "Auto-detected when ANTHROPIC_API_KEY is unset.")
@click.option("--cookies-from-browser", "cookies_from_browser", default=None,
              help="Use cookies from a logged-in browser (chrome/firefox/safari/...). "
                   "Bypasses YT anti-bot on blocked IPs.")
@click.option("--cookies", "cookies_file", type=click.Path(), default=None,
              help="Path to a Netscape-format cookies.txt. Alternative to "
                   "--cookies-from-browser.")
@click.option("--yes", is_flag=True)
def update(**kw):
    """Update an existing advisor with new videos from the saved filter.

    Videos that failed or were blocked by YouTube on an earlier run are
    retried here; there is no --reingest flag.
    """
    from . import update as up_mod
    result = up_mod.run(**kw)
    click.echo(result["guide"])
    _exit_if_blocked(result)


@main.command()
@click.argument("advisor_dir", type=click.Path(exists=True))
def status(advisor_dir):
    """Print a one-line live status snapshot for a running advisor bootstrap.

    Reads <advisor>/.progress.json. Silent (exit 0) if no progress file exists.
    """
    import json
    import pathlib

    p = pathlib.Path(advisor_dir) / ".progress.json"
    if not p.exists():
        return
    try:
        state = json.loads(p.read_text())
    except Exception:
        return
    stage = state.get("stage", "?")
    done = state.get("videos_done", 0)
    total = state.get("videos_total", 0)
    elapsed = state.get("elapsed_sec", 0) or 0
    eta = state.get("eta_sec")
    msg = state.get("message") or ""
    mm = f"{elapsed//60:02d}:{elapsed%60:02d}"
    parts = [f"\U0001F3AC {stage}"]
    if total:
        parts.append(f"{done}/{total}")
    parts.append(mm)
    if eta is not None and eta > 0:
        parts.append(f"ETA {eta//60:02d}:{eta%60:02d}")
    if msg and stage in {"init", "resolving", "filtering", "drafting", "evals", "done", "blocked"}:
        parts.append("· " + msg[:60])
    click.echo(" · ".join(parts))


@main.command("render-skill")
@click.argument("advisor_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--draft", "draft_path", required=True, type=click.Path(exists=True, dir_okay=False),
              help="JSON file with the drafted description, purpose, anti_patterns "
                   "and example_queries (the schema in .pending-llm-draft.json).")
def render_skill(advisor_dir, draft_path):
    """Render SKILL.md / AGENTS.md / README.md from an AI-drafted JSON.

    The hand-off step for runs without ANTHROPIC_API_KEY: answer language,
    quote style and channel name come from <advisor>/.pending-llm-draft.json.
    The description is written as a quoted YAML string, so the frontmatter
    stays valid whatever the text holds. Does not delete the hand-off file.
    """
    import json
    import pathlib

    from .gen_skill_md import render

    out = pathlib.Path(advisor_dir)
    pending = out / ".pending-llm-draft.json"
    if not pending.exists():
        raise click.ClickException(f"{pending} not found: render-skill needs the hand-off file.")
    hand_off = json.loads(pending.read_text())
    try:
        drafted = json.loads(pathlib.Path(draft_path).read_text())
        if not isinstance(drafted, dict):
            raise ValueError("draft must be a JSON object")
        render(out, drafted=drafted,
               answer_language=hand_off["answer_language"],
               quote_style=hand_off["quote_style"],
               channel_display_name=hand_off["channel_display_name"])
    except (ValueError, KeyError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"✓ Rendered {out / 'SKILL.md'} and AGENTS.md / README.md")


if __name__ == "__main__":
    main()
