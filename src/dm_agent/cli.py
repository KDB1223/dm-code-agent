"""Command-line interface for dm-agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dm_agent import __version__
from dm_agent.agent import Agent
from dm_agent.config import load_config
from dm_agent.errors import AgentError, ConfigError, LLMError
from dm_agent.llm import OpenAICompatibleLLM, public_base_url
from dm_agent.present import (
    format_changes,
    format_compare,
    format_dirs,
    format_failures,
    format_files,
    format_inspection,
    format_lint,
    format_patch,
    format_pytest,
    format_reads,
    format_search,
    format_shell,
    format_stats,
    format_timing,
    format_tools,
    format_transcript,
    render_html,
)
from dm_agent.session import (
    iter_session_files,
    load_events,
    resolve_session_file,
    session_changes,
    session_compare,
    session_dirs,
    session_failures,
    session_files,
    session_lint,
    session_patch,
    session_pytest,
    session_reads,
    session_search,
    session_shell,
    session_stats,
    session_timing,
    session_tools,
    summarize_session,
)
from dm_agent.tools import build_registry


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` and run a command. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    try:
        return handler(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (AgentError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dm-agent",
        description="Local-first coding agent with an append-only session log.",
    )
    parser.add_argument("--version", action="version", version=f"dm-agent {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--workspace",
        help="Workspace root the agent may edit. Default: current directory, or DM_AGENT_WORKSPACE.",
    )
    common.add_argument("--config", help="Path to a TOML config file.")
    common.add_argument(
        "--log-dir",
        help="Directory for JSONL session logs. Default: <workspace>/.dm-agent/sessions.",
    )

    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", parents=[common], help="Run a task against the workspace.")
    run.add_argument("task", help='Task text. Use "-" to read the task from stdin.')
    run.add_argument("--max-steps", type=int, help="Maximum model turns. Default 20.")
    run.add_argument("--model", help="Model name. Overrides OPENAI_MODEL and the config file.")
    run.set_defaults(handler=cmd_run)

    sessions = sub.add_parser("sessions", help="Inspect append-only session logs.")
    session_sub = sessions.add_subparsers(dest="sessions_command")

    listing = session_sub.add_parser(
        "list", parents=[common], help="List sessions in the workspace log directory."
    )
    listing.add_argument("--json", action="store_true", help="Print summaries as JSON.")
    listing.set_defaults(handler=cmd_list)

    show = session_sub.add_parser(
        "show", parents=[common], help="Show every event in a session."
    )
    show.add_argument("session_id", help="Session id or a unique prefix.")
    show.add_argument("--json", action="store_true", help="Print the raw JSONL file.")
    show.set_defaults(handler=cmd_show)

    stats = session_sub.add_parser(
        "stats",
        parents=[common],
        help="Summarize turns, tool counts, files edited, and whether the session ended cleanly.",
    )
    stats.add_argument("session_id", help="Session id or a unique prefix.")
    stats.add_argument("--json", action="store_true", help="Print the summary as JSON.")
    stats.set_defaults(handler=cmd_stats)

    changes = session_sub.add_parser(
        "changes",
        parents=[common],
        help="List successful edit_file and write_file mutations recorded in the log.",
    )
    changes.add_argument("session_id", help="Session id or a unique prefix.")
    changes.add_argument("--json", action="store_true", help="Print the changes as JSON.")
    changes.set_defaults(handler=cmd_changes)

    patch = session_sub.add_parser(
        "patch",
        parents=[common],
        help="Print unified diffs reconstructed from logged edit_file and write_file calls.",
    )
    patch.add_argument("session_id", help="Session id or a unique prefix.")
    patch.add_argument("--json", action="store_true", help="Print the patches as JSON.")
    patch.set_defaults(handler=cmd_patch)

    files = session_sub.add_parser(
        "files",
        parents=[common],
        help="List workspace paths recorded in tool calls, with per-tool ok/fail counts.",
    )
    files.add_argument("session_id", help="Session id or a unique prefix.")
    files.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    files.set_defaults(handler=cmd_files)

    tools = session_sub.add_parser(
        "tools",
        parents=[common],
        help=(
            "List tools called in the log, with ok/fail counts and recorded paths. "
            "Tools are not executed and the model is not called."
        ),
    )
    tools.add_argument("session_id", help="Session id or a unique prefix.")
    tools.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    tools.set_defaults(handler=cmd_tools)

    failures = session_sub.add_parser(
        "failures",
        parents=[common],
        help="List failed tool calls and session error events recorded in the log.",
    )
    failures.add_argument("session_id", help="Session id or a unique prefix.")
    failures.add_argument("--json", action="store_true", help="Print the failures as JSON.")
    failures.set_defaults(handler=cmd_failures)

    timing = session_sub.add_parser(
        "timing",
        parents=[common],
        help=(
            "Report wall-clock timing from timestamps already in the log. "
            "Tools are not executed and the model is not called."
        ),
    )
    timing.add_argument("session_id", help="Session id or a unique prefix.")
    timing.add_argument("--json", action="store_true", help="Print the timing as JSON.")
    timing.set_defaults(handler=cmd_timing)

    shell_help = (
        "List every run_shell call recorded in the log, including successes, refusals, and failures. "
        "Tools are not executed and the model is not called."
    )
    shell = session_sub.add_parser(
        "shell",
        parents=[common],
        help=shell_help,
        description=shell_help,
    )
    shell.add_argument("session_id", help="Session id or a unique prefix.")
    shell.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    shell.set_defaults(handler=cmd_shell)

    pytest_help = (
        "List every run_pytest call recorded in the log, including successes and failures. "
        "Tools are not executed and the model is not called."
    )
    pytest_cmd = session_sub.add_parser(
        "pytest",
        parents=[common],
        help=pytest_help,
        description=pytest_help,
    )
    pytest_cmd.add_argument("session_id", help="Session id or a unique prefix.")
    pytest_cmd.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    pytest_cmd.set_defaults(handler=cmd_pytest)

    search_help = (
        "List every search call recorded in the log, including successes, refusals, and failures. "
        "Only reads the JSONL. Does not run the search tool or call a model."
    )
    search_cmd = session_sub.add_parser(
        "search",
        parents=[common],
        help=search_help,
        description=search_help,
    )
    search_cmd.add_argument("session_id", help="Session id or a unique prefix.")
    search_cmd.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    search_cmd.set_defaults(handler=cmd_search)

    lint_help = (
        "List every lint_python call recorded in the log, including successes and failures. "
        "Tools are not executed and the model is not called."
    )
    lint_cmd = session_sub.add_parser(
        "lint",
        parents=[common],
        help=lint_help,
        description=lint_help,
    )
    lint_cmd.add_argument("session_id", help="Session id or a unique prefix.")
    lint_cmd.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    lint_cmd.set_defaults(handler=cmd_lint)

    reads_help = (
        "List every read_file call recorded in the log, including successes and failures. "
        "Only reads the JSONL. Does not run read_file or call a model."
    )
    reads_cmd = session_sub.add_parser(
        "reads",
        parents=[common],
        help=reads_help,
        description=reads_help,
    )
    reads_cmd.add_argument("session_id", help="Session id or a unique prefix.")
    reads_cmd.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    reads_cmd.set_defaults(handler=cmd_reads)

    dirs_help = (
        "List every list_dir call recorded in the log, including successes and failures. "
        "Only reads the JSONL. Does not run list_dir or call a model."
    )
    dirs_cmd = session_sub.add_parser(
        "dirs",
        parents=[common],
        help=dirs_help,
        description=dirs_help,
    )
    dirs_cmd.add_argument("session_id", help="Session id or a unique prefix.")
    dirs_cmd.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    dirs_cmd.set_defaults(handler=cmd_dirs)

    compare = session_sub.add_parser(
        "compare",
        parents=[common],
        help="Compare two recorded session logs. Does not diff the workspace or re-run tools.",
    )
    compare.add_argument("session_a", help="Baseline session id or a unique prefix.")
    compare.add_argument(
        "session_b",
        help="Candidate session id or a unique prefix. Deltas are this session minus the baseline.",
    )
    compare.add_argument("--json", action="store_true", help="Print the comparison as JSON.")
    compare.set_defaults(handler=cmd_compare)

    replay = session_sub.add_parser(
        "replay",
        parents=[common],
        help="Dry-replay a session transcript. Does not run tools or call the model.",
    )
    replay.add_argument("session_id", help="Session id or a unique prefix.")
    replay.add_argument("--json", action="store_true", help="Print events as a JSON array.")
    replay.set_defaults(handler=cmd_replay)

    html = session_sub.add_parser(
        "html", parents=[common], help="Write a self-contained HTML view of a session."
    )
    html.add_argument("session_id", help="Session id or a unique prefix.")
    html.add_argument("--output", help="Output path. Default: next to the JSONL file.")
    html.set_defaults(handler=cmd_html)

    sessions.set_defaults(handler=cmd_sessions_help)
    return parser


def cmd_sessions_help(_args: argparse.Namespace) -> int:
    build_parser().parse_args(["sessions", "--help"])
    return 2


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(
        workspace=args.workspace,
        config_path=args.config,
        max_steps=args.max_steps,
        model=args.model,
        log_dir=args.log_dir,
    )
    if not cfg.workspace.is_dir():
        raise ConfigError(f"workspace is not a directory: {cfg.workspace}")
    if not cfg.api_key:
        raise ConfigError(
            "OPENAI_API_KEY is not set. Export it, or set llm.api_key in the config file."
        )
    task = _read_task(args.task)
    if task.strip() == "":
        raise ConfigError("task is empty")

    from dm_agent.session import SessionLog

    session = SessionLog.create(cfg.log_dir)
    llm = OpenAICompatibleLLM(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        model=cfg.model,
        temperature=cfg.temperature,
        timeout=cfg.request_timeout_seconds,
    )
    agent = Agent(
        llm=llm,
        tools=build_registry(cfg.workspace, shell_timeout=cfg.shell_timeout_seconds),
        session=session,
        max_steps=cfg.max_steps,
        metadata={
            "model": cfg.model,
            "base_url": public_base_url(cfg.base_url),
            "workspace": str(cfg.workspace),
            "max_steps": cfg.max_steps,
        },
        on_event=_progress,
    )
    result = agent.run(task)
    print(result.answer)
    print(f"session: {result.session_id}", file=sys.stderr)
    print(f"log: {result.session_path}", file=sys.stderr)
    return 0 if result.finished else 3


def cmd_list(args: argparse.Namespace) -> int:
    cfg = _session_config(args)
    files = iter_session_files(cfg.log_dir)
    rows = [summarize_session(path) for path in files]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    if not rows:
        print(f"no sessions in {cfg.log_dir}")
        return 0
    print(f"{'SESSION':<26} {'STATUS':<10} {'EVENTS':>6}  TASK")
    for row in rows:
        task = _one_line(str(row.get("task") or ""))
        print(
            f"{row['session_id']:<26} {row['status']:<10} {row['events']:>6}  {task}"
        )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    path = _session_path(args)
    if args.json:
        sys.stdout.write(path.read_text(encoding="utf-8"))
        return 0
    events = load_events(path)
    print(f"file {path}")
    sys.stdout.write(format_inspection(events))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    """Print a summary from the log. Tools are not executed and the model is not called."""
    path = _session_path(args)
    stats = session_stats(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_stats(stats))
    return 0


def cmd_changes(args: argparse.Namespace) -> int:
    """Print recorded file mutations. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_changes(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_changes(payload))
    return 0


def cmd_patch(args: argparse.Namespace) -> int:
    """Print unified diffs from the log. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_patch(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_patch(payload))
    return 0


def cmd_files(args: argparse.Namespace) -> int:
    """Print paths recorded in tool calls. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_files(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_files(payload))
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    """Print tools recorded in the log. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_tools(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_tools(payload))
    return 0


def cmd_failures(args: argparse.Namespace) -> int:
    """Print failed tool calls and session errors. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_failures(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_failures(payload))
    return 0


def cmd_timing(args: argparse.Namespace) -> int:
    """Print timing reconstructed from the log. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_timing(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_timing(payload))
    return 0


def cmd_shell(args: argparse.Namespace) -> int:
    """Print run_shell calls recorded in the log. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_shell(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_shell(payload))
    return 0


def cmd_pytest(args: argparse.Namespace) -> int:
    """Print run_pytest calls recorded in the log. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_pytest(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_pytest(payload))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Print search calls recorded in the log. The search tool is not run and the model is not called."""
    path = _session_path(args)
    payload = session_search(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_search(payload))
    return 0


def cmd_lint(args: argparse.Namespace) -> int:
    """Print lint_python calls recorded in the log. Tools are not executed and the model is not called."""
    path = _session_path(args)
    payload = session_lint(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_lint(payload))
    return 0


def cmd_reads(args: argparse.Namespace) -> int:
    """Print read_file calls recorded in the log. read_file is not run and the model is not called."""
    path = _session_path(args)
    payload = session_reads(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_reads(payload))
    return 0


def cmd_dirs(args: argparse.Namespace) -> int:
    """Print list_dir calls recorded in the log. list_dir is not run and the model is not called."""
    path = _session_path(args)
    payload = session_dirs(load_events(path), session_id=path.stem)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_dirs(payload))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare two session logs. Tools are not executed and the model is not called."""
    path_a = _session_path(args, args.session_a)
    path_b = _session_path(args, args.session_b)
    summary_a = summarize_session(path_a)
    summary_b = summarize_session(path_b)
    payload = session_compare(
        load_events(path_a),
        load_events(path_b),
        session_id_a=path_a.stem,
        session_id_b=path_b.stem,
        status_a=summary_a["status"],
        status_b=summary_b["status"],
    )
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"file_a {path_a}")
    print(f"file_b {path_b}")
    sys.stdout.write(format_compare(payload))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """Reprint the transcript from the log. Tools are not executed."""
    path = _session_path(args)
    events = load_events(path)
    if args.json:
        print(json.dumps(events, indent=2, ensure_ascii=False))
        return 0
    print(f"file {path}")
    sys.stdout.write(format_transcript(events))
    return 0


def cmd_html(args: argparse.Namespace) -> int:
    path = _session_path(args)
    document = render_html(load_events(path))
    if args.output:
        out = Path(args.output).expanduser()
    else:
        out = path.with_suffix(".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(document, encoding="utf-8")
    print(out.resolve())
    return 0


def _session_config(args: argparse.Namespace):
    return load_config(
        workspace=getattr(args, "workspace", None),
        config_path=getattr(args, "config", None),
        log_dir=getattr(args, "log_dir", None),
    )


def _session_path(args: argparse.Namespace, token: str | None = None) -> Path:
    cfg = _session_config(args)
    if token is None:
        token = args.session_id
    if token.endswith(".jsonl"):
        token = token[: -len(".jsonl")]
    return resolve_session_file(cfg.log_dir, token)


def _read_task(task: str) -> str:
    if task == "-":
        return sys.stdin.read()
    return task


def _progress(event: dict) -> None:
    kind = event.get("kind")
    step = event.get("step")
    if kind == "session_start":
        print(f"session {event.get('session_id')}", file=sys.stderr)
    elif kind == "thought":
        lines = str(event.get("content") or "").strip().splitlines()
        preview = lines[0][:160] if lines else ""
        print(f"[step {step}] plan: {preview}", file=sys.stderr)
    elif kind == "tool_call":
        payload = json.dumps(event.get("arguments", {}), ensure_ascii=False)
        if len(payload) > 180:
            payload = payload[:180] + "..."
        print(f"[step {step}] {event.get('tool')} {payload}", file=sys.stderr)
    elif kind == "tool_result":
        mark = "ok" if event.get("ok") else "error"
        print(f"[step {step}] {event.get('tool')} -> {mark}", file=sys.stderr)
    elif kind in {"final", "max_steps", "error"}:
        print(f"[step {step}] {kind}", file=sys.stderr)


def _one_line(text: str, limit: int = 60) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"
