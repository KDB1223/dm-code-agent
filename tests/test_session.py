"""JSONL session log, inspection, and dry replay."""

import json
from pathlib import Path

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
    SessionLog,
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


def test_append_is_durable_and_one_json_object_per_line(tmp_path: Path) -> None:
    log = SessionLog.create(tmp_path)
    first = log.append(kind="user", step=0, content="line one\nline two")
    snapshot = log.path.read_bytes()
    second = log.append(kind="final", step=1, content="完成")
    assert log.path.read_bytes().startswith(snapshot)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["content"] == "line one\nline two"
    assert json.loads(lines[1])["content"] == "完成"
    assert first["seq"] == 1
    assert second["seq"] == 2
    assert first["ts"].endswith("Z")
    events = load_events(log.path)
    assert [event["kind"] for event in events] == ["user", "final"]


def test_replay_prints_tool_results_without_rerunning(tmp_path: Path) -> None:
    log = SessionLog.create(tmp_path)
    log.append(kind="session_start", step=0, task="fix it", model="m", workspace=str(tmp_path))
    log.append(kind="user", step=0, content="fix it")
    log.append(
        kind="tool_call",
        step=1,
        tool="read_file",
        call_id="c1",
        arguments={"path": "a.py"},
    )
    log.append(
        kind="tool_result",
        step=1,
        tool="read_file",
        call_id="c1",
        ok=True,
        output="print('hello')",
    )
    log.append(kind="final", step=2, content="done")
    events = load_events(log.path)
    transcript = format_transcript(events)
    assert "print('hello')" in transcript
    assert "tool_call read_file" in transcript
    assert "step 1" in transcript
    assert "tools were not re-run" in transcript
    inspection = format_inspection(events)
    assert "kind=tool_result" in inspection
    assert log.session_id in inspection
    summary = summarize_session(log.path)
    assert summary["status"] == "final"
    assert summary["task"] == "fix it"
    assert summary["events"] == 5


def test_session_stats_counts_turns_tools_and_clean_edits() -> None:
    events = [
        {
            "session_id": "20260101T000000Z-abc",
            "step": 0,
            "kind": "session_start",
            "task": "fix it",
        },
        {"step": 0, "kind": "user", "content": "fix it"},
        {
            "step": 1,
            "kind": "thought",
            "content": "read first",
        },
        {
            "step": 1,
            "kind": "tool_call",
            "tool": "read_file",
            "call_id": "c-read",
            "arguments": {"path": "math_utils.py"},
        },
        {"step": 1, "kind": "tool_result", "tool": "read_file", "call_id": "c-read", "ok": True},
        {
            "step": 2,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-fail",
            "arguments": {"path": "missing.py"},
        },
        {
            "step": 2,
            "kind": "tool_result",
            "tool": "edit_file",
            "call_id": "c-fail",
            "ok": False,
            "output": "Not a file: missing.py",
        },
        {
            "step": 2,
            "kind": "tool_call",
            "tool": "write_file",
            "call_id": "c-write",
            "arguments": {"path": "notes/out.txt"},
        },
        {"step": 2, "kind": "tool_result", "tool": "write_file", "call_id": "c-write", "ok": True},
        {
            "step": 3,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-edit",
            "arguments": {"path": "math_utils.py"},
        },
        {"step": 3, "kind": "tool_result", "tool": "edit_file", "call_id": "c-edit", "ok": True},
        {
            "step": 3,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-edit-again",
            "arguments": {"path": "math_utils.py"},
        },
        {
            "step": 3,
            "kind": "tool_result",
            "tool": "edit_file",
            "call_id": "c-edit-again",
            "ok": True,
        },
        {"step": 4, "kind": "final", "content": "done"},
    ]
    stats = session_stats(events)
    assert stats == {
        "session_id": "20260101T000000Z-abc",
        "turns": 4,
        "ended_cleanly": True,
        "tools": {"edit_file": 3, "read_file": 1, "write_file": 1},
        "files": ["math_utils.py", "notes/out.txt"],
    }
    reordered = [events[0], events[1], *events[7:11], *events[2:7], *events[11:]]
    assert session_stats(reordered) == stats
    text = format_stats(stats)
    assert text == format_stats(session_stats(reordered))
    assert "turns 4" in text
    assert "ended_cleanly yes" in text
    assert "tools edit_file=3 read_file=1 write_file=1" in text
    assert "math_utils.py" in text
    assert "missing.py" not in text
    assert "notes/out.txt" in text


def test_session_stats_open_error_and_max_steps() -> None:
    open_stats = session_stats(
        [
            {"session_id": "s", "step": 1, "kind": "tool_call", "tool": "search", "arguments": {"path": "."}},
            {"step": 1, "kind": "tool_result", "tool": "search", "ok": True},
            {
                "step": 1,
                "kind": "tool_call",
                "tool": "write_file",
                "call_id": "unpaired",
                "arguments": {"path": "new.py"},
            },
        ]
    )
    assert open_stats["turns"] == 1
    assert open_stats["ended_cleanly"] is False
    assert open_stats["tools"] == {"search": 1, "write_file": 1}
    assert open_stats["files"] == []
    assert "files (none)" in format_stats(open_stats)

    stopped = session_stats([{"step": 2, "kind": "max_steps", "content": "stopped"}])
    assert stopped["turns"] == 1
    assert stopped["ended_cleanly"] is False
    assert "ended_cleanly no" in format_stats(stopped)

    failed = session_stats(
        [
            {"step": 1, "kind": "error", "content": "boom"},
            {"step": 2, "kind": "final", "content": "too late"},
            {"step": 3, "kind": "error", "content": "still broken"},
        ]
    )
    assert failed["turns"] == 3
    assert failed["ended_cleanly"] is False
    assert format_stats({}) == (
        "session (unknown)\nturns 0\nended_cleanly no\ntools (none)\nfiles (none)\n"
    )


def test_session_changes_reconstructs_logged_mutations() -> None:
    start = {
        "session_id": "20260101T000000Z-abc",
        "step": 0,
        "kind": "session_start",
        "task": "fix it",
    }
    user = {"step": 0, "kind": "user", "content": "fix it"}
    read_call = {
        "step": 1,
        "kind": "tool_call",
        "tool": "read_file",
        "call_id": "c-read",
        "arguments": {"path": "math_utils.py"},
    }
    read_result = {
        "step": 1,
        "kind": "tool_result",
        "tool": "read_file",
        "call_id": "c-read",
        "ok": True,
        "output": "return a - b",
    }
    edit_call = {
        "step": 2,
        "kind": "tool_call",
        "tool": "edit_file",
        "call_id": "c-edit",
        "arguments": {
            "path": "math_utils.py",
            "old": "return a - b",
            "new": "return a + b",
        },
    }
    edit_result = {
        "step": 2,
        "kind": "tool_result",
        "tool": "edit_file",
        "call_id": "c-edit",
        "ok": True,
        "output": "Updated math_utils.py",
    }
    write_call = {
        "step": 2,
        "kind": "tool_call",
        "tool": "write_file",
        "call_id": "c-write",
        "arguments": {"path": "notes/out.txt", "content": "hello"},
    }
    write_result = {
        "step": 2,
        "kind": "tool_result",
        "tool": "write_file",
        "call_id": "c-write",
        "ok": True,
    }
    final = {"step": 3, "kind": "final", "content": "done"}
    events = [
        start,
        user,
        read_call,
        read_result,
        edit_call,
        edit_result,
        write_call,
        write_result,
        final,
    ]
    payload = session_changes(events)
    assert payload == {
        "session_id": "20260101T000000Z-abc",
        "changes": [
            {
                "tool": "edit_file",
                "path": "math_utils.py",
                "step": 2,
                "call_id": "c-edit",
                "old": "return a - b",
                "new": "return a + b",
                "replace_all": False,
            },
            {
                "tool": "write_file",
                "path": "notes/out.txt",
                "step": 2,
                "call_id": "c-write",
                "content": "hello",
            },
        ],
    }
    assert list(payload) == ["session_id", "changes"]
    assert list(payload["changes"][0]) == [
        "tool",
        "path",
        "step",
        "call_id",
        "old",
        "new",
        "replace_all",
    ]
    assert list(payload["changes"][1]) == ["tool", "path", "step", "call_id", "content"]
    text = format_changes(payload)
    assert text == (
        "session 20260101T000000Z-abc\n"
        "changes 2\n"
        "\n"
        "change 1 edit_file path=math_utils.py step=2 call_id=c-edit\n"
        "old:\n"
        "return a - b\n"
        "new:\n"
        "return a + b\n"
        "\n"
        "change 2 write_file path=notes/out.txt step=2 call_id=c-write\n"
        "content:\n"
        "hello\n"
    )
    # Non-change events, including the paired results, can move. The text
    # follows the successful tool_call order.
    reordered = [
        write_result,
        start,
        read_result,
        user,
        edit_call,
        final,
        read_call,
        edit_result,
        write_call,
    ]
    assert session_changes(reordered)["changes"] == payload["changes"]
    assert format_changes(session_changes(reordered)) == text


def test_session_changes_skips_failed_unpaired_and_incomplete_calls() -> None:
    events = [
        {"session_id": "s", "step": 1, "kind": "thought", "content": "edit"},
        {
            "step": 1,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-fail",
            "arguments": {"path": "math_utils.py", "old": "a", "new": "b"},
        },
        {
            "step": 1,
            "kind": "tool_result",
            "tool": "edit_file",
            "call_id": "c-fail",
            "ok": False,
            "output": "old string was not found in the file",
        },
        {
            "step": 1,
            "kind": "tool_call",
            "tool": "write_file",
            "call_id": "c-unpaired",
            "arguments": {"path": "notes/out.txt", "content": "nope"},
        },
        {
            "step": 2,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-missing",
            "arguments": {"path": "math_utils.py"},
        },
        {"step": 2, "kind": "tool_result", "call_id": "c-missing", "ok": True},
        {
            "step": 2,
            "kind": "tool_call",
            "tool": "write_file",
            "call_id": "c-bad-content",
            "arguments": {"path": "notes/out.txt", "content": None},
        },
        {"step": 2, "kind": "tool_result", "call_id": "c-bad-content", "ok": True},
        {
            "step": 2,
            "kind": "tool_call",
            "tool": "write_file",
            "call_id": "c-empty-path",
            "arguments": {"path": "", "content": "x"},
        },
        {"step": 2, "kind": "tool_result", "call_id": "c-empty-path", "ok": True},
        {
            "step": 2,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-num-ok",
            "arguments": {"path": "num.py", "old": "a", "new": "b"},
        },
        {"step": 2, "kind": "tool_result", "call_id": "c-num-ok", "ok": 1},
        {
            "step": 2,
            "kind": "tool_call",
            "tool": "write_file",
            "call_id": "c-no-args",
        },
        {"step": 2, "kind": "tool_result", "call_id": "c-no-args", "ok": True},
        {
            "step": 3,
            "kind": "tool_call",
            "tool": "search",
            "call_id": "c-search",
            "arguments": {"path": "math_utils.py"},
        },
        {"step": 3, "kind": "tool_result", "call_id": "c-search", "ok": True},
        {
            "step": 4,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-first",
            "arguments": {
                "path": "math_utils.py",
                "old": "line one\nline two",
                "new": "\nline three",
            },
        },
        {"step": 4, "kind": "tool_result", "call_id": "c-first", "ok": True},
        {
            "step": 4,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-second",
            "arguments": {
                "path": "math_utils.py",
                "old": "keep\n",
                "new": "kept",
                "replace_all": False,
            },
        },
        {"step": 4, "kind": "tool_result", "call_id": "c-second", "ok": True},
        {
            "step": True,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-all",
            "arguments": {
                "path": "math_utils.py",
                "old": "a",
                "new": "b",
                "replace_all": True,
            },
        },
        {"kind": "tool_result", "call_id": "c-all", "ok": True},
        {
            "step": "5",
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-flag",
            "arguments": {
                "path": "other.py",
                "old": "a",
                "new": "b",
                "replace_all": "yes",
            },
        },
        {"kind": "tool_result", "call_id": "c-flag", "ok": True},
        {
            "kind": "tool_call",
            "tool": "write_file",
            "call_id": "c-empty",
            "arguments": {"path": "notes/blank.txt", "content": ""},
        },
        {"kind": "tool_result", "call_id": "c-empty", "ok": True},
        {
            "step": 6,
            "kind": "tool_call",
            "tool": "lint_python",
            "call_id": "c-lint",
            "arguments": {"path": "math_utils.py"},
        },
        {"step": 6, "kind": "tool_result", "call_id": "c-lint", "ok": True},
    ]
    payload = session_changes(events)
    assert [item["call_id"] for item in payload["changes"]] == [
        "c-first",
        "c-second",
        "c-all",
        "c-flag",
        "c-empty",
    ]
    assert [item["path"] for item in payload["changes"]] == [
        "math_utils.py",
        "math_utils.py",
        "math_utils.py",
        "other.py",
        "notes/blank.txt",
    ]
    assert payload["changes"][0]["replace_all"] is False
    assert payload["changes"][1]["replace_all"] is False
    assert payload["changes"][2]["replace_all"] is True
    assert payload["changes"][2]["step"] is None
    assert payload["changes"][3]["replace_all"] is False
    assert payload["changes"][3]["step"] is None
    assert payload["changes"][4] == {
        "tool": "write_file",
        "path": "notes/blank.txt",
        "step": None,
        "call_id": "c-empty",
        "content": "",
    }
    # stats still lists each successful path once. changes keeps every call.
    assert session_stats(events)["files"] == [
        "math_utils.py",
        "notes/blank.txt",
        "notes/out.txt",
        "other.py",
    ]
    text = format_changes(payload)
    assert text.count("replace_all=true") == 1
    assert "replace_all=false" not in text
    assert "c-fail" not in text
    assert "c-unpaired" not in text
    assert "c-missing" not in text
    assert "nope" not in text
    assert "change 1 edit_file path=math_utils.py step=4 call_id=c-first\n" in text
    assert "old:\nline one\nline two\nnew:\n\nline three\n" in text
    assert "old:\nkeep\n\nnew:\nkept\n" in text
    assert "change 3 edit_file path=math_utils.py call_id=c-all replace_all=true\n" in text
    assert "step=True" not in text
    assert text.endswith("content:\n")
    assert not text.endswith("content:\n\n")


def test_session_changes_empty_events() -> None:
    assert session_changes([]) == {"session_id": "", "changes": []}
    assert format_changes(session_changes([])) == "session (unknown)\nchanges 0\n"
    assert format_changes({"session_id": "s", "changes": []}) == "session s\nchanges 0\n"
    fallback = session_changes(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {"session_id": "from-stem", "changes": []}
    assert format_changes(fallback) == "session from-stem\nchanges 0\n"


def _call(step: int, tool: str, call_id: str, arguments: dict) -> dict:
    return {
        "step": step,
        "kind": "tool_call",
        "tool": tool,
        "call_id": call_id,
        "arguments": arguments,
    }


def _ok(step: int, call_id: str, *, ok: bool = True) -> dict:
    return {"step": step, "kind": "tool_result", "call_id": call_id, "ok": ok}


def test_session_patch_edit_file_hunks() -> None:
    events = [
        {"session_id": "s", "step": 0, "kind": "session_start", "task": "edit"},
        _call(
            2,
            "edit_file",
            "c-one",
            {"path": "a.py", "old": "print(1)\n", "new": "print(2)\n"},
        ),
        _ok(2, "c-one"),
        _call(
            3,
            "edit_file",
            "c-multi",
            {
                "path": "a.py",
                "old": "alpha\nbeta\n",
                "new": "alpha\ngamma\n",
            },
        ),
        _ok(3, "c-multi"),
        _call(
            4,
            "edit_file",
            "c-insert",
            {"path": "new.py", "old": "", "new": "added\n"},
        ),
        _ok(4, "c-insert"),
        _call(
            4,
            "edit_file",
            "c-delete",
            {"path": "old.py", "old": "gone\n", "new": ""},
        ),
        _ok(4, "c-delete"),
    ]
    payload = session_patch(events)
    assert list(payload) == ["session_id", "patches"]
    assert [item["call_id"] for item in payload["patches"]] == [
        "c-one",
        "c-multi",
        "c-insert",
        "c-delete",
    ]
    assert list(payload["patches"][0]) == [
        "tool",
        "path",
        "step",
        "call_id",
        "old",
        "new",
        "replace_all",
        "diff",
    ]
    single = (
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-print(1)\n"
        "+print(2)\n"
    )
    multi = (
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-alpha\n"
        "-beta\n"
        "+alpha\n"
        "+gamma\n"
    )
    inserted = (
        "--- a/new.py\n"
        "+++ b/new.py\n"
        "@@ -1,0 +1,1 @@\n"
        "+added\n"
    )
    deleted = (
        "--- a/old.py\n"
        "+++ b/old.py\n"
        "@@ -1,1 +1,0 @@\n"
        "-gone\n"
    )
    assert payload["patches"][0]["diff"] == single
    assert payload["patches"][1]["diff"] == multi
    assert payload["patches"][2]["diff"] == inserted
    assert payload["patches"][3]["diff"] == deleted
    # Same path, two calls: two diffs, not one merged file.
    assert payload["patches"][0]["path"] == payload["patches"][1]["path"] == "a.py"
    assert single.count("--- a/a.py") == 1
    text = format_patch(payload)
    joined = "\n".join(item["diff"] for item in payload["patches"])
    assert text == f"session s\npatches 4\n\n{joined}"
    assert text.count("--- a/a.py\n") == 2


def test_session_patch_write_file_hunks() -> None:
    events = [
        {"session_id": "s", "step": 3, "kind": "user", "content": "write"},
        _call(3, "write_file", "c-write", {"path": "notes/out.txt", "content": "你好"}),
        _ok(3, "c-write"),
        _call(4, "write_file", "c-nl", {"path": "notes/out.txt", "content": "你好\n"}),
        _ok(4, "c-nl"),
        _call(5, "write_file", "c-empty", {"path": "notes/blank.txt", "content": ""}),
        _ok(5, "c-empty"),
    ]
    payload = session_patch(events)
    assert list(payload["patches"][0]) == [
        "tool",
        "path",
        "step",
        "call_id",
        "content",
        "diff",
    ]
    assert "old" not in payload["patches"][0]
    assert "replace_all" not in payload["patches"][0]
    unicode_diff = (
        "--- /dev/null\n"
        "+++ b/notes/out.txt\n"
        "@@ -0,0 +1,1 @@\n"
        "+你好\n"
        "\\ No newline at end of file\n"
    )
    newline_diff = (
        "--- /dev/null\n"
        "+++ b/notes/out.txt\n"
        "@@ -0,0 +1,1 @@\n"
        "+你好\n"
    )
    empty_diff = (
        "--- /dev/null\n"
        "+++ b/notes/blank.txt\n"
        "@@ -0,0 +0,0 @@\n"
    )
    assert payload["patches"][0]["content"] == "你好"
    assert payload["patches"][0]["diff"] == unicode_diff
    assert payload["patches"][1]["diff"] == newline_diff
    assert payload["patches"][2]["diff"] == empty_diff
    assert payload["patches"][2]["content"] == ""
    text = format_patch(payload)
    assert text == (
        "session s\npatches 3\n\n" + "\n".join(item["diff"] for item in payload["patches"])
    )


def test_session_patch_skips_failed_unpaired_and_incomplete_calls(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    events = [
        {"session_id": "s", "step": 1, "kind": "thought", "content": "edit"},
        _call(1, "edit_file", "c-fail", {"path": "math_utils.py", "old": "a", "new": "b"}),
        _ok(1, "c-fail", ok=False),
        _call(1, "write_file", "c-unpaired", {"path": "notes/out.txt", "content": "nope"}),
        _call(2, "edit_file", "c-missing", {"path": "math_utils.py"}),
        _ok(2, "c-missing"),
        _call(2, "write_file", "c-bad-content", {"path": "notes/out.txt", "content": None}),
        _ok(2, "c-bad-content"),
        _call(2, "write_file", "c-empty-path", {"path": "", "content": "x"}),
        _ok(2, "c-empty-path"),
        _call(2, "edit_file", "c-num-ok", {"path": "num.py", "old": "a", "new": "b"}),
        {"step": 2, "kind": "tool_result", "call_id": "c-num-ok", "ok": 1},
        _call(2, "write_file", "c-no-args", {}),
        _ok(2, "c-no-args"),
        _call(3, "search", "c-search", {"path": "math_utils.py"}),
        _ok(3, "c-search"),
        _call(
            4,
            "edit_file",
            "c-first",
            {"path": "math_utils.py", "old": "return a - b\n", "new": "return a + b\n"},
        ),
        _ok(4, "c-first"),
        _call(6, "lint_python", "c-lint", {"path": "math_utils.py"}),
        _ok(6, "c-lint"),
        _call(7, "write_file", "c-later", {"path": "notes/out.txt", "content": "later"}),
    ]
    changes = session_changes(events)
    payload = session_patch(events)
    assert payload["session_id"] == changes["session_id"] == "s"
    assert [item["call_id"] for item in payload["patches"]] == ["c-first"]
    assert [item["call_id"] for item in changes["changes"]] == ["c-first"]
    for key, value in changes["changes"][0].items():
        assert payload["patches"][0][key] == value
    text = format_patch(payload)
    for omitted in ("c-fail", "c-unpaired", "c-missing", "c-later", "nope", "later", "search"):
        assert omitted not in text
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "math_utils.py").exists()
    assert not (tmp_path / "notes").exists()


def test_session_patch_replace_all_is_annotated_once() -> None:
    events = [
        {"session_id": "s"},
        _call(
            2,
            "edit_file",
            "c-one",
            {"path": "a.py", "old": "token\n", "new": "other\n", "replace_all": False},
        ),
        _ok(2, "c-one"),
        _call(
            3,
            "edit_file",
            "c-all",
            {"path": "b.py", "old": "token\n", "new": "other\n", "replace_all": True},
        ),
        _ok(3, "c-all"),
    ]
    payload = session_patch(events)
    assert payload["patches"][0]["replace_all"] is False
    assert payload["patches"][1]["replace_all"] is True
    assert "# replace_all" not in payload["patches"][0]["diff"]
    flagged = payload["patches"][1]["diff"]
    assert flagged.startswith("# replace_all=true\n--- a/b.py\n+++ b/b.py\n")
    assert flagged.splitlines().count("-token") == 1
    assert flagged.splitlines().count("+other") == 1
    text = format_patch(payload)
    assert text.count("# replace_all=true") == 1
    assert "# replace_all=false" not in text
    assert "# replace_all=true\n--- a/b.py\n" in text
    assert text == (
        "session s\npatches 2\n\n" + "\n".join(item["diff"] for item in payload["patches"])
    )


def test_session_patch_marks_missing_newlines() -> None:
    events = [
        {"session_id": "s"},
        _call(1, "edit_file", "c-old", {"path": "old.py", "old": "print(1)", "new": "print(2)\n"}),
        _ok(1, "c-old"),
        _call(2, "edit_file", "c-new", {"path": "new.py", "old": "print(1)\n", "new": "print(2)"}),
        _ok(2, "c-new"),
        _call(3, "edit_file", "c-both", {"path": "a.py", "old": "print(1)", "new": "print(2)"}),
        _ok(3, "c-both"),
        _call(
            4,
            "edit_file",
            "c-multi",
            {"path": "snip.py", "old": "line one\nline two", "new": "\nline three"},
        ),
        _ok(4, "c-multi"),
    ]
    diffs = [item["diff"] for item in session_patch(events)["patches"]]
    assert diffs[0] == (
        "--- a/old.py\n"
        "+++ b/old.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-print(1)\n"
        "\\ No newline at end of file\n"
        "+print(2)\n"
    )
    assert diffs[1] == (
        "--- a/new.py\n"
        "+++ b/new.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-print(1)\n"
        "+print(2)\n"
        "\\ No newline at end of file\n"
    )
    assert diffs[2] == (
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-print(1)\n"
        "\\ No newline at end of file\n"
        "+print(2)\n"
        "\\ No newline at end of file\n"
    )
    assert diffs[3] == (
        "--- a/snip.py\n"
        "+++ b/snip.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-line one\n"
        "-line two\n"
        "\\ No newline at end of file\n"
        "+\n"
        "+line three\n"
        "\\ No newline at end of file\n"
    )


def test_session_patch_empty_events() -> None:
    assert session_patch([]) == {"session_id": "", "patches": []}
    assert format_patch(session_patch([])) == "session (unknown)\npatches 0\n"
    assert format_patch({"session_id": "s", "patches": []}) == "session s\npatches 0\n"
    fallback = session_patch(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {"session_id": "from-stem", "patches": []}
    assert format_patch(fallback) == "session from-stem\npatches 0\n"


def test_session_files_counts_paths_in_log_order(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        _call(1, "read_file", "c-read", {"path": "math_utils.py"}),
        _ok(1, "c-read"),
        _call(2, "edit_file", "c-edit", {"path": "math_utils.py", "old": "a - b", "new": "a + b"}),
        _ok(2, "c-edit"),
        _call(2, "edit_file", "c-fail", {"path": "math_utils.py", "old": "missing", "new": "nope"}),
        _ok(2, "c-fail", ok=False),
        _call(3, "write_file", "c-unpaired", {"path": "./notes/out.txt", "content": "later"}),
        _call(4, "lint_python", "c-lint", {"path": "math_utils.py"}),
        _ok(4, "c-lint"),
        _call(5, "run_shell", "c-shell", {"command": "pytest -q"}),
        _ok(5, "c-shell"),
        _call(6, "search", "c-search", {"path": "./notes/out.txt", "query": "later"}),
        _ok(6, "c-search"),
        _call(7, "read_file", "c-no-path", {"offset": 1}),
        _ok(7, "c-no-path"),
        _call(7, "write_file", "c-empty", {"path": "", "content": "x"}),
        _ok(7, "c-empty"),
        _call(7, "read_file", "c-num", {"path": 3}),
        _ok(7, "c-num"),
        {
            "step": 7,
            "kind": "tool_call",
            "tool": "read_file",
            "call_id": "c-list",
            "arguments": ["math_utils.py"],
        },
        _ok(7, "c-list"),
        {"step": 7, "kind": "tool_call", "tool": "edit_file", "call_id": "c-no-args"},
        _ok(7, "c-no-args"),
        {"step": 7, "kind": "tool_call", "tool": "write_file", "call_id": "c-none", "arguments": None},
        _call(7, "list_dir", "c-none-path", {"path": None}),
        _ok(7, "c-none-path"),
        {
            "step": 8,
            "kind": "tool_result",
            "tool": "read_file",
            "call_id": "c-ghost",
            "ok": True,
            "arguments": {"path": "ghost.py"},
        },
    ]
    payload = session_files(events)
    assert list(payload) == ["session_id", "files"]
    assert payload == {
        "session_id": "sess-1",
        "files": [
            {
                "path": "math_utils.py",
                "tools": [
                    {"tool": "read_file", "ok": 1, "fail": 0},
                    {"tool": "edit_file", "ok": 1, "fail": 1},
                    {"tool": "lint_python", "ok": 1, "fail": 0},
                ],
            },
            {
                "path": "./notes/out.txt",
                "tools": [
                    {"tool": "write_file", "ok": 0, "fail": 1},
                    {"tool": "search", "ok": 1, "fail": 0},
                ],
            },
        ],
    }
    for item in payload["files"]:
        assert list(item) == ["path", "tools"]
        for row in item["tools"]:
            assert list(row) == ["tool", "ok", "fail"]
            assert row["ok"] + row["fail"] > 0
    paths = [item["path"] for item in payload["files"]]
    assert paths == ["math_utils.py", "./notes/out.txt"]
    assert [row["tool"] for row in payload["files"][0]["tools"]] == [
        "read_file",
        "edit_file",
        "lint_python",
    ]
    assert [row["tool"] for row in payload["files"][1]["tools"]] == ["write_file", "search"]
    assert "run_shell" not in [row["tool"] for item in payload["files"] for row in item["tools"]]
    assert "ghost.py" not in paths
    assert "" not in paths
    text = format_files(payload)
    assert text == (
        "session sess-1\n"
        "files 2\n"
        "\n"
        "math_utils.py\n"
        "  read_file ok=1 fail=0\n"
        "  edit_file ok=1 fail=1\n"
        "  lint_python ok=1 fail=0\n"
        "\n"
        "./notes/out.txt\n"
        "  write_file ok=0 fail=1\n"
        "  search ok=1 fail=0\n"
    )
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "math_utils.py").exists()
    assert not (tmp_path / "notes").exists()
    assert not (tmp_path / "ghost.py").exists()


def test_session_files_counts_failures_and_keeps_logged_paths(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    events = [
        _call(1, "read_file", "c-ok", {"path": "a.py"}),
        _ok(1, "c-ok", ok=False),
        _ok(1, "c-ok"),
        _call(1, "edit_file", "c-flip", {"path": "a.py", "old": "a", "new": "b"}),
        _ok(1, "c-flip"),
        _ok(1, "c-flip", ok=False),
        _call(2, "lint_python", "c-num", {"path": "a.py"}),
        {"step": 2, "kind": "tool_result", "call_id": "c-num", "ok": 1},
        {"step": 2, "kind": "tool_call", "tool": "list_dir", "arguments": {"path": "a.py"}},
        _call(3, "run_pytest", "", {"path": "a.py"}),
        {"step": 3, "kind": "tool_result", "call_id": "", "ok": True},
        _call(4, "search", "c-dot", {"path": "./a.py", "query": "a"}),
        _ok(4, "c-dot"),
        _call(4, "read_file", "c-space", {"path": " "}),
        _ok(4, "c-space"),
        _call(4, "read_file", "c-rel", {"path": "a.py/../a.py"}),
        _ok(4, "c-rel"),
        _call(5, "run_shell", "c-sh", {"command": "pwd"}),
        _ok(5, "c-sh"),
        _call(5, "run_shell", "c-sh-path", {"path": "script.sh", "command": "python script.sh"}),
        _ok(5, "c-sh-path"),
        {
            "kind": "tool_result",
            "tool": "write_file",
            "call_id": "c-ghost",
            "ok": True,
            "arguments": {"path": "ghost.py"},
        },
        _call(6, "write_file", "c-open", {"path": "a.py", "content": "x"}),
        _call(6, "read_file", "c-again", {"path": "a.py"}),
        _ok(6, "c-again"),
    ]
    payload = session_files(events, session_id="from-stem")
    assert payload["session_id"] == "from-stem"
    assert payload == {
        "session_id": "from-stem",
        "files": [
            {
                "path": "a.py",
                "tools": [
                    {"tool": "read_file", "ok": 2, "fail": 0},
                    {"tool": "edit_file", "ok": 0, "fail": 1},
                    {"tool": "lint_python", "ok": 0, "fail": 1},
                    {"tool": "list_dir", "ok": 0, "fail": 1},
                    {"tool": "run_pytest", "ok": 0, "fail": 1},
                    {"tool": "write_file", "ok": 0, "fail": 1},
                ],
            },
            {
                "path": "./a.py",
                "tools": [{"tool": "search", "ok": 1, "fail": 0}],
            },
            {
                "path": " ",
                "tools": [{"tool": "read_file", "ok": 1, "fail": 0}],
            },
            {
                "path": "a.py/../a.py",
                "tools": [{"tool": "read_file", "ok": 1, "fail": 0}],
            },
            {
                "path": "script.sh",
                "tools": [{"tool": "run_shell", "ok": 1, "fail": 0}],
            },
        ],
    }
    names = [row["tool"] for item in payload["files"] for row in item["tools"]]
    assert names.count("run_shell") == 1
    assert "ghost.py" not in [item["path"] for item in payload["files"]]
    for item in payload["files"]:
        for row in item["tools"]:
            assert row["ok"] + row["fail"] > 0
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "a.py").exists()
    assert not (tmp_path / "script.sh").exists()


def test_session_files_empty_events_and_format() -> None:
    assert session_files([]) == {"session_id": "", "files": []}
    assert format_files(session_files([])) == "session (unknown)\nfiles 0\n"
    assert format_files({"session_id": "s", "files": []}) == "session s\nfiles 0\n"
    assert format_files({"session_id": "s", "files": None}) == "session s\nfiles 0\n"
    assert format_files({}) == "session (unknown)\nfiles 0\n"
    fallback = session_files(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {"session_id": "from-stem", "files": []}
    assert format_files(fallback) == "session from-stem\nfiles 0\n"
    small = {
        "session_id": "s",
        "files": [
            {
                "path": "math_utils.py",
                "tools": [
                    {"tool": "read_file", "ok": 1, "fail": 0},
                    {"tool": "edit_file", "ok": 1, "fail": 1},
                ],
            },
            {
                "path": "notes/out.txt",
                "tools": [{"tool": "write_file", "ok": 0, "fail": 1}],
            },
        ],
    }
    assert format_files(small) == (
        "session s\n"
        "files 2\n"
        "\n"
        "math_utils.py\n"
        "  read_file ok=1 fail=0\n"
        "  edit_file ok=1 fail=1\n"
        "\n"
        "notes/out.txt\n"
        "  write_file ok=0 fail=1\n"
    )
    skipped = format_files(
        {
            "session_id": "s",
            "files": [
                None,
                "math_utils.py",
                {
                    "path": "math_utils.py",
                    "tools": [None, {"tool": "read_file", "ok": 1, "fail": 0}],
                },
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "files 1\n"
        "\n"
        "math_utils.py\n"
        "  read_file ok=1 fail=0\n"
    )


def test_session_tools_counts_ok_fail_and_paths_in_log_order(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        _call(1, "read_file", "c-read", {"path": "math_utils.py"}),
        _ok(1, "c-read"),
        _call(2, "edit_file", "c-edit", {"path": "math_utils.py", "old": "a - b", "new": "a + b"}),
        _ok(2, "c-edit"),
        _call(2, "edit_file", "c-fail", {"path": "math_utils.py", "old": "missing", "new": "nope"}),
        _ok(2, "c-fail", ok=False),
        _call(3, "run_shell", "c-shell", {"command": "pytest -q"}),
        _ok(3, "c-shell"),
        _call(4, "write_file", "c-unpaired", {"path": "./notes/out.txt", "content": "later"}),
        _call(4, "read_file", "c-again", {"path": "./notes/out.txt"}),
        _ok(4, "c-again"),
        _call(5, "read_file", "c-dup", {"path": "math_utils.py"}),
        _ok(5, "c-dup"),
        _call(5, "search", "c-dot", {"path": "./notes/out.txt", "query": "later", "file": "other.py"}),
        _ok(5, "c-dot"),
        _call(6, "lint_python", "c-num", {"path": "a.py"}),
        {"step": 6, "kind": "tool_result", "call_id": "c-num", "ok": 1},
        _call(6, "run_pytest", "", {"path": "tests"}),
        {"step": 6, "kind": "tool_result", "call_id": "", "ok": True},
        {"step": 6, "kind": "tool_call", "tool": "list_dir", "arguments": {"path": "src"}},
        {
            "step": 6,
            "kind": "tool_call",
            "tool": "search",
            "call_id": 7,
            "arguments": {"path": "g.py", "query": "x"},
        },
        _call(7, "read_file", "c-space", {"path": " "}),
        _ok(7, "c-space"),
        _call(7, "read_file", "c-rel", {"path": "a.py/../a.py"}),
        _ok(7, "c-rel"),
        _call(7, "read_file", "c-empty", {"path": ""}),
        _ok(7, "c-empty"),
        _call(7, "read_file", "c-numpath", {"path": 3}),
        _ok(7, "c-numpath"),
        {
            "step": 7,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "c-list",
            "arguments": ["math_utils.py"],
        },
        _ok(7, "c-list"),
        {"step": 7, "kind": "tool_call", "tool": "write_file", "call_id": "c-no-args"},
        {
            "step": 7,
            "kind": "tool_call",
            "tool": "",
            "call_id": "c-blank",
            "arguments": {"path": "blank.py"},
        },
        {
            "step": 7,
            "kind": "tool_call",
            "tool": 3,
            "call_id": "c-badtool",
            "arguments": {"path": "nope.py"},
        },
        {"step": 7, "kind": "tool_call", "call_id": "c-notool", "arguments": {"path": "missing.py"}},
        _call(8, "run_shell", "c-sh-fail", {"command": "pwd", "cwd": "elsewhere"}),
        _ok(8, "c-sh-fail", ok=False),
        _call(8, "run_shell", "c-sh-path", {"path": "script.sh", "command": "python script.sh"}),
        _ok(8, "c-sh-path"),
        _call(9, "lint_python", "c-flip-ok", {"path": "b.py"}),
        _ok(9, "c-flip-ok", ok=False),
        _ok(9, "c-flip-ok"),
        _call(9, "search", "c-flip-fail", {"path": "b.py", "query": "q"}),
        _ok(9, "c-flip-fail"),
        _ok(9, "c-flip-fail", ok=False),
        {
            "step": 10,
            "kind": "tool_result",
            "tool": "read_file",
            "call_id": "c-ghost",
            "ok": True,
            "arguments": {"path": "ghost.py"},
        },
        {"step": 10, "kind": "error", "content": "boom"},
        {"step": 10, "kind": "final", "content": "done"},
        {"step": 10, "kind": "thought", "content": "nope"},
    ]
    payload = session_tools(events)
    assert list(payload) == ["session_id", "tools"]
    assert payload == {
        "session_id": "sess-1",
        "tools": [
            {
                "tool": "read_file",
                "ok": 7,
                "fail": 0,
                "paths": ["math_utils.py", "./notes/out.txt", " ", "a.py/../a.py"],
            },
            {
                "tool": "edit_file",
                "ok": 2,
                "fail": 1,
                "paths": ["math_utils.py"],
            },
            {
                "tool": "run_shell",
                "ok": 2,
                "fail": 1,
                "paths": ["script.sh"],
            },
            {
                "tool": "write_file",
                "ok": 0,
                "fail": 2,
                "paths": ["./notes/out.txt"],
            },
            {
                "tool": "search",
                "ok": 1,
                "fail": 2,
                "paths": ["./notes/out.txt", "g.py", "b.py"],
            },
            {
                "tool": "lint_python",
                "ok": 1,
                "fail": 1,
                "paths": ["a.py", "b.py"],
            },
            {
                "tool": "run_pytest",
                "ok": 0,
                "fail": 1,
                "paths": ["tests"],
            },
            {
                "tool": "list_dir",
                "ok": 0,
                "fail": 1,
                "paths": ["src"],
            },
        ],
    }
    for row in payload["tools"]:
        assert list(row) == ["tool", "ok", "fail", "paths"]
        assert row["ok"] + row["fail"] > 0
    names = [row["tool"] for row in payload["tools"]]
    assert names == [
        "read_file",
        "edit_file",
        "run_shell",
        "write_file",
        "search",
        "lint_python",
        "run_pytest",
        "list_dir",
    ]
    assert names != sorted(names)
    recorded = [path for row in payload["tools"] for path in row["paths"]]
    assert "blank.py" not in recorded
    assert "nope.py" not in recorded
    assert "missing.py" not in recorded
    assert "ghost.py" not in recorded
    assert "other.py" not in recorded
    assert "elsewhere" not in recorded
    assert "pytest -q" not in recorded
    assert "" not in recorded
    assert recorded.count("math_utils.py") == 2
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "math_utils.py").exists()
    assert not (tmp_path / "notes").exists()
    assert not (tmp_path / "script.sh").exists()
    assert not (tmp_path / "ghost.py").exists()
    text = format_tools(payload)
    assert text == (
        "session sess-1\n"
        "tools 8\n"
        "\n"
        "read_file ok=7 fail=0\n"
        "  math_utils.py\n"
        "  ./notes/out.txt\n"
        "   \n"
        "  a.py/../a.py\n"
        "\n"
        "edit_file ok=2 fail=1\n"
        "  math_utils.py\n"
        "\n"
        "run_shell ok=2 fail=1\n"
        "  script.sh\n"
        "\n"
        "write_file ok=0 fail=2\n"
        "  ./notes/out.txt\n"
        "\n"
        "search ok=1 fail=2\n"
        "  ./notes/out.txt\n"
        "  g.py\n"
        "  b.py\n"
        "\n"
        "lint_python ok=1 fail=1\n"
        "  a.py\n"
        "  b.py\n"
        "\n"
        "run_pytest ok=0 fail=1\n"
        "  tests\n"
        "\n"
        "list_dir ok=0 fail=1\n"
        "  src\n"
    )
    assert not text.endswith("\n\n")


def test_session_tools_empty_events_and_format() -> None:
    assert session_tools([]) == {"session_id": "", "tools": []}
    assert format_tools(session_tools([])) == "session (unknown)\ntools 0\n"
    assert format_tools({"session_id": "s", "tools": []}) == "session s\ntools 0\n"
    assert format_tools({"session_id": "s", "tools": None}) == "session s\ntools 0\n"
    assert format_tools({}) == "session (unknown)\ntools 0\n"
    fallback = session_tools(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {"session_id": "from-stem", "tools": []}
    assert format_tools(fallback) == "session from-stem\ntools 0\n"
    logged = session_tools(
        [
            {"session_id": "", "kind": "tool_call", "tool": "read_file", "call_id": "c", "arguments": {"path": "a.py"}},
            {"session_id": "later", "kind": "final", "step": 2, "content": "done"},
        ],
        session_id="from-stem",
    )
    assert logged == {
        "session_id": "later",
        "tools": [{"tool": "read_file", "ok": 0, "fail": 1, "paths": ["a.py"]}],
    }
    small = {
        "session_id": "s",
        "tools": [
            {"tool": "read_file", "ok": 1, "fail": 0, "paths": ["math_utils.py", "./a.py"]},
            {"tool": "run_shell", "ok": 1, "fail": 1, "paths": []},
        ],
    }
    assert format_tools(small) == (
        "session s\n"
        "tools 2\n"
        "\n"
        "read_file ok=1 fail=0\n"
        "  math_utils.py\n"
        "  ./a.py\n"
        "\n"
        "run_shell ok=1 fail=1\n"
    )
    skipped = format_tools(
        {
            "session_id": "s",
            "tools": [
                None,
                "read_file",
                {"tool": "read_file", "ok": True, "fail": "x", "paths": ["", 3, "a.py"]},
                {"tool": None, "ok": 1, "fail": 0, "paths": None},
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "tools 2\n"
        "\n"
        "read_file ok=0 fail=0\n"
        "  a.py\n"
        "\n"
        " ok=1 fail=0\n"
    )


def test_session_failures_lists_calls_and_errors_in_log_order(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        _call(1, "read_file", "c-ok", {"path": "a.py"}),
        _ok(1, "c-ok"),
        {"step": 1, "kind": "thought", "content": "edit next"},
        _call(2, "edit_file", "c-fail", {"path": "a.py", "old": "missing", "new": "nope"}),
        {
            "step": 2,
            "kind": "tool_result",
            "tool": "edit_file",
            "call_id": "c-fail",
            "ok": False,
            "output": "old string was not found",
        },
        {"step": 2, "kind": "error", "content": "connection reset"},
        _call(3, "write_file", "c-open", {"path": "notes/你好.txt", "content": "你好"}),
        _call(3, "run_shell", "c-shell", {"command": "pytest -q"}),
        {
            "step": 3,
            "kind": "tool_result",
            "call_id": "c-shell",
            "ok": False,
            "output": "exit 1\nfailed",
        },
        _call(4, "edit_file", "c-flip", {"path": "a.py", "old": "a", "new": "b"}),
        _ok(4, "c-flip", ok=False),
        _ok(4, "c-flip"),
        _call(4, "lint_python", "c-late", {"path": "./a.py"}),
        {"step": 4, "kind": "tool_result", "call_id": "c-late", "ok": True, "output": "first"},
        {
            "step": 4,
            "kind": "tool_result",
            "call_id": "c-late",
            "ok": False,
            "output": "second failed",
        },
        _call(5, "run_pytest", "c-num", {"path": "a.py/../a.py"}),
        {"step": 5, "kind": "tool_result", "call_id": "c-num", "ok": 1, "output": "not a bool"},
        _call(5, "search", "c-out", {"path": " "}),
        {"step": 5, "kind": "tool_result", "call_id": "c-out", "ok": False, "output": ["nope"]},
        {"step": 6, "kind": "tool_call", "tool": "list_dir", "arguments": {"path": "notes"}},
        _call(6, "read_file", "", {"path": "e.py"}),
        {"step": 6, "kind": "tool_result", "call_id": "", "ok": True, "output": "ignored"},
        {
            "step": 6,
            "kind": "tool_call",
            "tool": "search",
            "call_id": 7,
            "arguments": {"path": "g.py"},
        },
        {
            "step": 7,
            "kind": "tool_call",
            "tool": "read_file",
            "call_id": "c-list",
            "arguments": ["math_utils.py"],
        },
        {"step": 7, "kind": "tool_call", "tool": "edit_file", "call_id": "c-no-args"},
        {
            "step": 7,
            "kind": "tool_call",
            "tool": 3,
            "call_id": "c-badtool",
            "arguments": {"path": "nope.py"},
        },
        {
            "step": True,
            "kind": "tool_call",
            "tool": "read_file",
            "call_id": "c-bool",
            "arguments": {"path": "f.py"},
        },
        _call(8, "write_file", "c-empty", {"path": "", "content": "x"}),
        _call(8, "read_file", "c-numpath", {"path": 3}),
        _call(8, "run_shell", "c-sh-ok", {"command": "pwd"}),
        _ok(8, "c-sh-ok"),
        _call(8, "run_shell", "c-sh-path", {"path": "script.sh", "command": "python script.sh"}),
        _ok(8, "c-sh-path", ok=False),
        _call(9, "edit_file", "c-between", {"path": "between.py", "old": "a", "new": "b"}),
        {"step": 9, "kind": "error", "content": "between"},
        {
            "step": 9,
            "kind": "tool_result",
            "call_id": "c-between",
            "ok": False,
            "output": "later output",
        },
        {"kind": "error", "step": False, "content": None},
        {"kind": "error", "step": 0, "content": "zero"},
        {"kind": "final", "step": 10, "content": "done"},
        {"kind": "max_steps", "step": 11, "content": "stopped"},
        {
            "kind": "tool_result",
            "tool": "write_file",
            "call_id": "c-ghost",
            "ok": False,
            "output": "ghost",
            "arguments": {"path": "ghost.py"},
        },
        {"kind": "error", "content": "after"},
    ]
    payload = session_failures(events)
    assert list(payload) == ["session_id", "failures"]
    assert payload == {
        "session_id": "sess-1",
        "failures": [
            {
                "kind": "tool",
                "tool": "edit_file",
                "step": 2,
                "call_id": "c-fail",
                "path": "a.py",
                "status": "failed",
                "output": "old string was not found",
            },
            {"kind": "error", "step": 2, "content": "connection reset"},
            {
                "kind": "tool",
                "tool": "write_file",
                "step": 3,
                "call_id": "c-open",
                "path": "notes/你好.txt",
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "run_shell",
                "step": 3,
                "call_id": "c-shell",
                "path": None,
                "status": "failed",
                "output": "exit 1\nfailed",
            },
            {
                "kind": "tool",
                "tool": "lint_python",
                "step": 4,
                "call_id": "c-late",
                "path": "./a.py",
                "status": "failed",
                "output": "second failed",
            },
            {
                "kind": "tool",
                "tool": "run_pytest",
                "step": 5,
                "call_id": "c-num",
                "path": "a.py/../a.py",
                "status": "failed",
                "output": "not a bool",
            },
            {
                "kind": "tool",
                "tool": "search",
                "step": 5,
                "call_id": "c-out",
                "path": " ",
                "status": "failed",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "list_dir",
                "step": 6,
                "call_id": "",
                "path": "notes",
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "read_file",
                "step": 6,
                "call_id": "",
                "path": "e.py",
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "search",
                "step": 6,
                "call_id": "",
                "path": "g.py",
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "read_file",
                "step": 7,
                "call_id": "c-list",
                "path": None,
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "edit_file",
                "step": 7,
                "call_id": "c-no-args",
                "path": None,
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "read_file",
                "step": None,
                "call_id": "c-bool",
                "path": "f.py",
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "write_file",
                "step": 8,
                "call_id": "c-empty",
                "path": None,
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "read_file",
                "step": 8,
                "call_id": "c-numpath",
                "path": None,
                "status": "unpaired",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "run_shell",
                "step": 8,
                "call_id": "c-sh-path",
                "path": "script.sh",
                "status": "failed",
                "output": "",
            },
            {
                "kind": "tool",
                "tool": "edit_file",
                "step": 9,
                "call_id": "c-between",
                "path": "between.py",
                "status": "failed",
                "output": "later output",
            },
            {"kind": "error", "step": 9, "content": "between"},
            {"kind": "error", "step": None, "content": ""},
            {"kind": "error", "step": 0, "content": "zero"},
            {"kind": "error", "step": None, "content": "after"},
        ],
    }
    for item in payload["failures"]:
        if item["kind"] == "tool":
            assert list(item) == ["kind", "tool", "step", "call_id", "path", "status", "output"]
        else:
            assert list(item) == ["kind", "step", "content"]
    call_ids = [item["call_id"] for item in payload["failures"] if item["kind"] == "tool"]
    assert "c-ok" not in call_ids
    assert "c-flip" not in call_ids
    assert "c-sh-ok" not in call_ids
    assert "c-ghost" not in call_ids
    assert "c-badtool" not in call_ids
    assert [item["tool"] for item in payload["failures"] if item["kind"] == "tool"].count(
        "run_shell"
    ) == 2
    assert "ghost.py" not in [item.get("path") for item in payload["failures"]]
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "a.py").exists()
    assert not (tmp_path / "notes").exists()
    assert not (tmp_path / "ghost.py").exists()
    assert not (tmp_path / "script.sh").exists()
    assert not (tmp_path / "between.py").exists()


def test_session_failures_empty_events_and_format() -> None:
    assert session_failures([]) == {"session_id": "", "failures": []}
    assert format_failures(session_failures([])) == "session (unknown)\nfailures 0\n"
    assert format_failures({"session_id": "s", "failures": []}) == "session s\nfailures 0\n"
    assert format_failures({"session_id": "s", "failures": None}) == "session s\nfailures 0\n"
    assert format_failures({}) == "session (unknown)\nfailures 0\n"
    fallback = session_failures(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {"session_id": "from-stem", "failures": []}
    assert format_failures(fallback) == "session from-stem\nfailures 0\n"
    logged = session_failures(
        [
            {"session_id": "", "kind": "error", "step": 1, "content": "x"},
            {"session_id": "later", "kind": "final", "step": 2, "content": "done"},
        ],
        session_id="from-stem",
    )
    assert logged == {
        "session_id": "later",
        "failures": [{"kind": "error", "step": 1, "content": "x"}],
    }
    example = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start"},
        _call(1, "read_file", "c-ok", {"path": "a.py"}),
        _ok(1, "c-ok"),
        _call(2, "edit_file", "c-fail", {"path": "a.py", "old": "x", "new": "y"}),
        {
            "step": 2,
            "kind": "tool_result",
            "call_id": "c-fail",
            "ok": False,
            "output": "old string was not found",
        },
        _call(3, "write_file", "c-open", {"path": "notes/你好.txt", "content": "x"}),
        {"step": 4, "kind": "error", "content": "connection reset"},
        {"step": 5, "kind": "max_steps", "content": "stopped"},
        {"step": 5, "kind": "thought", "content": "nope"},
        {"step": 5, "kind": "final", "content": "done"},
    ]
    payload = session_failures(example)
    assert list(payload) == ["session_id", "failures"]
    assert payload == {
        "session_id": "sess-1",
        "failures": [
            {
                "kind": "tool",
                "tool": "edit_file",
                "step": 2,
                "call_id": "c-fail",
                "path": "a.py",
                "status": "failed",
                "output": "old string was not found",
            },
            {
                "kind": "tool",
                "tool": "write_file",
                "step": 3,
                "call_id": "c-open",
                "path": "notes/你好.txt",
                "status": "unpaired",
                "output": "",
            },
            {"kind": "error", "step": 4, "content": "connection reset"},
        ],
    }
    assert format_failures(payload) == (
        "session sess-1\n"
        "failures 3\n"
        "\n"
        "tool edit_file step=2 call_id=c-fail status=failed path=a.py\n"
        "  old string was not found\n"
        "\n"
        "tool write_file step=3 call_id=c-open status=unpaired path=notes/你好.txt\n"
        "\n"
        "error step=4\n"
        "  connection reset\n"
    )
    multiline = format_failures(
        {
            "session_id": "s",
            "failures": [
                {
                    "kind": "tool",
                    "tool": "run_shell",
                    "step": 1,
                    "call_id": "c",
                    "path": None,
                    "status": "failed",
                    "output": "line one\n\nline two\n",
                },
                {"kind": "error", "step": None, "content": "next\n"},
            ],
        }
    )
    assert multiline == (
        "session s\n"
        "failures 2\n"
        "\n"
        "tool run_shell step=1 call_id=c status=failed\n"
        "  line one\n"
        "  \n"
        "  line two\n"
        "\n"
        "error step=?\n"
        "  next\n"
    )
    assert "line two\n\n\nerror" not in multiline
    skipped = format_failures(
        {
            "session_id": "s",
            "failures": [
                None,
                "edit_file",
                {
                    "kind": "tool",
                    "tool": "edit_file",
                    "step": None,
                    "call_id": "c",
                    "path": None,
                    "status": "unpaired",
                    "output": "",
                },
                {"kind": "error", "step": 2, "content": ""},
                {
                    "kind": "tool",
                    "tool": None,
                    "step": True,
                    "call_id": 4,
                    "path": "",
                    "status": None,
                    "output": "kept",
                },
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "failures 3\n"
        "\n"
        "tool edit_file step=? call_id=c status=unpaired\n"
        "\n"
        "error step=2\n"
        "\n"
        "tool  step=? call_id= status=\n"
        "  kept\n"
    )


def test_html_escapes_markup(tmp_path: Path) -> None:
    log = SessionLog.create(tmp_path)
    log.append(kind="user", step=0, content="<script>alert(1)</script>")
    document = render_html(load_events(log.path))
    assert "<script>" not in document
    assert "&lt;script&gt;" in document
    assert "Tools were not re-run" in document


def test_session_prefix_and_ambiguous_id(tmp_path: Path) -> None:
    first = tmp_path / "20260101T000000Z-aaa111.jsonl"
    second = tmp_path / "20260101T000000Z-aaa222.jsonl"
    payload = {
        "ts": "2026-01-01T00:00:00.000Z",
        "seq": 1,
        "step": 0,
        "kind": "session_start",
        "task": "one",
    }
    first.write_text(json.dumps({**payload, "session_id": first.stem}) + "\n", encoding="utf-8")
    second.write_text(json.dumps({**payload, "session_id": second.stem, "task": "two"}) + "\n", encoding="utf-8")
    assert resolve_session_file(tmp_path, "20260101T000000Z-aaa111") == first
    from dm_agent.errors import AgentError
    import pytest

    with pytest.raises(AgentError, match="ambiguous"):
        resolve_session_file(tmp_path, "20260101T000000Z-aaa")
    with pytest.raises(AgentError, match="not found"):
        resolve_session_file(tmp_path, "missing")


def _baseline_events() -> list[dict]:
    return [
        {"session_id": "sess-a", "step": 0, "kind": "session_start", "task": "fix"},
        {"step": 1, "kind": "thought", "content": "read first"},
        _call(1, "read_file", "a-read", {"path": "math_utils.py"}),
        _ok(1, "a-read"),
        _call(2, "edit_file", "a-edit", {"path": "math_utils.py", "old": "a - b", "new": "a + b"}),
        _ok(2, "a-edit"),
        _call(2, "edit_file", "a-old", {"path": "./old.py", "old": "x", "new": "y"}),
        _ok(2, "a-old"),
        _call(3, "lint_python", "a-lint", {"path": "math_utils.py"}),
        _ok(3, "a-lint"),
        _call(3, "run_shell", "a-shell", {"command": "pytest -q"}),
        _ok(3, "a-shell"),
        {"step": 4, "kind": "final", "content": "done"},
    ]


def _candidate_events() -> list[dict]:
    return [
        {"session_id": "sess-b", "step": 0, "kind": "session_start", "task": "fix"},
        _call(1, "read_file", "b-read", {"path": "math_utils.py"}),
        _ok(1, "b-read"),
        _call(2, "edit_file", "b-edit", {"path": "math_utils.py", "old": "a - b", "new": "a + b"}),
        _ok(2, "b-edit"),
        _call(3, "edit_file", "b-new", {"path": "new.py", "old": "x", "new": "y"}),
        _ok(3, "b-new"),
        _call(4, "lint_python", "b-lint", {"path": "math_utils.py"}),
        _ok(4, "b-lint"),
        _call(4, "edit_file", "b-fail", {"path": "missing.py", "old": "x", "new": "y"}),
        {
            "step": 4,
            "kind": "tool_result",
            "call_id": "b-fail",
            "ok": False,
            "output": "not found",
        },
        _call(4, "search", "b-search", {"path": "notes/find.py", "query": "x"}),
        _ok(4, "b-search"),
        {"step": 5, "kind": "final", "content": "done"},
    ]


def test_session_compare_deltas_tools_files_and_failures() -> None:
    baseline = _baseline_events()
    candidate = _candidate_events()
    payload = session_compare(baseline, candidate)
    assert list(payload) == [
        "session_a",
        "session_b",
        "turns",
        "failures",
        "ended_cleanly",
        "tools",
        "files",
    ]
    assert list(payload["session_a"]) == [
        "session_id",
        "status",
        "turns",
        "ended_cleanly",
        "failures",
    ]
    assert payload == {
        "session_a": {
            "session_id": "sess-a",
            "status": "final",
            "turns": 4,
            "ended_cleanly": True,
            "failures": 0,
        },
        "session_b": {
            "session_id": "sess-b",
            "status": "final",
            "turns": 5,
            "ended_cleanly": True,
            "failures": 1,
        },
        "turns": {"a": 4, "b": 5, "delta": 1},
        "failures": {"a": 0, "b": 1, "delta": 1},
        "ended_cleanly": {"a": True, "b": True},
        "tools": [
            {"tool": "edit_file", "a": 2, "b": 3, "delta": 1},
            {"tool": "lint_python", "a": 1, "b": 1, "delta": 0},
            {"tool": "read_file", "a": 1, "b": 1, "delta": 0},
            {"tool": "run_shell", "a": 1, "b": 0, "delta": -1},
            {"tool": "search", "a": 0, "b": 1, "delta": 1},
        ],
        "files": {
            "only_a": ["./old.py"],
            "only_b": ["new.py"],
            "both": ["math_utils.py"],
        },
    }
    stats_a = session_stats(baseline)
    stats_b = session_stats(candidate)
    assert payload["turns"]["a"] == stats_a["turns"]
    assert payload["turns"]["b"] == stats_b["turns"]
    assert payload["session_a"]["ended_cleanly"] is stats_a["ended_cleanly"]
    assert payload["failures"]["a"] == len(session_failures(baseline)["failures"])
    assert payload["failures"]["b"] == len(session_failures(candidate)["failures"])
    assert [row["tool"] for row in payload["tools"]] == sorted(
        set(stats_a["tools"]) | set(stats_b["tools"])
    )
    listed = payload["files"]["only_a"] + payload["files"]["only_b"] + payload["files"]["both"]
    assert "missing.py" not in listed
    assert "notes/find.py" not in listed
    assert "old.py" not in listed
    assert "./old.py" in payload["files"]["only_a"]
    for row in payload["tools"]:
        assert list(row) == ["tool", "a", "b", "delta"]
    text = format_compare(payload)
    assert text == (
        "compare        sess-a -> sess-b\n"
        "status         final -> final\n"
        "turns          4 -> 5  (+1)\n"
        "ended_cleanly  yes -> yes\n"
        "failures       0 -> 1  (+1)\n"
        "\n"
        "tools\n"
        "  edit_file    2 -> 3  (+1)\n"
        "  lint_python  1 -> 1\n"
        "  read_file    1 -> 1\n"
        "  run_shell    1 -> 0  (-1)\n"
        "  search       0 -> 1  (+1)\n"
        "\n"
        "files\n"
        "  only_a\n"
        "    ./old.py\n"
        "  only_b\n"
        "    new.py\n"
        "  both\n"
        "    math_utils.py\n"
    )
    assert "(0)" not in text
    assert text.endswith("\n")
    assert not text.endswith("\n\n")


def test_session_compare_identical_logs_have_zero_deltas() -> None:
    baseline = _baseline_events()
    payload = session_compare(baseline, baseline)
    assert payload["session_a"] == payload["session_b"]
    assert payload["turns"] == {"a": 4, "b": 4, "delta": 0}
    assert payload["failures"] == {"a": 0, "b": 0, "delta": 0}
    assert payload["ended_cleanly"] == {"a": True, "b": True}
    assert payload["files"] == {
        "only_a": [],
        "only_b": [],
        "both": ["./old.py", "math_utils.py"],
    }
    assert [row["delta"] for row in payload["tools"]] == [0, 0, 0, 0]
    assert [row["a"] for row in payload["tools"]] == [row["b"] for row in payload["tools"]]
    text = format_compare(payload)
    assert text == (
        "compare        sess-a -> sess-a\n"
        "status         final -> final\n"
        "turns          4 -> 4\n"
        "ended_cleanly  yes -> yes\n"
        "failures       0 -> 0\n"
        "\n"
        "tools\n"
        "  edit_file    2 -> 2\n"
        "  lint_python  1 -> 1\n"
        "  read_file    1 -> 1\n"
        "  run_shell    1 -> 1\n"
        "\n"
        "files\n"
        "  only_a\n"
        "    (none)\n"
        "  only_b\n"
        "    (none)\n"
        "  both\n"
        "    ./old.py\n"
        "    math_utils.py\n"
    )
    assert "(0)" not in text


def test_session_compare_status_and_clean_ending(tmp_path: Path) -> None:
    clean = [{"session_id": "ok", "step": 1, "kind": "final", "content": "done"}]
    stopped = [{"session_id": "stop", "step": 3, "kind": "max_steps", "content": "stopped"}]
    payload = session_compare(clean, stopped)
    assert payload["session_a"]["status"] == "final"
    assert payload["session_a"]["ended_cleanly"] is True
    assert payload["session_b"]["status"] == "max_steps"
    assert payload["session_b"]["ended_cleanly"] is False
    assert payload["session_b"]["failures"] == 0
    assert payload["turns"] == {"a": 1, "b": 1, "delta": 0}
    assert format_compare(payload) == (
        "compare        ok -> stop\n"
        "status         final -> max_steps\n"
        "turns          1 -> 1\n"
        "ended_cleanly  yes -> no\n"
        "failures       0 -> 0\n"
        "\n"
        "tools (none)\n"
        "\n"
        "files (none)\n"
    )

    failed = [{"session_id": "err", "step": 1, "kind": "error", "content": "boom"}]
    broken = session_compare(clean, failed)
    assert broken["session_b"]["status"] == "error"
    assert broken["session_b"]["ended_cleanly"] is False
    assert broken["failures"] == {"a": 0, "b": 1, "delta": 1}
    assert "status         final -> error\n" in format_compare(broken)
    assert "ended_cleanly  yes -> no\n" in format_compare(broken)

    late = [
        {"session_id": "late", "step": 1, "kind": "final", "content": "done"},
        {"step": 2, "kind": "error", "content": "after"},
    ]
    late_payload = session_compare(late, [])
    assert late_payload["session_a"]["status"] == "final"
    assert late_payload["session_a"]["ended_cleanly"] is False
    assert late_payload["failures"]["a"] == len(session_failures(late)["failures"]) == 1
    assert late_payload["turns"]["a"] == 2

    recovered = [
        {"session_id": "re", "step": 1, "kind": "error", "content": "boom"},
        {"step": 2, "kind": "final", "content": "done"},
    ]
    recovered_payload = session_compare(recovered, recovered)
    assert recovered_payload["session_a"]["status"] == "final"
    assert recovered_payload["session_a"]["ended_cleanly"] is True
    assert recovered_payload["failures"]["delta"] == 0
    assert recovered_payload["failures"]["a"] == 1

    forced = session_compare(clean, failed, status_a="max_steps", status_b="open")
    assert forced["session_a"]["status"] == "max_steps"
    assert forced["session_b"]["status"] == "open"
    assert session_compare(clean, failed)["session_a"]["status"] == "final"

    blank = [
        {"session_id": "", "step": 0, "kind": "session_start"},
        {"session_id": "later", "step": 1, "kind": "final", "content": "done"},
    ]
    blank_payload = session_compare(blank, [], session_id_a="from-stem")
    assert blank_payload["session_a"]["session_id"] == "from-stem"
    assert session_stats(blank, session_id="from-stem")["session_id"] == "later"

    path = tmp_path / "20260101T000000Z-abc111.jsonl"
    recorded = [
        {"session_id": path.stem, "step": 1, "kind": "error", "content": "boom"},
        {"step": 2, "kind": "max_steps", "content": "stopped"},
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in recorded), encoding="utf-8")
    events = load_events(path)
    summary = summarize_session(path)
    from_file = session_compare(events, [], session_id_a=path.stem)
    assert summary["status"] == "max_steps"
    assert from_file["session_a"]["status"] == summary["status"]
    assert from_file["session_a"]["session_id"] == summary["session_id"]
    assert from_file["session_a"]["ended_cleanly"] is False
    assert from_file["session_a"]["failures"] == len(session_failures(events)["failures"]) == 1
    passed = session_compare(
        events,
        [],
        session_id_a=path.stem,
        status_a=summary["status"],
    )
    assert passed["session_a"]["status"] == summary["status"]


def test_session_compare_empty_events() -> None:
    payload = session_compare([], [])
    assert payload == {
        "session_a": {
            "session_id": "",
            "status": "open",
            "turns": 0,
            "ended_cleanly": False,
            "failures": 0,
        },
        "session_b": {
            "session_id": "",
            "status": "open",
            "turns": 0,
            "ended_cleanly": False,
            "failures": 0,
        },
        "turns": {"a": 0, "b": 0, "delta": 0},
        "failures": {"a": 0, "b": 0, "delta": 0},
        "ended_cleanly": {"a": False, "b": False},
        "tools": [],
        "files": {"only_a": [], "only_b": [], "both": []},
    }
    named = session_compare([], [], session_id_a="stem-a", session_id_b="stem-b")
    assert named["session_a"]["session_id"] == "stem-a"
    assert named["session_b"]["session_id"] == "stem-b"
    text = format_compare(payload)
    assert text == (
        "compare        (unknown) -> (unknown)\n"
        "status         open -> open\n"
        "turns          0 -> 0\n"
        "ended_cleanly  no -> no\n"
        "failures       0 -> 0\n"
        "\n"
        "tools (none)\n"
        "\n"
        "files (none)\n"
    )
    assert format_compare({}) == text
    assert "(0)" not in text


def test_session_timing_realistic_log_and_format() -> None:
    session_id = "20261108T100749Z-3c6c4a"
    events = [
        {
            "ts": "2026-11-08T10:07:49.000Z",
            "session_id": session_id,
            "seq": 1,
            "step": 0,
            "kind": "session_start",
            "task": "Fix add()",
        },
        {
            "ts": "2026-11-08T10:07:49.010Z",
            "session_id": session_id,
            "seq": 2,
            "step": 0,
            "kind": "user",
            "content": "Fix add() in math_utils.py",
        },
        {
            "ts": "2026-11-08T10:07:49.100Z",
            "seq": 3,
            "step": 1,
            "kind": "thought",
            "content": "I will read math_utils.py",
        },
        {
            "ts": "2026-11-08T10:07:49.150Z",
            "seq": 4,
            "step": 1,
            "kind": "tool_call",
            "tool": "read_file",
            "call_id": "call_1",
            "arguments": {"path": "math_utils.py"},
        },
        {
            "ts": "2026-11-08T10:07:49.400Z",
            "seq": 5,
            "step": 1,
            "kind": "tool_result",
            "tool": "read_file",
            "call_id": "call_1",
            "ok": True,
            "output": "return a - b",
        },
        {
            "ts": "2026-11-08T10:07:49.500Z",
            "seq": 6,
            "step": 2,
            "kind": "thought",
            "content": "The body subtracts.",
        },
        {
            "ts": "2026-11-08T10:07:49.600Z",
            "seq": 7,
            "step": 2,
            "kind": "tool_call",
            "tool": "edit_file",
            "call_id": "call_2",
            "arguments": {"path": "math_utils.py", "old": "return a - b", "new": "return a + b"},
        },
        {
            "ts": "2026-11-08T10:07:49.900Z",
            "seq": 8,
            "step": 2,
            "kind": "tool_result",
            "tool": "edit_file",
            "call_id": "call_2",
            "ok": True,
            "output": "Updated math_utils.py",
        },
        {
            "ts": "2026-11-08T10:07:49.910Z",
            "seq": 9,
            "step": 2,
            "kind": "tool_call",
            "tool": "run_shell",
            "call_id": "call_3",
            "arguments": {"command": "python -m pytest -q"},
        },
        {
            "ts": "2026-11-08T10:07:49.960Z",
            "seq": 10,
            "step": 2,
            "kind": "tool_result",
            "tool": "run_shell",
            "call_id": "call_3",
            "ok": True,
            "output": "passed",
        },
        {
            "ts": "2026-11-08T10:07:50.000Z",
            "seq": 11,
            "step": 3,
            "kind": "final",
            "content": "add() now returns the sum.",
        },
    ]
    payload = session_timing(events)
    assert list(payload) == [
        "session_id",
        "started",
        "ended",
        "duration_ms",
        "unparsed_ts",
        "steps",
        "calls",
    ]
    assert payload == {
        "session_id": session_id,
        "started": "2026-11-08T10:07:49.000Z",
        "ended": "2026-11-08T10:07:50.000Z",
        "duration_ms": 1000,
        "unparsed_ts": 0,
        "steps": [
            {
                "step": 1,
                "started": "2026-11-08T10:07:49.100Z",
                "ended": "2026-11-08T10:07:49.400Z",
                "duration_ms": 300,
            },
            {
                "step": 2,
                "started": "2026-11-08T10:07:49.500Z",
                "ended": "2026-11-08T10:07:49.960Z",
                "duration_ms": 460,
            },
            {
                "step": 3,
                "started": "2026-11-08T10:07:50.000Z",
                "ended": "2026-11-08T10:07:50.000Z",
                "duration_ms": 0,
            },
        ],
        "calls": [
            {
                "step": 1,
                "tool": "read_file",
                "call_id": "call_1",
                "started": "2026-11-08T10:07:49.150Z",
                "ended": "2026-11-08T10:07:49.400Z",
                "duration_ms": 250,
            },
            {
                "step": 2,
                "tool": "edit_file",
                "call_id": "call_2",
                "started": "2026-11-08T10:07:49.600Z",
                "ended": "2026-11-08T10:07:49.900Z",
                "duration_ms": 300,
            },
            {
                "step": 2,
                "tool": "run_shell",
                "call_id": "call_3",
                "started": "2026-11-08T10:07:49.910Z",
                "ended": "2026-11-08T10:07:49.960Z",
                "duration_ms": 50,
            },
        ],
    }
    for row in payload["steps"]:
        assert list(row) == ["step", "started", "ended", "duration_ms"]
    for row in payload["calls"]:
        assert list(row) == ["step", "tool", "call_id", "started", "ended", "duration_ms"]
    assert [row["step"] for row in payload["steps"]] == [1, 2, 3]
    text = format_timing(payload)
    assert text == format_timing(payload)
    assert text == (
        "session 20261108T100749Z-3c6c4a\n"
        "started 2026-11-08T10:07:49.000Z\n"
        "ended 2026-11-08T10:07:50.000Z\n"
        "duration_ms 1000\n"
        "unparsed_ts 0\n"
        "steps\n"
        "  1  2026-11-08T10:07:49.100Z  2026-11-08T10:07:49.400Z  300ms\n"
        "  2  2026-11-08T10:07:49.500Z  2026-11-08T10:07:49.960Z  460ms\n"
        "  3  2026-11-08T10:07:50.000Z  2026-11-08T10:07:50.000Z  0ms\n"
        "calls\n"
        "  1  read_file  call_1  250ms\n"
        "  2  edit_file  call_2  300ms\n"
        "  2  run_shell  call_3  50ms\n"
    )


def test_session_timing_unparsed_timestamps_do_not_move_the_ends() -> None:
    events = [
        {"ts": None, "kind": "session_start", "step": 0, "session_id": "s"},
        {"kind": "user", "step": 0, "content": "no ts"},
        {"ts": "", "kind": "thought", "step": 1},
        {"ts": 123, "kind": "tool_call", "step": 1, "tool": "read_file", "call_id": "c1"},
        {"ts": "not-a-time", "kind": "tool_result", "step": 1, "call_id": "c1", "ok": True},
        {"ts": "2026-11-08T10:07:49.100Z", "kind": "thought", "step": 2},
        {"ts": "   ", "kind": "final", "step": 2},
        {"ts": ["2026-11-08T10:07:49.100Z"], "kind": "error", "step": 3},
        {"ts": "2026-11-08T10:07:49.400Z", "kind": "max_steps", "step": 4},
    ]
    payload = session_timing(events, session_id="ignored")
    assert payload["session_id"] == "s"
    assert payload["started"] == "2026-11-08T10:07:49.100Z"
    assert payload["ended"] == "2026-11-08T10:07:49.400Z"
    assert payload["duration_ms"] == 300
    assert payload["unparsed_ts"] == 7
    assert payload["steps"] == [
        {"step": 1, "started": "", "ended": "", "duration_ms": 0},
        {
            "step": 2,
            "started": "2026-11-08T10:07:49.100Z",
            "ended": "2026-11-08T10:07:49.100Z",
            "duration_ms": 0,
        },
        {"step": 3, "started": "", "ended": "", "duration_ms": 0},
        {
            "step": 4,
            "started": "2026-11-08T10:07:49.400Z",
            "ended": "2026-11-08T10:07:49.400Z",
            "duration_ms": 0,
        },
    ]
    assert payload["calls"] == [
        {
            "step": 1,
            "tool": "read_file",
            "call_id": "c1",
            "started": "",
            "ended": "",
            "duration_ms": None,
        }
    ]
    text = format_timing(payload)
    assert "unparsed_ts 7\n" in text
    assert "  1  (none)  (none)  0ms\n" in text
    assert "  1  read_file  c1  unknown\n" in text


def test_session_timing_inverted_spans_are_zero() -> None:
    events = [
        {"ts": "2026-11-08T10:07:49.500Z", "session_id": "s", "kind": "thought", "step": 2},
        {
            "ts": "2026-11-08T10:07:49.100Z",
            "kind": "tool_call",
            "step": 2,
            "tool": "read_file",
            "call_id": "c",
        },
        {
            "ts": "2026-11-08T10:07:49.050Z",
            "kind": "tool_result",
            "step": 2,
            "call_id": "c",
            "ok": True,
        },
        {"ts": "2026-11-08T10:07:49.400Z", "kind": "thought", "step": 1},
    ]
    payload = session_timing(events)
    assert payload["started"] == "2026-11-08T10:07:49.500Z"
    assert payload["ended"] == "2026-11-08T10:07:49.400Z"
    assert payload["duration_ms"] == 0
    assert payload["unparsed_ts"] == 0
    assert [row["step"] for row in payload["steps"]] == [2, 1]
    assert payload["steps"][0]["duration_ms"] == 0
    assert payload["steps"][0]["started"] == "2026-11-08T10:07:49.500Z"
    assert payload["steps"][0]["ended"] == "2026-11-08T10:07:49.050Z"
    assert payload["steps"][1]["duration_ms"] == 0
    assert payload["calls"] == [
        {
            "step": 2,
            "tool": "read_file",
            "call_id": "c",
            "started": "2026-11-08T10:07:49.100Z",
            "ended": "2026-11-08T10:07:49.050Z",
            "duration_ms": 0,
        }
    ]
    assert "  2  read_file  c  0ms\n" in format_timing(payload)
    assert "unknown" not in format_timing(payload)


def test_session_timing_pairs_calls_and_skips_non_steps() -> None:
    events = [
        {
            "ts": "2026-11-08T10:00:00.000Z",
            "session_id": "s",
            "kind": "session_start",
            "step": 0,
        },
        {"ts": "2026-11-08T10:00:00.010Z", "kind": "user", "step": 0, "content": "hi"},
        {
            "ts": "2026-11-08T10:00:00.020Z",
            "kind": "tool_call",
            "step": 0,
            "tool": "read_file",
            "call_id": "c-zero",
            "arguments": {"path": "a.py"},
        },
        {
            "ts": "2026-11-08T10:00:00.040Z",
            "kind": "tool_result",
            "step": 0,
            "call_id": "c-zero",
            "ok": True,
            "output": "ok",
        },
        {
            "ts": "2026-11-08T10:00:00.100Z",
            "kind": "tool_call",
            "step": 4,
            "tool": "edit_file",
            "call_id": "c-open",
            "arguments": {"path": "a.py", "old": "a", "new": "b"},
        },
        {
            "ts": "2026-11-08T10:00:00.110Z",
            "kind": "tool_call",
            "step": 4,
            "tool": "write_file",
            "arguments": {"path": "b.py", "content": "x"},
        },
        {
            "ts": "2026-11-08T10:00:00.120Z",
            "kind": "tool_call",
            "step": 1,
            "tool": "run_shell",
            "call_id": "",
            "arguments": {"command": "pwd"},
        },
        {
            "ts": "2026-11-08T10:00:00.130Z",
            "kind": "tool_result",
            "step": 1,
            "call_id": "",
            "ok": True,
            "output": "nope",
        },
        {
            "ts": "2026-11-08T10:00:00.140Z",
            "kind": "tool_call",
            "step": 1,
            "tool": "search",
            "call_id": 7,
            "arguments": {"query": "x"},
        },
        {"ts": "2026-11-08T10:00:00.150Z", "kind": "tool_result", "step": 1, "call_id": 7, "ok": True},
        {
            "ts": "2026-11-08T10:00:00.200Z",
            "kind": "tool_call",
            "step": 2,
            "tool": "lint_python",
            "call_id": "c-flip",
            "arguments": {"path": "a.py"},
        },
        {
            "ts": "2026-11-08T10:00:00.210Z",
            "kind": "tool_result",
            "step": 2,
            "call_id": "c-flip",
            "ok": False,
            "output": "first",
        },
        {
            "ts": "2026-11-08T10:00:00.250Z",
            "kind": "tool_result",
            "step": 2,
            "call_id": "c-flip",
            "ok": True,
            "output": "second",
        },
        {
            "ts": "2026-11-08T10:00:00.220Z",
            "kind": "tool_call",
            "step": 2,
            "tool": "lint_python",
            "call_id": "c-flip",
        },
        {
            "ts": "2026-11-08T10:00:00.300Z",
            "kind": "tool_result",
            "step": 3,
            "tool": "read_file",
            "call_id": "c-ghost",
            "ok": True,
            "output": "ghost",
        },
        {"ts": "2026-11-08T10:00:00.310Z", "kind": "thought", "step": True},
        {"ts": "2026-11-08T10:00:00.320Z", "kind": "thought", "step": "1"},
        {"ts": "2026-11-08T10:00:00.330Z", "kind": "thought", "step": 1.5},
        {"ts": "2026-11-08T10:00:00.340Z", "kind": "thought", "step": -1},
        {"ts": "2026-11-08T10:00:00.345Z", "kind": "thought", "step": False},
        {"ts": "2026-11-08T10:00:00.350Z", "kind": "tool_call", "step": 5, "call_id": "c-noname"},
        {
            "ts": "2026-11-08T10:00:00.360Z",
            "kind": "tool_result",
            "step": 5,
            "call_id": "c-noname",
            "ok": True,
        },
        {
            "ts": "2026-11-08T10:00:00.370Z",
            "kind": "tool_call",
            "step": False,
            "tool": "",
            "call_id": "c-blank",
        },
        {
            "ts": "2026-11-08T10:00:00.380Z",
            "kind": "tool_call",
            "step": -2,
            "tool": 3,
            "call_id": "c-badtool",
        },
        {"ts": "2026-11-08T10:00:00.900Z", "kind": "user", "step": 4, "content": "still user"},
        {"ts": "2026-11-08T10:00:01.000Z", "kind": "session_start", "step": 9},
        {
            "ts": "2026-11-08T10:00:00.400Z",
            "kind": "tool_call",
            "step": 6,
            "tool": "read_file",
            "call_id": "c-badend",
        },
        {
            "ts": "2026-11-08T10:00:00.410Z",
            "kind": "tool_result",
            "step": 6,
            "call_id": "c-badend",
            "ok": True,
        },
        {"ts": "nope", "kind": "tool_result", "step": 6, "call_id": "c-badend", "ok": False},
    ]
    payload = session_timing(events)
    assert payload["started"] == "2026-11-08T10:00:00.000Z"
    assert payload["ended"] == "2026-11-08T10:00:00.410Z"
    assert payload["duration_ms"] == 410
    assert payload["unparsed_ts"] == 1
    assert [row["step"] for row in payload["steps"]] == [4, 1, 2, 3, 5, 6]
    assert payload["steps"][0] == {
        "step": 4,
        "started": "2026-11-08T10:00:00.100Z",
        "ended": "2026-11-08T10:00:00.110Z",
        "duration_ms": 10,
    }
    assert payload["steps"][2]["duration_ms"] == 20
    assert payload["calls"] == [
        {
            "step": None,
            "tool": "read_file",
            "call_id": "c-zero",
            "started": "2026-11-08T10:00:00.020Z",
            "ended": "2026-11-08T10:00:00.040Z",
            "duration_ms": 20,
        },
        {
            "step": 4,
            "tool": "edit_file",
            "call_id": "c-open",
            "started": "2026-11-08T10:00:00.100Z",
            "ended": "",
            "duration_ms": None,
        },
        {
            "step": 4,
            "tool": "write_file",
            "call_id": "",
            "started": "2026-11-08T10:00:00.110Z",
            "ended": "",
            "duration_ms": None,
        },
        {
            "step": 1,
            "tool": "run_shell",
            "call_id": "",
            "started": "2026-11-08T10:00:00.120Z",
            "ended": "",
            "duration_ms": None,
        },
        {
            "step": 1,
            "tool": "search",
            "call_id": "",
            "started": "2026-11-08T10:00:00.140Z",
            "ended": "",
            "duration_ms": None,
        },
        {
            "step": 2,
            "tool": "lint_python",
            "call_id": "c-flip",
            "started": "2026-11-08T10:00:00.200Z",
            "ended": "2026-11-08T10:00:00.250Z",
            "duration_ms": 50,
        },
        {
            "step": 2,
            "tool": "lint_python",
            "call_id": "c-flip",
            "started": "2026-11-08T10:00:00.220Z",
            "ended": "2026-11-08T10:00:00.250Z",
            "duration_ms": 30,
        },
        {
            "step": 5,
            "tool": "",
            "call_id": "c-noname",
            "started": "2026-11-08T10:00:00.350Z",
            "ended": "2026-11-08T10:00:00.360Z",
            "duration_ms": 10,
        },
        {
            "step": None,
            "tool": "",
            "call_id": "c-blank",
            "started": "2026-11-08T10:00:00.370Z",
            "ended": "",
            "duration_ms": None,
        },
        {
            "step": None,
            "tool": "",
            "call_id": "c-badtool",
            "started": "2026-11-08T10:00:00.380Z",
            "ended": "",
            "duration_ms": None,
        },
        {
            "step": 6,
            "tool": "read_file",
            "call_id": "c-badend",
            "started": "2026-11-08T10:00:00.400Z",
            "ended": "",
            "duration_ms": None,
        },
    ]
    assert all(row["call_id"] != "c-ghost" for row in payload["calls"])
    assert 0 not in [row["step"] for row in payload["steps"]]
    assert 9 not in [row["step"] for row in payload["steps"]]
    text = format_timing(payload)
    assert text == format_timing(payload)
    assert (
        "steps\n"
        "  4  2026-11-08T10:00:00.100Z  2026-11-08T10:00:00.110Z  10ms\n"
        "  1  "
    ) in text
    assert "  -  read_file  c-zero  20ms\n" in text
    assert "  4  edit_file  c-open  unknown\n" in text
    assert "  4  write_file  (none)  unknown\n" in text
    assert "  2  lint_python  c-flip  50ms\n" in text
    assert "  5  (unknown)  c-noname  10ms\n" in text
    assert "c-ghost" not in text


def test_session_timing_empty_events() -> None:
    assert session_timing([]) == {
        "session_id": "",
        "started": "",
        "ended": "",
        "duration_ms": 0,
        "unparsed_ts": 0,
        "steps": [],
        "calls": [],
    }
    assert list(session_timing([])) == [
        "session_id",
        "started",
        "ended",
        "duration_ms",
        "unparsed_ts",
        "steps",
        "calls",
    ]
    fallback = session_timing([], session_id="from-stem")
    assert fallback["session_id"] == "from-stem"
    assert fallback["duration_ms"] == 0
    assert format_timing(session_timing([])) == (
        "session (unknown)\n"
        "started (none)\n"
        "ended (none)\n"
        "duration_ms 0\n"
        "unparsed_ts 0\n"
        "steps (none)\n"
        "calls (none)\n"
    )
    logged = session_timing(
        [
            {"session_id": "", "kind": "user", "step": 0},
            {"session_id": "later", "kind": "final", "step": 1},
        ],
        session_id="from-stem",
    )
    assert logged["session_id"] == "later"
    assert logged["unparsed_ts"] == 2
    assert logged["started"] == ""
    assert logged["ended"] == ""
    assert logged["duration_ms"] == 0
    assert logged["steps"] == [{"step": 1, "started": "", "ended": "", "duration_ms": 0}]
    assert logged["calls"] == []
    assert format_timing(logged) == (
        "session later\n"
        "started (none)\n"
        "ended (none)\n"
        "duration_ms 0\n"
        "unparsed_ts 2\n"
        "steps\n"
        "  1  (none)  (none)  0ms\n"
        "calls (none)\n"
    )


def test_session_timing_parses_offset_timestamps() -> None:
    events = [
        {
            "ts": "2026-11-08T10:07:49.237+00:00",
            "session_id": "off",
            "kind": "session_start",
            "step": 0,
        },
        {"ts": "2026-11-08T10:07:49.237Z", "kind": "user", "step": 0, "content": "same instant"},
        {"ts": "2026-11-08T10:07:49.237100Z", "kind": "thought", "step": 2},
        {"ts": "2026-11-08T10:07:49.237900Z", "kind": "final", "step": 2},
        {
            "ts": "2026-11-08T15:37:49.300+05:30",
            "kind": "tool_call",
            "step": 1,
            "tool": "read_file",
            "call_id": "c",
            "arguments": {"path": "a.py"},
        },
        {
            "ts": "2026-11-08T10:07:49.450Z",
            "kind": "tool_result",
            "step": 1,
            "call_id": "c",
            "ok": True,
        },
    ]
    payload = session_timing(events)
    assert payload["unparsed_ts"] == 0
    assert payload["started"] == "2026-11-08T10:07:49.237+00:00"
    assert payload["ended"] == "2026-11-08T10:07:49.450Z"
    assert payload["duration_ms"] == 213
    assert [row["step"] for row in payload["steps"]] == [2, 1]
    assert payload["steps"][0]["duration_ms"] == 0
    assert payload["steps"][0]["started"] == "2026-11-08T10:07:49.237100Z"
    assert payload["steps"][0]["ended"] == "2026-11-08T10:07:49.237900Z"
    assert payload["calls"] == [
        {
            "step": 1,
            "tool": "read_file",
            "call_id": "c",
            "started": "2026-11-08T15:37:49.300+05:30",
            "ended": "2026-11-08T10:07:49.450Z",
            "duration_ms": 150,
        }
    ]
    text = format_timing(payload)
    assert "2026-11-08T10:07:49.237+00:00" in text
    assert "2026-11-08T15:37:49.300+05:30" in text
    assert "  1  read_file  c  150ms\n" in text


def test_session_shell_lists_run_shell_calls_in_log_order(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    def boom(*args, **kwargs):
        raise AssertionError("session_shell must not run a command")

    monkeypatch.setattr("subprocess.Popen", boom)
    refused = "Refused: absolute path is outside the workspace\ncommand was not started"
    long_output = "x" * 130
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        {"step": 1, "kind": "tool_result", "call_id": "c-early", "ok": True, "output": "early"},
        _call(1, "run_shell", "c-ok", {"command": "pytest -q", "timeout": 30}),
        {"step": 1, "kind": "tool_result", "call_id": "c-ok", "ok": True, "output": "1 passed\n"},
        _call(1, "read_file", "c-read", {"path": "a.py"}),
        _ok(1, "c-read"),
        _call(1, "run_pytest", "c-py", {"path": "tests"}),
        _ok(1, "c-py", ok=False),
        _call(1, "lint_python", "c-lint", {"path": "a.py"}),
        _call(1, "edit_file", "c-edit", {"path": "a.py", "old": "a", "new": "b"}),
        _call(1, "write_file", "c-write", {"path": "notes/out.txt", "content": "x"}),
        _call(2, "run_shell", "c-refused", {"command": "python3 -c 'open(\"/etc/passwd\")'"}),
        {
            "step": 2,
            "kind": "tool_result",
            "call_id": "c-refused",
            "ok": False,
            "output": refused,
        },
        _call(3, "run_shell", "c-num", {"command": "false", "timeout": 1.5}),
        {"step": 3, "kind": "tool_result", "call_id": "c-num", "ok": 1, "output": "not a bool"},
        _call(4, "run_shell", "c-flip", {"command": "echo hi", "timeout": 0}),
        {"step": 4, "kind": "tool_result", "call_id": "c-flip", "ok": True, "output": "first"},
        {
            "step": 4,
            "kind": "tool_result",
            "call_id": "c-flip",
            "ok": False,
            "output": "second failed",
        },
        {"step": 5, "kind": "tool_call", "tool": "run_shell", "arguments": {"command": "pwd"}},
        _call(5, "run_shell", "", {"command": "ls"}),
        {"step": 5, "kind": "tool_result", "call_id": "", "ok": True, "output": "ignored-empty-id"},
        {
            "step": 6,
            "kind": "tool_call",
            "tool": "run_shell",
            "call_id": 7,
            "arguments": {"command": "true"},
        },
        {
            "step": True,
            "kind": "tool_call",
            "tool": "run_shell",
            "call_id": "c-list",
            "arguments": ["pwd"],
        },
        _call(7, "run_shell", "c-empty", {"command": "", "timeout": True}),
        {"step": 7, "kind": "tool_result", "call_id": "c-empty", "ok": True, "output": ""},
        _call(8, "run_shell", "c-space", {"command": "  ", "timeout": 0}),
        {"step": 8, "kind": "tool_result", "call_id": "c-space", "ok": True, "output": "ok"},
        _call(9, "run_shell", "c-bad", {"command": ["ls"], "timeout": "30"}),
        {"step": 9, "kind": "tool_result", "call_id": "c-bad", "ok": False, "output": ["nope"]},
        {"step": 10, "kind": "tool_call", "tool": "run_shell", "call_id": "c-no-args"},
        {"step": 10, "kind": "tool_result", "call_id": "c-no-args", "ok": False},
        _call(11, "run_shell", "c-multi", {"command": "echo hi\necho there", "timeout": False}),
        {"step": 11, "kind": "tool_result", "call_id": "c-multi", "ok": True, "output": long_output},
        {
            "step": 12,
            "kind": "tool_call",
            "tool": "run_shell ",
            "call_id": "c-space-name",
            "arguments": {"command": "ignored-space"},
        },
        {
            "step": 12,
            "kind": "tool_call",
            "tool": "Run_Shell",
            "call_id": "c-case",
            "arguments": {"command": "ignored-case"},
        },
        {
            "step": 12,
            "kind": "tool_call",
            "tool": None,
            "call_id": "c-none-tool",
            "arguments": {"command": "ignored-none"},
        },
        {
            "step": 13,
            "kind": "tool_result",
            "tool": "run_shell",
            "call_id": "c-ghost",
            "ok": False,
            "output": "ghost-output",
        },
        {"step": 14, "kind": "error", "content": "boom"},
        {"step": 14, "kind": "final", "content": "done"},
        {"step": 14, "kind": "thought", "content": "nope"},
        _call(15, "run_shell", "c-shared", {"command": "first-shared"}),
        _call(15, "run_shell", "c-shared", {"command": "second-shared"}),
        {"step": 15, "kind": "tool_result", "call_id": "c-shared", "ok": True, "output": "shared-out"},
        _call(16, "run_shell", "c-early", {"command": "echo early"}),
        _call(17, "run_shell", "c-drop", {"command": "echo drop"}),
        {
            "step": 17,
            "kind": "tool_result",
            "call_id": "c-drop",
            "ok": False,
            "output": "kept-then-dropped",
        },
        {"step": 17, "kind": "tool_result", "call_id": "c-drop", "ok": True, "output": 5},
        _call(18, "run_shell", " ", {"command": "echo space-id"}),
        {"step": 18, "kind": "tool_result", "call_id": " ", "ok": False, "output": "id kept"},
        _call(19, "run_shell", "c-nl", {"command": "\n"}),
        _call(0, "run_shell", "c-zero", {"command": "true"}),
        {"step": 0, "kind": "tool_result", "call_id": "c-zero", "ok": True, "output": "zero"},
        _call(-1, "run_shell", "c-neg", {"command": "echo neg", "timeout": -3.5}),
        {"step": -1, "kind": "tool_result", "call_id": "c-neg", "ok": True, "output": "neg"},
        _call(20, "run_shell", "c-path", {"command": "echo only", "path": "script.sh"}),
        {"step": 20, "kind": "tool_result", "call_id": "c-path", "ok": True, "output": "ran"},
    ]
    expected_calls = [
        {
            "step": 1,
            "call_id": "c-ok",
            "command": "pytest -q",
            "timeout": 30,
            "status": "ok",
            "output": "1 passed\n",
        },
        {
            "step": 2,
            "call_id": "c-refused",
            "command": "python3 -c 'open(\"/etc/passwd\")'",
            "timeout": None,
            "status": "failed",
            "output": refused,
        },
        {
            "step": 3,
            "call_id": "c-num",
            "command": "false",
            "timeout": 1.5,
            "status": "failed",
            "output": "not a bool",
        },
        {
            "step": 4,
            "call_id": "c-flip",
            "command": "echo hi",
            "timeout": 0,
            "status": "failed",
            "output": "second failed",
        },
        {
            "step": 5,
            "call_id": None,
            "command": "pwd",
            "timeout": None,
            "status": "unpaired",
            "output": None,
        },
        {
            "step": 5,
            "call_id": None,
            "command": "ls",
            "timeout": None,
            "status": "unpaired",
            "output": None,
        },
        {
            "step": 6,
            "call_id": None,
            "command": "true",
            "timeout": None,
            "status": "unpaired",
            "output": None,
        },
        {
            "step": None,
            "call_id": "c-list",
            "command": None,
            "timeout": None,
            "status": "unpaired",
            "output": None,
        },
        {
            "step": 7,
            "call_id": "c-empty",
            "command": "",
            "timeout": None,
            "status": "ok",
            "output": "",
        },
        {
            "step": 8,
            "call_id": "c-space",
            "command": "  ",
            "timeout": 0,
            "status": "ok",
            "output": "ok",
        },
        {
            "step": 9,
            "call_id": "c-bad",
            "command": None,
            "timeout": None,
            "status": "failed",
            "output": None,
        },
        {
            "step": 10,
            "call_id": "c-no-args",
            "command": None,
            "timeout": None,
            "status": "failed",
            "output": None,
        },
        {
            "step": 11,
            "call_id": "c-multi",
            "command": "echo hi\necho there",
            "timeout": None,
            "status": "ok",
            "output": long_output,
        },
        {
            "step": 15,
            "call_id": "c-shared",
            "command": "first-shared",
            "timeout": None,
            "status": "ok",
            "output": "shared-out",
        },
        {
            "step": 15,
            "call_id": "c-shared",
            "command": "second-shared",
            "timeout": None,
            "status": "ok",
            "output": "shared-out",
        },
        {
            "step": 16,
            "call_id": "c-early",
            "command": "echo early",
            "timeout": None,
            "status": "ok",
            "output": "early",
        },
        {
            "step": 17,
            "call_id": "c-drop",
            "command": "echo drop",
            "timeout": None,
            "status": "ok",
            "output": None,
        },
        {
            "step": 18,
            "call_id": " ",
            "command": "echo space-id",
            "timeout": None,
            "status": "failed",
            "output": "id kept",
        },
        {
            "step": 19,
            "call_id": "c-nl",
            "command": "\n",
            "timeout": None,
            "status": "unpaired",
            "output": None,
        },
        {
            "step": 0,
            "call_id": "c-zero",
            "command": "true",
            "timeout": None,
            "status": "ok",
            "output": "zero",
        },
        {
            "step": -1,
            "call_id": "c-neg",
            "command": "echo neg",
            "timeout": -3.5,
            "status": "ok",
            "output": "neg",
        },
        {
            "step": 20,
            "call_id": "c-path",
            "command": "echo only",
            "timeout": None,
            "status": "ok",
            "output": "ran",
        },
    ]
    payload = session_shell(events)
    assert list(payload) == ["session_id", "n", "n_ok", "n_failed", "n_unpaired", "calls"]
    assert payload == {
        "session_id": "sess-1",
        "n": 22,
        "n_ok": 11,
        "n_failed": 6,
        "n_unpaired": 5,
        "calls": expected_calls,
    }
    assert payload["n_ok"] + payload["n_failed"] + payload["n_unpaired"] == payload["n"]
    for call in payload["calls"]:
        assert list(call) == ["step", "call_id", "command", "timeout", "status", "output"]
    commands = [call["command"] for call in payload["calls"]]
    assert commands[0] == "pytest -q"
    assert commands[8] == ""
    assert commands[9] == "  "
    assert commands[12] == "echo hi\necho there"
    assert "ignored-space" not in commands
    assert "ignored-case" not in commands
    assert "ignored-none" not in commands
    assert "script.sh" not in commands
    outputs = [call["output"] for call in payload["calls"]]
    assert "first" not in outputs
    assert "kept-then-dropped" not in outputs
    assert "ignored-empty-id" not in outputs
    assert "ghost-output" not in outputs
    assert refused in outputs
    assert payload["calls"][1]["status"] == "failed"
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "a.py").exists()
    assert not (tmp_path / "script.sh").exists()
    assert not (tmp_path / "notes").exists()

    text = format_shell(payload)
    parts = text.split("\n\n")
    assert parts[-1].endswith("\n")
    parts[-1] = parts[-1][:-1]
    long_preview = "x" * 117 + "..."
    assert parts == [
        "session sess-1\nshell calls=22 ok=11 failed=6 unpaired=5",
        "step=1 call_id=c-ok status=ok timeout=30\n  command: pytest -q\n  output: 1 passed",
        (
            "step=2 call_id=c-refused status=failed\n"
            "  command: python3 -c 'open(\"/etc/passwd\")'\n"
            "  output: Refused: absolute path is outside the workspace command was not started"
        ),
        "step=3 call_id=c-num status=failed timeout=1.5\n  command: false\n  output: not a bool",
        "step=4 call_id=c-flip status=failed timeout=0\n  command: echo hi\n  output: second failed",
        "step=5 call_id=(none) status=unpaired\n  command: pwd",
        "step=5 call_id=(none) status=unpaired\n  command: ls",
        "step=6 call_id=(none) status=unpaired\n  command: true",
        "step=? call_id=c-list status=unpaired\n  command: (none)",
        "step=7 call_id=c-empty status=ok\n  command: \n  output:",
        "step=8 call_id=c-space status=ok timeout=0\n  command:   \n  output: ok",
        "step=9 call_id=c-bad status=failed\n  command: (none)",
        "step=10 call_id=c-no-args status=failed\n  command: (none)",
        (
            "step=11 call_id=c-multi status=ok\n"
            "  command:\n"
            "    echo hi\n"
            "    echo there\n"
            f"  output: {long_preview}"
        ),
        "step=15 call_id=c-shared status=ok\n  command: first-shared\n  output: shared-out",
        "step=15 call_id=c-shared status=ok\n  command: second-shared\n  output: shared-out",
        "step=16 call_id=c-early status=ok\n  command: echo early\n  output: early",
        "step=17 call_id=c-drop status=ok\n  command: echo drop",
        "step=18 call_id=  status=failed\n  command: echo space-id\n  output: id kept",
        "step=19 call_id=c-nl status=unpaired\n  command:\n    \n    ",
        "step=0 call_id=c-zero status=ok\n  command: true\n  output: zero",
        "step=-1 call_id=c-neg status=ok timeout=-3.5\n  command: echo neg\n  output: neg",
        "step=20 call_id=c-path status=ok\n  command: echo only\n  output: ran",
    ]
    assert long_output not in text
    assert not text.endswith("\n\n")


def test_session_shell_empty_events_and_format() -> None:
    assert session_shell([]) == {
        "session_id": "",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_shell(session_shell([])) == (
        "session (unknown)\nshell calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_shell({"session_id": "s", "calls": []}) == (
        "session s\nshell calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_shell({"session_id": "s", "calls": None}) == (
        "session s\nshell calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_shell({}) == "session (unknown)\nshell calls=0 ok=0 failed=0 unpaired=0\n"
    fallback = session_shell(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {
        "session_id": "from-stem",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_shell(fallback) == (
        "session from-stem\nshell calls=0 ok=0 failed=0 unpaired=0\n"
    )
    logged = session_shell(
        [
            {
                "session_id": "",
                "kind": "tool_call",
                "tool": "run_shell",
                "call_id": "c",
                "arguments": {"command": "pwd"},
            },
            {"session_id": "later", "kind": "final", "step": 2, "content": "done"},
        ],
        session_id="from-stem",
    )
    assert logged["session_id"] == "later"
    assert logged["n"] == 1
    assert logged["n_unpaired"] == 1
    assert logged["calls"] == [
        {
            "step": None,
            "call_id": "c",
            "command": "pwd",
            "timeout": None,
            "status": "unpaired",
            "output": None,
        }
    ]
    exact = "y" * 120
    over = "y" * 121
    spaced = "   \n  "
    skipped = format_shell(
        {
            "session_id": "s",
            "n": True,
            "n_ok": "1",
            "n_failed": None,
            "n_unpaired": 1.5,
            "calls": [
                None,
                "run_shell",
                {
                    "step": None,
                    "call_id": None,
                    "command": None,
                    "timeout": True,
                    "status": None,
                    "output": None,
                },
                {
                    "step": 1,
                    "call_id": "",
                    "command": "echo hi",
                    "timeout": 2,
                    "status": "ok",
                    "output": "hi\nthere",
                },
                {
                    "step": 2,
                    "call_id": "c-empty-out",
                    "command": "echo",
                    "timeout": False,
                    "status": "ok",
                    "output": "",
                },
                {
                    "step": 3,
                    "call_id": "c-exact",
                    "command": "echo exact",
                    "timeout": 30.0,
                    "status": "failed",
                    "output": exact + "\n",
                },
                {
                    "step": 4,
                    "call_id": "c-over",
                    "command": "a\n\nb",
                    "timeout": "30",
                    "status": "failed",
                    "output": over,
                },
                {
                    "step": 5,
                    "call_id": "c-spaces",
                    "command": "echo spaces",
                    "status": "ok",
                    "output": spaced,
                },
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "shell calls=0 ok=0 failed=0 unpaired=0\n"
        "\n"
        "step=? call_id=(none) status=\n"
        "  command: (none)\n"
        "\n"
        "step=1 call_id=(none) status=ok timeout=2\n"
        "  command: echo hi\n"
        "  output: hi there\n"
        "\n"
        "step=2 call_id=c-empty-out status=ok\n"
        "  command: echo\n"
        "  output:\n"
        "\n"
        "step=3 call_id=c-exact status=failed timeout=30.0\n"
        "  command: echo exact\n"
        f"  output: {exact}\n"
        "\n"
        "step=4 call_id=c-over status=failed\n"
        "  command:\n"
        "    a\n"
        "    \n"
        "    b\n"
        f"  output: {'y' * 117}...\n"
        "\n"
        "step=5 call_id=c-spaces status=ok\n"
        "  command: echo spaces\n"
        "  output:       \n"
    )
    over_block = skipped.split("call_id=c-over", 1)[1].split("call_id=c-spaces", 1)[0]
    assert f"{'y' * 117}..." in over_block
    assert "y" * 118 not in over_block


def _pytest_row(
    step,
    call_id,
    path,
    keyword,
    timeout,
    status,
    pytest_status,
    exit_code,
    passed,
    failed,
    errors,
    output,
) -> dict:
    return {
        "step": step,
        "call_id": call_id,
        "path": path,
        "keyword": keyword,
        "timeout": timeout,
        "status": status,
        "pytest_status": pytest_status,
        "exit_code": exit_code,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "output": output,
    }


def test_session_pytest_lists_run_pytest_calls_in_log_order(tmp_path: Path, monkeypatch) -> None:
    from dm_agent.tools.run_pytest import _format

    monkeypatch.chdir(tmp_path)

    def boom(*args, **kwargs):
        raise AssertionError("session_pytest must not run pytest")

    monkeypatch.setattr("subprocess.run", boom)
    monkeypatch.setattr("subprocess.Popen", boom)

    def boom_parse(*args, **kwargs):
        raise AssertionError("session_pytest must not call parse_pytest_counts")

    monkeypatch.setattr("dm_agent.tools.run_pytest.parse_pytest_counts", boom_parse)

    passed = _format(status="passed", exit_code=0, counts=(1, 0, 0), output="你好\n1 passed")
    timeout = _format(
        status="timeout",
        exit_code=None,
        counts=(0, 0, 0),
        output="Timed out after 5s and the process was killed",
    )
    missing = (
        "status: error\n"
        "exit_code: 1\n"
        "passed: 0\n"
        "failed: 0\n"
        "errors: 0\n"
        "pytest is not installed for this interpreter. "
        'Install the dev extra: python -m pip install -e ".[dev]"'
    )
    numeric = _format(status="passed", exit_code=0, counts=(2, 0, 0), output="not a bool")
    dropped_header = _format(
        status="passed",
        exit_code=0,
        counts=(1, 0, 0),
        output="FIRST-HEADER-SHOULD-DROP",
    )
    long_output = _format(status="passed", exit_code=0, counts=(3, 0, 0), output="x" * 130)
    shared = _format(status="passed", exit_code=0, counts=(8, 0, 0), output="shared-out")
    flaky = (
        "status: flaky\n"
        "exit_code: -2\n"
        "passed: 0\n"
        "failed: 0\n"
        "errors: 4\n"
    )
    kept_then_dropped = _format(
        status="failed",
        exit_code=1,
        counts=(0, 1, 0),
        output="kept-then-dropped",
    )
    plus = (
        "status: error\n"
        "exit_code: +1\n"
        "passed: 0\n"
        "failed: 1\n"
        "errors: 0\n"
    )
    badcode = (
        "status: failed\n"
        "exit_code: boom\n"
        "passed: 4\n"
        "failed: 5\n"
        "errors: 6\n"
        "--- output ---\n"
        "hi"
    )
    mismatch = (
        "status: failed\n"
        "exit_code: 1\n"
        "passed: 3 passed\n"
        "failed: 1\n"
        "errors: 0\n"
        "--- output ---\n"
        "3 passed, 1 failed, 2 errors\n"
    )
    refused = "Refused: timeout waiting for the workspace"
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        {"step": 19, "kind": "tool_result", "call_id": "c-early", "ok": True, "output": flaky},
        _call(1, "run_pytest", "c-ok", {"path": "tests/test_math.py", "keyword": "add", "timeout": 30}),
        {"step": 1, "kind": "tool_result", "call_id": "c-ok", "ok": True, "output": passed},
        _call(1, "read_file", "c-read", {"path": "a.py"}),
        _ok(1, "c-read"),
        _call(1, "run_shell", "c-shell", {"command": "echo SHOULD-NOT-LIST"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-shell", "ok": True, "output": passed},
        _call(1, "lint_python", "c-lint", {"path": "lint.py"}),
        _call(1, "edit_file", "c-edit", {"path": "a.py", "old": "a", "new": "b"}),
        _call(1, "write_file", "c-write", {"path": "notes/out.txt", "content": "x"}),
        _call(2, "run_pytest", "c-timeout", {"path": "tests", "timeout": 5}),
        {"step": 2, "kind": "tool_result", "call_id": "c-timeout", "ok": False, "output": timeout},
        _call(3, "run_pytest", "c-missing", {"path": "tests", "keyword": ""}),
        {"step": 3, "kind": "tool_result", "call_id": "c-missing", "ok": False, "output": missing},
        _call(4, "run_pytest", "c-refused", {"path": "../secret"}),
        {"step": 4, "kind": "tool_result", "call_id": "c-refused", "ok": False, "output": refused},
        _call(5, "run_pytest", "c-validate", {"path": 1, "keyword": False}),
        {
            "step": 5,
            "kind": "tool_result",
            "call_id": "c-validate",
            "ok": False,
            "output": "path must be a string",
        },
        _call(6, "run_pytest", "c-notfound", {"path": "missing.py"}),
        {
            "step": 6,
            "kind": "tool_result",
            "call_id": "c-notfound",
            "ok": False,
            "output": "Path not found: missing.py",
        },
        _call(7, "run_pytest", "c-bare", {"path": "tests"}),
        {"step": 7, "kind": "tool_result", "call_id": "c-bare", "ok": False, "output": "failed"},
        _call(8, "run_pytest", "c-body", {"path": "tests"}),
        {"step": 8, "kind": "tool_result", "call_id": "c-body", "ok": True, "output": mismatch},
        _call(9, "run_pytest", "c-num", {"path": "tests", "timeout": 1.5}),
        {"step": 9, "kind": "tool_result", "call_id": "c-num", "ok": 1, "output": numeric},
        _call(10, "run_pytest", "c-flip", {"path": "tests"}),
        {"step": 10, "kind": "tool_result", "call_id": "c-flip", "ok": True, "output": dropped_header},
        {
            "step": 10,
            "kind": "tool_result",
            "call_id": "c-flip",
            "ok": False,
            "output": "second failed",
        },
        {"step": 11, "kind": "tool_call", "tool": "run_pytest", "arguments": {"path": "tests/pwd"}},
        _call(11, "run_pytest", "", {"path": "tests/ls"}),
        {"step": 11, "kind": "tool_result", "call_id": "", "ok": True, "output": "ignored-empty-id"},
        {
            "step": 12,
            "kind": "tool_call",
            "tool": "run_pytest",
            "call_id": 7,
            "arguments": {"path": "tests/true"},
        },
        {
            "step": True,
            "kind": "tool_call",
            "tool": "run_pytest",
            "call_id": "c-list",
            "arguments": ["tests"],
        },
        _call(13, "run_pytest", "c-empty", {"path": "", "timeout": True}),
        {"step": 13, "kind": "tool_result", "call_id": "c-empty", "ok": True, "output": ""},
        _call(14, "run_pytest", "c-space", {"path": "  ", "keyword": "  ", "timeout": 0}),
        {"step": 14, "kind": "tool_result", "call_id": "c-space", "ok": True, "output": "ok"},
        _call(15, "run_pytest", "c-bad", {"path": ["tests"], "keyword": 1, "timeout": "30"}),
        {"step": 15, "kind": "tool_result", "call_id": "c-bad", "ok": False, "output": ["nope"]},
        {"step": 16, "kind": "tool_call", "tool": "run_pytest", "call_id": "c-no-args"},
        {"step": 16, "kind": "tool_result", "call_id": "c-no-args", "ok": False},
        _call(17, "run_pytest", "c-long", {"path": "a\nb", "keyword": "k", "timeout": False}),
        {"step": 17, "kind": "tool_result", "call_id": "c-long", "ok": True, "output": long_output},
        {
            "step": 17,
            "kind": "tool_call",
            "tool": "run_pytest ",
            "call_id": "c-space-name",
            "arguments": {"path": "ignored-space"},
        },
        {
            "step": 17,
            "kind": "tool_call",
            "tool": "Run_Pytest",
            "call_id": "c-case",
            "arguments": {"path": "ignored-case"},
        },
        {
            "step": 17,
            "kind": "tool_call",
            "tool": None,
            "call_id": "c-none-tool",
            "arguments": {"path": "ignored-none"},
        },
        {
            "step": 17,
            "kind": "tool_result",
            "tool": "run_pytest",
            "call_id": "c-ghost",
            "ok": False,
            "output": (
                "status: ghosted\n"
                "exit_code: 9\n"
                "passed: 1\n"
                "failed: 1\n"
                "errors: 1\n"
            ),
        },
        {"step": 17, "kind": "error", "content": "boom"},
        {"step": 17, "kind": "final", "content": "done"},
        {"step": 17, "kind": "thought", "content": "nope"},
        _call(18, "run_pytest", "c-shared", {"path": "tests/first.py"}),
        _call(18, "run_pytest", "c-shared", {"path": "tests/second.py", "keyword": "second"}),
        {"step": 18, "kind": "tool_result", "call_id": "c-shared", "ok": True, "output": shared},
        _call(19, "run_pytest", "c-early", {"path": "tests/early.py"}),
        _call(20, "run_pytest", "c-drop", {"path": "tests/drop.py"}),
        {
            "step": 20,
            "kind": "tool_result",
            "call_id": "c-drop",
            "ok": False,
            "output": kept_then_dropped,
        },
        {"step": 20, "kind": "tool_result", "call_id": "c-drop", "ok": True, "output": 5},
        _call(21, "run_pytest", " ", {"path": "tests/space"}),
        {"step": 21, "kind": "tool_result", "call_id": " ", "ok": False, "output": "id kept"},
        _call(22, "run_pytest", "c-nl", {"path": "\n"}),
        _call(0, "run_pytest", "c-zero", {"path": "."}),
        {"step": 0, "kind": "tool_result", "call_id": "c-zero", "ok": True, "output": "zero"},
        _call(-1, "run_pytest", "c-neg", {"path": "test_neg.py", "timeout": -3.5}),
        {"step": -1, "kind": "tool_result", "call_id": "c-neg", "ok": True, "output": "neg"},
        _call(23, "run_pytest", "c-omit", {"timeout": 30}),
        {"step": 23, "kind": "tool_result", "call_id": "c-omit", "ok": True, "output": "ran"},
        _call(24, "run_pytest", "c-plus", {"path": "tests/plus.py"}),
        {"step": 24, "kind": "tool_result", "call_id": "c-plus", "ok": False, "output": plus},
        _call(25, "run_pytest", "c-badcode", {"path": "tests/bad.py"}),
        {"step": 25, "kind": "tool_result", "call_id": "c-badcode", "ok": True, "output": badcode},
    ]
    none = (None, None, None, None, None)
    expected_calls = [
        _pytest_row(1, "c-ok", "tests/test_math.py", "add", 30, "ok", "passed", 0, 1, 0, 0, passed),
        _pytest_row(2, "c-timeout", "tests", None, 5, "failed", "timeout", None, 0, 0, 0, timeout),
        _pytest_row(3, "c-missing", "tests", "", None, "failed", "error", 1, 0, 0, 0, missing),
        _pytest_row(4, "c-refused", "../secret", None, None, "failed", *none, refused),
        _pytest_row(5, "c-validate", None, None, None, "failed", *none, "path must be a string"),
        _pytest_row(6, "c-notfound", "missing.py", None, None, "failed", *none, "Path not found: missing.py"),
        _pytest_row(7, "c-bare", "tests", None, None, "failed", *none, "failed"),
        _pytest_row(8, "c-body", "tests", None, None, "ok", *none, mismatch),
        _pytest_row(9, "c-num", "tests", None, 1.5, "failed", "passed", 0, 2, 0, 0, numeric),
        _pytest_row(10, "c-flip", "tests", None, None, "failed", *none, "second failed"),
        _pytest_row(11, None, "tests/pwd", None, None, "unpaired", *none, None),
        _pytest_row(11, None, "tests/ls", None, None, "unpaired", *none, None),
        _pytest_row(12, None, "tests/true", None, None, "unpaired", *none, None),
        _pytest_row(None, "c-list", None, None, None, "unpaired", *none, None),
        _pytest_row(13, "c-empty", "", None, None, "ok", *none, ""),
        _pytest_row(14, "c-space", "  ", "  ", 0, "ok", *none, "ok"),
        _pytest_row(15, "c-bad", None, None, None, "failed", *none, None),
        _pytest_row(16, "c-no-args", None, None, None, "failed", *none, None),
        _pytest_row(17, "c-long", "a\nb", "k", None, "ok", "passed", 0, 3, 0, 0, long_output),
        _pytest_row(18, "c-shared", "tests/first.py", None, None, "ok", "passed", 0, 8, 0, 0, shared),
        _pytest_row(18, "c-shared", "tests/second.py", "second", None, "ok", "passed", 0, 8, 0, 0, shared),
        _pytest_row(19, "c-early", "tests/early.py", None, None, "ok", "flaky", -2, 0, 0, 4, flaky),
        _pytest_row(20, "c-drop", "tests/drop.py", None, None, "ok", *none, None),
        _pytest_row(21, " ", "tests/space", None, None, "failed", *none, "id kept"),
        _pytest_row(22, "c-nl", "\n", None, None, "unpaired", *none, None),
        _pytest_row(0, "c-zero", ".", None, None, "ok", *none, "zero"),
        _pytest_row(-1, "c-neg", "test_neg.py", None, -3.5, "ok", *none, "neg"),
        _pytest_row(23, "c-omit", None, None, 30, "ok", *none, "ran"),
        _pytest_row(24, "c-plus", "tests/plus.py", None, None, "failed", "error", None, 0, 1, 0, plus),
        _pytest_row(25, "c-badcode", "tests/bad.py", None, None, "ok", "failed", None, 4, 5, 6, badcode),
    ]
    payload = session_pytest(events)
    assert list(payload) == ["session_id", "n", "n_ok", "n_failed", "n_unpaired", "calls"]
    assert payload == {
        "session_id": "sess-1",
        "n": 30,
        "n_ok": 13,
        "n_failed": 12,
        "n_unpaired": 5,
        "calls": expected_calls,
    }
    assert payload["n_ok"] + payload["n_failed"] + payload["n_unpaired"] == payload["n"]
    keys = [
        "step",
        "call_id",
        "path",
        "keyword",
        "timeout",
        "status",
        "pytest_status",
        "exit_code",
        "passed",
        "failed",
        "errors",
        "output",
    ]
    for call in payload["calls"]:
        assert list(call) == keys
        assert call["status"] in {"ok", "failed", "unpaired"}
    paths = [call["path"] for call in payload["calls"]]
    assert paths[0] == "tests/test_math.py"
    assert "" in paths
    assert "  " in paths
    assert "a\nb" in paths
    assert "." in paths
    assert paths[27] is None
    assert "ignored-space" not in paths
    assert "ignored-case" not in paths
    assert "ignored-none" not in paths
    assert "lint.py" not in paths
    assert "notes/out.txt" not in paths
    assert "a.py" not in paths
    outputs = [call["output"] for call in payload["calls"]]
    assert "FIRST-HEADER-SHOULD-DROP" not in outputs
    assert "kept-then-dropped" not in "".join(item or "" for item in outputs)
    assert "ignored-empty-id" not in outputs
    assert "ghosted" not in "".join(item or "" for item in outputs)
    assert passed in outputs
    body = payload["calls"][7]
    assert body["status"] == "ok"
    assert body["pytest_status"] is None
    assert body["passed"] is None
    assert body["failed"] is None
    assert body["errors"] is None
    assert "3 passed, 1 failed, 2 errors" in body["output"]
    bare = payload["calls"][6]
    assert bare["output"] == "failed"
    assert bare["pytest_status"] is None
    assert bare["passed"] is None
    validate = payload["calls"][4]
    assert validate["output"] == "path must be a string"
    assert validate["passed"] is None
    assert validate["failed"] is None
    assert validate["errors"] is None
    timed = payload["calls"][1]
    assert timed["status"] == "failed"
    assert timed["pytest_status"] == "timeout"
    assert timed["exit_code"] is None
    assert timed["passed"] == 0
    assert timed["failed"] == 0
    assert timed["errors"] == 0
    assert payload["calls"][2]["pytest_status"] == "error"
    assert "--- output ---" not in payload["calls"][2]["output"]
    assert payload["calls"][3]["status"] == "failed"
    assert payload["calls"][3]["pytest_status"] is None
    assert payload["calls"][8]["status"] == "failed"
    assert payload["calls"][22]["output"] is None
    assert payload["calls"][22]["pytest_status"] is None
    assert payload["calls"][14]["path"] == ""
    assert payload["calls"][14]["output"] == ""
    assert payload["calls"][15]["path"] == "  "
    assert payload["calls"][15]["keyword"] == "  "
    assert payload["calls"][23]["call_id"] == " "
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "a.py").exists()
    assert not (tmp_path / "lint.py").exists()
    assert not (tmp_path / "notes").exists()
    assert not (tmp_path / ".pytest_cache").exists()

    text = format_pytest(payload)
    parts = text.split("\n\n")
    assert parts[-1].endswith("\n")
    parts[-1] = parts[-1][:-1]
    long_preview = (
        "status: passed exit_code: 0 passed: 3 failed: 0 errors: 0 --- output --- " + ("x" * 44) + "..."
    )
    assert parts == [
        "session sess-1\npytest calls=30 ok=13 failed=12 unpaired=5",
        (
            "step=1 call_id=c-ok status=ok timeout=30\n"
            "  path: tests/test_math.py\n"
            "  keyword: add\n"
            "  result: passed exit_code=0 passed=1 failed=0 errors=0\n"
            "  output: status: passed exit_code: 0 passed: 1 failed: 0 errors: 0 "
            "--- output --- 你好 1 passed"
        ),
        (
            "step=2 call_id=c-timeout status=failed timeout=5\n"
            "  path: tests\n"
            "  result: timeout exit_code=? passed=0 failed=0 errors=0\n"
            "  output: status: timeout exit_code:  passed: 0 failed: 0 errors: 0 "
            "--- output --- Timed out after 5s and the process was killed"
        ),
        (
            "step=3 call_id=c-missing status=failed\n"
            "  path: tests\n"
            "  keyword: \n"
            "  result: error exit_code=1 passed=0 failed=0 errors=0\n"
            "  output: status: error exit_code: 1 passed: 0 failed: 0 errors: 0 "
            "pytest is not installed for this interpreter. Install the de..."
        ),
        (
            "step=4 call_id=c-refused status=failed\n"
            "  path: ../secret\n"
            "  output: Refused: timeout waiting for the workspace"
        ),
        (
            "step=5 call_id=c-validate status=failed\n"
            "  path: (none)\n"
            "  output: path must be a string"
        ),
        (
            "step=6 call_id=c-notfound status=failed\n"
            "  path: missing.py\n"
            "  output: Path not found: missing.py"
        ),
        "step=7 call_id=c-bare status=failed\n  path: tests\n  output: failed",
        (
            "step=8 call_id=c-body status=ok\n"
            "  path: tests\n"
            "  output: status: failed exit_code: 1 passed: 3 passed failed: 1 errors: 0 "
            "--- output --- 3 passed, 1 failed, 2 errors"
        ),
        (
            "step=9 call_id=c-num status=failed timeout=1.5\n"
            "  path: tests\n"
            "  result: passed exit_code=0 passed=2 failed=0 errors=0\n"
            "  output: status: passed exit_code: 0 passed: 2 failed: 0 errors: 0 "
            "--- output --- not a bool"
        ),
        "step=10 call_id=c-flip status=failed\n  path: tests\n  output: second failed",
        "step=11 call_id=(none) status=unpaired\n  path: tests/pwd",
        "step=11 call_id=(none) status=unpaired\n  path: tests/ls",
        "step=12 call_id=(none) status=unpaired\n  path: tests/true",
        "step=? call_id=c-list status=unpaired\n  path: (none)",
        "step=13 call_id=c-empty status=ok\n  path: \n  output:",
        "step=14 call_id=c-space status=ok timeout=0\n  path:   \n  keyword:   \n  output: ok",
        "step=15 call_id=c-bad status=failed\n  path: (none)",
        "step=16 call_id=c-no-args status=failed\n  path: (none)",
        (
            "step=17 call_id=c-long status=ok\n"
            "  path:\n"
            "    a\n"
            "    b\n"
            "  keyword: k\n"
            "  result: passed exit_code=0 passed=3 failed=0 errors=0\n"
            f"  output: {long_preview}"
        ),
        (
            "step=18 call_id=c-shared status=ok\n"
            "  path: tests/first.py\n"
            "  result: passed exit_code=0 passed=8 failed=0 errors=0\n"
            "  output: status: passed exit_code: 0 passed: 8 failed: 0 errors: 0 "
            "--- output --- shared-out"
        ),
        (
            "step=18 call_id=c-shared status=ok\n"
            "  path: tests/second.py\n"
            "  keyword: second\n"
            "  result: passed exit_code=0 passed=8 failed=0 errors=0\n"
            "  output: status: passed exit_code: 0 passed: 8 failed: 0 errors: 0 "
            "--- output --- shared-out"
        ),
        (
            "step=19 call_id=c-early status=ok\n"
            "  path: tests/early.py\n"
            "  result: flaky exit_code=-2 passed=0 failed=0 errors=4\n"
            "  output: status: flaky exit_code: -2 passed: 0 failed: 0 errors: 4"
        ),
        "step=20 call_id=c-drop status=ok\n  path: tests/drop.py",
        "step=21 call_id=  status=failed\n  path: tests/space\n  output: id kept",
        "step=22 call_id=c-nl status=unpaired\n  path:\n    \n    ",
        "step=0 call_id=c-zero status=ok\n  path: .\n  output: zero",
        "step=-1 call_id=c-neg status=ok timeout=-3.5\n  path: test_neg.py\n  output: neg",
        "step=23 call_id=c-omit status=ok timeout=30\n  path: (none)\n  output: ran",
        (
            "step=24 call_id=c-plus status=failed\n"
            "  path: tests/plus.py\n"
            "  result: error exit_code=? passed=0 failed=1 errors=0\n"
            "  output: status: error exit_code: +1 passed: 0 failed: 1 errors: 0"
        ),
        (
            "step=25 call_id=c-badcode status=ok\n"
            "  path: tests/bad.py\n"
            "  result: failed exit_code=? passed=4 failed=5 errors=6\n"
            "  output: status: failed exit_code: boom passed: 4 failed: 5 errors: 6 "
            "--- output --- hi"
        ),
    ]
    assert long_output not in text
    assert missing not in text
    assert "FIRST-HEADER-SHOULD-DROP" not in text
    assert "SHOULD-NOT-LIST" not in text
    assert "ghosted" not in text
    assert "你好" in text
    assert "result:" not in parts[8]
    assert not text.endswith("\n\n")
    long_block = text.split("call_id=c-long", 1)[1].split("call_id=c-shared", 1)[0]
    assert ("x" * 44) + "..." in long_block
    assert "x" * 45 not in long_block


def test_session_pytest_empty_events_and_format() -> None:
    assert session_pytest([]) == {
        "session_id": "",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_pytest(session_pytest([])) == (
        "session (unknown)\npytest calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_pytest({"session_id": "s", "calls": []}) == (
        "session s\npytest calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_pytest({"session_id": "s", "calls": None}) == (
        "session s\npytest calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_pytest({}) == "session (unknown)\npytest calls=0 ok=0 failed=0 unpaired=0\n"
    fallback = session_pytest(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {
        "session_id": "from-stem",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_pytest(fallback) == (
        "session from-stem\npytest calls=0 ok=0 failed=0 unpaired=0\n"
    )
    logged = session_pytest(
        [
            {
                "session_id": "",
                "kind": "tool_call",
                "tool": "run_pytest",
                "call_id": "c",
                "arguments": {"path": "tests"},
            },
            {"session_id": "later", "kind": "final", "step": 2, "content": "done"},
        ],
        session_id="from-stem",
    )
    assert logged["session_id"] == "later"
    assert logged["n"] == 1
    assert logged["n_unpaired"] == 1
    assert logged["calls"] == [
        {
            "step": None,
            "call_id": "c",
            "path": "tests",
            "keyword": None,
            "timeout": None,
            "status": "unpaired",
            "pytest_status": None,
            "exit_code": None,
            "passed": None,
            "failed": None,
            "errors": None,
            "output": None,
        }
    ]
    exact = "y" * 120
    over = "y" * 121
    spaced = "   \n  "
    skipped = format_pytest(
        {
            "session_id": "s",
            "n": True,
            "n_ok": "1",
            "n_failed": None,
            "n_unpaired": 1.5,
            "calls": [
                None,
                "run_pytest",
                {
                    "step": None,
                    "call_id": None,
                    "path": None,
                    "keyword": None,
                    "timeout": True,
                    "status": None,
                    "pytest_status": None,
                    "exit_code": None,
                    "passed": 0,
                    "failed": 0,
                    "errors": 0,
                    "output": None,
                },
                {
                    "step": 1,
                    "call_id": "",
                    "path": "tests/a.py",
                    "keyword": None,
                    "timeout": 2,
                    "status": "ok",
                    "pytest_status": None,
                    "passed": 0,
                    "failed": 0,
                    "errors": 0,
                    "output": "hi\nthere",
                },
                {
                    "step": 2,
                    "call_id": "c-empty-out",
                    "path": "",
                    "keyword": "",
                    "timeout": False,
                    "status": "ok",
                    "pytest_status": "passed",
                    "exit_code": None,
                    "passed": 0,
                    "failed": 0,
                    "errors": 0,
                    "output": "",
                },
                {
                    "step": 3,
                    "call_id": "c-exact",
                    "path": "tests/exact.py",
                    "keyword": "add",
                    "timeout": 30.0,
                    "status": "failed",
                    "pytest_status": "failed",
                    "exit_code": 1,
                    "passed": 1,
                    "failed": 2,
                    "errors": 3,
                    "output": exact + "\n",
                },
                {
                    "step": 4,
                    "call_id": "c-over",
                    "path": "a\n\nb",
                    "keyword": None,
                    "timeout": "30",
                    "status": "failed",
                    "pytest_status": "timeout",
                    "exit_code": True,
                    "passed": True,
                    "failed": 1,
                    "errors": "0",
                    "output": over,
                },
                {
                    "step": 5,
                    "call_id": "c-spaces",
                    "path": "  tests  ",
                    "keyword": "  k  ",
                    "status": "ok",
                    "pytest_status": "",
                    "exit_code": -1,
                    "passed": 0,
                    "failed": 0,
                    "errors": 0,
                    "output": spaced,
                },
                {
                    "step": 6,
                    "call_id": "c-key",
                    "path": "p",
                    "keyword": "a\nb",
                    "status": "ok",
                    "pytest_status": 3,
                    "passed": 1,
                    "output": 5,
                },
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "pytest calls=0 ok=0 failed=0 unpaired=0\n"
        "\n"
        "step=? call_id=(none) status=\n"
        "  path: (none)\n"
        "\n"
        "step=1 call_id=(none) status=ok timeout=2\n"
        "  path: tests/a.py\n"
        "  output: hi there\n"
        "\n"
        "step=2 call_id=c-empty-out status=ok\n"
        "  path: \n"
        "  keyword: \n"
        "  result: passed exit_code=? passed=0 failed=0 errors=0\n"
        "  output:\n"
        "\n"
        "step=3 call_id=c-exact status=failed timeout=30.0\n"
        "  path: tests/exact.py\n"
        "  keyword: add\n"
        "  result: failed exit_code=1 passed=1 failed=2 errors=3\n"
        f"  output: {exact}\n"
        "\n"
        "step=4 call_id=c-over status=failed\n"
        "  path:\n"
        "    a\n"
        "    \n"
        "    b\n"
        "  result: timeout exit_code=? failed=1\n"
        f"  output: {'y' * 117}...\n"
        "\n"
        "step=5 call_id=c-spaces status=ok\n"
        "  path:   tests  \n"
        "  keyword:   k  \n"
        "  result:  exit_code=-1 passed=0 failed=0 errors=0\n"
        "  output:       \n"
        "\n"
        "step=6 call_id=c-key status=ok\n"
        "  path: p\n"
        "  keyword:\n"
        "    a\n"
        "    b\n"
    )
    over_block = skipped.split("call_id=c-over", 1)[1].split("call_id=c-spaces", 1)[0]
    assert f"{'y' * 117}..." in over_block
    assert "y" * 118 not in over_block
    assert "result:" not in skipped.split("call_id=(none) status=ok", 1)[1].split("call_id=c-empty-out", 1)[0]
    assert "passed=0" not in skipped.split("status=\n", 1)[1].split("call_id=(none) status=ok", 1)[0]


def _search_row(
    step,
    call_id,
    pattern,
    path,
    glob_value,
    literal,
    max_results,
    status,
    match_count,
    files_searched,
    truncated,
    output,
) -> dict:
    return {
        "step": step,
        "call_id": call_id,
        "pattern": pattern,
        "path": path,
        "glob": glob_value,
        "literal": literal,
        "max_results": max_results,
        "status": status,
        "match_count": match_count,
        "files_searched": files_searched,
        "truncated": truncated,
        "output": output,
    }


def test_session_search_lists_search_calls_in_log_order(tmp_path: Path, monkeypatch) -> None:
    import os
    import re

    import dm_agent.tools.search as search_mod

    monkeypatch.chdir(tmp_path)
    real_compile = re.compile
    real_walk = os.walk

    def boom(*args, **kwargs):
        raise AssertionError("session_search must not run search")

    monkeypatch.setattr(search_mod, "search", boom)
    monkeypatch.setattr(os, "walk", boom)
    monkeypatch.setattr(re, "compile", boom)

    matches = "3 match(es)\nsrc/a.py:1: 你好\nsrc/b.py:2: beta"
    truncated = "3 match(es) (stopped at max_results=50)\nsrc/a.py:1: hit"
    no_paren = "No matches for 'foo(bar)' (2 files searched)"
    no_nested = "No matches for 'a (9 files searched)' (0 files searched)"
    buried = "note\n3 match(es)\nsrc/a.py:1: buried"
    body = "2 match(es)\nsrc/a.py:1: one\nsrc/a.py:2: two"
    numeric = "2 match(es)\nnot a bool"
    dropped_header = "1 match(es)\nFIRST-HEADER-SHOULD-DROP"
    long_output = "4 match(es)\n" + ("x" * 130)
    shared = "8 match(es)\nshared-out"
    early = "No matches for 'early' (5 files searched)"
    kept_then_dropped = "1 match(es)\nkept-then-dropped"
    double_nl = "No matches for 'x' (4 files searched)\n\n"
    trail = "No matches for 'trail' (3 files searched)\n"
    extra = "No matches for 'x' (1 files searched)\nextra"
    loose = "3 match(es) extra"
    stopped_zero = "0 match(es) (stopped at max_results=1)"
    uni = "1 match(es)\n你好.py:1: 你好"
    plain = "1 match(es)"
    stopped_other = "1 match(es) (stopped at max_results=200)"
    required = "pattern is required"
    not_found = "Path not found: missing.py"
    bad_pat = "Bad pattern: nothing to repeat at position 0"
    refused = "Refused: path is outside the workspace"
    none = (None, None, None)
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        {"step": 22, "kind": "tool_result", "call_id": "c-early", "ok": True, "output": early},
        _call(
            1,
            "search",
            "c-ok",
            {"pattern": "你好", "path": "src", "glob": "*.py", "literal": False, "max_results": 50},
        ),
        {"step": 1, "kind": "tool_result", "call_id": "c-ok", "ok": True, "output": matches},
        _call(1, "read_file", "c-read", {"path": "a.py"}),
        _ok(1, "c-read"),
        _call(1, "run_shell", "c-shell", {"command": "echo SHOULD-NOT-LIST"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-shell", "ok": True, "output": matches},
        _call(1, "run_pytest", "c-py", {"path": "tests"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-py", "ok": True, "output": no_paren},
        _call(1, "lint_python", "c-lint", {"path": "lint.py"}),
        _call(1, "edit_file", "c-edit", {"path": "a.py", "old": "a", "new": "b"}),
        _call(1, "write_file", "c-write", {"path": "notes/out.txt", "content": "x"}),
        _call(2, "search", "c-trunc", {"pattern": "hit"}),
        {"step": 2, "kind": "tool_result", "call_id": "c-trunc", "ok": True, "output": truncated},
        _call(
            3,
            "search",
            "c-paren",
            {"pattern": "foo(bar)", "path": ".", "glob": "", "literal": True, "max_results": 10},
        ),
        {"step": 3, "kind": "tool_result", "call_id": "c-paren", "ok": True, "output": no_paren},
        _call(
            4,
            "search",
            "c-nested",
            {
                "pattern": "a (9 files searched)",
                "path": "  ",
                "glob": "  ",
                "literal": False,
                "max_results": 0,
            },
        ),
        {"step": 4, "kind": "tool_result", "call_id": "c-nested", "ok": True, "output": no_nested},
        _call(5, "search", "c-required", {"pattern": ""}),
        {"step": 5, "kind": "tool_result", "call_id": "c-required", "ok": False, "output": required},
        _call(6, "search", "c-notfound", {"pattern": "x", "path": "missing.py"}),
        {"step": 6, "kind": "tool_result", "call_id": "c-notfound", "ok": False, "output": not_found},
        _call(7, "search", "c-badpat", {"pattern": "("}),
        {"step": 7, "kind": "tool_result", "call_id": "c-badpat", "ok": False, "output": bad_pat},
        _call(8, "search", "c-refused", {"pattern": "secret", "path": "../secret"}),
        {"step": 8, "kind": "tool_result", "call_id": "c-refused", "ok": False, "output": refused},
        _call(9, "search", "c-buried", {"pattern": "buried"}),
        {"step": 9, "kind": "tool_result", "call_id": "c-buried", "ok": True, "output": buried},
        _call(10, "search", "c-body", {"pattern": "one"}),
        {"step": 10, "kind": "tool_result", "call_id": "c-body", "ok": True, "output": body},
        _call(11, "search", "c-num", {"pattern": "num", "max_results": 1}),
        {"step": 11, "kind": "tool_result", "call_id": "c-num", "ok": 1, "output": numeric},
        _call(12, "search", "c-flip", {"pattern": "flip"}),
        {"step": 12, "kind": "tool_result", "call_id": "c-flip", "ok": True, "output": dropped_header},
        {"step": 12, "kind": "tool_result", "call_id": "c-flip", "ok": False, "output": "second failed"},
        {"step": 11, "kind": "tool_call", "tool": "search", "arguments": {"pattern": "pwd"}},
        _call(11, "search", "", {"pattern": "ls"}),
        {"step": 11, "kind": "tool_result", "call_id": "", "ok": True, "output": "ignored-empty-id"},
        {
            "step": 12,
            "kind": "tool_call",
            "tool": "search",
            "call_id": 7,
            "arguments": {"pattern": "true"},
        },
        {"step": 12, "kind": "tool_result", "call_id": 7, "ok": True, "output": "3 match(es)"},
        {
            "step": True,
            "kind": "tool_call",
            "tool": "search",
            "call_id": "c-list",
            "arguments": ["tests"],
        },
        _call(
            13,
            "search",
            "c-empty",
            {"pattern": "", "path": "", "glob": "", "literal": False, "max_results": 0},
        ),
        {"step": 13, "kind": "tool_result", "call_id": "c-empty", "ok": True, "output": ""},
        _call(
            14,
            "search",
            "c-space",
            {"pattern": "  ", "path": "  ", "glob": "  ", "literal": True, "max_results": 201},
        ),
        {"step": 14, "kind": "tool_result", "call_id": "c-space", "ok": True, "output": "ok"},
        _call(
            15,
            "search",
            "c-bad",
            {"pattern": 12, "path": ["src"], "glob": 1, "literal": "true", "max_results": 1.5},
        ),
        {"step": 15, "kind": "tool_result", "call_id": "c-bad", "ok": False, "output": ["nope"]},
        _call(16, "search", "c-float", {"pattern": "f", "literal": 1, "max_results": 1.5}),
        {"step": 16, "kind": "tool_result", "call_id": "c-float", "ok": True, "output": plain},
        _call(17, "search", "c-strmax", {"pattern": "s", "literal": "true", "max_results": "50"}),
        {"step": 17, "kind": "tool_result", "call_id": "c-strmax", "ok": False, "output": required},
        _call(18, "search", "c-boolmax", {"pattern": "b", "literal": False, "max_results": True}),
        {"step": 18, "kind": "tool_result", "call_id": "c-boolmax", "ok": True, "output": stopped_other},
        {"step": 19, "kind": "tool_call", "tool": "search", "call_id": "c-no-args"},
        {"step": 19, "kind": "tool_result", "call_id": "c-no-args", "ok": False},
        _call(
            20,
            "search",
            "c-long",
            {
                "pattern": "a\nb",
                "path": "p\nq",
                "glob": "*.py\n*.md",
                "literal": True,
                "max_results": 40,
            },
        ),
        {"step": 20, "kind": "tool_result", "call_id": "c-long", "ok": True, "output": long_output},
        {
            "step": 20,
            "kind": "tool_call",
            "tool": "search ",
            "call_id": "c-space-name",
            "arguments": {"pattern": "ignored-space"},
        },
        {"step": 20, "kind": "tool_result", "call_id": "c-space-name", "ok": True, "output": "9 match(es)"},
        {
            "step": 20,
            "kind": "tool_call",
            "tool": "Search",
            "call_id": "c-case",
            "arguments": {"pattern": "ignored-case"},
        },
        {
            "step": 20,
            "kind": "tool_call",
            "tool": None,
            "call_id": "c-none-tool",
            "arguments": {"pattern": "ignored-none"},
        },
        {
            "step": 20,
            "kind": "tool_result",
            "tool": "search",
            "call_id": "c-ghost",
            "ok": False,
            "output": "3 match(es)\nghosted",
        },
        {"step": 20, "kind": "error", "content": "boom"},
        {"step": 20, "kind": "final", "content": "done"},
        {"step": 20, "kind": "thought", "content": "nope"},
        _call(21, "search", "c-shared", {"pattern": "first", "path": "src/first.py"}),
        _call(21, "search", "c-shared", {"pattern": "second", "glob": "*.py"}),
        {"step": 21, "kind": "tool_result", "call_id": "c-shared", "ok": True, "output": shared},
        _call(22, "search", "c-early", {"pattern": "early"}),
        _call(23, "search", "c-drop", {"pattern": "drop"}),
        {"step": 23, "kind": "tool_result", "call_id": "c-drop", "ok": False, "output": kept_then_dropped},
        {"step": 23, "kind": "tool_result", "call_id": "c-drop", "ok": True, "output": 5},
        _call(24, "search", " ", {"pattern": "space"}),
        {"step": 24, "kind": "tool_result", "call_id": " ", "ok": False, "output": "id kept"},
        _call(25, "search", "c-nl", {"pattern": "\n", "path": "\n", "glob": "\n"}),
        _call(0, "search", "c-zero", {"pattern": "zero", "path": "."}),
        {"step": 0, "kind": "tool_result", "call_id": "c-zero", "ok": True, "output": "zero"},
        _call(-1, "search", "c-neg", {"pattern": "neg", "max_results": -3}),
        {"step": -1, "kind": "tool_result", "call_id": "c-neg", "ok": True, "output": "neg"},
        _call(26, "search", "c-omit", {"pattern": "only"}),
        {"step": 26, "kind": "tool_result", "call_id": "c-omit", "ok": True, "output": "ran"},
        _call(27, "search", "c-dot", {"pattern": "dot", "path": "."}),
        {"step": 27, "kind": "tool_result", "call_id": "c-dot", "ok": True, "output": "0 match(es)"},
        _call(
            28,
            "search",
            "c-uni",
            {"pattern": "你好", "path": "src/你好.py", "glob": "*.py", "literal": False, "max_results": 5},
        ),
        {"step": 28, "kind": "tool_result", "call_id": "c-uni", "ok": True, "output": uni},
        _call(29, "search", "c-double", {"pattern": "double"}),
        {"step": 29, "kind": "tool_result", "call_id": "c-double", "ok": True, "output": double_nl},
        _call(30, "search", "c-trail", {"pattern": "trail"}),
        {"step": 30, "kind": "tool_result", "call_id": "c-trail", "ok": True, "output": trail},
        _call(31, "search", "c-extra", {"pattern": "extra"}),
        {"step": 31, "kind": "tool_result", "call_id": "c-extra", "ok": True, "output": extra},
        _call(32, "search", "c-loose", {"pattern": "loose"}),
        {"step": 32, "kind": "tool_result", "call_id": "c-loose", "ok": False, "output": loose},
        _call(33, "search", "c-stopped0", {"pattern": "stopped0"}),
        {"step": 33, "kind": "tool_result", "call_id": "c-stopped0", "ok": True, "output": stopped_zero},
        _call(34, "search", "c-nopattern", {"path": "src", "glob": "*.py"}),
        {"step": 34, "kind": "tool_result", "call_id": "c-nopattern", "ok": True, "output": "1 match(es)\nfile.py:1: z"},
        _call(35, "search", "c-false-max", {"pattern": "mf", "max_results": False}),
        {"step": 35, "kind": "tool_result", "call_id": "c-false-max", "ok": True, "output": plain},
    ]
    expected_calls = [
        _search_row(1, "c-ok", "你好", "src", "*.py", False, 50, "ok", 3, None, False, matches),
        _search_row(2, "c-trunc", "hit", None, None, None, None, "ok", 3, None, True, truncated),
        _search_row(3, "c-paren", "foo(bar)", ".", "", True, 10, "ok", 0, 2, False, no_paren),
        _search_row(4, "c-nested", "a (9 files searched)", "  ", "  ", False, 0, "ok", 0, 0, False, no_nested),
        _search_row(5, "c-required", "", None, None, None, None, "failed", *none, required),
        _search_row(6, "c-notfound", "x", "missing.py", None, None, None, "failed", *none, not_found),
        _search_row(7, "c-badpat", "(", None, None, None, None, "failed", *none, bad_pat),
        _search_row(8, "c-refused", "secret", "../secret", None, None, None, "failed", *none, refused),
        _search_row(9, "c-buried", "buried", None, None, None, None, "ok", *none, buried),
        _search_row(10, "c-body", "one", None, None, None, None, "ok", 2, None, False, body),
        _search_row(11, "c-num", "num", None, None, None, 1, "failed", 2, None, False, numeric),
        _search_row(12, "c-flip", "flip", None, None, None, None, "failed", *none, "second failed"),
        _search_row(11, None, "pwd", None, None, None, None, "unpaired", *none, None),
        _search_row(11, None, "ls", None, None, None, None, "unpaired", *none, None),
        _search_row(12, None, "true", None, None, None, None, "unpaired", *none, None),
        _search_row(None, "c-list", None, None, None, None, None, "unpaired", *none, None),
        _search_row(13, "c-empty", "", "", "", False, 0, "ok", *none, ""),
        _search_row(14, "c-space", "  ", "  ", "  ", True, 201, "ok", *none, "ok"),
        _search_row(15, "c-bad", None, None, None, None, None, "failed", *none, None),
        _search_row(16, "c-float", "f", None, None, None, None, "ok", 1, None, False, plain),
        _search_row(17, "c-strmax", "s", None, None, None, None, "failed", *none, required),
        _search_row(18, "c-boolmax", "b", None, None, False, None, "ok", 1, None, True, stopped_other),
        _search_row(19, "c-no-args", None, None, None, None, None, "failed", *none, None),
        _search_row(20, "c-long", "a\nb", "p\nq", "*.py\n*.md", True, 40, "ok", 4, None, False, long_output),
        _search_row(21, "c-shared", "first", "src/first.py", None, None, None, "ok", 8, None, False, shared),
        _search_row(21, "c-shared", "second", None, "*.py", None, None, "ok", 8, None, False, shared),
        _search_row(22, "c-early", "early", None, None, None, None, "ok", 0, 5, False, early),
        _search_row(23, "c-drop", "drop", None, None, None, None, "ok", *none, None),
        _search_row(24, " ", "space", None, None, None, None, "failed", *none, "id kept"),
        _search_row(25, "c-nl", "\n", "\n", "\n", None, None, "unpaired", *none, None),
        _search_row(0, "c-zero", "zero", ".", None, None, None, "ok", *none, "zero"),
        _search_row(-1, "c-neg", "neg", None, None, None, -3, "ok", *none, "neg"),
        _search_row(26, "c-omit", "only", None, None, None, None, "ok", *none, "ran"),
        _search_row(27, "c-dot", "dot", ".", None, None, None, "ok", 0, None, False, "0 match(es)"),
        _search_row(28, "c-uni", "你好", "src/你好.py", "*.py", False, 5, "ok", 1, None, False, uni),
        _search_row(29, "c-double", "double", None, None, None, None, "ok", *none, double_nl),
        _search_row(30, "c-trail", "trail", None, None, None, None, "ok", 0, 3, False, trail),
        _search_row(31, "c-extra", "extra", None, None, None, None, "ok", *none, extra),
        _search_row(32, "c-loose", "loose", None, None, None, None, "failed", *none, loose),
        _search_row(33, "c-stopped0", "stopped0", None, None, None, None, "ok", 0, None, True, stopped_zero),
        _search_row(34, "c-nopattern", None, "src", "*.py", None, None, "ok", 1, None, False, "1 match(es)\nfile.py:1: z"),
        _search_row(35, "c-false-max", "mf", None, None, None, None, "ok", 1, None, False, plain),
    ]
    try:
        payload = session_search(events)
    finally:
        monkeypatch.setattr(os, "walk", real_walk)
        monkeypatch.setattr(re, "compile", real_compile)
    n_ok = sum(row["status"] == "ok" for row in expected_calls)
    n_failed = sum(row["status"] == "failed" for row in expected_calls)
    n_unpaired = sum(row["status"] == "unpaired" for row in expected_calls)
    assert list(payload) == ["session_id", "n", "n_ok", "n_failed", "n_unpaired", "calls"]
    assert payload == {
        "session_id": "sess-1",
        "n": len(expected_calls),
        "n_ok": n_ok,
        "n_failed": n_failed,
        "n_unpaired": n_unpaired,
        "calls": expected_calls,
    }
    assert payload["n_ok"] + payload["n_failed"] + payload["n_unpaired"] == payload["n"]
    keys = [
        "step",
        "call_id",
        "pattern",
        "path",
        "glob",
        "literal",
        "max_results",
        "status",
        "match_count",
        "files_searched",
        "truncated",
        "output",
    ]
    for call in payload["calls"]:
        assert list(call) == keys
        assert call["status"] in {"ok", "failed", "unpaired"}
    patterns = [call["pattern"] for call in payload["calls"]]
    assert "ignored-space" not in patterns
    assert "ignored-case" not in patterns
    assert "ignored-none" not in patterns
    assert "SHOULD-NOT-LIST" not in patterns
    assert "" in patterns
    assert "  " in patterns
    assert "a\nb" in patterns
    assert "你好" in patterns
    outputs = [call["output"] for call in payload["calls"]]
    assert "FIRST-HEADER-SHOULD-DROP" not in "".join(item or "" for item in outputs)
    assert "kept-then-dropped" not in "".join(item or "" for item in outputs)
    assert "ignored-empty-id" not in "".join(item or "" for item in outputs)
    assert "ghosted" not in "".join(item or "" for item in outputs)
    assert "9 match(es)" not in outputs
    assert matches in outputs
    buried_row = payload["calls"][8]
    assert buried_row["status"] == "ok"
    assert buried_row["match_count"] is None
    assert buried_row["files_searched"] is None
    assert buried_row["truncated"] is None
    assert "3 match(es)" in buried_row["output"]
    body_row = payload["calls"][9]
    assert body_row["match_count"] == 2
    assert body_row["files_searched"] is None
    assert "src/a.py:2: two" in body_row["output"]
    assert payload["calls"][10]["status"] == "failed"
    assert payload["calls"][10]["match_count"] == 2
    assert payload["calls"][3]["files_searched"] == 0
    assert payload["calls"][3]["match_count"] == 0
    assert payload["calls"][33]["match_count"] == 0
    assert payload["calls"][33]["files_searched"] is None
    assert payload["calls"][1]["path"] is None
    assert payload["calls"][1]["max_results"] is None
    assert payload["calls"][32]["path"] is None
    assert payload["calls"][32]["max_results"] is None
    assert payload["calls"][21]["max_results"] is None
    assert payload["calls"][21]["truncated"] is True
    assert payload["calls"][17]["max_results"] == 201
    assert payload["calls"][41]["max_results"] is None
    assert payload["calls"][19]["literal"] is None
    assert payload["calls"][19]["max_results"] is None
    assert payload["calls"][16]["pattern"] == ""
    assert payload["calls"][16]["output"] == ""
    assert payload["calls"][28]["call_id"] == " "
    assert payload["calls"][27]["output"] is None
    assert payload["calls"][27]["match_count"] is None
    assert payload["calls"][7]["status"] == "failed"
    assert payload["calls"][7]["match_count"] is None
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "a.py").exists()
    assert not (tmp_path / "lint.py").exists()
    assert not (tmp_path / "notes").exists()

    text = format_search(payload)
    assert text.startswith(
        f"session sess-1\nsearch calls={payload['n']} ok={payload['n_ok']} "
        f"failed={payload['n_failed']} unpaired={payload['n_unpaired']}\n"
    )
    assert text.endswith("\n")
    assert not text.endswith("\n\n")

    def block(call_id: str) -> str:
        marker = f"call_id={call_id}"
        start = text.index(marker)
        line_start = text.rfind("\n", 0, start) + 1
        rest = text[line_start:]
        end = rest.find("\n\n")
        if end == -1:
            return rest[:-1] if rest.endswith("\n") else rest
        return rest[:end]

    assert block("c-ok") == (
        "step=1 call_id=c-ok status=ok max_results=50\n"
        "  pattern: 你好\n"
        "  path: src\n"
        "  glob: *.py\n"
        "  literal: false\n"
        "  result: matches=3 truncated=false\n"
        "  output: 3 match(es) src/a.py:1: 你好 src/b.py:2: beta"
    )
    assert block("c-trunc") == (
        "step=2 call_id=c-trunc status=ok\n"
        "  pattern: hit\n"
        "  path: (none)\n"
        "  result: matches=3 truncated=true\n"
        "  output: 3 match(es) (stopped at max_results=50) src/a.py:1: hit"
    )
    assert block("c-paren") == (
        "step=3 call_id=c-paren status=ok max_results=10\n"
        "  pattern: foo(bar)\n"
        "  path: .\n"
        "  glob: \n"
        "  literal: true\n"
        "  result: matches=0 files_searched=2 truncated=false\n"
        "  output: No matches for 'foo(bar)' (2 files searched)"
    )
    assert block("c-nested") == (
        "step=4 call_id=c-nested status=ok max_results=0\n"
        "  pattern: a (9 files searched)\n"
        "  path:   \n"
        "  glob:   \n"
        "  literal: false\n"
        "  result: matches=0 files_searched=0 truncated=false\n"
        "  output: No matches for 'a (9 files searched)' (0 files searched)"
    )
    assert block("c-required") == (
        "step=5 call_id=c-required status=failed\n"
        "  pattern: \n"
        "  path: (none)\n"
        "  output: pattern is required"
    )
    assert block("c-buried") == (
        "step=9 call_id=c-buried status=ok\n"
        "  pattern: buried\n"
        "  path: (none)\n"
        "  output: note 3 match(es) src/a.py:1: buried"
    )
    assert "result:" not in block("c-buried")
    assert block("c-refused") == (
        "step=8 call_id=c-refused status=failed\n"
        "  pattern: secret\n"
        "  path: ../secret\n"
        "  output: Refused: path is outside the workspace"
    )
    long_preview = "4 match(es) " + ("x" * 105) + "..."
    assert block("c-long") == (
        "step=20 call_id=c-long status=ok max_results=40\n"
        "  pattern:\n"
        "    a\n"
        "    b\n"
        "  path:\n"
        "    p\n"
        "    q\n"
        "  glob:\n"
        "    *.py\n"
        "    *.md\n"
        "  literal: true\n"
        "  result: matches=4 truncated=false\n"
        f"  output: {long_preview}"
    )
    assert long_output not in text
    assert ("x" * 106) not in text
    assert block("c-omit") == (
        "step=26 call_id=c-omit status=ok\n"
        "  pattern: only\n"
        "  path: (none)\n"
        "  output: ran"
    )
    assert "max_results=50\n" not in block("c-omit")
    assert block("c-neg") == (
        "step=-1 call_id=c-neg status=ok max_results=-3\n"
        "  pattern: neg\n"
        "  path: (none)\n"
        "  output: neg"
    )
    assert block("c-zero") == (
        "step=0 call_id=c-zero status=ok\n"
        "  pattern: zero\n"
        "  path: .\n"
        "  output: zero"
    )
    assert block("c-nl") == (
        "step=25 call_id=c-nl status=unpaired\n"
        "  pattern:\n"
        "    \n"
        "    \n"
        "  path:\n"
        "    \n"
        "    \n"
        "  glob:\n"
        "    \n"
        "    "
    )
    assert block("c-list") == (
        "step=? call_id=c-list status=unpaired\n"
        "  pattern: (none)\n"
        "  path: (none)"
    )
    assert (
        "step=24 call_id=  status=failed\n"
        "  pattern: space\n"
        "  path: (none)\n"
        "  output: id kept"
    ) in text
    assert "SHOULD-NOT-LIST" not in text
    assert "ghosted" not in text
    assert "ignored-space" not in text
    assert "FIRST-HEADER-SHOULD-DROP" not in text
    assert "你好" in text
    assert "max_results=1.5" not in text
    assert "max_results=True" not in text
    assert "max_results=False" not in text
    assert "literal: 1" not in text
    assert "result: matches=0 files_searched=0 truncated=false" in text


def test_session_search_empty_events_and_format() -> None:
    assert session_search([]) == {
        "session_id": "",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_search(session_search([])) == (
        "session (unknown)\nsearch calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_search({"session_id": "s", "calls": []}) == (
        "session s\nsearch calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_search({"session_id": "s", "calls": None}) == (
        "session s\nsearch calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_search({}) == "session (unknown)\nsearch calls=0 ok=0 failed=0 unpaired=0\n"
    assert format_search({"session_id": ""}) == (
        "session (unknown)\nsearch calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_search({"session_id": 12}) == (
        "session (unknown)\nsearch calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_search(None) == (  # type: ignore[arg-type]
        "session (unknown)\nsearch calls=0 ok=0 failed=0 unpaired=0\n"
    )
    fallback = session_search(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {
        "session_id": "from-stem",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_search(fallback) == (
        "session from-stem\nsearch calls=0 ok=0 failed=0 unpaired=0\n"
    )
    logged = session_search(
        [
            {
                "session_id": "",
                "kind": "tool_call",
                "tool": "search",
                "call_id": "c",
                "arguments": {"pattern": "你好"},
            },
            {"session_id": "later", "kind": "final", "step": 2, "content": "done"},
        ],
        session_id="from-stem",
    )
    assert logged["session_id"] == "later"
    assert logged["n"] == 1
    assert logged["n_unpaired"] == 1
    assert logged["calls"] == [
        _search_row(None, "c", "你好", None, None, None, None, "unpaired", None, None, None, None)
    ]
    exact = "y" * 120
    over = "y" * 121
    spaced = "   \n  "
    skipped = format_search(
        {
            "session_id": "s",
            "n": True,
            "n_ok": "1",
            "n_failed": None,
            "n_unpaired": 1.5,
            "calls": [
                None,
                "search",
                {
                    "step": None,
                    "call_id": None,
                    "pattern": None,
                    "path": None,
                    "glob": None,
                    "literal": None,
                    "max_results": True,
                    "status": None,
                    "match_count": None,
                    "files_searched": 0,
                    "truncated": False,
                    "output": None,
                },
                {
                    "step": 1,
                    "call_id": "",
                    "pattern": "find me",
                    "path": "src/a.py",
                    "glob": None,
                    "literal": 1,
                    "max_results": 2,
                    "status": "ok",
                    "match_count": True,
                    "files_searched": 0,
                    "truncated": False,
                    "output": "hi\nthere",
                },
                {
                    "step": 2,
                    "call_id": "c-empty-out",
                    "pattern": "",
                    "path": "",
                    "glob": "",
                    "literal": False,
                    "max_results": False,
                    "status": "ok",
                    "match_count": 0,
                    "files_searched": 0,
                    "truncated": False,
                    "output": "",
                },
                {
                    "step": 3,
                    "call_id": "c-exact",
                    "pattern": "add",
                    "path": "tests/exact.py",
                    "glob": "*.py",
                    "literal": True,
                    "max_results": 30,
                    "status": "failed",
                    "match_count": 1,
                    "files_searched": None,
                    "truncated": True,
                    "output": exact + "\n",
                },
                {
                    "step": 4,
                    "call_id": "c-over",
                    "pattern": "a\n\nb",
                    "path": "p\nq",
                    "glob": None,
                    "literal": "true",
                    "max_results": 1.5,
                    "status": "failed",
                    "match_count": 4,
                    "files_searched": True,
                    "truncated": "false",
                    "output": over,
                },
                {
                    "step": 5,
                    "call_id": "c-spaces",
                    "pattern": "  pat  ",
                    "path": "  tests  ",
                    "glob": "  *.py  ",
                    "literal": True,
                    "max_results": 0,
                    "status": "ok",
                    "match_count": 0,
                    "files_searched": 8,
                    "truncated": False,
                    "output": spaced,
                },
                {
                    "step": -1,
                    "call_id": "c-glob",
                    "pattern": "p",
                    "path": "dir",
                    "glob": "a\nb",
                    "literal": False,
                    "max_results": -5,
                    "status": "unpaired",
                    "match_count": 2,
                    "truncated": False,
                    "output": None,
                },
                {
                    "step": 6,
                    "call_id": " ",
                    "pattern": "\n",
                    "path": "\n",
                    "status": "",
                    "match_count": 0,
                    "files_searched": 1,
                    "truncated": True,
                    "output": "你好",
                },
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "search calls=0 ok=0 failed=0 unpaired=0\n"
        "\n"
        "step=? call_id=(none) status=\n"
        "  pattern: (none)\n"
        "  path: (none)\n"
        "\n"
        "step=1 call_id=(none) status=ok max_results=2\n"
        "  pattern: find me\n"
        "  path: src/a.py\n"
        "  output: hi there\n"
        "\n"
        "step=2 call_id=c-empty-out status=ok\n"
        "  pattern: \n"
        "  path: \n"
        "  glob: \n"
        "  literal: false\n"
        "  result: matches=0 files_searched=0 truncated=false\n"
        "  output:\n"
        "\n"
        "step=3 call_id=c-exact status=failed max_results=30\n"
        "  pattern: add\n"
        "  path: tests/exact.py\n"
        "  glob: *.py\n"
        "  literal: true\n"
        "  result: matches=1 truncated=true\n"
        f"  output: {exact}\n"
        "\n"
        "step=4 call_id=c-over status=failed\n"
        "  pattern:\n"
        "    a\n"
        "    \n"
        "    b\n"
        "  path:\n"
        "    p\n"
        "    q\n"
        "  result: matches=4\n"
        f"  output: {'y' * 117}...\n"
        "\n"
        "step=5 call_id=c-spaces status=ok max_results=0\n"
        "  pattern:   pat  \n"
        "  path:   tests  \n"
        "  glob:   *.py  \n"
        "  literal: true\n"
        "  result: matches=0 files_searched=8 truncated=false\n"
        "  output:       \n"
        "\n"
        "step=-1 call_id=c-glob status=unpaired max_results=-5\n"
        "  pattern: p\n"
        "  path: dir\n"
        "  glob:\n"
        "    a\n"
        "    b\n"
        "  literal: false\n"
        "  result: matches=2 truncated=false\n"
        "\n"
        "step=6 call_id=  status=\n"
        "  pattern:\n"
        "    \n"
        "    \n"
        "  path:\n"
        "    \n"
        "    \n"
        "  result: matches=0 files_searched=1 truncated=true\n"
        "  output: 你好\n"
    )
    over_block = skipped.split("call_id=c-over", 1)[1].split("call_id=c-spaces", 1)[0]
    assert f"{'y' * 117}..." in over_block
    assert "y" * 118 not in over_block
    assert "result:" not in skipped.split("status=\n", 1)[1].split("call_id=(none) status=ok", 1)[0]
    assert "matches=0" not in skipped.split("status=\n", 1)[1].split("max_results=2", 1)[0]
    assert "files_searched=0" not in skipped.split("max_results=2", 1)[1].split("c-empty-out", 1)[0]

def _lint_row(
    step,
    call_id,
    path,
    status,
    lint_status,
    files,
    issues,
    truncated,
    output,
) -> dict:
    return {
        "step": step,
        "call_id": call_id,
        "path": path,
        "status": status,
        "lint_status": lint_status,
        "files": files,
        "issues": issues,
        "truncated": truncated,
        "output": output,
    }


def test_session_lint_lists_lint_python_calls_in_log_order(tmp_path: Path, monkeypatch) -> None:
    import ast
    import os

    import dm_agent.tools.lint_python as lint_mod

    monkeypatch.chdir(tmp_path)
    real_parse = ast.parse
    real_walk = os.walk

    def boom(*args, **kwargs):
        raise AssertionError("session_lint must not run lint_python")

    monkeypatch.setattr(lint_mod, "lint_python", boom)
    monkeypatch.setattr("subprocess.run", boom)
    monkeypatch.setattr("subprocess.Popen", boom)
    monkeypatch.setattr(os, "walk", boom)
    monkeypatch.setattr(ast, "parse", boom)

    note = "note: stopped after 200 files"
    clean = "status: ok\nfiles: 2\nissues: 0\n"
    findings = (
        "status: fail\n"
        "files: 1\n"
        "issues: 1\n"
        "app.py:3:1: bare-except: bare except swallows all exceptions\n"
        "app.py:4:1: debug-call: breakpoint() or pdb.set_trace() left in source"
    )
    empty_tree = (
        "status: ok\n"
        "files: 0\n"
        "issues: 0\n"
        "No Python files found.\n"
        + note
    )
    truncated = (
        "status: fail\n"
        "files: 200\n"
        "issues: 1\n"
        f"{note}\n"
        "pkg/a.py:1:1: syntax-error: invalid syntax"
    )
    note_late = (
        "status: fail\n"
        "files: 1\n"
        "issues: 1\n"
        "app.py:1:1: syntax-error: invalid syntax\n"
        + note
    )
    early = "status: ok\nfiles: 5\nissues: 0"
    numeric = "status: ok\nfiles: 3\nissues: 0\nnot a bool"
    dropped_header = (
        "status: ok\n"
        "files: 9\n"
        "issues: 0\n"
        "FIRST-HEADER-SHOULD-DROP"
    )
    kept_then_dropped = (
        "status: fail\n"
        "files: 7\n"
        "issues: 7\n"
        "kept-then-dropped"
    )
    long_output = (
        "status: fail\n"
        "files: 1\n"
        "issues: 1\n"
        "app.py:1:1: syntax-error: " + ("x" * 130)
    )
    shared = "status: ok\nfiles: 8\nissues: 0\nshared-out"
    none_path_out = "status: ok\nfiles: 1\nissues: 0"
    header_fail = (
        "status: fail\n"
        "files: 1\n"
        "issues: 3\n"
        "a.py:1:1: bare-except: msg"
    )
    header_ok = "status: ok\nfiles: 4\nissues: 0"
    token = "status: FAIL\nfiles: 0\nissues: 0"
    copied = "status: ok \nfiles: 1\nissues: 0"
    bodycount = (
        "status: fail\n"
        "files: 1\n"
        "issues: 1\n"
        "files: 99\n"
        "issues: 99\n"
        "app.py:1:1: bare-except: bare except swallows all exceptions\n"
        "app.py:2:1: debug-call: left behind"
    )
    zeros = "status: ok\nfiles: 0\nissues: 0"
    blank = "status: \nfiles: 0\nissues: 0"
    trunc0 = f"status: ok\nfiles: 0\nissues: 0\n{note}"
    buried = "report\nstatus: ok\nfiles: 1\nissues: 0\n"
    malformed = "status: ok\nfiles: 1 file\nissues: 0\n"
    prose = "bare-except in app.py and status: fail files: 1 issues: 1"
    refused = "Refused: path is outside the workspace"
    only_note = note
    none = (None, None, None, None)
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        {"step": 26, "kind": "tool_result", "call_id": "c-early", "ok": True, "output": early},
        _call(1, "lint_python", "c-ok", {"path": "src/你好.py"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-ok", "ok": True, "output": clean},
        _call(1, "read_file", "c-read", {"path": "a.py"}),
        _ok(1, "c-read"),
        _call(1, "run_shell", "c-shell", {"command": "echo SHOULD-NOT-LIST"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-shell", "ok": True, "output": clean},
        _call(1, "run_pytest", "c-py", {"path": "tests"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-py", "ok": False, "output": findings},
        _call(1, "search", "c-search", {"pattern": "SHOULD-NOT-SEARCH", "path": "src"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-search", "ok": True, "output": clean},
        _call(1, "edit_file", "c-edit", {"path": "a.py", "old": "a", "new": "b"}),
        _call(1, "write_file", "c-write", {"path": "notes/out.txt", "content": "x"}),
        _call(2, "lint_python", "c-findings", {"path": "app.py"}),
        {"step": 2, "kind": "tool_result", "call_id": "c-findings", "ok": False, "output": findings},
        _call(3, "lint_python", "c-empty-tree", {"path": "empty"}),
        {"step": 3, "kind": "tool_result", "call_id": "c-empty-tree", "ok": True, "output": empty_tree},
        _call(4, "lint_python", "c-trunc", {"path": "pkg"}),
        {"step": 4, "kind": "tool_result", "call_id": "c-trunc", "ok": False, "output": truncated},
        _call(5, "lint_python", "c-note-late", {"path": "late.py"}),
        {"step": 5, "kind": "tool_result", "call_id": "c-note-late", "ok": False, "output": note_late},
        _call(6, "lint_python", "c-refused", {"path": "../secret"}),
        {"step": 6, "kind": "tool_result", "call_id": "c-refused", "ok": False, "output": refused},
        _call(7, "lint_python", "c-validate", {"path": 1}),
        {
            "step": 7,
            "kind": "tool_result",
            "call_id": "c-validate",
            "ok": False,
            "output": "path must be a string",
        },
        _call(8, "lint_python", "c-notfound", {"path": "missing.py"}),
        {
            "step": 8,
            "kind": "tool_result",
            "call_id": "c-notfound",
            "ok": False,
            "output": "Path not found: missing.py",
        },
        _call(9, "lint_python", "c-notpy", {"path": "notes.txt"}),
        {
            "step": 9,
            "kind": "tool_result",
            "call_id": "c-notpy",
            "ok": False,
            "output": "Not a Python file: notes.txt",
        },
        _call(10, "lint_python", "c-prose", {"path": "app.py"}),
        {"step": 10, "kind": "tool_result", "call_id": "c-prose", "ok": False, "output": prose},
        _call(11, "lint_python", "c-buried", {"path": "buried.py"}),
        {"step": 11, "kind": "tool_result", "call_id": "c-buried", "ok": True, "output": buried},
        _call(12, "lint_python", "c-malformed", {"path": "bad.py"}),
        {"step": 12, "kind": "tool_result", "call_id": "c-malformed", "ok": True, "output": malformed},
        _call(13, "lint_python", "c-num", {"path": "num.py"}),
        {"step": 13, "kind": "tool_result", "call_id": "c-num", "ok": 1, "output": numeric},
        _call(14, "lint_python", "c-flip", {"path": "flip.py"}),
        {"step": 14, "kind": "tool_result", "call_id": "c-flip", "ok": True, "output": dropped_header},
        {"step": 14, "kind": "tool_result", "call_id": "c-flip", "ok": False, "output": "second failed"},
        {"step": 15, "kind": "tool_call", "tool": "lint_python", "arguments": {"path": "pwd.py"}},
        _call(15, "lint_python", "", {"path": "ls.py"}),
        {"step": 15, "kind": "tool_result", "call_id": "", "ok": True, "output": "ignored-empty-id"},
        {
            "step": 16,
            "kind": "tool_call",
            "tool": "lint_python",
            "call_id": 7,
            "arguments": {"path": "true.py"},
        },
        {
            "step": 16,
            "kind": "tool_result",
            "call_id": 7,
            "ok": True,
            "output": "status: ok\nfiles: 1\nissues: 0",
        },
        {
            "step": True,
            "kind": "tool_call",
            "tool": "lint_python",
            "call_id": "c-list",
            "arguments": ["app.py"],
        },
        _call(17, "lint_python", "c-empty", {"path": ""}),
        {"step": 17, "kind": "tool_result", "call_id": "c-empty", "ok": True, "output": ""},
        _call(18, "lint_python", "c-space", {"path": "  "}),
        {"step": 18, "kind": "tool_result", "call_id": "c-space", "ok": True, "output": "ok"},
        _call(19, "lint_python", "c-bad", {"path": ["app.py"]}),
        {"step": 19, "kind": "tool_result", "call_id": "c-bad", "ok": False, "output": ["nope"]},
        {"step": 20, "kind": "tool_call", "tool": "lint_python", "call_id": "c-no-args"},
        {"step": 20, "kind": "tool_result", "call_id": "c-no-args", "ok": False},
        _call(21, "lint_python", "c-omit", {}),
        {"step": 21, "kind": "tool_result", "call_id": "c-omit", "ok": True, "output": "ran"},
        _call(22, "lint_python", "c-none-path", {"path": None}),
        {"step": 22, "kind": "tool_result", "call_id": "c-none-path", "ok": True, "output": none_path_out},
        _call(23, "lint_python", "c-dot", {"path": "."}),
        {"step": 23, "kind": "tool_result", "call_id": "c-dot", "ok": True, "output": "dot"},
        _call(24, "lint_python", "c-long", {"path": "a\nb"}),
        {"step": 24, "kind": "tool_result", "call_id": "c-long", "ok": False, "output": long_output},
        {
            "step": 24,
            "kind": "tool_call",
            "tool": "lint_python ",
            "call_id": "c-space-name",
            "arguments": {"path": "ignored-space"},
        },
        {
            "step": 24,
            "kind": "tool_call",
            "tool": "Lint_Python",
            "call_id": "c-case",
            "arguments": {"path": "ignored-case"},
        },
        {
            "step": 24,
            "kind": "tool_call",
            "tool": None,
            "call_id": "c-none-tool",
            "arguments": {"path": "ignored-none"},
        },
        {
            "step": 24,
            "kind": "tool_result",
            "tool": "lint_python",
            "call_id": "c-ghost",
            "ok": False,
            "output": "status: ghosted\nfiles: 9\nissues: 9\n",
        },
        {"step": 24, "kind": "error", "content": "boom"},
        {"step": 24, "kind": "final", "content": "done"},
        {"step": 24, "kind": "thought", "content": "nope"},
        _call(25, "lint_python", "c-shared", {"path": "first.py"}),
        _call(25, "lint_python", "c-shared", {"path": "second.py"}),
        {"step": 25, "kind": "tool_result", "call_id": "c-shared", "ok": True, "output": shared},
        _call(26, "lint_python", "c-early", {"path": "early.py"}),
        _call(27, "lint_python", "c-drop", {"path": "drop.py"}),
        {
            "step": 27,
            "kind": "tool_result",
            "call_id": "c-drop",
            "ok": False,
            "output": kept_then_dropped,
        },
        {"step": 27, "kind": "tool_result", "call_id": "c-drop", "ok": True, "output": 5},
        _call(28, "lint_python", " ", {"path": "space.py"}),
        {"step": 28, "kind": "tool_result", "call_id": " ", "ok": False, "output": "id kept"},
        _call(29, "lint_python", "c-nl", {"path": "\n"}),
        _call(0, "lint_python", "c-zero", {"path": "zero.py"}),
        {"step": 0, "kind": "tool_result", "call_id": "c-zero", "ok": True, "output": "zero"},
        _call(-1, "lint_python", "c-neg", {"path": "neg.py"}),
        {"step": -1, "kind": "tool_result", "call_id": "c-neg", "ok": True, "output": "neg"},
        {
            "step": 1.5,
            "kind": "tool_call",
            "tool": "lint_python",
            "call_id": "c-float-step",
            "arguments": {"path": "f.py"},
        },
        _call(30, "lint_python", "c-words", {"path": "ghost.py"}),
        {
            "step": 30,
            "kind": "tool_result",
            "call_id": "c-words",
            "ok": True,
            "output": "Path not found: ghost",
        },
        _call(31, "lint_python", "c-header-fail", {"path": "mismatch.py"}),
        {"step": 31, "kind": "tool_result", "call_id": "c-header-fail", "ok": True, "output": header_fail},
        _call(32, "lint_python", "c-header-ok", {"path": "mismatch-ok.py"}),
        {"step": 32, "kind": "tool_result", "call_id": "c-header-ok", "ok": False, "output": header_ok},
        _call(33, "lint_python", "c-token", {"path": "token.py"}),
        {"step": 33, "kind": "tool_result", "call_id": "c-token", "ok": True, "output": token},
        _call(34, "lint_python", "c-copy", {"path": "copy.py"}),
        {"step": 34, "kind": "tool_result", "call_id": "c-copy", "ok": True, "output": copied},
        _call(35, "lint_python", "c-bodycount", {"path": "body.py"}),
        {"step": 35, "kind": "tool_result", "call_id": "c-bodycount", "ok": False, "output": bodycount},
        _call(36, "lint_python", "c-only-note", {"path": "note.py"}),
        {"step": 36, "kind": "tool_result", "call_id": "c-only-note", "ok": False, "output": only_note},
        _call(37, "lint_python", "c-zeros", {"path": "zeros.py"}),
        {"step": 37, "kind": "tool_result", "call_id": "c-zeros", "ok": True, "output": zeros},
        _call(38, "lint_python", "c-failword", {"path": "word.py"}),
        {"step": 38, "kind": "tool_result", "call_id": "c-failword", "ok": True, "output": "status: fail"},
        _call(39, "lint_python", "c-blank", {"path": "blank.py"}),
        {"step": 39, "kind": "tool_result", "call_id": "c-blank", "ok": True, "output": blank},
        _call(40, "lint_python", "c-trunc0", {"path": "trunc0"}),
        {"step": 40, "kind": "tool_result", "call_id": "c-trunc0", "ok": True, "output": trunc0},
    ]
    expected_calls = [
        _lint_row(1, "c-ok", "src/你好.py", "ok", "ok", 2, 0, False, clean),
        _lint_row(2, "c-findings", "app.py", "failed", "fail", 1, 1, False, findings),
        _lint_row(3, "c-empty-tree", "empty", "ok", "ok", 0, 0, False, empty_tree),
        _lint_row(4, "c-trunc", "pkg", "failed", "fail", 200, 1, True, truncated),
        _lint_row(5, "c-note-late", "late.py", "failed", "fail", 1, 1, False, note_late),
        _lint_row(6, "c-refused", "../secret", "failed", *none, refused),
        _lint_row(7, "c-validate", None, "failed", *none, "path must be a string"),
        _lint_row(8, "c-notfound", "missing.py", "failed", *none, "Path not found: missing.py"),
        _lint_row(9, "c-notpy", "notes.txt", "failed", *none, "Not a Python file: notes.txt"),
        _lint_row(10, "c-prose", "app.py", "failed", *none, prose),
        _lint_row(11, "c-buried", "buried.py", "ok", *none, buried),
        _lint_row(12, "c-malformed", "bad.py", "ok", *none, malformed),
        _lint_row(13, "c-num", "num.py", "failed", "ok", 3, 0, False, numeric),
        _lint_row(14, "c-flip", "flip.py", "failed", *none, "second failed"),
        _lint_row(15, None, "pwd.py", "unpaired", *none, None),
        _lint_row(15, None, "ls.py", "unpaired", *none, None),
        _lint_row(16, None, "true.py", "unpaired", *none, None),
        _lint_row(None, "c-list", None, "unpaired", *none, None),
        _lint_row(17, "c-empty", "", "ok", *none, ""),
        _lint_row(18, "c-space", "  ", "ok", *none, "ok"),
        _lint_row(19, "c-bad", None, "failed", *none, None),
        _lint_row(20, "c-no-args", None, "failed", *none, None),
        _lint_row(21, "c-omit", None, "ok", *none, "ran"),
        _lint_row(22, "c-none-path", None, "ok", "ok", 1, 0, False, none_path_out),
        _lint_row(23, "c-dot", ".", "ok", *none, "dot"),
        _lint_row(24, "c-long", "a\nb", "failed", "fail", 1, 1, False, long_output),
        _lint_row(25, "c-shared", "first.py", "ok", "ok", 8, 0, False, shared),
        _lint_row(25, "c-shared", "second.py", "ok", "ok", 8, 0, False, shared),
        _lint_row(26, "c-early", "early.py", "ok", "ok", 5, 0, False, early),
        _lint_row(27, "c-drop", "drop.py", "ok", *none, None),
        _lint_row(28, " ", "space.py", "failed", *none, "id kept"),
        _lint_row(29, "c-nl", "\n", "unpaired", *none, None),
        _lint_row(0, "c-zero", "zero.py", "ok", *none, "zero"),
        _lint_row(-1, "c-neg", "neg.py", "ok", *none, "neg"),
        _lint_row(None, "c-float-step", "f.py", "unpaired", *none, None),
        _lint_row(30, "c-words", "ghost.py", "ok", *none, "Path not found: ghost"),
        _lint_row(31, "c-header-fail", "mismatch.py", "ok", "fail", 1, 3, False, header_fail),
        _lint_row(32, "c-header-ok", "mismatch-ok.py", "failed", "ok", 4, 0, False, header_ok),
        _lint_row(33, "c-token", "token.py", "ok", "FAIL", 0, 0, False, token),
        _lint_row(34, "c-copy", "copy.py", "ok", "ok ", 1, 0, False, copied),
        _lint_row(35, "c-bodycount", "body.py", "failed", "fail", 1, 1, False, bodycount),
        _lint_row(36, "c-only-note", "note.py", "failed", *none, only_note),
        _lint_row(37, "c-zeros", "zeros.py", "ok", "ok", 0, 0, False, zeros),
        _lint_row(38, "c-failword", "word.py", "ok", *none, "status: fail"),
        _lint_row(39, "c-blank", "blank.py", "ok", "", 0, 0, False, blank),
        _lint_row(40, "c-trunc0", "trunc0", "ok", "ok", 0, 0, True, trunc0),
    ]
    try:
        payload = session_lint(events)
    finally:
        monkeypatch.setattr(os, "walk", real_walk)
        monkeypatch.setattr(ast, "parse", real_parse)
    n_ok = sum(row["status"] == "ok" for row in expected_calls)
    n_failed = sum(row["status"] == "failed" for row in expected_calls)
    n_unpaired = sum(row["status"] == "unpaired" for row in expected_calls)
    assert list(payload) == ["session_id", "n", "n_ok", "n_failed", "n_unpaired", "calls"]
    assert payload == {
        "session_id": "sess-1",
        "n": len(expected_calls),
        "n_ok": n_ok,
        "n_failed": n_failed,
        "n_unpaired": n_unpaired,
        "calls": expected_calls,
    }
    assert payload["n_ok"] + payload["n_failed"] + payload["n_unpaired"] == payload["n"]
    keys = [
        "step",
        "call_id",
        "path",
        "status",
        "lint_status",
        "files",
        "issues",
        "truncated",
        "output",
    ]
    for call in payload["calls"]:
        assert list(call) == keys
        assert call["status"] in {"ok", "failed", "unpaired"}
    paths = [call["path"] for call in payload["calls"]]
    assert "src/你好.py" in paths
    assert "" in paths
    assert "  " in paths
    assert "a\nb" in paths
    assert "." in paths
    assert paths.count(None) >= 1
    assert "ignored-space" not in paths
    assert "ignored-case" not in paths
    assert "ignored-none" not in paths
    assert "notes/out.txt" not in paths
    assert "SHOULD-NOT-LIST" not in paths
    ids = [call["call_id"] for call in payload["calls"]]
    assert "c-shell" not in ids
    assert "c-py" not in ids
    assert "c-search" not in ids
    assert "c-read" not in ids
    assert "c-ghost" not in ids
    assert "c-space-name" not in ids
    assert "c-case" not in ids
    outputs = [call["output"] for call in payload["calls"]]
    joined = "".join(item or "" for item in outputs)
    assert "FIRST-HEADER-SHOULD-DROP" not in joined
    assert "kept-then-dropped" not in joined
    assert "ignored-empty-id" not in joined
    assert "ghosted" not in joined
    assert "SHOULD-NOT-LIST" not in joined
    assert findings in outputs
    findings_row = next(call for call in payload["calls"] if call["call_id"] == "c-findings")
    assert findings_row["status"] == "failed"
    assert findings_row["lint_status"] == "fail"
    assert findings_row["files"] == 1
    assert findings_row["issues"] == 1
    assert findings_row["output"].count("bare-except") == 1
    assert findings_row["output"].count("debug-call") == 1
    body = next(call for call in payload["calls"] if call["call_id"] == "c-bodycount")
    assert body["files"] == 1
    assert body["issues"] == 1
    assert body["truncated"] is False
    assert "files: 99" in body["output"]
    buried_row = next(call for call in payload["calls"] if call["call_id"] == "c-buried")
    assert buried_row["status"] == "ok"
    assert buried_row["lint_status"] is None
    assert buried_row["files"] is None
    assert buried_row["issues"] is None
    assert buried_row["truncated"] is None
    prose_row = next(call for call in payload["calls"] if call["call_id"] == "c-prose")
    assert prose_row["status"] == "failed"
    assert prose_row["lint_status"] is None
    assert prose_row["files"] is None
    assert "bare-except" in prose_row["output"]
    words = next(call for call in payload["calls"] if call["call_id"] == "c-words")
    assert words["status"] == "ok"
    assert words["lint_status"] is None
    assert "Path not found" in words["output"]
    header_fail_row = next(call for call in payload["calls"] if call["call_id"] == "c-header-fail")
    assert header_fail_row["status"] == "ok"
    assert header_fail_row["lint_status"] == "fail"
    header_ok_row = next(call for call in payload["calls"] if call["call_id"] == "c-header-ok")
    assert header_ok_row["status"] == "failed"
    assert header_ok_row["lint_status"] == "ok"
    assert header_ok_row["files"] == 4
    assert header_ok_row["issues"] == 0
    zeros_row = next(call for call in payload["calls"] if call["call_id"] == "c-zeros")
    assert zeros_row["files"] == 0
    assert zeros_row["issues"] == 0
    assert zeros_row["truncated"] is False
    empty_tree_row = next(call for call in payload["calls"] if call["call_id"] == "c-empty-tree")
    assert empty_tree_row["files"] == 0
    assert empty_tree_row["issues"] == 0
    assert empty_tree_row["truncated"] is False
    assert "No Python files found." in empty_tree_row["output"]
    trunc_row = next(call for call in payload["calls"] if call["call_id"] == "c-trunc")
    assert trunc_row["truncated"] is True
    assert trunc_row["files"] == 200
    assert trunc_row["issues"] == 1
    late_row = next(call for call in payload["calls"] if call["call_id"] == "c-note-late")
    assert late_row["truncated"] is False
    assert note in late_row["output"]
    trunc0_row = next(call for call in payload["calls"] if call["call_id"] == "c-trunc0")
    assert trunc0_row["files"] == 0
    assert trunc0_row["issues"] == 0
    assert trunc0_row["truncated"] is True
    omit_row = next(call for call in payload["calls"] if call["call_id"] == "c-omit")
    assert omit_row["path"] is None
    none_path_row = next(call for call in payload["calls"] if call["call_id"] == "c-none-path")
    assert none_path_row["path"] is None
    assert none_path_row["lint_status"] == "ok"
    dot_row = next(call for call in payload["calls"] if call["call_id"] == "c-dot")
    assert dot_row["path"] == "."
    assert next(call for call in payload["calls"] if call["call_id"] == "c-empty")["path"] == ""
    assert next(call for call in payload["calls"] if call["call_id"] == "c-empty")["output"] == ""
    assert next(call for call in payload["calls"] if call["call_id"] == "c-space")["path"] == "  "
    assert next(call for call in payload["calls"] if call["call_id"] == " ")["call_id"] == " "
    assert next(call for call in payload["calls"] if call["call_id"] == "c-copy")["lint_status"] == "ok "
    assert next(call for call in payload["calls"] if call["call_id"] == "c-token")["lint_status"] == "FAIL"
    assert next(call for call in payload["calls"] if call["call_id"] == "c-blank")["lint_status"] == ""
    assert next(call for call in payload["calls"] if call["call_id"] == "c-failword")["status"] == "ok"
    assert next(call for call in payload["calls"] if call["call_id"] == "c-failword")["lint_status"] is None
    assert next(call for call in payload["calls"] if call["call_id"] == "c-drop")["output"] is None
    assert next(call for call in payload["calls"] if call["call_id"] == "c-num")["status"] == "failed"
    assert next(call for call in payload["calls"] if call["call_id"] == "c-num")["files"] == 3
    validate = next(call for call in payload["calls"] if call["call_id"] == "c-validate")
    assert validate["path"] is None
    assert validate["output"] == "path must be a string"
    assert validate["files"] is None
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "app.py").exists()
    assert not (tmp_path / "notes").exists()

    text = format_lint(payload)
    assert text.startswith(
        f"session sess-1\nlint calls={payload['n']} ok={payload['n_ok']} "
        f"failed={payload['n_failed']} unpaired={payload['n_unpaired']}\n"
    )
    assert text.endswith("\n")
    assert not text.endswith("\n\n")

    def block(call_id: str) -> str:
        marker = f"call_id={call_id} "
        start = text.index(marker)
        line_start = text.rfind("\n", 0, start) + 1
        rest = text[line_start:]
        end = rest.find("\n\n")
        if end == -1:
            return rest[:-1] if rest.endswith("\n") else rest
        return rest[:end]

    assert block("c-ok") == (
        "step=1 call_id=c-ok status=ok\n"
        "  path: src/你好.py\n"
        "  result: ok files=2 issues=0 truncated=false\n"
        "  output: status: ok files: 2 issues: 0"
    )
    assert block("c-findings") == (
        "step=2 call_id=c-findings status=failed\n"
        "  path: app.py\n"
        "  result: fail files=1 issues=1 truncated=false\n"
        "  output: status: fail files: 1 issues: 1 "
        "app.py:3:1: bare-except: bare except swallows all exceptions "
        "app.py:4:1: debug-call: ..."
    )
    assert block("c-empty-tree") == (
        "step=3 call_id=c-empty-tree status=ok\n"
        "  path: empty\n"
        "  result: ok files=0 issues=0 truncated=false\n"
        "  output: status: ok files: 0 issues: 0 No Python files found. "
        "note: stopped after 200 files"
    )
    assert block("c-trunc") == (
        "step=4 call_id=c-trunc status=failed\n"
        "  path: pkg\n"
        "  result: fail files=200 issues=1 truncated=true\n"
        "  output: status: fail files: 200 issues: 1 note: stopped after 200 files "
        "pkg/a.py:1:1: syntax-error: invalid syntax"
    )
    assert "result:" not in block("c-buried")
    assert "result:" not in block("c-refused")
    assert "result:" not in block("c-validate")
    assert block("c-validate") == (
        "step=7 call_id=c-validate status=failed\n"
        "  path: (none)\n"
        "  output: path must be a string"
    )
    assert block("c-notpy") == (
        "step=9 call_id=c-notpy status=failed\n"
        "  path: notes.txt\n"
        "  output: Not a Python file: notes.txt"
    )
    long_preview = (
        "status: fail files: 1 issues: 1 app.py:1:1: syntax-error: " + ("x" * 59) + "..."
    )
    assert block("c-long") == (
        "step=24 call_id=c-long status=failed\n"
        "  path:\n"
        "    a\n"
        "    b\n"
        "  result: fail files=1 issues=1 truncated=false\n"
        f"  output: {long_preview}"
    )
    assert long_output not in text
    assert ("x" * 60) not in text
    assert block("c-none-path") == (
        "step=22 call_id=c-none-path status=ok\n"
        "  path: (none)\n"
        "  result: ok files=1 issues=0 truncated=false\n"
        "  output: status: ok files: 1 issues: 0"
    )
    assert block("c-omit") == (
        "step=21 call_id=c-omit status=ok\n"
        "  path: (none)\n"
        "  output: ran"
    )
    assert block("c-empty") == "step=17 call_id=c-empty status=ok\n  path: \n  output:"
    assert block("c-nl") == "step=29 call_id=c-nl status=unpaired\n  path:\n    \n    "
    assert block("c-list") == "step=? call_id=c-list status=unpaired\n  path: (none)"
    assert block("c-zero") == "step=0 call_id=c-zero status=ok\n  path: zero.py\n  output: zero"
    assert block("c-neg") == "step=-1 call_id=c-neg status=ok\n  path: neg.py\n  output: neg"
    assert block("c-header-fail") == (
        "step=31 call_id=c-header-fail status=ok\n"
        "  path: mismatch.py\n"
        "  result: fail files=1 issues=3 truncated=false\n"
        "  output: status: fail files: 1 issues: 3 a.py:1:1: bare-except: msg"
    )
    assert block("c-trunc0") == (
        "step=40 call_id=c-trunc0 status=ok\n"
        "  path: trunc0\n"
        "  result: ok files=0 issues=0 truncated=true\n"
        "  output: status: ok files: 0 issues: 0 note: stopped after 200 files"
    )
    assert block("c-blank") == (
        "step=39 call_id=c-blank status=ok\n"
        "  path: blank.py\n"
        "  result:  files=0 issues=0 truncated=false\n"
        "  output: status:  files: 0 issues: 0"
    )
    assert (
        "step=28 call_id=  status=failed\n"
        "  path: space.py\n"
        "  output: id kept"
    ) in text
    assert "SHOULD-NOT-LIST" not in text
    assert "SHOULD-NOT-SEARCH" not in text
    assert "ghosted" not in text
    assert "ignored-space" not in text
    assert "FIRST-HEADER-SHOULD-DROP" not in text
    assert "你好" in text
    assert "truncated=true" in text
    assert "truncated=false" in text
    assert "result: fail files=1 issues=1 truncated=false" in text


def test_session_lint_empty_events_and_format() -> None:
    assert session_lint([]) == {
        "session_id": "",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_lint(session_lint([])) == (
        "session (unknown)\nlint calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_lint({"session_id": "s", "calls": []}) == (
        "session s\nlint calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_lint({"session_id": "s", "calls": None}) == (
        "session s\nlint calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_lint({}) == "session (unknown)\nlint calls=0 ok=0 failed=0 unpaired=0\n"
    assert format_lint({"session_id": ""}) == (
        "session (unknown)\nlint calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_lint({"session_id": 12}) == (
        "session (unknown)\nlint calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_lint(None) == (  # type: ignore[arg-type]
        "session (unknown)\nlint calls=0 ok=0 failed=0 unpaired=0\n"
    )
    fallback = session_lint(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {
        "session_id": "from-stem",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_lint(fallback) == (
        "session from-stem\nlint calls=0 ok=0 failed=0 unpaired=0\n"
    )
    logged = session_lint(
        [
            {
                "session_id": "",
                "kind": "tool_call",
                "tool": "lint_python",
                "call_id": "c",
                "arguments": {"path": "你好.py"},
            },
            {"session_id": "later", "kind": "final", "step": 2, "content": "done"},
        ],
        session_id="from-stem",
    )
    assert logged["session_id"] == "later"
    assert logged["n"] == 1
    assert logged["n_unpaired"] == 1
    assert logged["calls"] == [
        _lint_row(None, "c", "你好.py", "unpaired", None, None, None, None, None)
    ]
    exact = "y" * 120
    over = "y" * 121
    spaced = "   \n  "
    skipped = format_lint(
        {
            "session_id": "s",
            "n": True,
            "n_ok": "1",
            "n_failed": None,
            "n_unpaired": 1.5,
            "calls": [
                None,
                "lint_python",
                {
                    "step": None,
                    "call_id": None,
                    "path": None,
                    "status": None,
                    "lint_status": None,
                    "files": 0,
                    "issues": 0,
                    "truncated": False,
                    "output": None,
                },
                {
                    "step": 1,
                    "call_id": "",
                    "path": "src/a.py",
                    "status": "ok",
                    "lint_status": None,
                    "files": 0,
                    "issues": 0,
                    "truncated": False,
                    "output": "hi\nthere",
                },
                {
                    "step": 2,
                    "call_id": "c-empty-out",
                    "path": "",
                    "status": "ok",
                    "lint_status": "ok",
                    "files": 0,
                    "issues": 0,
                    "truncated": False,
                    "output": "",
                },
                {
                    "step": 3,
                    "call_id": "c-exact",
                    "path": "tests/exact.py",
                    "status": "failed",
                    "lint_status": "fail",
                    "files": 1,
                    "issues": 2,
                    "truncated": True,
                    "output": exact + "\n",
                },
                {
                    "step": 4,
                    "call_id": "c-over",
                    "path": "a\n\nb",
                    "status": "failed",
                    "lint_status": "fail",
                    "files": True,
                    "issues": 1,
                    "truncated": "false",
                    "output": over,
                },
                {
                    "step": 5,
                    "call_id": "c-spaces",
                    "path": "  tests  ",
                    "status": "ok",
                    "lint_status": "",
                    "files": 0,
                    "issues": 0,
                    "truncated": False,
                    "output": spaced,
                },
                {
                    "step": 6,
                    "call_id": "c-plain",
                    "path": "p",
                    "status": "ok",
                    "lint_status": 3,
                    "files": 1,
                    "issues": 1,
                    "truncated": True,
                    "output": 5,
                },
                {
                    "step": -1,
                    "call_id": "c-trunc-false",
                    "path": "dir",
                    "status": "unpaired",
                    "lint_status": "ok",
                    "files": 2,
                    "issues": 0,
                    "truncated": False,
                    "output": None,
                },
                {
                    "step": 7,
                    "call_id": " ",
                    "path": "\n",
                    "status": "",
                    "lint_status": "fail",
                    "files": 0,
                    "issues": 1,
                    "truncated": True,
                    "output": "你好",
                },
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "lint calls=0 ok=0 failed=0 unpaired=0\n"
        "\n"
        "step=? call_id=(none) status=\n"
        "  path: (none)\n"
        "\n"
        "step=1 call_id=(none) status=ok\n"
        "  path: src/a.py\n"
        "  output: hi there\n"
        "\n"
        "step=2 call_id=c-empty-out status=ok\n"
        "  path: \n"
        "  result: ok files=0 issues=0 truncated=false\n"
        "  output:\n"
        "\n"
        "step=3 call_id=c-exact status=failed\n"
        "  path: tests/exact.py\n"
        "  result: fail files=1 issues=2 truncated=true\n"
        f"  output: {exact}\n"
        "\n"
        "step=4 call_id=c-over status=failed\n"
        "  path:\n"
        "    a\n"
        "    \n"
        "    b\n"
        "  result: fail issues=1\n"
        f"  output: {'y' * 117}...\n"
        "\n"
        "step=5 call_id=c-spaces status=ok\n"
        "  path:   tests  \n"
        "  result:  files=0 issues=0 truncated=false\n"
        "  output:       \n"
        "\n"
        "step=6 call_id=c-plain status=ok\n"
        "  path: p\n"
        "\n"
        "step=-1 call_id=c-trunc-false status=unpaired\n"
        "  path: dir\n"
        "  result: ok files=2 issues=0 truncated=false\n"
        "\n"
        "step=7 call_id=  status=\n"
        "  path:\n"
        "    \n"
        "    \n"
        "  result: fail files=0 issues=1 truncated=true\n"
        "  output: 你好\n"
    )
    over_block = skipped.split("call_id=c-over", 1)[1].split("call_id=c-spaces", 1)[0]
    assert f"{'y' * 117}..." in over_block
    assert "y" * 118 not in over_block
    assert "result:" not in skipped.split("status=\n", 1)[1].split("call_id=(none) status=ok", 1)[0]
    assert "files=0" not in skipped.split("status=\n", 1)[1].split("call_id=(none) status=ok", 1)[0]
    assert "result:" not in skipped.split("call_id=c-plain", 1)[1].split("call_id=c-trunc-false", 1)[0]
    assert "truncated=true" in skipped
    assert "truncated=false" in skipped


def _reads_row(
    step,
    call_id,
    path,
    offset,
    limit,
    status,
    start_line,
    end_line,
    total_lines,
    truncated,
    output,
) -> dict:
    return {
        "step": step,
        "call_id": call_id,
        "path": path,
        "offset": offset,
        "limit": limit,
        "status": status,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "truncated": truncated,
        "output": output,
    }


def test_session_reads_lists_read_file_calls_in_log_order(tmp_path: Path, monkeypatch) -> None:
    import ast
    import os

    import dm_agent.tools.files as files_mod

    monkeypatch.chdir(tmp_path)
    real_parse = ast.parse
    real_walk = os.walk
    real_read_bytes = Path.read_bytes

    def boom(*args, **kwargs):
        raise AssertionError("session_reads must not run read_file")

    def _reads_frame() -> bool:
        import traceback

        for frame in traceback.extract_stack():
            path = frame.filename.replace("\\", "/")
            if path.endswith("dm_agent/tools/files.py"):
                return True
            if frame.name in {
                "session_reads",
                "_parse_reads_header",
                "_read_header_range",
                "_read_more_lines_note",
            }:
                return True
        return False

    def guarded_parse(*args, **kwargs):
        if _reads_frame():
            raise AssertionError("session_reads must not parse Python")
        return real_parse(*args, **kwargs)

    def guarded_walk(*args, **kwargs):
        if _reads_frame():
            raise AssertionError("session_reads must not walk the workspace")
        return real_walk(*args, **kwargs)

    def guarded_read_bytes(self, *args, **kwargs):
        if _reads_frame():
            raise AssertionError("session_reads must not read the workspace file")
        return real_read_bytes(self, *args, **kwargs)

    monkeypatch.setattr(files_mod, "read_file", boom)
    monkeypatch.setattr("subprocess.run", boom)
    monkeypatch.setattr("subprocess.Popen", boom)
    monkeypatch.setattr(os, "walk", guarded_walk)
    monkeypatch.setattr(ast, "parse", guarded_parse)
    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)

    normal = (
        "src/你好.py  lines 1-2 of 2\n"
        "     1|def add(a, b):\n"
        "     2|    return a - b"
    )
    empty_file = "notes/空.txt  lines 0-0 of 0\n<empty>"
    truncated = (
        "pkg/a.py  lines 10-11 of 40\n"
        "    10|alpha\n"
        "    11|beta\n"
        "...[29 more lines; raise offset or limit]"
    )
    note_in_body = (
        "body.py  lines 1-1 of 1\n"
        "     1|...[3 more lines; raise offset or limit]"
    )
    note_middle = (
        "mid.py  lines 1-1 of 5\n"
        "...[4 more lines; raise offset or limit]\n"
        "     1|x"
    )
    mix = (
        "mix.py  lines 1-1 of 8\n"
        "     1|...[99 more lines; raise offset or limit]\n"
        "...[3 more lines; raise offset or limit]"
    )
    buried = "report\nsrc/a.py  lines 1-2 of 2\n     1|x"
    one_space = "one.py lines 1-2 of 2\n     1|x"
    trailing_word = "extra.py  lines 1-2 of 2 extra"
    malformed_note = (
        "note.py  lines 1-1 of 3\n"
        "...[x more lines; raise offset or limit]"
    )
    zeros_header = "zeros.py  lines 0-0 of 0"
    leading_zeros = "pad.py  lines 01-02 of 03"
    explicit = "def.py  lines 1-400 of 400\n     1|x"
    none_path_out = "none.py  lines 2-2 of 4\n     2|y"
    early = "early.py  lines 5-5 of 9\n     5|early"
    numeric = "num.py  lines 3-3 of 3\n     3|n"
    shared = "shared.py  lines 8-8 of 8\n     8|s"
    header_fail = "mismatch.py  lines 1-1 of 1\n     1|x"
    embedded = "weird  lines 9-9 of 9  lines 1-2 of 3\n     1|x"
    three_spaces = "three.py   lines 1-2 of 2"
    note_trailing_nl = (
        "nlnote.py  lines 1-1 of 4\n"
        "     1|z\n"
        "...[3 more lines; raise offset or limit]\n"
    )
    long_output = "a.py  lines 1-1 of 1\n     1|" + ("x" * 130)
    not_a_file = "Not a file: missing.py"
    bad_range = "offset and limit must be >= 1"
    binary = "Refusing to read binary file: data.bin"
    past_end = "a.py has 2 lines; offset 10 is past the end"
    refused = "Refused: path is outside the workspace"
    large = (
        "File is larger than 2MB. Read a smaller range with offset and limit, or use search."
    )
    none = (None, None, None, None)
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        {"step": 36, "kind": "tool_result", "call_id": "c-early", "ok": True, "output": early},
        _call(1, "read_file", "c-ok", {"path": "src/你好.py", "offset": 1, "limit": 2}),
        {"step": 1, "kind": "tool_result", "call_id": "c-ok", "ok": True, "output": normal},
        _call(1, "write_file", "c-write", {"path": "notes/out.txt", "content": "x"}),
        _call(1, "edit_file", "c-edit", {"path": "a.py", "old": "a", "new": "b"}),
        _call(1, "list_dir", "c-list-dir", {"path": "src"}),
        _call(1, "search", "c-search", {"pattern": "SHOULD-NOT-SEARCH", "path": "src"}),
        _call(1, "lint_python", "c-lint", {"path": "app.py"}),
        _call(1, "run_pytest", "c-py", {"path": "tests"}),
        _call(1, "run_shell", "c-shell", {"command": "echo SHOULD-NOT-LIST"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-shell", "ok": True, "output": normal},
        _call(3, "read_file", "c-empty-file", {"path": "notes/空.txt"}),
        {"step": 3, "kind": "tool_result", "call_id": "c-empty-file", "ok": True, "output": empty_file},
        _call(4, "read_file", "c-trunc", {"path": "pkg/a.py", "offset": 10, "limit": 2}),
        {"step": 4, "kind": "tool_result", "call_id": "c-trunc", "ok": True, "output": truncated},
        _call(5, "read_file", "c-notfile", {"path": "missing.py"}),
        {"step": 5, "kind": "tool_result", "call_id": "c-notfile", "ok": False, "output": not_a_file},
        _call(6, "read_file", "c-range", {"path": "a.py", "offset": 0, "limit": 0}),
        {"step": 6, "kind": "tool_result", "call_id": "c-range", "ok": False, "output": bad_range},
        _call(7, "read_file", "c-binary", {"path": "data.bin", "offset": True, "limit": False}),
        {"step": 7, "kind": "tool_result", "call_id": "c-binary", "ok": False, "output": binary},
        _call(8, "read_file", "c-past", {"path": "a.py", "offset": 10, "limit": 1.5}),
        {"step": 8, "kind": "tool_result", "call_id": "c-past", "ok": False, "output": past_end},
        _call(9, "read_file", "c-refused", {"path": "../secret"}),
        {"step": 9, "kind": "tool_result", "call_id": "c-refused", "ok": False, "output": refused},
        _call(10, "read_file", "c-open", {"path": "open.py", "offset": 5, "limit": 5}),
        _call(11, "read_file", "c-body", {"path": "body.py"}),
        {"step": 11, "kind": "tool_result", "call_id": "c-body", "ok": True, "output": note_in_body},
        _call(12, "read_file", "c-middle", {"path": "mid.py"}),
        {"step": 12, "kind": "tool_result", "call_id": "c-middle", "ok": True, "output": note_middle},
        _call(13, "read_file", "c-mix", {"path": "mix.py"}),
        {"step": 13, "kind": "tool_result", "call_id": "c-mix", "ok": True, "output": mix},
        _call(14, "read_file", "c-buried", {"path": "buried.py"}),
        {"step": 14, "kind": "tool_result", "call_id": "c-buried", "ok": True, "output": buried},
        _call(15, "read_file", "c-onespace", {"path": "one.py"}),
        {"step": 15, "kind": "tool_result", "call_id": "c-onespace", "ok": True, "output": one_space},
        _call(16, "read_file", "c-extra", {"path": "extra.py"}),
        {"step": 16, "kind": "tool_result", "call_id": "c-extra", "ok": True, "output": trailing_word},
        _call(17, "read_file", "c-badnote", {"path": "note.py"}),
        {"step": 17, "kind": "tool_result", "call_id": "c-badnote", "ok": True, "output": malformed_note},
        _call(18, "read_file", "c-zeros", {"path": "zeros.py"}),
        {"step": 18, "kind": "tool_result", "call_id": "c-zeros", "ok": True, "output": zeros_header},
        _call(19, "read_file", "c-pad", {"path": "pad.py"}),
        {"step": 19, "kind": "tool_result", "call_id": "c-pad", "ok": True, "output": leading_zeros},
        _call(20, "read_file", "c-stroff", {"path": "str.py", "offset": "1", "limit": "400"}),
        {"step": 20, "kind": "tool_result", "call_id": "c-stroff", "ok": True, "output": "ran"},
        _call(21, "read_file", "c-explicit", {"path": "def.py", "offset": 1, "limit": 400}),
        {"step": 21, "kind": "tool_result", "call_id": "c-explicit", "ok": True, "output": explicit},
        _call(22, "read_file", "c-neg", {"path": "neg.py", "offset": -1, "limit": 0}),
        {"step": 22, "kind": "tool_result", "call_id": "c-neg", "ok": False, "output": bad_range},
        _call(23, "read_file", "c-none-off", {"path": "none.py", "offset": None, "limit": 8}),
        {"step": 23, "kind": "tool_result", "call_id": "c-none-off", "ok": True, "output": none_path_out},
        _call(24, "read_file", "c-space", {"path": "  "}),
        {"step": 24, "kind": "tool_result", "call_id": "c-space", "ok": True, "output": "ok"},
        _call(25, "read_file", "c-empty", {"path": ""}),
        {"step": 25, "kind": "tool_result", "call_id": "c-empty", "ok": True, "output": ""},
        _call(26, "read_file", "c-dot", {"path": "./src/../src/a.py"}),
        {"step": 26, "kind": "tool_result", "call_id": "c-dot", "ok": True, "output": "dot"},
        _call(27, "read_file", "c-long", {"path": "a\nb", "offset": 1, "limit": 1}),
        {"step": 27, "kind": "tool_result", "call_id": "c-long", "ok": False, "output": long_output},
        {
            "step": 27,
            "kind": "tool_call",
            "tool": "read_file ",
            "call_id": "c-space-name",
            "arguments": {"path": "ignored-space"},
        },
        {
            "step": 27,
            "kind": "tool_call",
            "tool": "Read_file",
            "call_id": "c-case",
            "arguments": {"path": "ignored-case"},
        },
        {
            "step": 27,
            "kind": "tool_call",
            "tool": "read",
            "call_id": "c-read",
            "arguments": {"path": "ignored-read"},
        },
        {
            "step": 27,
            "kind": "tool_call",
            "tool": None,
            "call_id": "c-none-tool",
            "arguments": {"path": "ignored-none"},
        },
        _call(28, "read_file", "c-num", {"path": "num.py", "offset": 3, "limit": 3}),
        {"step": 28, "kind": "tool_result", "call_id": "c-num", "ok": 1, "output": numeric},
        _call(29, "read_file", "c-flip", {"path": "flip.py"}),
        {"step": 29, "kind": "tool_result", "call_id": "c-flip", "ok": True, "output": normal},
        {"step": 29, "kind": "tool_result", "call_id": "c-flip", "ok": False, "output": "second failed"},
        {"step": 30, "kind": "tool_call", "tool": "read_file", "arguments": {"path": "pwd.py"}},
        _call(30, "read_file", "", {"path": "ls.py"}),
        {"step": 30, "kind": "tool_result", "call_id": "", "ok": True, "output": "ignored-empty-id"},
        {
            "step": 31,
            "kind": "tool_call",
            "tool": "read_file",
            "call_id": 7,
            "arguments": {"path": "true.py", "offset": 1, "limit": 1},
        },
        {
            "step": True,
            "kind": "tool_call",
            "tool": "read_file",
            "call_id": "c-list",
            "arguments": ["src/a.py"],
        },
        {"step": 32, "kind": "tool_call", "tool": "read_file", "call_id": "c-no-args"},
        {"step": 32, "kind": "tool_result", "call_id": "c-no-args", "ok": False},
        _call(33, "read_file", "c-omit", {}),
        {"step": 33, "kind": "tool_result", "call_id": "c-omit", "ok": True, "output": "ran"},
        _call(34, "read_file", "c-none-path", {"path": None, "limit": 4}),
        {"step": 34, "kind": "tool_result", "call_id": "c-none-path", "ok": True, "output": none_path_out},
        _call(35, "read_file", "c-shared", {"path": "first.py"}),
        _call(35, "read_file", "c-shared", {"path": "second.py", "offset": 8}),
        {"step": 35, "kind": "tool_result", "call_id": "c-shared", "ok": True, "output": shared},
        _call(36, "read_file", "c-early", {"path": "early.py"}),
        _call(37, "read_file", "c-drop", {"path": "drop.py", "offset": 2, "limit": 2}),
        {"step": 37, "kind": "tool_result", "call_id": "c-drop", "ok": False, "output": normal},
        {"step": 37, "kind": "tool_result", "call_id": "c-drop", "ok": True, "output": 5},
        _call(38, "read_file", " ", {"path": "space.py"}),
        {"step": 38, "kind": "tool_result", "call_id": " ", "ok": False, "output": "id kept"},
        _call(0, "read_file", "c-zero", {"path": "zero.py"}),
        {"step": 0, "kind": "tool_result", "call_id": "c-zero", "ok": True, "output": "zero"},
        _call(-1, "read_file", "c-negstep", {"path": "negstep.py"}),
        {"step": -1, "kind": "tool_result", "call_id": "c-negstep", "ok": True, "output": "neg"},
        {
            "step": 1.5,
            "kind": "tool_call",
            "tool": "read_file",
            "call_id": "c-float-step",
            "arguments": {"path": "f.py"},
        },
        _call(39, "read_file", "c-words", {"path": "ghost.py"}),
        {"step": 39, "kind": "tool_result", "call_id": "c-words", "ok": True, "output": "Not a file: ghost"},
        _call(40, "read_file", "c-header-fail", {"path": "mismatch.py", "offset": 1, "limit": 1}),
        {
            "step": 40,
            "kind": "tool_result",
            "call_id": "c-header-fail",
            "ok": False,
            "output": header_fail,
        },
        _call(41, "read_file", "c-embedded", {"path": "weird.py"}),
        {"step": 41, "kind": "tool_result", "call_id": "c-embedded", "ok": True, "output": embedded},
        _call(42, "read_file", "c-three", {"path": "three.py"}),
        {"step": 42, "kind": "tool_result", "call_id": "c-three", "ok": True, "output": three_spaces},
        _call(43, "read_file", "c-large", {"path": "big.bin"}),
        {"step": 43, "kind": "tool_result", "call_id": "c-large", "ok": False, "output": large},
        _call(44, "read_file", "c-nlnote", {"path": "nlnote.py"}),
        {
            "step": 44,
            "kind": "tool_result",
            "call_id": "c-nlnote",
            "ok": True,
            "output": note_trailing_nl,
        },
        {
            "step": 45,
            "kind": "tool_result",
            "tool": "read_file",
            "call_id": "c-ghost",
            "ok": False,
            "output": "src/ghost.py  lines 1-1 of 1\n",
        },
        {"step": 45, "kind": "error", "content": "boom"},
        {"step": 45, "kind": "final", "content": "done"},
        {"step": 45, "kind": "thought", "content": "nope"},
    ]
    expected_calls = [
        _reads_row(1, "c-ok", "src/你好.py", 1, 2, "ok", 1, 2, 2, False, normal),
        _reads_row(3, "c-empty-file", "notes/空.txt", None, None, "ok", 0, 0, 0, False, empty_file),
        _reads_row(4, "c-trunc", "pkg/a.py", 10, 2, "ok", 10, 11, 40, True, truncated),
        _reads_row(5, "c-notfile", "missing.py", None, None, "failed", *none, not_a_file),
        _reads_row(6, "c-range", "a.py", 0, 0, "failed", *none, bad_range),
        _reads_row(7, "c-binary", "data.bin", None, None, "failed", *none, binary),
        _reads_row(8, "c-past", "a.py", 10, None, "failed", *none, past_end),
        _reads_row(9, "c-refused", "../secret", None, None, "failed", *none, refused),
        _reads_row(10, "c-open", "open.py", 5, 5, "unpaired", *none, None),
        _reads_row(11, "c-body", "body.py", None, None, "ok", 1, 1, 1, False, note_in_body),
        _reads_row(12, "c-middle", "mid.py", None, None, "ok", 1, 1, 5, True, note_middle),
        _reads_row(13, "c-mix", "mix.py", None, None, "ok", 1, 1, 8, True, mix),
        _reads_row(14, "c-buried", "buried.py", None, None, "ok", *none, buried),
        _reads_row(15, "c-onespace", "one.py", None, None, "ok", *none, one_space),
        _reads_row(16, "c-extra", "extra.py", None, None, "ok", *none, trailing_word),
        _reads_row(17, "c-badnote", "note.py", None, None, "ok", 1, 1, 3, False, malformed_note),
        _reads_row(18, "c-zeros", "zeros.py", None, None, "ok", 0, 0, 0, False, zeros_header),
        _reads_row(19, "c-pad", "pad.py", None, None, "ok", 1, 2, 3, False, leading_zeros),
        _reads_row(20, "c-stroff", "str.py", None, None, "ok", *none, "ran"),
        _reads_row(21, "c-explicit", "def.py", 1, 400, "ok", 1, 400, 400, False, explicit),
        _reads_row(22, "c-neg", "neg.py", -1, 0, "failed", *none, bad_range),
        _reads_row(23, "c-none-off", "none.py", None, 8, "ok", 2, 2, 4, False, none_path_out),
        _reads_row(24, "c-space", "  ", None, None, "ok", *none, "ok"),
        _reads_row(25, "c-empty", "", None, None, "ok", *none, ""),
        _reads_row(26, "c-dot", "./src/../src/a.py", None, None, "ok", *none, "dot"),
        _reads_row(27, "c-long", "a\nb", 1, 1, "failed", 1, 1, 1, False, long_output),
        _reads_row(28, "c-num", "num.py", 3, 3, "failed", 3, 3, 3, False, numeric),
        _reads_row(29, "c-flip", "flip.py", None, None, "failed", *none, "second failed"),
        _reads_row(30, None, "pwd.py", None, None, "unpaired", *none, None),
        _reads_row(30, None, "ls.py", None, None, "unpaired", *none, None),
        _reads_row(31, None, "true.py", 1, 1, "unpaired", *none, None),
        _reads_row(None, "c-list", None, None, None, "unpaired", *none, None),
        _reads_row(32, "c-no-args", None, None, None, "failed", *none, None),
        _reads_row(33, "c-omit", None, None, None, "ok", *none, "ran"),
        _reads_row(34, "c-none-path", None, None, 4, "ok", 2, 2, 4, False, none_path_out),
        _reads_row(35, "c-shared", "first.py", None, None, "ok", 8, 8, 8, False, shared),
        _reads_row(35, "c-shared", "second.py", 8, None, "ok", 8, 8, 8, False, shared),
        _reads_row(36, "c-early", "early.py", None, None, "ok", 5, 5, 9, False, early),
        _reads_row(37, "c-drop", "drop.py", 2, 2, "ok", *none, None),
        _reads_row(38, " ", "space.py", None, None, "failed", *none, "id kept"),
        _reads_row(0, "c-zero", "zero.py", None, None, "ok", *none, "zero"),
        _reads_row(-1, "c-negstep", "negstep.py", None, None, "ok", *none, "neg"),
        _reads_row(None, "c-float-step", "f.py", None, None, "unpaired", *none, None),
        _reads_row(39, "c-words", "ghost.py", None, None, "ok", *none, "Not a file: ghost"),
        _reads_row(40, "c-header-fail", "mismatch.py", 1, 1, "failed", 1, 1, 1, False, header_fail),
        _reads_row(41, "c-embedded", "weird.py", None, None, "ok", 1, 2, 3, False, embedded),
        _reads_row(42, "c-three", "three.py", None, None, "ok", 1, 2, 2, False, three_spaces),
        _reads_row(43, "c-large", "big.bin", None, None, "failed", *none, large),
        _reads_row(44, "c-nlnote", "nlnote.py", None, None, "ok", 1, 1, 4, True, note_trailing_nl),
    ]
    try:
        payload = session_reads(events)
    finally:
        monkeypatch.setattr(os, "walk", real_walk)
        monkeypatch.setattr(ast, "parse", real_parse)
        monkeypatch.setattr(Path, "read_bytes", real_read_bytes)
    n_ok = sum(row["status"] == "ok" for row in expected_calls)
    n_failed = sum(row["status"] == "failed" for row in expected_calls)
    n_unpaired = sum(row["status"] == "unpaired" for row in expected_calls)
    assert list(payload) == ["session_id", "n", "n_ok", "n_failed", "n_unpaired", "calls"]
    assert payload == {
        "session_id": "sess-1",
        "n": len(expected_calls),
        "n_ok": n_ok,
        "n_failed": n_failed,
        "n_unpaired": n_unpaired,
        "calls": expected_calls,
    }
    assert payload["n_ok"] + payload["n_failed"] + payload["n_unpaired"] == payload["n"]
    keys = [
        "step",
        "call_id",
        "path",
        "offset",
        "limit",
        "status",
        "start_line",
        "end_line",
        "total_lines",
        "truncated",
        "output",
    ]
    for call in payload["calls"]:
        assert list(call) == keys
        assert call["status"] in {"ok", "failed", "unpaired"}
    paths = [call["path"] for call in payload["calls"]]
    assert "src/你好.py" in paths
    assert "../secret" in paths
    assert "./src/../src/a.py" in paths
    assert "" in paths
    assert "  " in paths
    assert "a\nb" in paths
    assert "notes/out.txt" not in paths
    assert "ignored-space" not in paths
    assert "ignored-case" not in paths
    assert "ignored-read" not in paths
    assert "ignored-none" not in paths
    ids = [call["call_id"] for call in payload["calls"]]
    assert "c-write" not in ids
    assert "c-edit" not in ids
    assert "c-list-dir" not in ids
    assert "c-search" not in ids
    assert "c-lint" not in ids
    assert "c-py" not in ids
    assert "c-shell" not in ids
    assert "c-ghost" not in ids
    assert "c-space-name" not in ids
    assert "c-case" not in ids
    assert "c-read" not in ids
    outputs = [call["output"] for call in payload["calls"]]
    joined = "".join(item or "" for item in outputs)
    assert "SHOULD-NOT-LIST" not in joined
    assert "SHOULD-NOT-SEARCH" not in joined
    assert "ignored-empty-id" not in joined
    assert "ghost.py  lines" not in joined
    assert "FIRST-HEADER-SHOULD-DROP" not in joined
    omit = next(call for call in payload["calls"] if call["call_id"] == "c-omit")
    assert omit["path"] is None
    assert omit["offset"] is None
    assert omit["limit"] is None
    assert omit["offset"] != 1
    assert omit["limit"] != 400
    stroff = next(call for call in payload["calls"] if call["call_id"] == "c-stroff")
    assert stroff["offset"] is None
    assert stroff["limit"] is None
    binary_row = next(call for call in payload["calls"] if call["call_id"] == "c-binary")
    assert binary_row["offset"] is None
    assert binary_row["limit"] is None
    past = next(call for call in payload["calls"] if call["call_id"] == "c-past")
    assert past["offset"] == 10
    assert past["limit"] is None
    explicit_row = next(call for call in payload["calls"] if call["call_id"] == "c-explicit")
    assert explicit_row["offset"] == 1
    assert explicit_row["limit"] == 400
    neg = next(call for call in payload["calls"] if call["call_id"] == "c-neg")
    assert neg["offset"] == -1
    assert neg["limit"] == 0
    zeros_row = next(call for call in payload["calls"] if call["call_id"] == "c-zeros")
    assert zeros_row["start_line"] == 0
    assert zeros_row["end_line"] == 0
    assert zeros_row["total_lines"] == 0
    assert zeros_row["truncated"] is False
    empty_row = next(call for call in payload["calls"] if call["call_id"] == "c-empty-file")
    assert empty_row["start_line"] == 0
    assert empty_row["total_lines"] == 0
    assert "<empty>" in empty_row["output"]
    trunc_row = next(call for call in payload["calls"] if call["call_id"] == "c-trunc")
    assert trunc_row["truncated"] is True
    assert trunc_row["start_line"] == 10
    assert trunc_row["end_line"] == 11
    assert trunc_row["total_lines"] == 40
    body = next(call for call in payload["calls"] if call["call_id"] == "c-body")
    assert body["truncated"] is False
    assert body["total_lines"] == 1
    assert "...[3 more lines" in body["output"]
    mix_row = next(call for call in payload["calls"] if call["call_id"] == "c-mix")
    assert mix_row["truncated"] is True
    assert mix_row["total_lines"] == 8
    assert mix_row["end_line"] == 1
    buried_row = next(call for call in payload["calls"] if call["call_id"] == "c-buried")
    assert buried_row["status"] == "ok"
    assert buried_row["start_line"] is None
    assert buried_row["truncated"] is None
    words = next(call for call in payload["calls"] if call["call_id"] == "c-words")
    assert words["status"] == "ok"
    assert words["start_line"] is None
    assert "Not a file" in words["output"]
    header_fail_row = next(call for call in payload["calls"] if call["call_id"] == "c-header-fail")
    assert header_fail_row["status"] == "failed"
    assert header_fail_row["start_line"] == 1
    dot_row = next(call for call in payload["calls"] if call["call_id"] == "c-dot")
    assert dot_row["path"] == "./src/../src/a.py"
    assert next(call for call in payload["calls"] if call["call_id"] == "c-drop")["output"] is None
    assert next(call for call in payload["calls"] if call["call_id"] == " ")["call_id"] == " "
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "src").exists()
    assert not (tmp_path / "pkg").exists()
    assert not (tmp_path / "a.py").exists()

    text = format_reads(payload)
    assert text.startswith(
        f"session sess-1\nreads calls={payload['n']} ok={payload['n_ok']} "
        f"failed={payload['n_failed']} unpaired={payload['n_unpaired']}\n"
    )
    assert text.endswith("\n")
    assert not text.endswith("\n\n")

    def preview(value: str) -> str:
        flat = " ".join(value.splitlines())
        if len(flat) <= 120:
            return flat
        return flat[:117] + "..."

    def block(call_id: str) -> str:
        marker = f"call_id={call_id} "
        start = text.index(marker)
        line_start = text.rfind("\n", 0, start) + 1
        rest = text[line_start:]
        end = rest.find("\n\n")
        if end == -1:
            return rest[:-1] if rest.endswith("\n") else rest
        return rest[:end]

    assert block("c-ok") == (
        "step=1 call_id=c-ok status=ok offset=1 limit=2\n"
        "  path: src/你好.py\n"
        "  result: start_line=1 end_line=2 total_lines=2 truncated=false\n"
        f"  output: {preview(normal)}"
    )
    assert block("c-empty-file") == (
        "step=3 call_id=c-empty-file status=ok\n"
        "  path: notes/空.txt\n"
        "  result: start_line=0 end_line=0 total_lines=0 truncated=false\n"
        f"  output: {preview(empty_file)}"
    )
    assert block("c-trunc") == (
        "step=4 call_id=c-trunc status=ok offset=10 limit=2\n"
        "  path: pkg/a.py\n"
        "  result: start_line=10 end_line=11 total_lines=40 truncated=true\n"
        f"  output: {preview(truncated)}"
    )
    assert "result:" not in block("c-notfile")
    assert "result:" not in block("c-buried")
    assert "result:" not in block("c-refused")
    assert block("c-notfile") == (
        "step=5 call_id=c-notfile status=failed\n"
        "  path: missing.py\n"
        "  output: Not a file: missing.py"
    )
    assert block("c-binary") == (
        "step=7 call_id=c-binary status=failed\n"
        "  path: data.bin\n"
        "  output: Refusing to read binary file: data.bin"
    )
    assert block("c-past") == (
        "step=8 call_id=c-past status=failed offset=10\n"
        "  path: a.py\n"
        "  output: a.py has 2 lines; offset 10 is past the end"
    )
    assert block("c-open") == (
        "step=10 call_id=c-open status=unpaired offset=5 limit=5\n"
        "  path: open.py"
    )
    assert block("c-long") == (
        "step=27 call_id=c-long status=failed offset=1 limit=1\n"
        "  path:\n"
        "    a\n"
        "    b\n"
        "  result: start_line=1 end_line=1 total_lines=1 truncated=false\n"
        f"  output: {preview(long_output)}"
    )
    assert long_output not in text
    assert ("x" * 120) not in text
    assert block("c-empty") == "step=25 call_id=c-empty status=ok\n  path: \n  output:"
    assert block("c-omit") == (
        "step=33 call_id=c-omit status=ok\n"
        "  path: (none)\n"
        "  output: ran"
    )
    assert block("c-list") == "step=? call_id=c-list status=unpaired\n  path: (none)"
    assert block("c-zero") == "step=0 call_id=c-zero status=ok\n  path: zero.py\n  output: zero"
    assert block("c-negstep") == (
        "step=-1 call_id=c-negstep status=ok\n  path: negstep.py\n  output: neg"
    )
    assert block("c-header-fail") == (
        "step=40 call_id=c-header-fail status=failed offset=1 limit=1\n"
        "  path: mismatch.py\n"
        "  result: start_line=1 end_line=1 total_lines=1 truncated=false\n"
        f"  output: {preview(header_fail)}"
    )
    assert block("c-dot") == (
        "step=26 call_id=c-dot status=ok\n"
        "  path: ./src/../src/a.py\n"
        "  output: dot"
    )
    assert (
        "step=38 call_id=  status=failed\n"
        "  path: space.py\n"
        "  output: id kept"
    ) in text
    assert "SHOULD-NOT-LIST" not in text
    assert "SHOULD-NOT-SEARCH" not in text
    assert "ignored-space" not in text
    assert "你好" in text
    assert "truncated=true" in text
    assert "truncated=false" in text
    assert "result: start_line=0 end_line=0 total_lines=0 truncated=false" in text


def test_session_reads_empty_events_and_format() -> None:
    assert session_reads([]) == {
        "session_id": "",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_reads(session_reads([])) == (
        "session (unknown)\nreads calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_reads({"session_id": "s", "calls": []}) == (
        "session s\nreads calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_reads({"session_id": "s", "calls": None}) == (
        "session s\nreads calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_reads({}) == "session (unknown)\nreads calls=0 ok=0 failed=0 unpaired=0\n"
    assert format_reads({"session_id": ""}) == (
        "session (unknown)\nreads calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_reads({"session_id": 12}) == (
        "session (unknown)\nreads calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_reads(None) == (  # type: ignore[arg-type]
        "session (unknown)\nreads calls=0 ok=0 failed=0 unpaired=0\n"
    )
    fallback = session_reads(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {
        "session_id": "from-stem",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_reads(fallback) == (
        "session from-stem\nreads calls=0 ok=0 failed=0 unpaired=0\n"
    )
    logged = session_reads(
        [
            {
                "session_id": "",
                "kind": "tool_call",
                "tool": "read_file",
                "call_id": "c",
                "arguments": {"path": "你好.py"},
            },
            {"session_id": "later", "kind": "final", "step": 2, "content": "done"},
        ],
        session_id="from-stem",
    )
    assert logged["session_id"] == "later"
    assert logged["n"] == 1
    assert logged["n_unpaired"] == 1
    assert logged["calls"] == [
        _reads_row(None, "c", "你好.py", None, None, "unpaired", None, None, None, None, None)
    ]
    exact = "y" * 120
    over = "y" * 121
    spaced = "   \n  "
    skipped = format_reads(
        {
            "session_id": "s",
            "n": True,
            "n_ok": "1",
            "n_failed": None,
            "n_unpaired": 1.5,
            "calls": [
                None,
                "read_file",
                {
                    "step": None,
                    "call_id": None,
                    "path": None,
                    "offset": True,
                    "limit": 1.5,
                    "status": None,
                    "start_line": None,
                    "end_line": None,
                    "total_lines": None,
                    "truncated": None,
                    "output": None,
                },
                {
                    "step": 1,
                    "call_id": "",
                    "path": "src/a.py",
                    "offset": 10,
                    "limit": 20,
                    "status": "ok",
                    "start_line": None,
                    "end_line": 2,
                    "total_lines": 3,
                    "truncated": False,
                    "output": "hi\nthere",
                },
                {
                    "step": 2,
                    "call_id": "c-empty-out",
                    "path": "",
                    "offset": None,
                    "limit": None,
                    "status": "ok",
                    "start_line": 0,
                    "end_line": 0,
                    "total_lines": 0,
                    "truncated": False,
                    "output": "",
                },
                {
                    "step": 3,
                    "call_id": "c-exact",
                    "path": "tests/exact.py",
                    "offset": 1,
                    "limit": None,
                    "status": "failed",
                    "start_line": 1,
                    "end_line": 2,
                    "total_lines": 9,
                    "truncated": True,
                    "output": exact + "\n",
                },
                {
                    "step": 4,
                    "call_id": "c-over",
                    "path": "a\n\nb",
                    "offset": "1",
                    "limit": 400,
                    "status": "failed",
                    "start_line": 1,
                    "end_line": True,
                    "total_lines": 1,
                    "truncated": "false",
                    "output": over,
                },
                {
                    "step": 5,
                    "call_id": "c-spaces",
                    "path": "  tests  ",
                    "offset": 0,
                    "limit": 0,
                    "status": "ok",
                    "start_line": 0,
                    "end_line": 0,
                    "total_lines": 0,
                    "truncated": False,
                    "output": spaced,
                },
                {
                    "step": 6,
                    "call_id": "c-plain",
                    "path": "p",
                    "offset": None,
                    "limit": False,
                    "status": "ok",
                    "start_line": True,
                    "end_line": 1,
                    "total_lines": 1,
                    "truncated": True,
                    "output": 5,
                },
                {
                    "step": -1,
                    "call_id": "c-trunc-false",
                    "path": "dir",
                    "offset": -3,
                    "limit": None,
                    "status": "unpaired",
                    "start_line": 2,
                    "end_line": 2,
                    "total_lines": 8,
                    "truncated": False,
                    "output": None,
                },
                {
                    "step": 7,
                    "call_id": " ",
                    "path": "\n",
                    "offset": None,
                    "limit": 9,
                    "status": "",
                    "start_line": 1,
                    "end_line": 1,
                    "total_lines": 4,
                    "truncated": True,
                    "output": "你好",
                },
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "reads calls=0 ok=0 failed=0 unpaired=0\n"
        "\n"
        "step=? call_id=(none) status=\n"
        "  path: (none)\n"
        "\n"
        "step=1 call_id=(none) status=ok offset=10 limit=20\n"
        "  path: src/a.py\n"
        "  output: hi there\n"
        "\n"
        "step=2 call_id=c-empty-out status=ok\n"
        "  path: \n"
        "  result: start_line=0 end_line=0 total_lines=0 truncated=false\n"
        "  output:\n"
        "\n"
        "step=3 call_id=c-exact status=failed offset=1\n"
        "  path: tests/exact.py\n"
        "  result: start_line=1 end_line=2 total_lines=9 truncated=true\n"
        f"  output: {exact}\n"
        "\n"
        "step=4 call_id=c-over status=failed limit=400\n"
        "  path:\n"
        "    a\n"
        "    \n"
        "    b\n"
        "  result: start_line=1 total_lines=1\n"
        f"  output: {'y' * 117}...\n"
        "\n"
        "step=5 call_id=c-spaces status=ok offset=0 limit=0\n"
        "  path:   tests  \n"
        "  result: start_line=0 end_line=0 total_lines=0 truncated=false\n"
        "  output: " + (" " * 6) + "\n"
        "\n"
        "step=6 call_id=c-plain status=ok\n"
        "  path: p\n"
        "\n"
        "step=-1 call_id=c-trunc-false status=unpaired offset=-3\n"
        "  path: dir\n"
        "  result: start_line=2 end_line=2 total_lines=8 truncated=false\n"
        "\n"
        "step=7 call_id=  status= limit=9\n"
        "  path:\n"
        "    \n"
        "    \n"
        "  result: start_line=1 end_line=1 total_lines=4 truncated=true\n"
        "  output: 你好\n"
    )
    over_block = skipped.split("call_id=c-over", 1)[1].split("call_id=c-spaces", 1)[0]
    assert f"{'y' * 117}..." in over_block
    assert "y" * 118 not in over_block
    assert "result:" not in skipped.split("status=\n", 1)[1].split("call_id=(none) status=ok", 1)[0]
    assert "offset=" not in skipped.split("status=\n", 1)[1].split("call_id=(none) status=ok", 1)[0]
    assert "result:" not in skipped.split("call_id=c-plain", 1)[1].split("call_id=c-trunc-false", 1)[0]
    assert "truncated=true" in skipped
    assert "truncated=false" in skipped


def _dirs_row(
    step,
    call_id,
    path,
    max_entries,
    status,
    entries,
    truncated,
    output,
) -> dict:
    return {
        "step": step,
        "call_id": call_id,
        "path": path,
        "max_entries": max_entries,
        "status": status,
        "entries": entries,
        "truncated": truncated,
        "output": output,
    }


def test_session_dirs_lists_list_dir_calls_in_log_order(tmp_path: Path, monkeypatch) -> None:
    import os

    import dm_agent.tools.files as files_mod

    monkeypatch.chdir(tmp_path)
    real_walk = os.walk
    real_iterdir = Path.iterdir
    real_is_dir = Path.is_dir

    def boom(*args, **kwargs):
        raise AssertionError("session_dirs must not run list_dir")

    def _dirs_frame() -> bool:
        import traceback

        for frame in traceback.extract_stack():
            path = frame.filename.replace("\\", "/")
            if path.endswith("dm_agent/tools/files.py"):
                return True
            if frame.name in {
                "session_dirs",
                "_parse_dirs_header",
                "_dir_header_count",
                "_dir_more_entries_note",
            }:
                return True
        return False

    def guarded_walk(*args, **kwargs):
        if _dirs_frame():
            raise AssertionError("session_dirs must not walk the workspace")
        return real_walk(*args, **kwargs)

    def guarded_iterdir(self, *args, **kwargs):
        if _dirs_frame():
            raise AssertionError("session_dirs must not list the workspace")
        return real_iterdir(self, *args, **kwargs)

    def guarded_is_dir(self, *args, **kwargs):
        if _dirs_frame():
            raise AssertionError("session_dirs must not stat the workspace")
        return real_is_dir(self, *args, **kwargs)

    monkeypatch.setattr(files_mod, "list_dir", boom)
    monkeypatch.setattr("subprocess.run", boom)
    monkeypatch.setattr("subprocess.Popen", boom)
    monkeypatch.setattr(os, "walk", guarded_walk)
    monkeypatch.setattr(Path, "iterdir", guarded_iterdir)
    monkeypatch.setattr(Path, "is_dir", guarded_is_dir)

    normal = "src/你好  2 entries\nsrc/  dir\nREADME.md  file  12B"
    empty_dir = "notes/空  0 entries"
    truncated = "pkg  5 entries\na/  dir\n...[3 more entries]"
    note_in_row = "body  1 entries\nreadme  ...[3 more entries]  file  4B"
    note_middle = "mid  4 entries\n...[2 more entries]\na/  dir"
    mix = "mix  8 entries\nname  ...[99 more entries]  file  1B\n...[3 more entries]"
    buried = "report\nsrc  3 entries\na/  dir"
    one_space = "one 3 entries"
    trailing_word = "extra  2 entries extra"
    malformed_note = "note  3 entries\n...[x more entries]"
    zeros_header = "zeros  0 entries"
    leading_zeros = "pad  01 entries"
    explicit = "def  4 entries\na/  dir\nb  file  1B\nc  file  2B\nd/  dir"
    none_path_out = "listed  2 entries\na/  dir"
    early = "early  5 entries\na/  dir"
    numeric = "num  3 entries\na/  dir"
    shared = "shared  8 entries\na/  dir"
    header_fail = "mismatch  1 entries\na/  dir"
    three_spaces = "three   2 entries"
    note_trailing_nl = "nl  4 entries\na/  dir\n...[1 more entries]\n"
    float_out = "a  3 entries\nb/  dir"
    long_output = "a  1 entries\n" + ("x" * 130)
    not_a_dir = "Not a directory: missing.py"
    bad_type = "path must be a string"
    bad_max = "max_entries must be >= 1"
    refused = "Refused: path is outside the workspace"
    none = (None, None)
    events = [
        {"session_id": "sess-1", "step": 0, "kind": "session_start", "task": "audit"},
        {"step": 35, "kind": "tool_result", "call_id": "c-early", "ok": True, "output": early},
        _call(1, "list_dir", "c-ok", {"path": "src/你好", "max_entries": 50}),
        {"step": 1, "kind": "tool_result", "call_id": "c-ok", "ok": True, "output": normal},
        _call(1, "read_file", "c-read", {"path": "a.py", "offset": 1, "limit": 2}),
        _call(1, "write_file", "c-write", {"path": "notes/out.txt", "content": "x"}),
        _call(1, "edit_file", "c-edit", {"path": "a.py", "old": "a", "new": "b"}),
        _call(1, "search", "c-search", {"pattern": "SHOULD-NOT-SEARCH", "path": "src"}),
        _call(1, "lint_python", "c-lint", {"path": "app.py"}),
        _call(1, "run_pytest", "c-py", {"path": "tests"}),
        _call(1, "run_shell", "c-shell", {"command": "echo SHOULD-NOT-LIST"}),
        {"step": 1, "kind": "tool_result", "call_id": "c-shell", "ok": True, "output": normal},
        _call(3, "list_dir", "c-empty", {"path": "notes/空"}),
        {"step": 3, "kind": "tool_result", "call_id": "c-empty", "ok": True, "output": empty_dir},
        _call(4, "list_dir", "c-trunc", {"path": "pkg", "max_entries": 2}),
        {"step": 4, "kind": "tool_result", "call_id": "c-trunc", "ok": True, "output": truncated},
        _call(5, "list_dir", "c-notdir", {"path": "missing.py", "max_entries": True}),
        {"step": 5, "kind": "tool_result", "call_id": "c-notdir", "ok": False, "output": not_a_dir},
        _call(6, "list_dir", "c-type", {"path": 12}),
        {"step": 6, "kind": "tool_result", "call_id": "c-type", "ok": False, "output": bad_type},
        _call(7, "list_dir", "c-max", {"path": "src", "max_entries": 0}),
        {"step": 7, "kind": "tool_result", "call_id": "c-max", "ok": False, "output": bad_max},
        _call(8, "list_dir", "c-refused", {"path": "../secret"}),
        {"step": 8, "kind": "tool_result", "call_id": "c-refused", "ok": False, "output": refused},
        _call(9, "list_dir", "c-open", {"path": "open", "max_entries": 5}),
        _call(10, "list_dir", "c-body", {"path": "body"}),
        {"step": 10, "kind": "tool_result", "call_id": "c-body", "ok": True, "output": note_in_row},
        _call(11, "list_dir", "c-middle", {"path": "mid"}),
        {"step": 11, "kind": "tool_result", "call_id": "c-middle", "ok": True, "output": note_middle},
        _call(12, "list_dir", "c-mix", {"path": "mix"}),
        {"step": 12, "kind": "tool_result", "call_id": "c-mix", "ok": True, "output": mix},
        _call(13, "list_dir", "c-buried", {"path": "buried"}),
        {"step": 13, "kind": "tool_result", "call_id": "c-buried", "ok": True, "output": buried},
        _call(14, "list_dir", "c-onespace", {"path": "one"}),
        {"step": 14, "kind": "tool_result", "call_id": "c-onespace", "ok": True, "output": one_space},
        _call(15, "list_dir", "c-extra", {"path": "extra"}),
        {"step": 15, "kind": "tool_result", "call_id": "c-extra", "ok": True, "output": trailing_word},
        _call(16, "list_dir", "c-badnote", {"path": "note"}),
        {"step": 16, "kind": "tool_result", "call_id": "c-badnote", "ok": True, "output": malformed_note},
        _call(17, "list_dir", "c-zeros", {"path": "zeros"}),
        {"step": 17, "kind": "tool_result", "call_id": "c-zeros", "ok": True, "output": zeros_header},
        _call(18, "list_dir", "c-pad", {"path": "pad"}),
        {"step": 18, "kind": "tool_result", "call_id": "c-pad", "ok": True, "output": leading_zeros},
        _call(19, "list_dir", "c-strmax", {"path": "str", "max_entries": "200"}),
        {"step": 19, "kind": "tool_result", "call_id": "c-strmax", "ok": True, "output": "ran"},
        _call(20, "list_dir", "c-explicit", {"path": "def", "max_entries": 200}),
        {"step": 20, "kind": "tool_result", "call_id": "c-explicit", "ok": True, "output": explicit},
        _call(21, "list_dir", "c-neg", {"path": "neg", "max_entries": -1}),
        {"step": 21, "kind": "tool_result", "call_id": "c-neg", "ok": False, "output": bad_max},
        _call(22, "list_dir", "c-none-path", {"path": None, "max_entries": 4}),
        {"step": 22, "kind": "tool_result", "call_id": "c-none-path", "ok": True, "output": none_path_out},
        _call(23, "list_dir", "c-space", {"path": "  "}),
        {"step": 23, "kind": "tool_result", "call_id": "c-space", "ok": True, "output": "ok"},
        _call(24, "list_dir", "c-empty-path", {"path": ""}),
        {"step": 24, "kind": "tool_result", "call_id": "c-empty-path", "ok": True, "output": ""},
        _call(25, "list_dir", "c-dot", {"path": "./src/../src"}),
        {"step": 25, "kind": "tool_result", "call_id": "c-dot", "ok": True, "output": "dot"},
        _call(26, "list_dir", "c-long", {"path": "a\nb", "max_entries": 1}),
        {"step": 26, "kind": "tool_result", "call_id": "c-long", "ok": False, "output": long_output},
        {
            "step": 26,
            "kind": "tool_call",
            "tool": "list_dir ",
            "call_id": "c-space-name",
            "arguments": {"path": "ignored-space"},
        },
        {
            "step": 26,
            "kind": "tool_call",
            "tool": "List_dir",
            "call_id": "c-case",
            "arguments": {"path": "ignored-case"},
        },
        {
            "step": 26,
            "kind": "tool_call",
            "tool": "listdir",
            "call_id": "c-listdir",
            "arguments": {"path": "ignored-listdir"},
        },
        {
            "step": 26,
            "kind": "tool_call",
            "tool": None,
            "call_id": "c-none-tool",
            "arguments": {"path": "ignored-none"},
        },
        _call(27, "list_dir", "c-float", {"path": "a", "max_entries": 1.5}),
        {"step": 27, "kind": "tool_result", "call_id": "c-float", "ok": True, "output": float_out},
        _call(28, "list_dir", "c-num", {"path": "num", "max_entries": 3}),
        {"step": 28, "kind": "tool_result", "call_id": "c-num", "ok": 1, "output": numeric},
        _call(29, "list_dir", "c-flip", {"path": "flip"}),
        {"step": 29, "kind": "tool_result", "call_id": "c-flip", "ok": True, "output": normal},
        {"step": 29, "kind": "tool_result", "call_id": "c-flip", "ok": False, "output": "second failed"},
        {"step": 30, "kind": "tool_call", "tool": "list_dir", "arguments": {"path": "pwd"}},
        _call(30, "list_dir", "", {"path": "ls"}),
        {"step": 30, "kind": "tool_result", "call_id": "", "ok": True, "output": "ignored-empty-id"},
        {
            "step": 31,
            "kind": "tool_call",
            "tool": "list_dir",
            "call_id": 7,
            "arguments": {"path": "true.py", "max_entries": 1},
        },
        {
            "step": True,
            "kind": "tool_call",
            "tool": "list_dir",
            "call_id": "c-list",
            "arguments": ["src"],
        },
        {"step": 32, "kind": "tool_call", "tool": "list_dir", "call_id": "c-no-args"},
        {"step": 32, "kind": "tool_result", "call_id": "c-no-args", "ok": False},
        _call(33, "list_dir", "c-omit", {}),
        {"step": 33, "kind": "tool_result", "call_id": "c-omit", "ok": True, "output": "ran"},
        _call(34, "list_dir", "c-shared", {"path": "first.py"}),
        _call(34, "list_dir", "c-shared", {"path": "second.py", "max_entries": 8}),
        {"step": 34, "kind": "tool_result", "call_id": "c-shared", "ok": True, "output": shared},
        _call(35, "list_dir", "c-early", {"path": "early"}),
        _call(36, "list_dir", "c-drop", {"path": "drop", "max_entries": 2}),
        {"step": 36, "kind": "tool_result", "call_id": "c-drop", "ok": False, "output": normal},
        {"step": 36, "kind": "tool_result", "call_id": "c-drop", "ok": True, "output": 5},
        _call(37, "list_dir", " ", {"path": "space.py"}),
        {"step": 37, "kind": "tool_result", "call_id": " ", "ok": False, "output": "id kept"},
        _call(0, "list_dir", "c-zero", {"path": "zero"}),
        {"step": 0, "kind": "tool_result", "call_id": "c-zero", "ok": True, "output": "zero"},
        _call(-1, "list_dir", "c-negstep", {"path": "negstep"}),
        {"step": -1, "kind": "tool_result", "call_id": "c-negstep", "ok": True, "output": "neg"},
        {
            "step": 1.5,
            "kind": "tool_call",
            "tool": "list_dir",
            "call_id": "c-float-step",
            "arguments": {"path": "f"},
        },
        _call(38, "list_dir", "c-words", {"path": "ghost"}),
        {
            "step": 38,
            "kind": "tool_result",
            "call_id": "c-words",
            "ok": True,
            "output": "Not a directory: ghost",
        },
        _call(39, "list_dir", "c-header-fail", {"path": "mismatch", "max_entries": 1}),
        {
            "step": 39,
            "kind": "tool_result",
            "call_id": "c-header-fail",
            "ok": False,
            "output": header_fail,
        },
        _call(40, "list_dir", "c-three", {"path": "three"}),
        {"step": 40, "kind": "tool_result", "call_id": "c-three", "ok": True, "output": three_spaces},
        _call(41, "list_dir", "c-nlnote", {"path": "nl"}),
        {
            "step": 41,
            "kind": "tool_result",
            "call_id": "c-nlnote",
            "ok": True,
            "output": note_trailing_nl,
        },
        {
            "step": 42,
            "kind": "tool_result",
            "tool": "list_dir",
            "call_id": "c-ghost",
            "ok": False,
            "output": "ghost  1 entries\n",
        },
        {"step": 42, "kind": "error", "content": "boom"},
        {"step": 42, "kind": "final", "content": "done"},
        {"step": 42, "kind": "thought", "content": "nope"},
    ]
    expected_calls = [
        _dirs_row(1, "c-ok", "src/你好", 50, "ok", 2, False, normal),
        _dirs_row(3, "c-empty", "notes/空", None, "ok", 0, False, empty_dir),
        _dirs_row(4, "c-trunc", "pkg", 2, "ok", 5, True, truncated),
        _dirs_row(5, "c-notdir", "missing.py", None, "failed", *none, not_a_dir),
        _dirs_row(6, "c-type", None, None, "failed", *none, bad_type),
        _dirs_row(7, "c-max", "src", 0, "failed", *none, bad_max),
        _dirs_row(8, "c-refused", "../secret", None, "failed", *none, refused),
        _dirs_row(9, "c-open", "open", 5, "unpaired", *none, None),
        _dirs_row(10, "c-body", "body", None, "ok", 1, False, note_in_row),
        _dirs_row(11, "c-middle", "mid", None, "ok", 4, True, note_middle),
        _dirs_row(12, "c-mix", "mix", None, "ok", 8, True, mix),
        _dirs_row(13, "c-buried", "buried", None, "ok", *none, buried),
        _dirs_row(14, "c-onespace", "one", None, "ok", *none, one_space),
        _dirs_row(15, "c-extra", "extra", None, "ok", *none, trailing_word),
        _dirs_row(16, "c-badnote", "note", None, "ok", 3, False, malformed_note),
        _dirs_row(17, "c-zeros", "zeros", None, "ok", 0, False, zeros_header),
        _dirs_row(18, "c-pad", "pad", None, "ok", 1, False, leading_zeros),
        _dirs_row(19, "c-strmax", "str", None, "ok", *none, "ran"),
        _dirs_row(20, "c-explicit", "def", 200, "ok", 4, False, explicit),
        _dirs_row(21, "c-neg", "neg", -1, "failed", *none, bad_max),
        _dirs_row(22, "c-none-path", None, 4, "ok", 2, False, none_path_out),
        _dirs_row(23, "c-space", "  ", None, "ok", *none, "ok"),
        _dirs_row(24, "c-empty-path", "", None, "ok", *none, ""),
        _dirs_row(25, "c-dot", "./src/../src", None, "ok", *none, "dot"),
        _dirs_row(26, "c-long", "a\nb", 1, "failed", 1, False, long_output),
        _dirs_row(27, "c-float", "a", None, "ok", 3, False, float_out),
        _dirs_row(28, "c-num", "num", 3, "failed", 3, False, numeric),
        _dirs_row(29, "c-flip", "flip", None, "failed", *none, "second failed"),
        _dirs_row(30, None, "pwd", None, "unpaired", *none, None),
        _dirs_row(30, None, "ls", None, "unpaired", *none, None),
        _dirs_row(31, None, "true.py", 1, "unpaired", *none, None),
        _dirs_row(None, "c-list", None, None, "unpaired", *none, None),
        _dirs_row(32, "c-no-args", None, None, "failed", *none, None),
        _dirs_row(33, "c-omit", None, None, "ok", *none, "ran"),
        _dirs_row(34, "c-shared", "first.py", None, "ok", 8, False, shared),
        _dirs_row(34, "c-shared", "second.py", 8, "ok", 8, False, shared),
        _dirs_row(35, "c-early", "early", None, "ok", 5, False, early),
        _dirs_row(36, "c-drop", "drop", 2, "ok", *none, None),
        _dirs_row(37, " ", "space.py", None, "failed", *none, "id kept"),
        _dirs_row(0, "c-zero", "zero", None, "ok", *none, "zero"),
        _dirs_row(-1, "c-negstep", "negstep", None, "ok", *none, "neg"),
        _dirs_row(None, "c-float-step", "f", None, "unpaired", *none, None),
        _dirs_row(38, "c-words", "ghost", None, "ok", *none, "Not a directory: ghost"),
        _dirs_row(39, "c-header-fail", "mismatch", 1, "failed", 1, False, header_fail),
        _dirs_row(40, "c-three", "three", None, "ok", 2, False, three_spaces),
        _dirs_row(41, "c-nlnote", "nl", None, "ok", 4, True, note_trailing_nl),
    ]
    try:
        payload = session_dirs(events)
    finally:
        monkeypatch.setattr(os, "walk", real_walk)
        monkeypatch.setattr(Path, "iterdir", real_iterdir)
        monkeypatch.setattr(Path, "is_dir", real_is_dir)
    n_ok = sum(row["status"] == "ok" for row in expected_calls)
    n_failed = sum(row["status"] == "failed" for row in expected_calls)
    n_unpaired = sum(row["status"] == "unpaired" for row in expected_calls)
    assert list(payload) == ["session_id", "n", "n_ok", "n_failed", "n_unpaired", "calls"]
    assert payload == {
        "session_id": "sess-1",
        "n": len(expected_calls),
        "n_ok": n_ok,
        "n_failed": n_failed,
        "n_unpaired": n_unpaired,
        "calls": expected_calls,
    }
    assert payload["n_ok"] + payload["n_failed"] + payload["n_unpaired"] == payload["n"]
    keys = [
        "step",
        "call_id",
        "path",
        "max_entries",
        "status",
        "entries",
        "truncated",
        "output",
    ]
    for call in payload["calls"]:
        assert list(call) == keys
        assert call["status"] in {"ok", "failed", "unpaired"}
        assert "kind" not in call
    ids = [call["call_id"] for call in payload["calls"]]
    assert "c-read" not in ids
    assert "c-write" not in ids
    assert "c-edit" not in ids
    assert "c-search" not in ids
    assert "c-lint" not in ids
    assert "c-py" not in ids
    assert "c-shell" not in ids
    assert "c-ghost" not in ids
    assert "c-space-name" not in ids
    assert "c-case" not in ids
    assert "c-listdir" not in ids
    assert "c-none-tool" not in ids
    paths = [call["path"] for call in payload["calls"]]
    assert "ignored-space" not in paths
    assert "ignored-case" not in paths
    assert "ignored-listdir" not in paths
    assert "ignored-none" not in paths
    outputs = [call["output"] for call in payload["calls"]]
    joined = "".join(item or "" for item in outputs)
    assert "SHOULD-NOT-LIST" not in joined
    assert "SHOULD-NOT-SEARCH" not in joined
    assert "ignored-empty-id" not in joined
    assert "ghost  1 entries" not in joined
    omit = next(call for call in payload["calls"] if call["call_id"] == "c-omit")
    assert omit["path"] is None
    assert omit["path"] != "."
    assert omit["max_entries"] is None
    assert omit["max_entries"] != 200
    assert omit["entries"] is None
    none_path = next(call for call in payload["calls"] if call["call_id"] == "c-none-path")
    assert none_path["path"] is None
    assert none_path["max_entries"] == 4
    assert none_path["entries"] == 2
    notdir = next(call for call in payload["calls"] if call["call_id"] == "c-notdir")
    assert notdir["status"] == "failed"
    assert notdir["max_entries"] is None
    assert notdir["entries"] is None
    assert notdir["truncated"] is None
    assert notdir["output"] == "Not a directory: missing.py"
    trunc_row = next(call for call in payload["calls"] if call["call_id"] == "c-trunc")
    assert trunc_row["entries"] == 5
    assert trunc_row["truncated"] is True
    assert trunc_row["max_entries"] == 2
    zeros_row = next(call for call in payload["calls"] if call["call_id"] == "c-zeros")
    assert zeros_row["entries"] == 0
    assert zeros_row["truncated"] is False
    body = next(call for call in payload["calls"] if call["call_id"] == "c-body")
    assert body["entries"] == 1
    assert body["truncated"] is False
    assert "...[3 more entries]" in body["output"]
    words = next(call for call in payload["calls"] if call["call_id"] == "c-words")
    assert words["status"] == "ok"
    assert words["entries"] is None
    assert "Not a directory" in words["output"]
    header_fail_row = next(call for call in payload["calls"] if call["call_id"] == "c-header-fail")
    assert header_fail_row["status"] == "failed"
    assert header_fail_row["entries"] == 1
    assert next(call for call in payload["calls"] if call["call_id"] == "c-max")["max_entries"] == 0
    assert next(call for call in payload["calls"] if call["call_id"] == "c-strmax")["max_entries"] is None
    assert next(call for call in payload["calls"] if call["call_id"] == "c-float")["max_entries"] is None
    assert next(call for call in payload["calls"] if call["call_id"] == "c-explicit")["max_entries"] == 200
    assert next(call for call in payload["calls"] if call["call_id"] == "c-neg")["max_entries"] == -1
    assert next(call for call in payload["calls"] if call["call_id"] == "c-dot")["path"] == "./src/../src"
    assert next(call for call in payload["calls"] if call["call_id"] == " ")["call_id"] == " "
    assert next(call for call in payload["calls"] if call["call_id"] == "c-drop")["output"] is None
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path / "src").exists()
    assert not (tmp_path / "pkg").exists()

    text = format_dirs(payload)
    assert text.startswith(
        f"session sess-1\ndirs calls={payload['n']} ok={payload['n_ok']} "
        f"failed={payload['n_failed']} unpaired={payload['n_unpaired']}\n"
    )
    assert text.endswith("\n")
    assert not text.endswith("\n\n")

    def preview(value: str) -> str:
        flat = " ".join(value.splitlines())
        if len(flat) <= 120:
            return flat
        return flat[:117] + "..."

    def block(call_id: str) -> str:
        marker = f"call_id={call_id} "
        start = text.index(marker)
        line_start = text.rfind("\n", 0, start) + 1
        rest = text[line_start:]
        end = rest.find("\n\n")
        if end == -1:
            return rest[:-1] if rest.endswith("\n") else rest
        return rest[:end]

    assert block("c-ok") == (
        "step=1 call_id=c-ok status=ok max_entries=50\n"
        "  path: src/你好\n"
        "  result: entries=2 truncated=false\n"
        f"  output: {preview(normal)}"
    )
    assert block("c-empty") == (
        "step=3 call_id=c-empty status=ok\n"
        "  path: notes/空\n"
        "  result: entries=0 truncated=false\n"
        f"  output: {preview(empty_dir)}"
    )
    assert block("c-trunc") == (
        "step=4 call_id=c-trunc status=ok max_entries=2\n"
        "  path: pkg\n"
        "  result: entries=5 truncated=true\n"
        f"  output: {preview(truncated)}"
    )
    assert "result:" not in block("c-notdir")
    assert "max_entries=" not in block("c-notdir")
    assert block("c-notdir") == (
        "step=5 call_id=c-notdir status=failed\n"
        "  path: missing.py\n"
        "  output: Not a directory: missing.py"
    )
    assert block("c-open") == "step=9 call_id=c-open status=unpaired max_entries=5\n  path: open"
    assert block("c-omit") == (
        "step=33 call_id=c-omit status=ok\n"
        "  path: (none)\n"
        "  output: ran"
    )
    assert block("c-max") == (
        "step=7 call_id=c-max status=failed max_entries=0\n"
        "  path: src\n"
        "  output: max_entries must be >= 1"
    )
    assert block("c-empty-path") == "step=24 call_id=c-empty-path status=ok\n  path: \n  output:"
    assert block("c-long") == (
        "step=26 call_id=c-long status=failed max_entries=1\n"
        "  path:\n"
        "    a\n"
        "    b\n"
        "  result: entries=1 truncated=false\n"
        f"  output: {preview(long_output)}"
    )
    assert long_output not in text
    assert ("x" * 120) not in text
    assert block("c-zero") == "step=0 call_id=c-zero status=ok\n  path: zero\n  output: zero"
    assert block("c-negstep") == (
        "step=-1 call_id=c-negstep status=ok\n  path: negstep\n  output: neg"
    )
    assert block("c-list") == "step=? call_id=c-list status=unpaired\n  path: (none)"
    assert block("c-dot") == "step=25 call_id=c-dot status=ok\n  path: ./src/../src\n  output: dot"
    assert (
        "step=37 call_id=  status=failed\n"
        "  path: space.py\n"
        "  output: id kept"
    ) in text
    assert "SHOULD-NOT-LIST" not in text
    assert "SHOULD-NOT-SEARCH" not in text
    assert "ignored-space" not in text
    assert "你好" in text
    assert "truncated=true" in text
    assert "truncated=false" in text
    assert "result: entries=0 truncated=false" in text


def test_session_dirs_empty_events_and_format() -> None:
    assert session_dirs([]) == {
        "session_id": "",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_dirs(session_dirs([])) == (
        "session (unknown)\ndirs calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_dirs({"session_id": "s", "calls": []}) == (
        "session s\ndirs calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_dirs({"session_id": "s", "calls": None}) == (
        "session s\ndirs calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_dirs({}) == "session (unknown)\ndirs calls=0 ok=0 failed=0 unpaired=0\n"
    assert format_dirs({"session_id": ""}) == (
        "session (unknown)\ndirs calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_dirs({"session_id": 12}) == (
        "session (unknown)\ndirs calls=0 ok=0 failed=0 unpaired=0\n"
    )
    assert format_dirs(None) == (  # type: ignore[arg-type]
        "session (unknown)\ndirs calls=0 ok=0 failed=0 unpaired=0\n"
    )
    fallback = session_dirs(
        [{"kind": "final", "step": 1, "content": "done"}],
        session_id="from-stem",
    )
    assert fallback == {
        "session_id": "from-stem",
        "n": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_unpaired": 0,
        "calls": [],
    }
    assert format_dirs(fallback) == (
        "session from-stem\ndirs calls=0 ok=0 failed=0 unpaired=0\n"
    )
    logged = session_dirs(
        [
            {
                "session_id": "",
                "kind": "tool_call",
                "tool": "list_dir",
                "call_id": "c",
                "arguments": {"path": "你好"},
            },
            {"session_id": "later", "kind": "final", "step": 2, "content": "done"},
        ],
        session_id="from-stem",
    )
    assert logged["session_id"] == "later"
    assert logged["n"] == 1
    assert logged["n_unpaired"] == 1
    assert logged["calls"] == [
        _dirs_row(None, "c", "你好", None, "unpaired", None, None, None)
    ]
    exact = "y" * 120
    over = "y" * 121
    spaced = "   \n  "
    skipped = format_dirs(
        {
            "session_id": "s",
            "n": True,
            "n_ok": "1",
            "n_failed": None,
            "n_unpaired": 1.5,
            "calls": [
                None,
                "list_dir",
                {
                    "step": None,
                    "call_id": None,
                    "path": None,
                    "max_entries": True,
                    "status": None,
                    "entries": None,
                    "truncated": None,
                    "output": None,
                },
                {
                    "step": 1,
                    "call_id": "",
                    "path": "src",
                    "max_entries": 10,
                    "status": "ok",
                    "entries": None,
                    "truncated": False,
                    "output": "hi\nthere",
                },
                {
                    "step": 2,
                    "call_id": "c-empty-out",
                    "path": "",
                    "max_entries": None,
                    "status": "ok",
                    "entries": 0,
                    "truncated": False,
                    "output": "",
                },
                {
                    "step": 3,
                    "call_id": "c-exact",
                    "path": "tests",
                    "max_entries": 1,
                    "status": "failed",
                    "entries": 9,
                    "truncated": True,
                    "output": exact + "\n",
                },
                {
                    "step": 4,
                    "call_id": "c-over",
                    "path": "a\n\nb",
                    "max_entries": "200",
                    "status": "failed",
                    "entries": 1,
                    "truncated": "false",
                    "output": over,
                },
                {
                    "step": 5,
                    "call_id": "c-spaces",
                    "path": "  tests  ",
                    "max_entries": 0,
                    "status": "ok",
                    "entries": 0,
                    "truncated": False,
                    "output": spaced,
                },
                {
                    "step": 6,
                    "call_id": "c-plain",
                    "path": "p",
                    "max_entries": False,
                    "status": "ok",
                    "entries": True,
                    "truncated": True,
                    "output": 5,
                },
                {
                    "step": -1,
                    "call_id": "c-trunc-false",
                    "path": "dir",
                    "max_entries": -3,
                    "status": "unpaired",
                    "entries": 2,
                    "truncated": False,
                    "output": None,
                },
                {
                    "step": 7,
                    "call_id": " ",
                    "path": "\n",
                    "max_entries": 9,
                    "status": "",
                    "entries": 4,
                    "truncated": True,
                    "output": "你好",
                },
            ],
        }
    )
    assert skipped == (
        "session s\n"
        "dirs calls=0 ok=0 failed=0 unpaired=0\n"
        "\n"
        "step=? call_id=(none) status=\n"
        "  path: (none)\n"
        "\n"
        "step=1 call_id=(none) status=ok max_entries=10\n"
        "  path: src\n"
        "  output: hi there\n"
        "\n"
        "step=2 call_id=c-empty-out status=ok\n"
        "  path: \n"
        "  result: entries=0 truncated=false\n"
        "  output:\n"
        "\n"
        "step=3 call_id=c-exact status=failed max_entries=1\n"
        "  path: tests\n"
        "  result: entries=9 truncated=true\n"
        f"  output: {exact}\n"
        "\n"
        "step=4 call_id=c-over status=failed\n"
        "  path:\n"
        "    a\n"
        "    \n"
        "    b\n"
        "  result: entries=1\n"
        f"  output: {'y' * 117}...\n"
        "\n"
        "step=5 call_id=c-spaces status=ok max_entries=0\n"
        "  path:   tests  \n"
        "  result: entries=0 truncated=false\n"
        "  output: " + (" " * 6) + "\n"
        "\n"
        "step=6 call_id=c-plain status=ok\n"
        "  path: p\n"
        "\n"
        "step=-1 call_id=c-trunc-false status=unpaired max_entries=-3\n"
        "  path: dir\n"
        "  result: entries=2 truncated=false\n"
        "\n"
        "step=7 call_id=  status= max_entries=9\n"
        "  path:\n"
        "    \n"
        "    \n"
        "  result: entries=4 truncated=true\n"
        "  output: 你好\n"
    )
    over_block = skipped.split("call_id=c-over", 1)[1].split("call_id=c-spaces", 1)[0]
    assert f"{'y' * 117}..." in over_block
    assert "y" * 118 not in over_block
    assert "result:" not in skipped.split("status=\n", 1)[1].split("call_id=(none) status=ok", 1)[0]
    assert "max_entries=" not in skipped.split("status=\n", 1)[1].split("call_id=(none) status=ok", 1)[0]
    assert "result:" not in skipped.split("call_id=c-plain", 1)[1].split("call_id=c-trunc-false", 1)[0]
    assert "truncated=true" in skipped
    assert "truncated=false" in skipped
