# dm-agent

[![CI](https://github.com/KDB1223/dm-code-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/KDB1223/dm-code-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](src/dm_agent/__init__.py)

A local-first coding agent that edits one workspace with a ReAct loop and writes every step to an append-only JSONL log you can inspect and replay.

Hosted chat hides the tool trace. dm-agent keeps the trace on disk, next to the project: the plan, the tool call, the observation, and the final answer. The kernel is small enough to read in a lab.

- **ReAct loop.** Plan, call a tool, read the observation, repeat until a final answer or the step limit.
- **Workspace tools.** Read, write, edit, list, and search. The shell refuses commands that point outside the project.
- **Course tools.** `lint_python` reports syntax errors, bare `except`, and leftover `breakpoint()` calls. `run_pytest` returns a structured pass/fail summary.
- **Audit log.** Append-only JSONL under `.dm-agent/sessions/`, with `list`, `show`, `stats`, `changes`, `patch`, `files`, `tools`, `failures`, `timing`, `shell`, `pytest`, `search`, `lint`, `reads`, `dirs`, `compare`, and a dry `replay` that does not re-run tools.
- **Offline evals.** Three toy tasks with golden checks. `python -m evals.run` prints `score 3/3` without an API key.

**Topics:** `coding-agent` `react` `auditability` `local-first` `llm` `education`

This is an original implementation inspired by the idea of a local-first, auditable coding agent: a ReAct loop, workspace tools, and an inspectable log. It is not a fork of hwfengcs/DM-Code-Agent, and none of that project's code is included here.

中文说明：[README.zh-CN.md](README.zh-CN.md)。课程实验：[docs/lab-zh.md](docs/lab-zh.md)。

## What this adds beyond a minimal baseline

A minimal baseline is the loop, the file/search/shell tools, and the JSONL log. This repo also ships:

| Addition | Where |
| --- | --- |
| `lint_python` and `run_pytest` | `src/dm_agent/tools/` |
| Offline evals with golden `check.py` scripts | `evals/` |
| Chinese guide and a course lab | `README.zh-CN.md`, `docs/lab-zh.md` |
| Demo workspace, example config, CI | `examples/`, `.github/workflows/ci.yml` |

## Quickstart

From a clean checkout, about a minute, no API key:

```bash
git clone https://github.com/KDB1223/dm-code-agent.git
cd dm-code-agent
python -m pip install -e ".[dev]"
python -m evals.run
```

Stdout is the scoreboard (also checked in as `evals/expected_output.txt`):

```text
fix-add        PASS
write-greet    PASS
clear-debug    PASS
score 3/3
```

Print the tool trace for one task. Stdout is the dry transcript. A one-line `PASS` or `FAIL` goes to stderr:

```bash
python -m evals.run --transcript fix-add
```

### Live run on the demo bug

`examples/demo_workspace/math_utils.py` implements `add()` with subtraction. The test expects a sum.

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"
# Any OpenAI-compatible server. Omit this for api.openai.com.
# export OPENAI_BASE_URL="https://api.openai.com/v1"

python -m dm_agent run --workspace examples/demo_workspace \
  "$(cat examples/demo_workspace/TASK.txt)"
python -m dm_agent sessions list --workspace examples/demo_workspace
python -m dm_agent sessions stats SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions changes SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions patch SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions files SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions tools SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions failures SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions timing SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions shell SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions pytest SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions search SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions lint SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions reads SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions dirs SESSION_ID --workspace examples/demo_workspace
python -m dm_agent sessions compare SESSION_A SESSION_B --workspace examples/demo_workspace
python -m dm_agent sessions replay SESSION_ID --workspace examples/demo_workspace
```

`pip install` also installs a `dm-agent` script. If it is not on `PATH`, use `python -m dm_agent`.

The session file is:

```text
examples/demo_workspace/.dm-agent/sessions/<session-id>.jsonl
```

`replay` reprints the transcript from that file. It does not call the model and does not edit the workspace again. `changes` lists every successful `edit_file` and `write_file` recorded in that file, in log order. It does not diff the workspace or re-run tools. `patch` prints those same mutations as unified diffs rebuilt from the logged arguments, not from a live workspace diff. A `write_file` is the recorded content as a full-file add, not a deletion of any previous workspace bytes. `files` lists every path a tool call recorded, including reads, lints, searches, and failed edits, with per-tool ok/fail counts. It only reads the JSONL and is not a listing of the current workspace. `tools` lists each tool called in that file, in first-seen order, with ok and fail counts, including tools that recorded no path. Each tool also lists the unique paths those calls recorded. It only reads the JSONL and does not re-run tools. `failures` lists each failed tool call and each session error event in log order, including calls that recorded no path. It only reads the JSONL and does not re-run tools. `timing` reports how long the session, each step, and each tool call took, using only timestamps already in that file. A call with no parseable end is unknown, not a duration of 0. It does not call the model or re-run tools. `shell` lists every `run_shell` call recorded in that file, in log order, with the command text, including calls that succeeded, failed, or were refused. It does not run the command or need an API key. `pytest` lists every `run_pytest` call recorded in that file, in log order, with the path, keyword, and structured passed/failed/errors counts when the result header recorded them. It does not run pytest or need an API key. `search` lists every `search` call recorded in that file, in log order, with the pattern, path, glob, literal flag, max_results, and match counts when the result header recorded them. It does not run the search tool or need an API key. `lint` lists every `lint_python` call recorded in that file, in log order, with the recorded path and the structured lint header (status, file count, issue count, and whether the file walk stopped after 200 files) when that header was recorded. A run that found issues is a failed pairing because the tool records `ok` false. It does not run lint or need an API key. `reads` lists every `read_file` call recorded in that file, in log order, with the recorded path, numeric offset and limit, and the structured line range when the result header recorded it. It does not run `read_file` or need an API key. `dirs` lists every `list_dir` call recorded in that file, in log order, with the recorded path, numeric max_entries, and the structured entry count when the result header recorded it. It does not run `list_dir` or need an API key. `compare` reads two of those logs and prints the candidate minus the baseline: turns, failure counts, tool counts, and paths recorded on successful edits. It does not diff the workspace or score the model.

## Sample transcript

Recorded from `python -m evals.run --transcript fix-add`. The model turns are the script in `evals/tasks/01_fix_add/task.json`, so a second run follows the same tool sequence. The temporary workspace path changes; the events do not.

```text
# session 20261108T100749Z-3c6c4a
[2026-11-08T10:07:49.237Z] session_start model=scripted-harness workspace=/tmp/dm-eval-fix-add-md11xv6p/workspace

[2026-11-08T10:07:49.238Z] user
Fix add() in math_utils.py so it returns the sum of its arguments. Do not change the function signature.

[2026-11-08T10:07:49.239Z] step 1 thought
I will read math_utils.py before changing it.

[2026-11-08T10:07:49.239Z] step 1 tool_call read_file {"path": "math_utils.py"}

[2026-11-08T10:07:49.239Z] step 1 tool_result read_file ok
math_utils.py  lines 1-2 of 2
     1|def add(a, b):
     2|    return a - b

[2026-11-08T10:07:49.240Z] step 2 thought
The body subtracts. I will switch it to addition.

[2026-11-08T10:07:49.240Z] step 2 tool_call edit_file {"path": "math_utils.py", "old": "return a - b", "new": "return a + b"}

[2026-11-08T10:07:49.240Z] step 2 tool_result edit_file ok
Updated math_utils.py: replaced 1 occurrence(s)

[2026-11-08T10:07:49.241Z] step 3 thought
I will lint the file I just edited.

[2026-11-08T10:07:49.241Z] step 3 tool_call lint_python {"path": "math_utils.py"}

[2026-11-08T10:07:49.241Z] step 3 tool_result lint_python ok
status: ok
files: 1
issues: 0

[2026-11-08T10:07:49.241Z] step 4 final
add() now returns the sum of a and b. lint_python reported no issues.

# replay complete (tool results printed from the log; tools were not re-run)
```

## Compared with an opaque chat window

| | dm-agent | Typical hosted chat |
| --- | --- | --- |
| Where the code runs | On your machine, in one workspace | Whatever the product's sandbox does |
| What is stored | Append-only JSONL you can diff and replay | A transcript the vendor keeps |
| Tool trace | Every plan, call, and observation has a step id | Often hidden, or not downloadable as data |
| Teaching | A lab can point at one `call_id` and its result | Hard to grade the intermediate steps |
| Setup | `pip install`, a TOML file, an API key only for live runs | An account and a hosted UI |
| Offline check | `python -m evals.run` needs no key | Needs the service |

## Configure

Copy [`examples/config.example.toml`](examples/config.example.toml) to `dm-agent.toml` in the workspace, or pass `--config`.

Precedence, lowest to highest: built-in defaults, the TOML file, environment variables, CLI flags.

| Setting | Environment | CLI |
| --- | --- | --- |
| API key | `OPENAI_API_KEY` (preferred) | |
| Model | `OPENAI_MODEL` | `--model` |
| Base URL | `OPENAI_BASE_URL` | |
| Max model turns | `DM_AGENT_MAX_STEPS` | `--max-steps` |
| Workspace | `DM_AGENT_WORKSPACE` | `--workspace` |
| Session directory | `DM_AGENT_LOG_DIR` | `--log-dir` |
| Shell and pytest timeout | `DM_AGENT_SHELL_TIMEOUT` | |

`provider = "openai"` means any server that accepts `POST {base_url}/chat/completions` with bearer auth and the usual tools array. A local llama.cpp, vLLM, or a hosted gateway all use the same client. The native Anthropic API is not implemented.

The API key is never written to the session log. `session_start` records the model name and the base URL's scheme and host only.

File discovery order when `--config` is omitted: `<workspace>/dm-agent.toml`, `./dm-agent.toml`, then `$XDG_CONFIG_HOME/dm-agent/config.toml` (or `~/.config/dm-agent/config.toml`).

## Commands

```text
python -m dm_agent run "task" --workspace PATH
python -m dm_agent run - --workspace PATH          # task text from stdin
python -m dm_agent sessions list --workspace PATH
python -m dm_agent sessions show SESSION --workspace PATH
python -m dm_agent sessions stats SESSION --workspace PATH
python -m dm_agent sessions changes SESSION --workspace PATH
python -m dm_agent sessions patch SESSION --workspace PATH
python -m dm_agent sessions files SESSION --workspace PATH
python -m dm_agent sessions tools SESSION --workspace PATH
python -m dm_agent sessions failures SESSION --workspace PATH
python -m dm_agent sessions timing SESSION --workspace PATH
python -m dm_agent sessions shell SESSION --workspace PATH
python -m dm_agent sessions pytest SESSION --workspace PATH
python -m dm_agent sessions search SESSION --workspace PATH
python -m dm_agent sessions lint SESSION --workspace PATH
python -m dm_agent sessions reads SESSION --workspace PATH
python -m dm_agent sessions dirs SESSION --workspace PATH
python -m dm_agent sessions compare SESSION_A SESSION_B --workspace PATH
python -m dm_agent sessions replay SESSION --workspace PATH
python -m dm_agent sessions html SESSION --workspace PATH
```

`SESSION` may be the full id or a unique prefix. Exit codes: `0` finished, `1` runtime or log error, `2` bad config or usage, `3` stopped at `max_steps`. Progress lines go to stderr. The final answer goes to stdout.

## Tools

| Tool | Role |
| --- | --- |
| `read_file` | Numbered lines of a UTF-8 file. Optional `offset` and `limit`. |
| `write_file` | Create or replace a file, including parent directories inside the workspace. |
| `edit_file` | Exact string replace. Fails if `old` matches more than once unless `replace_all` is true. |
| `list_dir` | Directory listing. Symlinks that leave the workspace are labeled and not followed. |
| `search` | Regex or literal search. Skips `.git`, virtualenvs, and `.dm-agent`. |
| `run_shell` | Shell command with `cwd` and `HOME` set to the workspace. See Safety. |
| `lint_python` | Structured report: `syntax-error`, `bare-except`, `debug-call`. |
| `run_pytest` | `pytest` on a workspace path. Returns `status`, exit code, and passed/failed/error counts. |

`run_pytest` uses the current interpreter. Install pytest with the `dev` extra (`pip install -e ".[dev]"`). If pytest is missing, the tool says so.

## Session log

Each line is one JSON object. Lines are appended and `fsync`'d. A crash keeps every event that was already written.

```json
{"ts":"2026-11-08T10:07:49.240Z","session_id":"20261108T100749Z-3c6c4a","seq":6,"step":2,"kind":"tool_call","call_id":"call_2_1","tool":"edit_file","arguments":{"path":"math_utils.py","old":"return a - b","new":"return a + b"}}
```

`kind` is one of `session_start`, `user`, `thought`, `tool_call`, `tool_result`, `final`, `max_steps`, `error`. A `tool_call` and its `tool_result` share `step` and `call_id`.

`sessions show` prints every field. `sessions replay` prints the narrative transcript and states that tools were not re-run. `sessions html` writes a self-contained HTML file with the event text escaped.

`sessions stats` reads the same JSONL and prints a fixed summary: model turns (distinct `step` values from 1 up), tool counts, files recorded on successful `edit_file` and `write_file` calls, and whether the last terminal event is `final`. It does not need an API key, and it does not call the model or re-run tools. `--json` prints that summary as JSON.

`sessions changes` reads the same JSONL and lists every successful `edit_file` and `write_file` in log order. Each entry has the path, the step, the call id, and the recorded `old`/`new` text or `write_file` content. The same path is listed once per successful mutation. The text is rebuilt from those logged arguments, not from a diff of the workspace. It does not need an API key, and it does not call the model or re-run tools. `--json` prints the list as JSON.

`sessions patch` reads the same JSONL and prints a unified diff for every mutation `sessions changes` would list, in the same order. An `edit_file` becomes a snippet hunk (`@@ -1,N +1,M @@`) built from the recorded `old` and `new` text, with no surrounding context. A `write_file` is a full-file add of the recorded content (`--- /dev/null`), not a deletion of any previous workspace bytes. Repeated edits to the same path stay separate diffs. `replace_all=true` is a comment above that file header and is not expanded into extra hunks. The patch is rebuilt from logged arguments, not from a live diff of the workspace. It does not need an API key, and it does not call the model or re-run tools. `--json` prints the patches as JSON, including each `diff` string.

`sessions files` reads the same JSONL and lists every path a tool call recorded, with per-tool ok/fail counts. Any call that logged a non-empty `path` is included: reads, lints, searches, and failed edits. A failed result and an unpaired call count as fail. It is not a listing of the current workspace. It does not need an API key, and it does not call the model or re-run tools. `--json` prints the inventory as JSON.

`sessions tools` reads the same JSONL and lists each tool that was called, in first-seen order, with ok and fail counts. A call is ok when its last paired `tool_result` has `ok` true. A failed result, a result whose `ok` is not true, an unpaired call, and a missing or empty `call_id` count as fail. Tools that recorded no path, such as a typical `run_shell`, are included. Each tool also lists the unique non-empty `arguments.path` strings those calls recorded, in first-seen order, unnormalized. A call without a usable path adds no path, and other argument keys are not turned into paths. It is not a listing of the current workspace. It does not need an API key, and it does not call the model or re-run tools. `--json` prints the inventory as JSON.

`sessions failures` reads the same JSONL and lists each failed tool call and each session `error` event, in log order. A call is included when its last result is not ok, when it has no paired result, or when it has no `call_id`, including tools that recorded no path, such as `run_shell`. Each entry has the step, call id, status (`failed` or `unpaired`), the logged path when there is one, and the logged output. It is not a listing of the current workspace. It does not need an API key, and it does not call the model or re-run tools. `--json` prints the list as JSON.

`sessions timing` reads the same JSONL and reports wall-clock time reconstructed from the `ts` strings already on each event. It prints the session start, end, and duration in milliseconds, a count of timestamps that are missing or not parseable, then one row per model step and one row per tool call. A step is a `thought`, `tool_call`, `tool_result`, `final`, `max_steps`, or `error` whose integer `step` is 1 or greater, in the order that step number first appears. A tool call is paired with the last `tool_result` that shares its `call_id`. Duration is an integer millisecond count. It is 0 when the end is earlier than the start. A call whose start or end cannot be parsed, including a call with no pair, has a null duration in JSON and the word `unknown` in text. 0 is a computed duration, not a stand-in for unknown. The command does not report ok or failure, and it is not a second failures inventory. It does not need an API key, and it does not call the model, re-run tools, or diff the workspace. An empty log, missing timestamps, and unpaired calls still exit 0. `--json` prints the timing as JSON.

`sessions shell` reads the same JSONL and lists every `run_shell` call in log order, including calls that succeeded. `sessions tools` only counts that tool and does not show the command. `sessions failures` lists failed calls of every tool, not the full shell history. Each entry has the step, the call id, the recorded `arguments.command` (kept as written, including an empty or whitespace-only string), the recorded `arguments.timeout` when that value is a number, a status, and the paired result output. A bool timeout is left out, and the config default is not filled in. Status is `ok` when the last `tool_result` with that `call_id` has `ok` true, `failed` when a paired result exists and `ok` is not true, and `unpaired` when the call id is missing or no result shares it. A refusal is `failed` when `ok` is not true. The output is not parsed for an exit code. Other tools are ignored. It does not need an API key, and it does not call the model, re-run the command, or diff the workspace. An empty log, a log with no `run_shell` calls, unpaired calls, and failed calls still exit 0. `--json` prints the inventory as JSON, including the full output string.

`sessions pytest` reads the same JSONL and lists every `run_pytest` call in log order, including calls that succeeded. `sessions tools` only counts that tool and does not show the test path or keyword. `sessions failures` lists failed calls of every tool, not the full pytest history. Each entry has the step, the call id, the recorded `arguments.path` and `arguments.keyword` (kept as written when they are strings, including an empty or whitespace-only string), the recorded `arguments.timeout` when that value is a number, a pairing status, and the paired result output. A bool timeout is left out. The tool default path `.` and the config timeout are not filled in. Status is `ok` when the last `tool_result` with that `call_id` has `ok` true, `failed` when a paired result exists and `ok` is not true, and `unpaired` when the call id is missing or no result shares it. When that paired output is a string whose first five lines are the structured `run_pytest` header (`status`, `exit_code`, `passed`, `failed`, `errors`), those fields are copied from the header, including a recorded 0. An empty `exit_code` is null. If those five lines do not match, the parsed fields stay null: a refusal, `path must be a string`, or a body that mentions `3 passed` is not turned into counts. Other tools are ignored. It does not need an API key, and it does not call the model, run pytest, or diff the workspace. An empty log, a log with no `run_pytest` calls, unpaired calls, and failed calls still exit 0. `--json` prints the inventory as JSON, including the full output string.

`sessions search` reads the same JSONL and lists every `search` call in log order, including calls that succeeded. `sessions tools` only counts that tool and does not show the pattern, path, glob, literal flag, or max_results. `sessions failures` lists failed calls of every tool, not the full search history. Each entry has the step, the call id, the recorded `arguments.pattern`, `arguments.path`, and `arguments.glob` (kept as written when they are strings, including an empty or whitespace-only string), the recorded `arguments.literal` when that value is a bool, the recorded `arguments.max_results` when that value is an int, a pairing status, and the paired result output. A non-bool literal and a non-int max_results are left out. The tool default path `.` and the default max_results of 50 are not filled in, and a recorded max_results above 200 is not capped. Status is `ok` when the last `tool_result` with that `call_id` has `ok` true, `failed` when a paired result exists and `ok` is not true, and `unpaired` when the call id is missing or no result shares it. When that paired output is a well-formed `search` header, `match_count`, `files_searched`, and `truncated` are copied from it, including a recorded 0. A no-match line is the whole output (one trailing newline may be dropped) and sets `match_count` to 0 and `files_searched` to the recorded file count. A matches line is the first line only: `N match(es)`, or `N match(es) (stopped at max_results=M)` when the search stopped early. If the output is not that header, the parsed fields stay null: a refusal, `pattern is required`, `Path not found`, `Bad pattern`, a header buried under another line, or a body line such as `path:lineno: snippet` is not turned into a count. It is not a live workspace search. Other tools are ignored. It does not need an API key, and it does not call the model, compile the pattern, walk files, or diff the workspace. An empty log, a log with no `search` calls, unpaired calls, and failed calls still exit 0. `--json` prints the inventory as JSON, including the full output string.

`sessions lint` reads the same JSONL and lists every `lint_python` call in log order, including calls that succeeded. `sessions tools` only counts that tool and does not show the path or the structured lint header. `sessions failures` lists failed calls of every tool, not the full lint history. Each entry has the step, the call id, the recorded `arguments.path` (kept as written when it is a string, including an empty or whitespace-only string), a pairing status, and the paired result output. A missing path stays null. The tool default path `.` is not filled in. Status is `ok` when the last `tool_result` with that `call_id` has `ok` true, `failed` when a paired result exists and `ok` is not true, and `unpaired` when the call id is missing or no result shares it. A lint run that completed and found issues is pairing status `failed`, because `lint_python` records `ok` false when the report has issues, even though the header says `status: fail`. When that paired output is a string whose first three lines are the structured header (`status: ` plus the recorded token, `files: ` plus digits, `issues: ` plus digits), `lint_status`, `files`, and `issues` are copied from the header, including a recorded 0. The status token is copied as written and is not rewritten. `truncated` is true only when the immediate fourth line is exactly `note: stopped after 200 files`, and false when the three-line header is valid but that note is not the next line. If those three lines do not match, the parsed fields stay null: a refusal, `path must be a string`, `Path not found`, `Not a Python file`, `No Python files found.` by itself, a header buried under another line, or an issue line such as `app.py:1:1: bare-except: ...` is not turned into a count. Other tools are ignored. It does not need an API key, and it does not call the model, run `lint_python`, or diff the workspace. An empty log, a log with no `lint_python` calls, unpaired calls, and failed calls still exit 0. `--json` prints the inventory as JSON, including the full output string.

`sessions reads` reads the same JSONL and lists every `read_file` call in log order, including calls that succeeded. `sessions files` only counts paths. `sessions tools` only counts that tool and does not show the offset, limit, or the structured line-range header. `sessions failures` lists failed calls of every tool, not the full read history. Each entry has the step, the call id, the recorded `arguments.path` (kept as written when it is a string, including an empty or whitespace-only string), the recorded `arguments.offset` and `arguments.limit` when each value is an int, a pairing status, and the paired result output. A bool or other non-int offset or limit is left out. A missing path stays null. The path is not resolved. The tool defaults offset 1 and limit 400 are not filled in. Status is `ok` when the last `tool_result` with that `call_id` has `ok` true, `failed` when a paired result exists and `ok` is not true, and `unpaired` when the call id is missing or no result shares it. When that paired output is a string whose first line is `<text>  lines <start>-<end> of <total>` (two spaces before `lines`, ASCII digits only), `start_line`, `end_line`, and `total_lines` are copied from that header, including a recorded 0. `truncated` is true only when a later line is exactly `...[N more lines; raise offset or limit]` with N ASCII digits, and false when the header is valid but that note is absent. If the first line is not that header, the parsed fields stay null: a refusal, `Not a file`, `offset and limit must be >= 1`, a binary-file refusal, a past-the-end message, or a header buried under another line is not turned into a count. Numbered body lines are not counted. Other tools are ignored, including `write_file`, `edit_file`, `list_dir`, `search`, `lint_python`, `run_pytest`, and `run_shell`. It does not need an API key, and it does not call the model, run `read_file`, or read the workspace file. An empty log, a log with no `read_file` calls, unpaired calls, and failed calls still exit 0. `--json` prints the inventory as JSON, including the full output string.

`sessions dirs` reads the same JSONL and lists every `list_dir` call in log order, including calls that succeeded. `sessions list` lists sessions, not directory calls. `sessions files` only counts paths. `sessions tools` only counts that tool and does not show max_entries or the structured entry-count header. `sessions failures` lists failed calls of every tool, not the full directory-listing history. Each entry has the step, the call id, the recorded `arguments.path` (kept as written when it is a string, including an empty or whitespace-only string), the recorded `arguments.max_entries` when that value is an int, a pairing status, and the paired result output. A bool or other non-int max_entries is left out. A missing path stays null. The path is not resolved. The tool default path `.` and the default max_entries of 200 are not filled in. A recorded 0 stays 0. Status is `ok` when the last `tool_result` with that `call_id` has `ok` true, `failed` when a paired result exists and `ok` is not true, and `unpaired` when the call id is missing or no result shares it. When that paired output is a string whose first line is `<text>  <count> entries` (two spaces before the count, ASCII digits only, then ` entries` through the end of the line), `entries` is copied from that header, including a recorded 0. `truncated` is true only when a later line is exactly `...[N more entries]` with N ASCII digits, and false when the header is valid but that note is absent. If the first line is not that header, the parsed fields stay null: a refusal, `Not a directory`, `path must be a string`, `max_entries must be >= 1`, or a header buried under another line is not turned into a count. Later listing rows are not counted, and they are not classified as file, dir, or link. Other tools are ignored, including `read_file`, `write_file`, `edit_file`, `search`, `lint_python`, `run_pytest`, and `run_shell`. It does not need an API key, and it does not call the model, run `list_dir`, or read the workspace. An empty log, a log with no `list_dir` calls, unpaired calls, and failed calls still exit 0. `--json` prints the inventory as JSON, including the full output string.

`sessions compare` reads two JSONL logs from the same directory. The first id is the baseline and the second is the candidate. Deltas are the candidate minus the baseline: turn counts, the number of entries `sessions failures` would list, and tool counts from `sessions stats`. A tool used on only one side counts as 0 on the other, and a tool whose counts match is still listed. Edited paths are the successful `edit_file` and `write_file` paths from `sessions stats`, split into paths only in the baseline, only in the candidate, and in both. The strings are compared as recorded. Status is the same word `sessions list` shows for a readable log (`open`, `final`, `max_steps`, or `error`). `ended_cleanly` is whether the last terminal event is `final`, which can differ from that status when a later `error` does not replace an earlier `final` or `max_steps`. It does not diff the live workspace, rebuild patches, score the model, call the model, or re-run tools. Sessions that differ, or that did not end cleanly, still exit 0. `--json` prints only the comparison.

## Safety

File tools resolve every path and refuse anything that is not inside the workspace, including a symlink whose target is outside. `run_pytest` uses the same check.

`run_shell` is more powerful and is not a container, seccomp profile, or user namespace:

- The process starts in the workspace. `HOME` is the workspace, so `~/file` stays inside. `~otheruser` is refused.
- Before the process starts, the command text is scanned. An absolute path must resolve inside the workspace. A `..` segment that resolves outside is refused. `file://` URLs are treated as paths. Ordinary `https://` URLs are not.
- Call programs by name (`python3`, `pytest`) so the command does not have to mention `/usr/bin/...`.
- Output is capped and the process group is killed on timeout.

A command can still reach the network, or build an outside path at runtime from pieces the static scan cannot see (`"/" + "etc/passwd"`). Run the shell only on workspaces and tasks you trust.

## Layout

```text
src/dm_agent/agent.py          ReAct loop
src/dm_agent/llm.py            OpenAI-compatible HTTP client (stdlib only)
src/dm_agent/session.py        Append-only JSONL
src/dm_agent/safety.py         Path jail and shell scan
src/dm_agent/tools/            read/write/edit/list/search/shell/lint/pytest
src/dm_agent/cli.py            dm-agent / python -m dm_agent
evals/                         Offline tasks, harness, golden checks
examples/demo_workspace/       add() bug for a live run
examples/config.example.toml
docs/lab-zh.md                 Course lab (Chinese)
```

There are no runtime dependencies. Python 3.11+ is enough. pytest is the only dev extra, and CI runs it on 3.11 and 3.12.

If the model does not return native tool calls, the loop also accepts a single JSON object `{"tool": "name", "arguments": {}}`, optionally inside a ` ```json ` fence. Any other assistant text is the final answer.

## Development

```bash
python -m pip install -e ".[dev]"
pytest
python -m evals.run
```

See [CONTRIBUTING.md](CONTRIBUTING.md). The course write-up is [docs/lab-zh.md](docs/lab-zh.md).

## License

[MIT](LICENSE). Copyright 2026 dm-agent contributors.
