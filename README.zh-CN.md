# dm-agent

[![CI](https://github.com/KDB1223/dm-code-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/KDB1223/dm-code-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](src/dm_agent/__init__.py)

在本地用 ReAct 循环修改一个工作区，并把每一步追加写入 JSONL 会话日志，方便检查和回放。

网页聊天往往看不到工具轨迹。dm-agent 把轨迹留在项目旁边：计划、工具调用、观察结果、最终回答。内核足够短，可以当作课程实验来读。

- **ReAct 循环。** 计划，调用工具，读取观察，重复，直到最终回答或达到步数上限。
- **工作区工具。** 读、写、精确替换、列目录、搜索。Shell 会拒绝指向项目之外的路径。
- **课程工具。** `lint_python` 报告语法错误、裸 `except`、残留的 `breakpoint()`。`run_pytest` 返回结构化的通过/失败计数。
- **审计日志。** `.dm-agent/sessions/` 下的追加 JSONL，支持 `list`、`show`、`stats`、`changes`、`patch`、`files`、`tools`、`failures`、`timing`、`shell`、`pytest`、`search`、`lint`、`reads`、`dirs`、`compare`，以及不重新执行工具的干跑 `replay`。
- **离线评测。** 三个小题配有黄金检查。不需要 API key，`python -m evals.run` 应输出 `score 3/3`。

**Topics:** `coding-agent` `react` `auditability` `local-first` `llm` `education`

这是受「本地优先、可审计的编程代理」这一想法启发的**原创实现**（ReAct 循环、工作区工具、可检查的日志）。它不是 hwfengcs/DM-Code-Agent 的 fork，也没有复制该项目的代码。

English: [README.md](README.md). 课程实验：[docs/lab-zh.md](docs/lab-zh.md)（实验：可审计的本地 Coding Agent）。

## 相对最小基线多出来的部分

最小基线是循环、文件/搜索/shell 工具和 JSONL 日志。本仓库另外包含：

| 增加的内容 | 位置 |
| --- | --- |
| `lint_python` 与 `run_pytest` | `src/dm_agent/tools/` |
| 带 `check.py` 黄金检查的离线评测 | `evals/` |
| 中文说明与课程实验 | `README.zh-CN.md`、`docs/lab-zh.md` |
| 示例工作区、示例配置、CI | `examples/`、`.github/workflows/ci.yml` |

## 一分钟跑起来

不需要 API key：

```bash
git clone https://github.com/KDB1223/dm-code-agent.git
cd dm-code-agent
python -m pip install -e ".[dev]"
python -m evals.run
```

标准输出应与 `evals/expected_output.txt` 一致：

```text
fix-add        PASS
write-greet    PASS
clear-debug    PASS
score 3/3
```

查看某题的工具轨迹（标准输出是干跑转录，标准错误是一行 PASS/FAIL）：

```bash
python -m evals.run --transcript fix-add
```

### 配置 API 并改示例里的 bug

`examples/demo_workspace/math_utils.py` 里的 `add()` 写成了减法，测试期望的是加法。

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"
# 任何 OpenAI 兼容服务。用官方接口时可以不设。
# export OPENAI_BASE_URL="https://api.openai.com/v1"

python -m dm_agent run --workspace examples/demo_workspace \
  "$(cat examples/demo_workspace/TASK.txt)"
python -m dm_agent sessions list --workspace examples/demo_workspace
python -m dm_agent sessions show SESSION_ID --workspace examples/demo_workspace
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

`stats` 只读已有 JSONL，打印回合数、工具次数、成功的 `edit_file` / `write_file` 所记录的文件，以及会话是否以 `final` 结束。不需要 API key，也不会重新执行工具。加上 `--json` 时输出同一份摘要的 JSON。

`changes` 只读同一份 JSONL，按日志顺序打印每一次成功的 `edit_file` 和 `write_file`：路径、step、call id，以及记下的 `old`/`new` 或 `write_file` 内容。同一路径的多次成功修改都会列出。输出重建的是日志参数，不是当前工作区的 diff。不需要 API key，也不会调用模型或重新执行工具。加上 `--json` 时输出同一份列表的 JSON。

`patch` 只读同一份 JSONL，把 `changes` 会列出的每一次成功修改打成 unified diff，顺序相同。`edit_file` 用记下的 `old`/`new` 片段做成从第 1 行起算的 hunk，没有周围上下文。`write_file` 把记下的内容当作整文件新增（`--- /dev/null`），不是删除工作区里被覆盖前的旧字节。同一路径的多次修改各自成段，不合并。`replace_all=true` 只写在该文件头上方的注释里，不会把同一处替换展开成多次。补丁来自日志参数，不是当前工作区的 diff。不需要 API key，也不会调用模型或重新执行工具。加上 `--json` 时输出带每段 `diff` 的 JSON。

`files` 只读同一份 JSONL，列出工具调用记下的路径，并给出每个工具的成功/失败次数。只要调用记录了非空 `path` 就会计入，包括读取、lint、搜索和失败的修改；失败的结果和没有配对结果的调用都算失败。它不是当前工作区的文件列表。不需要 API key，也不会调用模型或重新执行工具。加上 `--json` 时输出同一份清单的 JSON。

`tools` 只读同一份 JSONL，按日志中第一次出现的顺序列出被调用过的工具，并给出成功和失败次数。一次调用在最后一次配对的 `tool_result` 里 `ok` 为 true 时算成功；失败的结果、`ok` 不是 true、没有配对结果、以及缺少或为空的 `call_id` 都算失败。没有记下路径的工具（例如常见的 `run_shell`）也会列出。每个工具还列出这些调用记下的、非空且互不重复的 `arguments.path`，顺序为首次出现，不做规范化。没有可用路径的调用不补路径，也不会从其他参数键推断路径。它不是当前工作区的文件列表。不需要 API key，也不会调用模型或重新执行工具。加上 `--json` 时输出同一份清单的 JSON。

`failures` 只读同一份 JSONL，按日志顺序列出每一次失败的工具调用，以及会话里的 `error` 事件。最后一次结果不是成功、没有配对结果、或者没有 `call_id` 的调用都会计入，包括没有记下路径的工具（例如 `run_shell`）。每条包含 step、call id、状态（`failed` 或 `unpaired`）、记下的路径（如果有）和记下的输出。它不是当前工作区的文件列表。不需要 API key，也不会调用模型或重新执行工具。加上 `--json` 时输出同一份清单的 JSON。

`timing` 只读同一份 JSONL，用每条事件上已有的 `ts` 还原墙钟时间。它打印会话的开始、结束和毫秒耗时，无法解析的时间戳条数，然后按 step 第一次出现的顺序列出每个模型回合，并按日志顺序列出每一次工具调用。回合与 `stats` 相同：`thought`、`tool_call`、`tool_result`、`final`、`max_steps`、`error`，且 `step` 为大于等于 1 的整数。一次调用与最后一个共享 `call_id` 的 `tool_result` 配对。耗时是整数毫秒；结束早于开始时为 0。开始或结束无法解析时（包括没有配对结果），JSON 里的耗时为 null，文本里写 `unknown`。0 只表示算出来的非负耗时，不表示未知。它不判断成功或失败，也不是另一份失败清单。不需要 API key，不会调用模型、重新执行工具，或对照工作区。空日志、缺少时间戳、未配对的调用仍然退出 0。加上 `--json` 时输出同一份计时的 JSON。

`shell` 只读同一份 JSONL，按日志顺序列出每一次 `run_shell` 调用，包括成功的调用。`tools` 只按工具名计数，不显示命令文本。`failures` 列出的是所有工具的失败调用，不是完整的 shell 历史。每条包含 step、call id、记下的 `arguments.command`（按原文保留，包括空字符串和只有空白的字符串）、记下的数字 `arguments.timeout`（布尔值不算，也不用配置里的默认超时填上）、状态，以及配对结果的输出。状态为 `ok` 表示最后一个相同 `call_id` 的 `tool_result` 里 `ok` 为 true；`failed` 表示有配对结果且 `ok` 不是 true；`unpaired` 表示没有 call id，或没有共享该 id 的结果。被拒绝的命令在 `ok` 不是 true 时就是 `failed`，不会另设状态，也不会从输出里解析退出码。其他工具忽略。不需要 API key，不会调用模型、重新执行命令，或对照工作区。空日志、没有 `run_shell` 的日志、未配对的调用和失败的调用仍然退出 0。加上 `--json` 时输出同一份清单的 JSON，其中包含完整的输出字符串。

`pytest` 只读同一份 JSONL，按日志顺序列出每一次 `run_pytest` 调用，包括成功的调用。`tools` 只按工具名计数，不显示测试路径或 keyword。`failures` 列出的是所有工具的失败调用，不是完整的 pytest 历史。每条包含 step、call id、记下的 `arguments.path` 和 `arguments.keyword`（是字符串时按原文保留，包括空字符串和只有空白的字符串）、记下的数字 `arguments.timeout`（布尔值不算，也不用工具默认路径 `.` 或配置里的默认超时填上）、状态，以及配对结果的输出。状态为 `ok` 表示最后一个相同 `call_id` 的 `tool_result` 里 `ok` 为 true；`failed` 表示有配对结果且 `ok` 不是 true；`unpaired` 表示没有 call id，或没有共享该 id 的结果。配对输出如果是字符串，且前五行正好是 `run_pytest` 写下的结构化头（`status`、`exit_code`、`passed`、`failed`、`errors`），这些字段就从该头复制，记下的 0 仍然是 0；`exit_code` 为空时是 null。前五行对不上时，解析出的字段保持 null：被拒绝、`path must be a string`，或正文里出现 `3 passed`，都不会被当成计数。其他工具忽略。不需要 API key，不会调用模型、重新执行 pytest，或对照工作区。空日志、没有 `run_pytest` 的日志、未配对的调用和失败的调用仍然退出 0。加上 `--json` 时输出同一份清单的 JSON，其中包含完整的输出字符串。

`search` 只读同一份 JSONL，按日志顺序列出每一次 `search` 调用，包括成功的调用。`tools` 只按工具名计数，不显示 pattern、path、glob、literal 或 max_results。`failures` 列出的是所有工具的失败调用，不是完整的搜索历史。每条包含 step、call id、记下的 `arguments.pattern`、`arguments.path`、`arguments.glob`（是字符串时按原文保留，包括空字符串和只有空白的字符串）、记下的布尔 `arguments.literal`、记下的整数 `arguments.max_results`（布尔值和浮点数不算，也不用工具默认路径 `.` 或默认的 50 填上，大于 200 的记录值也不会被截断）、配对状态，以及配对结果的输出。状态为 `ok` 表示最后一个相同 `call_id` 的 `tool_result` 里 `ok` 为 true；`failed` 表示有配对结果且 `ok` 不是 true；`unpaired` 表示没有 call id，或没有共享该 id 的结果。配对输出如果是字符串，且整段（最多去掉末尾一个换行）是「没有匹配」行，或第一行正好是 `N match(es)` / `N match(es) (stopped at max_results=M)`，则 `match_count`、`files_searched`、`truncated` 从该头复制，记下的 0 仍然是 0。对不上时这些字段保持 null：被拒绝、`pattern is required`、`Path not found`、`Bad pattern`、埋在其他行下面的头，或正文里的 `path:lineno: snippet`，都不会被当成计数。它不是对当前工作区的实时搜索。其他工具忽略。不需要 API key，不会编译 pattern、遍历文件、调用模型，或对照工作区。空日志、没有 `search` 的日志、未配对的调用和失败的调用仍然退出 0。加上 `--json` 时输出同一份清单的 JSON，其中包含完整的输出字符串。

`lint` 只读同一份 JSONL，按日志顺序列出每一次 `lint_python` 调用，包括成功的调用。`tools` 只按工具名计数，不显示路径和结构化的 lint 头。`failures` 列出的是所有工具的失败调用，不是完整的 lint 历史。每条包含 step、call id、记下的 `arguments.path`（是字符串时按原文保留，包括空字符串和只有空白的字符串；没有 path 时为 null，也不用工具默认路径 `.` 填上）、配对状态，以及配对结果的输出。状态为 `ok` 表示最后一个相同 `call_id` 的 `tool_result` 里 `ok` 为 true；`failed` 表示有配对结果且 `ok` 不是 true；`unpaired` 表示没有 call id，或没有共享该 id 的结果。一次 lint 如果跑完并发现了问题，配对状态是 `failed`，因为 `lint_python` 在有问题时记下的 `ok` 是 false，即使结果头写的是 `status: fail`。配对输出如果是字符串，且前三行正好是 `status: ` 加记下的记号、`files: ` 加纯数字、`issues: ` 加纯数字，则 `lint_status`、`files`、`issues` 从该头复制，记号按原文保留，记下的 0 仍然是 0。这三行成立时，紧接着的第四行如果正好是 `note: stopped after 200 files`，`truncated` 为 true，否则为 false；不会到后面的问题行里再找这句说明。前三行对不上时，这些字段保持 null：被拒绝、`path must be a string`、`Path not found`、`Not a Python file`、单独的 `No Python files found.`、埋在其他行下面的头，或正文里的 `path:line:col: code: message`，都不会被当成计数。其他工具忽略。不需要 API key，不会调用模型、重新执行 lint，或对照工作区。空日志、没有 `lint_python` 的日志、未配对的调用和失败的调用仍然退出 0。加上 `--json` 时输出同一份清单的 JSON，其中包含完整的输出字符串。

`reads` 只读同一份 JSONL，按日志顺序列出每一次 `read_file` 调用，包括成功的调用。`files` 只按路径计数。`tools` 只按工具名计数，不显示 offset、limit 和结构化的行范围头。`failures` 列出的是所有工具的失败调用，不是完整的读取历史。每条包含 step、call id、记下的 `arguments.path`（是字符串时按原文保留，包括空字符串和只有空白的字符串；没有 path 时为 null，也不解析或改写路径）、记下的整数 `arguments.offset` 和 `arguments.limit`（布尔值、浮点数和其他非整数不算，也不用工具默认的 offset 1 和 limit 400 填上）、配对状态，以及配对结果的输出。状态为 `ok` 表示最后一个相同 `call_id` 的 `tool_result` 里 `ok` 为 true；`failed` 表示有配对结果且 `ok` 不是 true；`unpaired` 表示没有 call id，或没有共享该 id 的结果。配对输出如果是字符串，且第一行是 `<文本>  lines <start>-<end> of <total>`（`lines` 前是两个空格，三段都是纯 ASCII 数字），则 `start_line`、`end_line`、`total_lines` 从该头复制，记下的 0 仍然是 0。头成立时，后面某一行如果正好是 `...[N more lines; raise offset or limit]`（N 为纯数字），`truncated` 为 true，否则为 false；不会根据编号正文去数行。第一行对不上时，这些字段保持 null：被拒绝、`Not a file`、`offset and limit must be >= 1`、二进制文件拒绝、越过文件末尾、埋在其他行下面的头，或非字符串输出，都不会被当成行号。其他工具忽略，包括 `write_file`、`edit_file`、`list_dir`、`search`、`lint_python`、`run_pytest`、`run_shell`，以及 `read_file `（末尾空格）、`Read_file`、`read`。不需要 API key，不会调用模型、重新执行 `read_file`，或去读工作区里的目标文件。空日志、没有 `read_file` 的日志、未配对的调用和失败的调用仍然退出 0。加上 `--json` 时输出同一份清单的 JSON，其中包含完整的输出字符串。

`dirs` 只读同一份 JSONL，按日志顺序列出每一次 `list_dir` 调用，包括成功的调用。`list` 列出的是会话，不是目录调用。`files` 只按路径计数。`tools` 只按工具名计数，不显示 max_entries 和结构化的条目数头。`failures` 列出的是所有工具的失败调用，不是完整的列目录历史。每条包含 step、call id、记下的 `arguments.path`（是字符串时按原文保留，包括空字符串和只有空白的字符串；没有 path 时为 null，也不解析或改写路径，更不会填上工具默认的 `.`）、记下的整数 `arguments.max_entries`（布尔值、浮点数和其他非整数不算，也不用工具默认的 200 填上；记下的 0 仍然是 0）、配对状态，以及配对结果的输出。状态为 `ok` 表示最后一个相同 `call_id` 的 `tool_result` 里 `ok` 为 true；`failed` 表示有配对结果且 `ok` 不是 true；`unpaired` 表示没有 call id，或没有共享该 id 的结果。配对输出如果是字符串，且第一行是 `<文本>  <count> entries`（count 前是两个空格，count 是纯 ASCII 数字，然后是 ` entries` 直到行尾），则 `entries` 从该头复制，记下的 0 仍然是 0。头成立时，后面某一行如果正好是 `...[N more entries]`（N 为纯数字），`truncated` 为 true，否则为 false；不会根据后面的列表行去数条目，也不会把行分成 file、dir 或 link。第一行对不上时，这些字段保持 null：被拒绝、`Not a directory`、`path must be a string`、`max_entries must be >= 1`、埋在其他行下面的头，或非字符串输出，都不会被当成条目数。其他工具忽略，包括 `read_file`、`write_file`、`edit_file`、`search`、`lint_python`、`run_pytest`、`run_shell`，以及 `list_dir `（末尾空格）、`List_dir`、`listdir`。不需要 API key，不会调用模型、重新执行 `list_dir`，或去读工作区。空日志、没有 `list_dir` 的日志、未配对的调用和失败的调用仍然退出 0。加上 `--json` 时输出同一份清单的 JSON，其中包含完整的输出字符串。

`compare` 只读同一目录里的两份 JSONL。第一个 id 是基线，第二个是候选，差值是候选减去基线：回合数、`failures` 会列出的失败条数、各工具调用次数，以及成功的 `edit_file` / `write_file` 记下的路径（只在基线、只在候选、或两边都有）。路径按日志原文比较，不做规范化。状态与 `list` 对这份可读日志给出的词相同（`open`、`final`、`max_steps` 或 `error`）。`ended_cleanly` 表示最后一个终止事件是不是 `final`，因此可能和状态不同。这不是当前工作区的 diff，也不是模型质量分。不需要 API key，不会调用模型或重新执行工具。两边不同，或其中一边没有干净结束，仍然退出 0。加上 `--json` 时只输出这份比较的 JSON。

若 `dm-agent` 已在 `PATH` 上，可以把 `python -m dm_agent` 换成 `dm-agent`。

会话文件：

```text
examples/demo_workspace/.dm-agent/sessions/<session-id>.jsonl
```

`replay` 只根据日志重印转录，不会再次调用模型，也不会再改工作区。

配置示例：[`examples/config.example.toml`](examples/config.example.toml)。优先级从低到高：内置默认值、TOML 文件、环境变量、命令行。密钥请放在 `OPENAI_API_KEY`，不要写进仓库。会话日志只记录模型名和 base URL 的协议与主机，不记录密钥。

| 配置 | 环境变量 | 命令行 |
| --- | --- | --- |
| 密钥 | `OPENAI_API_KEY` | |
| 模型 | `OPENAI_MODEL` | `--model` |
| 接口地址 | `OPENAI_BASE_URL` | |
| 最大回合数 | `DM_AGENT_MAX_STEPS` | `--max-steps` |
| 工作区 | `DM_AGENT_WORKSPACE` | `--workspace` |
| 日志目录 | `DM_AGENT_LOG_DIR` | `--log-dir` |
| Shell / pytest 超时 | `DM_AGENT_SHELL_TIMEOUT` | |

未指定 `--config` 时，按顺序查找：`<workspace>/dm-agent.toml`、`./dm-agent.toml`、`$XDG_CONFIG_HOME/dm-agent/config.toml`（否则 `~/.config/dm-agent/config.toml`）。

`llm.provider = "openai"` 表示任何兼容 `POST {base_url}/chat/completions` 的服务（官方 API、本机 llama.cpp、vLLM 或网关）。没有实现 Anthropic 原生接口。

## 和黑盒聊天的差别

| | dm-agent | 常见托管聊天 |
| --- | --- | --- |
| 代码在哪跑 | 你的机器上，限定一个工作区 | 取决于产品自己的沙箱 |
| 留下什么 | 可 diff、可回放的 JSONL | 服务商保存的对话 |
| 工具轨迹 | 每一步计划、调用、观察都有 step id | 经常不可导出 |
| 教学 | 实验可以对照同一个 `call_id` | 中间步骤难以批改 |
| 安装 | `pip install`、一份 TOML；只有真跑模型才要密钥 | 账号和网页 |
| 离线检查 | `python -m evals.run` 不需要密钥 | 依赖在线服务 |

## 会话日志里要看什么

每一行是一个 JSON 对象，只追加、不改写。`kind` 包括 `session_start`、`user`、`thought`、`tool_call`、`tool_result`、`final`、`max_steps`、`error`。同一次工具调用和它的结果共享 `step` 与 `call_id`。

实验步骤、思考题和「应在 JSONL 里观察到什么」写在 [docs/lab-zh.md](docs/lab-zh.md)。

## 安全

文件工具和 `run_pytest` 会解析路径，拒绝工作区之外的目标，包括指向外部的符号链接。

`run_shell` 很强，但不是容器：它把工作目录和 `HOME` 固定在工作区，并在启动前拒绝文本里出现的越界绝对路径和 `..`。运行时拼出来的路径，以及访问网络，静态检查看不到。只在可信任务上使用 shell。更完整的说明见 [README.md](README.md) 的 Safety 一节。

## 开发

```bash
python -m pip install -e ".[dev]"
pytest
python -m evals.run
```

运行时依赖为零（Python 3.11+）。pytest 在 `dev` extra 里。许可证：[MIT](LICENSE)。
