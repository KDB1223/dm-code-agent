# 实验：可审计的本地 Coding Agent

本实验用 dm-agent 观察一个编程代理的完整轨迹：模型想做什么、调用了哪个工具、工具返回了什么、最后如何收束。实现是原创的，想法上来自「本地优先、每一步都可审计」的 coding agent，**不是**任何现有仓库的 fork，也没有复制第三方源码。

## 实验目标

1. 在本机安装并运行一个 ReAct 编程代理，不依赖网页聊天窗口。
2. 读懂追加写入的 JSONL 会话：用 `step` 和 `call_id` 把一次工具调用和它的观察结果对上。
3. 用离线评测确认结果可复现：没有 API key 也能得到 `score 3/3`。
4. 说明工作区禁闭（path jail）挡住了什么，以及 shell 为什么仍然要小心使用。

## 你将修改或阅读的代码

| 路径 | 作用 |
| --- | --- |
| `src/dm_agent/agent.py` | ReAct 循环：计划 → 工具 → 观察 → 重复或给出最终答案 |
| `src/dm_agent/session.py` | 追加写入 `.dm-agent/sessions/*.jsonl` |
| `src/dm_agent/safety.py` | 文件路径与 shell 文本的工作区检查 |
| `src/dm_agent/tools/lint_python.py` | 课程新增工具：语法、裸 `except`、残留 `breakpoint()` |
| `src/dm_agent/tools/run_pytest.py` | 课程新增工具：在工作区内运行 pytest 并返回计数 |
| `evals/run.py` | 用脚本化模型跑三个小题，并用 `check.py` 做黄金检查 |

## 环境

需要 Python 3.11 或更新版本。在仓库根目录执行：

```bash
python -m pip install -e ".[dev]"
pytest
python -m evals.run
```

`pytest` 应全部通过。`python -m evals.run` 的标准输出应是：

```text
fix-add        PASS
write-greet    PASS
clear-debug    PASS
score 3/3
```

这一步不需要 `OPENAI_API_KEY`。模型回合写在每个任务的 `evals/tasks/*/task.json` 里，由 `evals/harness.py` 按顺序回放。黄金检查在同目录的 `check.py`。

## 步骤

### 1. 看一次真实轨迹

```bash
python -m evals.run --transcript fix-add
```

标准输出是干跑转录（dry replay）：工具没有被重新执行，打印的是日志里已经记下的观察结果。在输出里找出下面几类事件：

- `user`：任务原文
- `thought`：模型在调用工具前写下的计划
- `tool_call` / `tool_result`：同一步（同一个 `step`）里的调用和观察，用 `call_id` 配对
- `final`：最终回答

`fix-add` 应出现成功的 `read_file`、`edit_file` 和 `lint_python`。`write-greet` 还应出现成功的 `run_pytest`。`clear-debug` 会先看到一次失败的 `lint_python`（裸 `except` 和 `breakpoint()`），编辑之后再看到一次 `status: ok`。

### 2. 打开 JSONL 而不是只看转录

离线评测把会话写在临时目录里，进程结束就删掉。要留下可以反复打开的文件，在示例工作区上跑一次真实模型，或在实验报告里贴 `--transcript` 的输出。

配置好密钥后：

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"
# 可选：export OPENAI_BASE_URL="https://api.openai.com/v1"

dm-agent run --workspace examples/demo_workspace "$(cat examples/demo_workspace/TASK.txt)"
dm-agent sessions list --workspace examples/demo_workspace
dm-agent sessions show <id> --workspace examples/demo_workspace
dm-agent sessions stats <id> --workspace examples/demo_workspace
dm-agent sessions changes <id> --workspace examples/demo_workspace
dm-agent sessions patch <id> --workspace examples/demo_workspace
dm-agent sessions files <id> --workspace examples/demo_workspace
dm-agent sessions tools <id> --workspace examples/demo_workspace
dm-agent sessions failures <id> --workspace examples/demo_workspace
dm-agent sessions timing <id> --workspace examples/demo_workspace
dm-agent sessions shell <id> --workspace examples/demo_workspace
dm-agent sessions pytest <id> --workspace examples/demo_workspace
dm-agent sessions search <id> --workspace examples/demo_workspace
dm-agent sessions lint <id> --workspace examples/demo_workspace
dm-agent sessions reads <id> --workspace examples/demo_workspace
dm-agent sessions dirs <id> --workspace examples/demo_workspace
dm-agent sessions compare <id-a> <id-b> --workspace examples/demo_workspace
dm-agent sessions replay <id> --workspace examples/demo_workspace
```

日志路径：

```text
examples/demo_workspace/.dm-agent/sessions/<id>.jsonl
```

每一行是一个 JSON 对象，追加写入，不会回头改前面的行。字段顺序里始终有 `ts`、`session_id`、`seq`、`step`、`kind`。

建议用编辑器打开该文件，完成下面的对照：

1. 找到 `kind` 为 `tool_call` 且 `tool` 为 `edit_file` 的那一行，记下 `step` 和 `call_id`。
2. 找到 `call_id` 相同的 `tool_result`。确认它的 `step` 与调用相同，`ok` 为 true，`output` 写明替换了哪一处。
3. 找到随后的 `lint_python` 或 `run_pytest` 结果，确认最终回答不是在工具失败时结束的。

`dm-agent sessions replay` 只重印这些行。它不会再次改文件。可以先复制一份 `math_utils.py`，再执行 replay，确认副本没有变化。

`dm-agent sessions stats` 同样只读 JSONL。它打印模型回合数、各工具调用次数、成功写入或修改并已记录在日志里的文件路径，以及会话是否以 `final` 干净结束。不需要 API key，也不会重新执行工具。

`dm-agent sessions changes` 只读 JSONL，按日志顺序打印已记录的成功 `edit_file` 和 `write_file` 变更（路径，以及替换文本或写入内容）。它不重新执行工具，也不对照当前工作区文件重算 diff。

`dm-agent sessions patch` 只读同一份 JSONL，把 `changes` 会列出的成功修改打成 unified diff。片段来自日志里记下的参数，不是对照当前工作区重算的 diff。`write_file` 显示为记下内容的整文件新增，而不是删掉写入前的旧字节。它不重新执行工具，也不需要 API key。

`dm-agent sessions files` 只读同一份 JSONL，列出工具调用记下的路径，以及每个工具的成功和失败次数。读取、lint、搜索和失败的修改都会计入；没有配对结果的调用算失败。它不是当前工作区的目录列表，也不重新执行工具，不需要 API key。

`dm-agent sessions tools` 只读同一份 JSONL，按工具名汇总调用：成功次数、失败次数，以及记下的路径。没有记下路径的工具（例如 `run_shell`）也会计入。失败包括结果不是成功、没有配对结果，以及没有 `call_id` 的调用。路径按日志原文保留。它不是当前工作区的目录列表，也不重新执行工具，不需要 API key。

`dm-agent sessions failures` 只读同一份 JSONL，按日志顺序列出失败的工具调用和会话 `error` 事件。结果不是成功的调用、没有配对结果的调用、以及没有记下路径的调用（例如 `run_shell`）都会列出，并带上 step、call id 和记下的输出。它不是当前工作区的目录列表，也不重新执行工具，不需要 API key。

`dm-agent sessions timing` 只读同一份 JSONL，用日志里已有的 `ts` 计算会话、每个 step、以及每次工具调用的毫秒耗时。step 的定义与 `stats` 相同。调用与最后一个相同 `call_id` 的 `tool_result` 配对。结束早于开始时耗时为 0；没有可解析的结束时间时显示未知，而不是 0。它不判断成功或失败，也不是另一份失败清单。不需要 API key，也不会调用模型、重新执行工具或对照工作区。空日志和未配对的调用仍然成功退出。

`dm-agent sessions shell` 只读同一份 JSONL，按日志顺序列出每一次 `run_shell` 调用，包括成功的调用，并带上记下的命令。状态是 `ok`、`failed` 或 `unpaired`。被拒绝的命令在结果不是成功时记为 `failed`。它不重新执行命令，不需要 API key，也不会调用模型或对照工作区。空日志和失败的调用仍然成功退出。

`dm-agent sessions pytest` 只读同一份 JSONL，按日志顺序列出每一次 `run_pytest` 调用，包括成功的调用，并带上记下的测试路径、keyword，以及结果头里已有的 passed/failed/errors 计数。状态是 `ok`、`failed` 或 `unpaired`。没有结构化头时这些计数为空，而不是 0。它不重新执行 pytest，不需要 API key，也不会调用模型或对照工作区。空日志和失败的调用仍然成功退出。

`dm-agent sessions search` 只读同一份 JSONL，按日志顺序列出每一次 `search` 调用，包括成功的调用。每条带上记下的 pattern、path、glob、literal、max_results 和配对状态；结果头格式正确时还带上从该头复制的 match_count、files_searched、truncated。记下的 0 仍然是 0，对不上的输出这些字段为空而不是 0。它不是对当前工作区的实时搜索，不会编译 pattern、遍历文件、调用模型，也不需要 API key。空日志和失败的调用仍然成功退出。加上 `--json` 时输出同一份清单，其中包含完整的输出字符串。

`dm-agent sessions lint` 只读同一份 JSONL，按日志顺序列出每一次 `lint_python` 调用，包括成功的调用，并带上记下的路径。配对状态是 `ok`、`failed` 或 `unpaired`。结果头的前三行格式正确时，`lint_status`、`files`、`issues` 从该头复制，记下的 0 仍然是 0；第四行正好是 `note: stopped after 200 files` 时 `truncated` 为 true，否则为 false。对不上的输出这些字段为空而不是 0。发现了问题的一次 lint 配对状态是 `failed`，因为工具记下的 `ok` 是 false；`path must be a string`、`Path not found`、`Not a Python file` 这类校验错误没有结构化头，解析字段为空。它不重新执行 lint，不需要 API key，也不会调用模型或对照工作区。空日志和失败的调用仍然成功退出。加上 `--json` 时输出同一份清单，其中包含完整的输出字符串。

`dm-agent sessions reads` 只读同一份 JSONL，按日志顺序列出每一次 `read_file` 调用，包括成功的调用，并带上记下的路径、整数 offset 和 limit。配对状态是 `ok`、`failed` 或 `unpaired`。结果第一行是 `<文本>  lines <start>-<end> of <total>`（`lines` 前两个空格，数字为 ASCII）时，`start_line`、`end_line`、`total_lines` 从该头复制，记下的 0 仍然是 0；后面有一行正好是 `...[N more lines; raise offset or limit]` 时 `truncated` 为 true，否则为 false。对不上的输出这些字段为空而不是 0。空文件头 `lines 0-0 of 0` 会记下 0。`Not a file`、`offset and limit must be >= 1`、二进制拒绝和越过末尾没有结构化头，解析字段为空。路径按日志原文保留，不会解析，也不会填上工具默认的 offset 1 和 limit 400。它不重新执行 `read_file`，不需要 API key，也不会调用模型或去读工作区文件。空日志和失败的调用仍然成功退出。加上 `--json` 时输出同一份清单，其中包含完整的输出字符串。

`dm-agent sessions dirs` 只读同一份 JSONL，按日志顺序列出每一次 `list_dir` 调用，包括成功的调用，并带上记下的路径和整数 max_entries。配对状态是 `ok`、`failed` 或 `unpaired`。结果第一行是 `<文本>  <count> entries`（count 前两个空格，数字为 ASCII，行以 ` entries` 结束）时，`entries` 从该头复制，记下的 0 仍然是 0；后面有一行正好是 `...[N more entries]` 时 `truncated` 为 true，否则为 false。对不上的输出这些字段为空而不是 0。空目录头 `0 entries` 会记下 0。`Not a directory`、`path must be a string`、`max_entries must be >= 1` 没有结构化头，解析字段为空。路径按日志原文保留，不会解析，也不会填上工具默认的 `.` 或 max_entries 200。它不重新执行 `list_dir`，不需要 API key，也不会调用模型或去读工作区。空日志和失败的调用仍然成功退出。加上 `--json` 时输出同一份清单，其中包含完整的输出字符串。

`dm-agent sessions compare` 只读两份已有 JSONL，比较基线会话和候选会话。差值是候选减去基线：回合数、失败条数（与 `failures` 列出的条数相同）、各工具的调用次数，以及成功 `edit_file` / `write_file` 记下的路径。路径按日志原文比较。它不是当前工作区的 diff，也不是模型质量分。不需要 API key，也不会重新执行工具。两边不同时命令仍然成功退出。

### 3. 观察工作区禁闭

在 Python 里对一个临时目录调用（或直接阅读 `tests/test_safety.py`）：

- `read_file` 请求 `../` 或 `/etc/passwd` 时，日志里的 `tool_result` 应以 `Refused` 开头，且 `ok` 为 false。
- 工作区里的符号链接如果指向外部文件，解析后同样被拒绝。
- `run_shell` 的命令文本里如果出现工作区以外的绝对路径（包括写在 Python 字符串里的 `/etc/passwd`），命令不会启动。
- `cd` 到工作区子目录是允许的；`cd ..` 会在启动前被拒绝。

同时写进实验报告：shell **不是**容器。它把 `cwd` 和 `HOME` 固定在工作区，并做静态路径检查。运行时拼接出来的路径、以及访问网络，仍然可能发生。只在你信任的任务上使用 `run_shell`。

### 4. 自己改一处并让评测失败一次（可选）

把 `evals/tasks/01_fix_add/task.json` 里的 `new` 暂时改错（例如仍写成减法），运行 `python -m evals.run`。分数应变为 `score 2/3`，`fix-add` 为 `FAIL`，标准错误里能看到黄金检查的断言。改回后分数恢复为 `3/3`。不要把改错的版本提交。

## 思考题

1. 为什么干跑回放不能代替重新执行工具？什么时候回放是更合适的审计方式？
2. `clear-debug` 里第一次 `lint_python` 的 `ok` 为什么是 false？如果代理在那一次之后就给出最终答案，评测为什么仍然不会通过？
3. 把 API 密钥放进 `llm.api_key` 和放进 `OPENAI_API_KEY`，哪一个会写进会话日志？阅读 `session_start` 事件验证你的判断（日志里应出现模型名和主机名，不应出现密钥）。
4. 如果模型调用 `run_shell` 执行 `python3 -c 'open("/etc/passwd")'`，静态检查为什么能拒绝它？构造一个静态检查看不到、但仍然危险的命令，并说明这为什么意味着 shell 不能当成安全沙箱。

## 可以提交的材料

- `pytest` 与 `python -m evals.run` 的输出（应为 `score 3/3`）。
- 一份会话转录，并标出一对 `call_id` 相同的 `tool_call` 与 `tool_result`。
- 对思考题 2 和 4 的简短回答。
