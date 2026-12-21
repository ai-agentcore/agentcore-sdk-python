# AgentCore Collaboration for Python

为 AgentCore Agent 添加 Worker 任务协作能力，包括任务执行、进度反馈和成果提交。

这是基础 SDK 的可选扩展包，可以独立安装和升级。

协作能力目前按白名单开放，需先在 AgentCore 平台开通。安装本包不会自动开通平台协作能力。

## 安装

公开发行版的安装方式（可用版本以正式发布为准）：

```bash
pip install "alibabacloud-agentcore-sdk[collaboration]"
```

协作包 0.1.6 适用于基础 SDK `>=0.1.0,<0.4.0`。

本页使用 LangChain，完整服务示例还需要 Server 支持。请额外安装：

```bash
pip install "alibabacloud-agentcore-sdk[langchain,server]"
```

使用其他框架时，按需选择对应的 [框架 extra](../../examples/README.md)。

## 使用

在 AgentCore 配置协作身份。团队任务需要加入对应团队并担任 Worker，Workspace Direct 任务允许没有团队。将协作指令、工具及 Skill 加入 Agent。

```python
from agentcore import AsyncAgentCore
from agentcore.integrations.langchain import skill_tools, tools

core = AsyncAgentCore.auto()
worker = core.collaboration.worker()

instructions = worker.compose_prompt("完成分配的业务任务。")
agent_tools = [*tools(worker.tools()), *skill_tools(worker.skills())]
# 将 instructions 和 agent_tools 传给 LangChain Agent。
# 应用退出时 await core.aclose()。
```

完整示例见 [LangChain 协作服务](../../examples/collaboration_agent.py)。其他框架可使用各自的工具适配器。

建议通过 `AgentCoreServer` 接收协作任务；自建服务器需要在完整的 Agent 执行范围内使用 `worker.request_context(headers)`，并确保请求来自受信任的调用方。

## Direct 任务与子任务

使用 Team Direct 和 Workspace Direct 任务时，请同时升级基础 SDK 和协作包。原有子任务仍可使用。

```sh
python -m pip install -U "alibabacloud-agentcore-sdk[server,langchain]>=0.3.1" "alibabacloud-agentcore-collaboration>=0.1.6"
```

应用沿用上面的接入方式，向模型提供当前通知，确保注册全部 Worker 工具和加载 Skill 的工具。自行维护工具白名单或缓存 Prompt 的应用需要同步刷新。模型按 `task-execution` 指令调用工具，Task Service 负责最终鉴权和状态变更。应用无需解析卡片、代替模型启动任务或另起 Task 心跳线程。

| 场景 | Worker 行为 |
| --- | --- |
| 顶层 Direct | 根据通知中的精确 ID 调用 `agentteams_get_task` 获取任务要求。确认分配后用 `agentteams_start_task` 启动 pending 任务。 |
| 执行中 | 用 `agentteams_report_task_progress` 报告进展，缺少输入时调用 `agentteams_block_task`，遇到不可恢复错误时调用 `agentteams_fail_task`。 |
| 交付与评审 | 用 `agentteams_write_task_file` 或 `agentteams_write_task_file_from_path` 上传交付物，再用 `agentteams_submit_task_result` 提交摘要和文件引用。收到修改通知后读取最新结果和评审事件，实际修改后在 running 状态重新提交。 |
| 子任务 | 优先用 `agentteams_get_subtask` 获取任务说明，根据返回的父任务 ID 调用 `agentteams_get_task`。继续使用原有子任务工具。 |

每次写入 Direct 任务前，Worker 都会重新核对任务 ID、房间、任务范围、完整 Matrix 用户 ID、执行模式、归档和运行状态。团队名称和服务端的团队 ID 可以不同。仅允许在所属任务房间操作，开始要求 `pending`，后续写入要求 `running`。

- Team 任务沿用 `roomKind=task` 和 `teamId`，允许显式 `taskScope=team`。历史消息可省略范围。
- Workspace 任务要求 `roomKind=task`、显式 `taskScope=workspace` 且无 `teamId`。允许 `spec.teams: []`，仍需配置自身 Matrix 身份与令牌。`agentteams_get_team_context` 只返回自身身份和空团队列表。只允许操作当前分配的任务、历史与任务文件，禁用团队列表查询、团队文件、房间附件和子任务工具。
- 新基础 SDK 默认阻止旧协作包在 Workspace 任务中读取上下文，避免自动选择默认团队。新协作包搭配旧基础 SDK 时可继续处理原有 Team 请求。Workspace 需要同时升级两包，并由平台传递范围。自定义上下文读取方只有在实现同等隔离后才能传入 `supports_workspace_tasks=True`。

## 使用自己的 Server

不使用 `AgentCoreServer` 时，也可以将协作工具接入已有应用。沿用上面的 `core`、`worker`、`instructions` 和 `agent_tools`，构建一次 Agent：

```python
from langchain.agents import create_agent
from agentcore.integrations.langchain import model

agent = create_agent(
    model=model("test-mc", model_name="qwen3.8-max"),
    system_prompt=instructions,
    tools=agent_tools,
)
```

在现有 Server 的请求处理函数中，将请求头和解析后的消息传入以下接入函数。普通调用：

```python
async def invoke_agent(headers, messages):
    with worker.request_context(headers):
        return await agent.ainvoke({"messages": messages})
```

流式调用：

```python
async def stream_agent(headers, messages):
    # 绑定发生在生成器内部，覆盖完整迭代和工具执行。
    with worker.request_context(headers):
        async for update in agent.astream(
            {"messages": messages}, stream_mode="updates"
        ):
            yield update
```

这些函数返回 LangChain 的结果或更新，不是 AG-UI / OpenAI 协议响应。自建 Server 负责解析请求、按平台配置的协议编码响应，并在客户端断开时取消执行、关闭生成器。不要只在 Context 内创建生成器、退出 Context 后再消费它。

请求入口应先完成鉴权，并从可信平台入口接收 `X-AgentCore-Collaboration-Context` 和 `X-AgentCore-Session-ID`，不能直接信任任意客户端提供的协作 Header。`worker.request_context()` 只绑定协作上下文，不代替入口鉴权，也不绑定 SDK 的普通请求 Context。

应用退出时调用 `await core.aclose()`。这些接入函数不需要 `server` extra；安装协作和 LangChain extra，以及应用自己使用的 Web 框架即可。

## 协作环境配置

协作工具调用时重新读取运行时 env 文件（默认 `/var/run/agentcore/agent/env`）。任务服务地址和具名 Matrix Token 优先使用文件中的值，缺少的字段从进程环境变量补充。文件不存在时允许仅使用环境变量；必需字段仍缺失、文件无法读取或格式错误时，调用报错，不静默回退。文件中的凭证更新会在后续调用中生效，不会被旧的进程环境变量覆盖。

## Matrix 房间附件

注册上述工具和 Skills 后，会包含 `room-files` Skill 以及两个工具，无需修改 AG-UI / OpenAI 消息格式，也不需要增加附件 Header：

| 工具 | 参数 | 成功结果 `data` |
|---|---|---|
| `agentteams_download_room_file` | `event_id` | `event_id`、`local_path`、`filename`、`content_type`、`size` |
| `agentteams_send_room_file` | `local_path`、可选 `caption` | `event_id`、`filename`、`status: "sent"` |

支持未加密的普通文件、PNG/JPEG/GIF/WebP 图片收发；其他图片类型按普通文件发送。群聊可先上传文件，再回复该文件并 @Agent。转发输入只包含附件摘要及事件 ID；工具按当前请求的房间取得附件，Token 和媒体 URL 不会交给模型。房间文件不要求属于某个 Team，但需要有效 Matrix 身份、当前请求 Context 及房间访问权限。

下载保存在协作工作目录的独立 `attachments/` 子目录中，失败或取消时清理半文件。上传只允许该工作目录中的普通文件，不接受越界路径或符号链接。文件大小受 Matrix 媒体上限约束。成功下载文件由应用管理保留周期，SDK 不在会话结束时删除。

下载只完成文件传输，不代表模型已读懂文件。应用需要注册自己的文本、文档或图片读取工具；图片还需要支持视觉的模型。参见 [AgentScope 原生 Read/Write 接入示例](../../examples/collaboration_room_files.py)，SDK 不另包通用读取工具。

安装 `agentscope,collaboration,server` extras，配置运行时后可执行：

```bash
uvicorn examples.collaboration_room_files:server --host 0.0.0.0 --port 8080
```

示例使用 `test-mc` 模型连接，可通过 `EXAMPLE_MODEL_NAME` 指定该连接下的视觉模型。工作目录使用 `AGENT_WORKSPACE`（默认当前目录），必须与读取工具共享同一文件系统。

发送成功后，Matrix 房间会出现回复当前消息的原生附件；这不会提交 Task Result，也不会结束 Agent Run。只有返回 `status: "sent"` 才可确认送达。`COLLABORATION_ROOM_FILE_SEND_UNKNOWN` 表示结果无法确认，不要盲目再次调用发送工具。

自建 Server 沿用上文的 `worker.request_context(headers)`，无需预下载附件。先升级协作包和 Agent，再部署支持附件摘要的转发组件。

## 升级

```bash
pip install -U alibabacloud-agentcore-collaboration
```

保持基础 SDK 版本兼容，升级后重启应用即可使用新的协作能力。镜像部署时请重新构建镜像。
