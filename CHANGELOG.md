# Release notes

## SDK 0.3.2 — 2026-12-30

- 托管 Skill 的下载和归档读取上限从 10 MiB 提高到 30 MiB。解压后或从本地目录加载时，单个 Skill 的文件总大小上限从 10 MiB 提高到 50 MiB。

## SDK 0.3.1 — 2026-12-21

- 基础 SDK 支持显式 Workspace 任务范围，保留历史 Team 请求格式，防止旧协作包在无团队任务中使用默认团队。

## Collaboration 0.1.6 — 2026-12-21

- 协作包支持 Team 和 Workspace 的 Direct 任务，新增启动、进度、阻塞、失败、任务文件写入和结果提交工具，补充评审修改及恢复流程。

## SDK 0.3.0

- 托管 MCP 支持 Modern 协议，保留旧协议握手和 SSE 直连。控制面依赖升级至 `alibabacloud-agentcore20260804==3.11.0`。
- `[mcp]` 兼容 `mcp>=1.21.2,<2` 和 `mcp>=2.3,<3`。CrewAI 等依赖 MCP 1.x 的框架可以继续使用旧协议服务。访问仅支持 Modern 的托管服务时，需要支持 MCP 2.x 的环境。
- MCP 2.x 原生返回值使用 `result.is_error` 和 `result.structured_content`，协议异常类型为 `mcp.MCPError`。使用 MCP 1.x 时保留原有类型和字段。
- 同时使用协作功能时，请通过 `pip install -U "alibabacloud-agentcore-sdk[collaboration]"` 升级两个包，按需加入其他扩展。

## Collaboration 0.1.5

- 支持基础 SDK 0.3.x，继续兼容 0.1.x 和 0.2.x。

## SDK 0.2.0 — 2026-12-15

- 基础安装不再包含 LiteLLM。托管模型、MCP、Skill、Memory、凭证和服务端接口的用法不变。
- 使用 `direct_model()` / `AsyncModelClient.direct()` 的应用，升级时将安装项改为 `alibabacloud-agentcore-sdk[litellm]`（可与原有 extras 合并）。包括直连 OpenAI 协议服务的场景，调用代码无需修改。
- `google-adk` 和 `crewai` extras 显式包含 LiteLLM，保持现有框架安装方式；LangChain、LangGraph 等其余框架不会由 SDK 额外引入 LiteLLM。
- 基础包允许 OpenAI 2.x 和 3.x。LiteLLM 及所选框架仍可能有更窄的 OpenAI 版本要求，以最终依赖解析结果为准。
- LiteLLM extra 保留已验证的 `1.102.4` 版本，避免把依赖拆分与后端升级混在一起。
- 原地升级可能保留 LiteLLM 1.102.4，它要求 OpenAI `>=2.20.0,<3`。如需使用 OpenAI 3.x，请在干净环境中按需安装依赖，并运行 `pip check` 检查兼容性。尚未调整安装声明的直连应用可暂时约束 SDK `<0.2`。
- 已安装协作包的应用请同时升级两个包，执行 `pip install --upgrade "alibabacloud-agentcore-sdk[collaboration]"`。使用直连模型时请同时指定 `litellm` 扩展。

## Collaboration 0.1.4 — 2026-12-15

- 支持基础 SDK 0.2.x，继续兼容 0.1.x。

## SDK 0.1.11 — 2026-11-26

- 支持检索 AgentCore 原生知识库，并提供同步、异步调用与框架工具适配。
- 新增可选的 `agentcore.BaseModel`，支持业务模型按下划线字段名或驼峰别名输入，默认按驼峰别名序列化，并支持显式别名和 Pydantic 配置覆盖。
- 补充 LangChain／LangGraph 自定义工具参数模型示例与回归测试。

## SDK 0.1.10 — 2026-11-19

- 高代码本地调试支持省略 `matrixUrl` 的调试 Token。模型和 MCP 可继续使用平台网关，已有携带 Matrix 地址的纳管 Token 仍可使用。

## SDK 0.1.9 — 2026-11-19

- 绑定凭据使用的 Workload Access Token（WAT）在到期前 30 秒按需刷新。刷新遇到临时故障时，可继续使用仍有效且未被拒绝的旧票。
- AgentIdentityData 拒绝 WAT 时，清除缓存并换票重试一次。第二次也被拒绝时，清除该票并返回错误。
- 移除此前未发布的独立 Memory Plugin 源码和构建配置。

## SDK 0.1.8 — 2026-11-17

- LangChain、LangGraph、AgentScope、Google ADK、PydanticAI 和 CrewAI 的 Memory 适配器支持直接使用 Context Memory 客户端检索记忆和写入本轮对话事件，保留原有 MemoryStore 用法。
- 检查逐事件写入回执，并按接口上限分批提交；Google ADK 导入保留原始事件时间戳。
- 修复旧 Memory 接口的部分成功结果与多个任务 ID 处理，避免丢失已返回的结果。
- 更新框架用法示例并补充回归测试。

## SDK 0.1.6 — 2026-11-03

- 支持通过环境变量选择默认模型和 AgentSpec，以及批量加载多个 MCP 和带独立版本的 Skill。
- 显式资源参数保持优先，默认模型和版本不跨资源继承；新增使用示例和配置解析、公共入口回归测试。

## SDK 0.1.5 — 2026-10-30

- 平台 MCP 调用从当前请求上下文透传 WAT，按请求隔离身份；直接连接第三方 MCP 时不自动附加平台身份。
- 支持每次 MCP 工具调用传入业务 Header，并在同一请求内复用 MCP 会话。
- 请求结束时清理会话，兼容同步和异步调用；恢复重定向兼容性，跨源重定向不转发 WAT。

## Collaboration 0.1.3 — 2026-10-22

- 新增房间附件下载与发送工具，按当前房间中的 Matrix Event ID 下载附件到工作区，并将本地文件或图片作为原生 Matrix 消息回复。
- 内置 `room-files` Skill；文件解析和图片理解继续使用应用已有的工具，无需加入 Team 即可处理房间文件。
- 支持请求取消时清理下载中的临时文件；发送结果不确定时保留事务信息，避免盲目重传导致重复消息。

## 0.1.4 — 2026-10-19

- 新增 Agent 模版读取入口 `core.templates.get()`，支持异步和同步调用，按指定版本或 `latest` 标签加载 Workspace 中的模版。
- 通过 `template.instruction` 获取主 Agent 的 Prompt，通过 `load_skills()` 按需加载随包静态 Skill 和引用的云端 Skill；模型仍由应用独立选择。
- Skill 加载支持并发复用和成功结果缓存；同一模版的静态 Skill 保持同级目录，兼容现有工具的相对路径命令执行。
- 补充 LangChain 使用示例，以及模版解析、真实 HTTP 协议和工具执行的回归测试。

## 0.1.3 — 2026-10-18

- Memory 写入默认改为异步提取，`add_memories()` 返回任务 ID。需要立即读取记忆 ID 时，显式传入 `sync=True`。
- 新增 `get_memory_task(task_id)`，用于查询提取进度、记忆 ID 和任务错误；写入支持通过 `reference_time` 指定时间参考点。
- LangChain、LangGraph、AgentScope、Google ADK、Pydantic AI 和 CrewAI 的记忆回写改为等待任务受理，不等待提取完成。
- 修复 Google ADK 适配器加载不相关扩展依赖的问题。
- 将 LiteLLM 固定为 `1.102.4`，修复已知的启动异常。
