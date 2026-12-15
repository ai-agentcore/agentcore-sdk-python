# AgentCore SDK for Python

使用 Python 构建 Agent，连接 AgentCore 云端资源或自有服务，并与常用 Agent 框架集成。

[AgentCore 官网](https://www.aliyun.com/product/agentcore) · [官方文档](https://help.aliyun.com/zh/agentcore/) · [示例指南](examples/README.md)

## 从这里开始

| 你想做什么 | 入口 |
| --- | --- |
| 连接平台上的模型、MCP 和 Skill | [云端资源](#使用云端资源) |
| 在本地调用高代码 Agent 的平台模型和 MCP | [本地调试](#本地调试高代码-agent) |
| 在部署时选择模型、模版、MCP 和 Skill | [环境变量配置](#通过环境变量选择资源) |
| 使用自己的模型、MCP 或本地 Skill | [自定义资源](#使用自定义资源) |
| 检索原生知识库中的文档 | [原生知识库](#使用原生知识库) |
| 为 Agent 添加长期记忆 | [Memory](#使用-memory) |
| 原生 Context 事件与完整记忆检索 | [Context Memory](#使用原生-context-memory) |
| 为自有 harness 显式采集事件和召回 | [原生 Context Memory 示例](examples/context_memory.py) |
| 配置 MCP 凭证与固定 Header | [凭证与 Header](#凭证与-mcp-header) |
| 接入已有 Agent 框架 | [框架集成](#框架集成) |
| 将 Agent 发布为 HTTP 服务 | [服务协议](#提供-agent-服务) |
| 为业务参数使用驼峰 JSON 字段 | [业务数据模型](#业务数据模型) |

## 功能

- **模型**：访问托管模型，或连接自定义模型服务。
- **工具与 Skill**：接入 MCP 服务，使用云端或随应用分发的 Skill。
- **记忆**：检索和保存长期记忆，接入框架的 Agent 执行流程。
- **凭证**：按名称获取托管 API Key，或为 MCP 显式绑定 Header 凭证。
- **服务协议**：通过 AG-UI 或 OpenAI Chat Completions 提供 Agent 服务。

支持 LangChain、LangGraph、AgentScope、Google ADK、PydanticAI 和 CrewAI。

## 安装

需要 Python 3.10+；AgentScope 2.x 需要 Python 3.11+。

```bash
pip install alibabacloud-agentcore-sdk

# 按需安装 MCP、服务端和框架支持
pip install "alibabacloud-agentcore-sdk[mcp,server,langchain]"
```

按使用场景选择 extras：`mcp`、`server`、`credentials`、`litellm`、`langchain`、`langgraph`、`agentscope`、`google-adk`、`pydantic-ai`、`crewai`。

## 快速开始

### 使用云端资源

先参考[官方文档](https://help.aliyun.com/zh/agentcore/)创建 Workspace，再按需准备模型连接、MCP 和 Skill，并为 Agent 授予访问权限。以下代码在部署到 AgentCore 的应用中运行；将资源名称替换为当前 Workspace 中自己的资源名称。只使用模型时，无需创建 MCP 或 Skill。

```python
import asyncio

from agentcore import AsyncAgentCore


async def main():
    async with AsyncAgentCore.auto() as core:
        model = await core.model("test-mc", model="qwen3.8-max")
        response = await model.invoke([{"role": "user", "content": "你好"}])
        print(response["choices"][0]["message"]["content"])

        mcp = await core.mcp("test-mcp")
        print([tool.name for tool in await mcp.list_tools()])

        skill = await core.skills.managed("test-skill")
        print(skill.name)


asyncio.run(main())
```

### 本地调试高代码 Agent

1. 安装 Python SDK `0.1.10` 或更高版本。
2. 从 AgentCore 获取该 Agent 的调试 Token，将其设为本地进程的 `AGENTCORE_DEBUG_TOKEN` 环境变量。
3. 启动本地程序，调用该 Agent 已获授权的模型或 MCP。初始化和调用方式可参考上方示例。

### 凭证与 MCP Header

在平台创建凭证并授权后，使用 `await core.credentials.get(name)` 按名称获取。API Key 凭证通过 `credential.value` 读取；MCP Header 凭证通过 `credential.as_headers()` 读取。不要将凭证值写入日志或提交到代码仓库。

托管 MCP 可在创建时显式绑定 MCP Header 凭证，并追加固定 Header。只有该 MCP 在凭证允许的应用范围内时才能使用：

```python
mcp = await core.mcp(
    "test-mcp",
    credential_name="my-mcp-credential",  # 可省略；须在平台创建并允许访问该 MCP
    headers={"x-business-id": "my-app"},  # 可省略
)
```

Header 作用于该客户端的握手、工具发现和工具调用，不是请求级身份上下文。
SDK 会复制配置，不同 Header 配置使用不同客户端和 Session；不传时保持原有行为。
合并顺序为平台 Header → 凭证 Header → 自定义 Header；名称大小写不敏感，冲突直接报错，不做覆盖。
`Authorization`、平台已配置的 Header，以及 `Host`、`Mcp-Session-Id`、`Mcp-Protocol-Version` 等协议维护字段不可覆盖。
HTTP Header provider 在每次发送请求时求值，Session 复用不影响 Header 更新。
托管 MCP 使用 Streamable HTTP；直连 MCP 保留 `headers_provider`，stdio 不承载 HTTP Header。
不要修改共享客户端来切换用户身份。Header 的内容由业务明确选择，不自动透传入站请求头。
固定 Header 不等于可信身份。完整示例见 [MCP 凭证与 Header](examples/mcp_credentials.py)。

### 使用自定义资源

连接自有模型、MCP 服务，无需在 AgentCore 注册资源。使用 `direct_model()` 需安装 `litellm` extra；以下示例同时使用 MCP：

```bash
pip install "alibabacloud-agentcore-sdk[litellm,mcp]"
```

`google-adk` 和 `crewai` extras 已包含所需的 LiteLLM 依赖。


```python
import asyncio
import os

from agentcore import AsyncAgentCore


async def main():
    async with AsyncAgentCore() as core:
        model = core.direct_model(
            provider="openai",
            model=os.environ["CUSTOM_MODEL_NAME"],
            base_url=os.environ["CUSTOM_MODEL_BASE_URL"],
            api_key=os.environ["CUSTOM_MODEL_API_KEY"],
        )
        response = await model.invoke([{"role": "user", "content": "你好"}])
        print(response["choices"][0]["message"]["content"])

        mcp = core.direct_mcp(url=os.environ["CUSTOM_MCP_URL"])
        print([tool.name for tool in await mcp.list_tools()])


asyncio.run(main())
```

本地 Skill 加载方式及完整配置见 [自定义资源示例](examples/direct_resources.py)。

## 使用 Agent 模版

在当前 Workspace 中准备一个已发布的 Agent 模版，并授予应用相应的模版和 Skill 读取权限：

```python
async with AsyncAgentCore.auto() as core:
    template = await core.templates.get("my-agent-template", version="1.0.0")
    instruction = template.instruction
    skills = await template.load_skills()
```

`instruction` 是模版主 Agent 的 Prompt 字符串。`load_skills()` 按需加载随包 Skill 和引用的云端 Skill，返回现有 `Skill` 对象，可直接交给各框架的 `skill_tools()`。模型由应用独立配置。

省略模版版本时使用 `latest` 标签；同一个模版对象成功加载 Skill 后会复用结果，不自动跟随引用标签变化。同步 `AgentCore` 提供相同入口，无需 `await`。请在 Core 的生命周期内加载和使用 Skill。完整用法见 [Agent 模版示例](examples/agent_template.py)。

## 通过环境变量选择资源

部署时可通过进程环境变量配置一个默认模型、一个 Agent 模版（AgentSpec），以及多个 MCP 和 Skill，不必把资源名称写死在代码中。先在当前 Workspace 准备对应资源并授予应用访问权限。使用 MCP 时需安装 `alibabacloud-agentcore-sdk[mcp]`。

| 环境变量 | 内容 |
| --- | --- |
| `AGENTCORE_MODEL_CONNECTION_NAME` | 默认模型连接名称 |
| `AGENTCORE_MODEL_NAME` | 默认连接下的模型名称，可选；省略时沿用连接的模型选择规则 |
| `AGENTCORE_AGENT_SPEC_NAME` | 默认 AgentSpec 名称 |
| `AGENTCORE_AGENT_SPEC_VERSION` | AgentSpec 版本，可选；省略时使用 `latest` 标签 |
| `AGENTCORE_MCP_NAMES` | MCP 名称的 JSON 字符串数组 |
| `AGENTCORE_SKILLS` | Skill 的 JSON 对象数组；每项包含 `name` 和可选的 `version`，省略版本时使用 `latest` 标签 |

例如，将下列名称和版本替换为自己 Workspace 中的资源：

```bash
export AGENTCORE_MODEL_CONNECTION_NAME=test-mc
export AGENTCORE_MODEL_NAME=qwen3.8-max
export AGENTCORE_AGENT_SPEC_NAME=my-agent-spec
export AGENTCORE_AGENT_SPEC_VERSION=1.0.0
export AGENTCORE_MCP_NAMES='["test-mcp","another-mcp"]'
export AGENTCORE_SKILLS='[{"name":"test-skill"},{"name":"another-skill","version":"1.0.0"}]'
```

```python
async with AsyncAgentCore.auto() as core:
    model = await core.model()
    mcps = await core.mcps_from_env()
    skills = await core.skills.from_env()
    template = await core.templates.get()
    instruction = template.instruction
```

[完整示例](examples/environment_resources.py)。同步 `AgentCore` 提供相同入口，无需 `await`。Python 框架便捷函数（如 LangChain 的 `model()`）也支持省略资源名。

显式传资源名时保持原有行为，不继承默认连接的模型名称或默认 AgentSpec 的版本；省略资源名时，也可显式传模型名称或版本覆盖对应默认值。MCP／Skill 未配置时批量入口返回空列表，配置为 `[]` 也表示不加载；非法 JSON 或列表项会在调用相应入口时报错。

只需配置实际使用的资源。SDK 不自动加载这些资源，也不自动将 AgentSpec 内的 Skill 与环境变量 Skill 合并。同一个已初始化客户端不会随环境变量变化自动切换资源；修改后请重新创建客户端或重新部署。认证与访问权限的配置方式不变。

## 使用原生知识库

在 AgentCore 中准备知识库并完成文档导入，确认应用具有该知识库的检索权限。使用同一 Workspace 下的知识库 ID 进行检索：

```python
from agentcore import AgentCore

with AgentCore.auto() as core:
    kb = core.knowledge_base("你的知识库 ID")
    result = kb.search("产品如何配置？", top_k=5)
    for chunk in result.chunks:
        print(chunk.file_name, chunk.content)
```

`AsyncAgentCore` 的用法相同，检索时使用 `await kb.search(...)`。

返回结果包含切片正文、文档来源和相关性评分，可将正文作为上下文传给 Agent。支持关键词、向量、混合检索，以及重排和元数据过滤；省略的参数沿用知识库配置。评分用于排序，不代表准确率。

完整示例见 [知识库检索](examples/knowledge_base.py)。

## 使用 Memory

Memory 用于保存和检索长期记忆，也支持查询、更新、删除记忆以及查看会话消息。使用前，在 AgentCore 中创建 MemoryStore 并授予应用访问权限。

```python
import asyncio

from agentcore import AsyncAgentCore
from agentcore.memory import MemoryScope


async def main():
    async with AsyncAgentCore.auto() as core:
        store = core.memory_store("test-memory")
        # 默认异步提交：收到 task_id 即返回，不等待服务端完成记忆提取。
        submission = await store.add_memories(
            scope=MemoryScope(user_id="example-user", session_id="session-1"),
            text="用户喜欢简短的中文回答。",
        )
        print(submission.task_id)

        # 按需查询任务；SDK 不会自动轮询。
        for task_id in submission.task_ids or (submission.task_id,):
            task = await store.get_memory_task(task_id)
            print(task.status, task.memory_ids, task.error)

        # Newly added memories may take time to become searchable.
        result = await store.search_memories(
            "用户有哪些回答偏好？",
            scope=MemoryScope(user_id="example-user"),
            top_k=5,
        )
        for hit in result.memories:
            print(hit.memory.content.text)


if __name__ == "__main__":
    asyncio.run(main())
```

- `user_id`、`agent_id`、`session_id` 是彼此独立的记忆范围字段；写入时都可省略，服务端会将未传字段归入默认范围。
- 查询时只传需要精确匹配的字段，未传字段按通配范围查询；响应中的默认范围字段会表现为 `None`。
- `list_memory_session_messages` 要求 `session_id`，并且 `user_id`、`agent_id` 至少传一个。
- `add_memories` 默认 `sync=False`，返回 `AddMemoriesSubmission(task_id)`，表示任务已受理，不代表记忆提取完成。可用 `get_memory_task` 查询：`PENDING`/`RUNNING` 表示仍在处理，`memory_ids` 包含已生成的记忆，失败时也可能保留部分结果；错误原因可查看 `error`。如果返回了 `task_ids`，需分别查询其中的任务，单个任务完成不代表全部提取完成。结果未知、超时或连接断开时不要自动重提 Add。
- 需要等待提取结果时，显式传 `sync=True`，返回 `AddMemoriesResult(memory_ids)`。已有代码若直接读取 `memory_ids`，请补上 `sync=True`，或改用任务查询。此默认值同时适用于 `AsyncAgentCore` 和同步的 `AgentCore`。
- `reference_time` 是可选的带时区 RFC3339 字符串，原样传给服务端，用于解释文本中的相对时间。
- MemoryStore 的 `extractInstructions` 由控制面配置，只影响后续写入；本数据面客户端不提供 MemoryStore CRUD，也不会重处理已有记忆。
- 分区标识由可信业务上下文提供，不替代访问权限控制。

示例会写入真实数据，建议使用测试记忆空间。新写入的记忆可能需要一定时间才能检索到，首次查询可能为空。

完整代码见 [Memory 基础示例](examples/memory.py)；让 Agent 自动检索并使用记忆，参见 [六框架 Memory 示例](examples/memory_frameworks/README.md)。

## 使用原生 Context Memory

`AsyncAgentCore.context_memory(name, endpoint=None)` 绑定已有 MemoryStore，提供 `create_events`、`list_events` 和 `search_memories`。同步 `AgentCore.context_memory` 使用同一 portal，方法参数相同。

```python
from agentcore import AsyncAgentCore
from agentcore.memory import MemoryScope, MemoryType

async def recall(query, trusted_agent, trusted_team):
    async with AsyncAgentCore.auto() as core:
        memory = core.context_memory("existing-store")
        result = await memory.search_memories(
            query,
            scope=MemoryScope(agent_id=trusted_agent, team_id=trusted_team),
            types=[MemoryType.SKILL, MemoryType.USER_PROFILE],
            top_k=20,
            timeout=2.0,
        )
        return result.memories
```

此入口只请求 `purpose=context` 凭据，沿用 SDK 的 Agent SA 与 STS 缓存。endpoint 优先使用显式参数，其次是可信 Runtime 环境投影或进程环境的 `AGENTCORE_MEMORY_ENDPOINT`，最后使用区域 `agentcore.{region}.aliyuncs.com`。它不继承控制面 endpoint，不自动切换地址重发。已有 `memory_store` 保持 `highcode_sdk` 行为。独立调用方可用公开 `AsyncContextMemoryClient.from_credentials` 注入一个 `ResourceSTSProvider` 或 `AccessKeyCredential`，调用方负责其生命周期；独立入口使用显式 endpoint、进程环境、区域地址的同一优先级。

`MemoryScope` 的 user、team、agent、session 四维彼此独立可选。空字符串和保留通配值非法。搜索仅校验实际传入的 scope 条件。`types` 接受 semantic、skill、user_profile、session_summary，省略或空列表表示不限制类型，不能传 auto。`top_k` 为 1 至 200，省略时使用服务默认值。结果保留 score、similarity、type、source、valid、source_event_ids、version 和时间，服务未返回的可选字段保持 `None`。

`ContextEvent.from_source(type, timestamp, data)` 将五类来源事件转为部署支持的 message envelope，opaque 值为规范 JSON 字符串。仅在服务明确支持 typed 事件时使用 `ContextEvent.typed`。`create_events` 返回逐输入的 `input_index`、`status`、`event_id` 及 `request_id`。只有 `STORED` 且 event ID 合法表示已存储，不代表记忆提取完成。缺失、重复或越界回执会抛出 `CreateEventsOutcomeUnknownError`，不会生成假的回执。

写请求不自动重试。派发后超时、连接断开、5xx 或回执损坏均可能已写成功，错误携带 `outcome_unknown=True`。派发后的异步取消保留取消异常类型，并附加 `operation` 和 `outcome_unknown`，不能证明云端操作已取消。认证或校验失败发生在派发前，显式拒绝也不表示未知写入。`timeout` 以秒计，包含凭据获取与请求执行。读取失败与合法空结果分开，错误保留可用的 request ID。

`list_events` 保留不可变的服务事件 envelope 与 `next_token`，不假定固定事件行结构。宿主使用分页结果对账，继续拥有 source ID、持久 outbox、重试决策及多库编排。参见 [原生 CLI 示例](examples/context_memory.py)。本次未进行真实云端验收。

## 框架集成

| 框架 | 使用指南 | 完整示例 |
| --- | --- | --- |
| LangChain | [LangChain / LangGraph](docs/langchain.md) | [Agent](examples/frameworks/langchain_agent.py) |
| LangGraph | [LangChain / LangGraph](docs/langchain.md#langgraph) | [模型与工具循环](examples/frameworks/langgraph_agent.py) |
| AgentScope 2.x | [AgentScope](docs/agentscope.md) | [Agent](examples/frameworks/agentscope_agent.py) |
| Google ADK | [Google ADK](docs/google-adk.md) | [Agent 与 Runner](examples/frameworks/google_adk_agent.py) |
| PydanticAI | [PydanticAI](docs/pydantic-ai.md) | [Agent](examples/frameworks/pydantic_ai_agent.py) |
| CrewAI | [CrewAI](docs/crewai.md) | [Agent、Task 与 Crew](examples/frameworks/crewai_agent.py) |

需要接入长期记忆或展示工具执行过程时，参见 [Memory 框架示例](examples/memory_frameworks/README.md)和[框架执行事件](examples/frameworks/execution-events.md)。

## 提供 Agent 服务

`AgentCoreServer` 支持 AG-UI、OpenAI Chat Completions 和自定义 `ProtocolHandler`。

```bash
uvicorn examples.basic_agent:server --host 0.0.0.0 --port 8080
```

默认接口为 `POST /ag-ui/agent` 和 `POST /openai/v1/chat/completions`，支持流式响应。参见 [最小服务示例](examples/basic_agent.py)。

需要完整工具执行流程时，运行 [LangChain 服务示例](examples/langchain_server.py)：它将托管模型、MCP、Skill、框架事件转换器和两个协议入口串起来。此示例使用 Python 3.11+；安装 `alibabacloud-agentcore-sdk[mcp,server,langchain]` 后，在云端应用中执行：

```bash
uvicorn examples.langchain_server:server --host 0.0.0.0 --port 8080 --log-level info
```

示例使用 OpenAI/v1 模型连接，每次处理最新一条用户文本，不保存会话历史。AG-UI/OpenAI 请求及预期输出见 [调用 Agent 服务](examples/README.md#调用-agent-服务)。

框架执行流应使用对应的[事件转换器](examples/frameworks/execution-events.md)，不要只提取文本。AG-UI 可表达消息边界、工具调用和工具结果；OpenAI Chat Completions 按其标准表达文本和工具调用，不提供独立的工具结果流式事件。会话历史的保存与恢复仍由应用或所用框架负责。

## 业务数据模型

需要在 Python 中使用下划线字段名、在 JSON 中使用驼峰字段名时，可以继承 SDK 的 `BaseModel`：

```python
from agentcore import BaseModel


class CharacterRequest(BaseModel):
    character_id: str


request = CharacterRequest.model_validate({"characterId": "alice"})
print(request.character_id)                  # alice
print(request.model_dump())                  # {"characterId": "alice"}
print(request.model_dump_json())             # {"characterId":"alice"}
print(request.model_dump(by_alias=False))    # {"character_id": "alice"}
```

也可以用 `CharacterRequest(character_id="alice")` 创建对象。用 Pydantic 的 `Field(alias="...")` 指定别名时，显式别名优先。两种名称同时传入时，别名值优先。

嵌套模型需要同样继承此基类才能应用相同约定；普通字典的键保持原样。此能力需主动使用，不会自动转换 `AgentCoreServer` 的原始请求。处理自定义参数时，在业务入口对相应数据调用 `model_validate()`。完整示例见 [业务数据模型](examples/business_models.py)。

作为 LangChain／LangGraph 工具的 `args_schema` 时，在参数模型上设置 `model_config = ConfigDict(serialize_by_alias=False)`，使工具按 Python 字段名传参。完整用法见 [自定义工具参数](docs/langchain.md#自定义工具参数)。

## 使用提示

`AgentCoreServer` 在当前执行上下文中保留入站网关设置的 `X-AgentCore-Accessor-WAT`。
`core.mcp()` 调用平台 MCP 时自动携带该原始值，同一次入站请求内复用 MCP Session，
不同入站请求隔离，请求结束（包括失败或取消）后关闭 Session。已有网关 `Authorization` 继续保留；
直连 MCP 不会自动收到平台 WAT。不要把 Accessor JWT、WAT 或 Matrix ID 配成固定 MCP
Header。自行启动的后台任务或跨进程执行需要显式传播可信请求上下文。
MCP HTTP 请求保留自动跳转；同源跳转继续携带认证，跨源跳转不会重新注入平台凭据或携带 WAT。
MCP 依赖从 1.30.0 起拒绝跨源跳转；此时应直接配置最终 MCP 地址。
`list_tools(headers={"X-Trace-ID": "..."})`、`call_tool(name, args, headers={...})`
支持逐次传入业务 Header，不改变 MCP Session；身份、Authorization 和协议 Header 不可覆盖。
同步 MCP 的 `tools()`、`list_tools()`、`call_tool()` 同样支持逐次传入 `headers`。
手动管理 `RequestContext` 时，在请求结束后调用 `await context.aclose()` 释放 Session。
WAT 兑换、到期恢复和工具权限校验由网关负责，SDK 不会自动重试工具调用。

- 在应用生命周期内复用 Core；异步应用使用 `async with`，同步应用可使用 `with AgentCore.auto()`。
- 普通同步调用和异步文本流见 [模型调用示例](examples/model_calls.py)；Responses 用法见 [示例指南](examples/README.md#模型调用方式)。
- 模型的工具调用、Responses 和 Embedding 支持情况取决于所选模型。
- 仅加载可信 Skill；不需要执行命令时设置 `ALLOW_EXECUTE_COMMAND=false`。
- 使用 `logging.basicConfig(level=logging.INFO)` 开启日志，不要记录 API Key 等敏感信息。

更多资源配置、框架依赖与运行命令见 [示例指南](examples/README.md)。
