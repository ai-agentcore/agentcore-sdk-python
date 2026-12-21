from __future__ import annotations

import base64
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from agentcore_collaboration.task_service import TaskServiceClient
from agentcore_collaboration.teams import parse_teams_config
from agentcore_collaboration.worker import WorkerCollaboration

from agentcore.collaboration import bind_collaboration_context

USER = "@worker-a:matrix.example.com"
ROOM = "!task:matrix.example.com"
TASK = {"task_id": "task-1"}
DENIED = "COLLABORATION_TASK_UNAUTHORIZED"


def _context(scope: str, event: str = "$event"):
    fields = {"version": 1, "roomKind": "task", "roomId": ROOM, "eventId": event}
    if scope != "workspace":
        fields["teamId"] = "team-alpha"
    if scope != "legacy":
        fields["taskScope"] = scope
    encoded = base64.urlsafe_b64encode(json.dumps(fields).encode()).decode()
    return bind_collaboration_context({"X-AgentCore-Collaboration-Context": encoded})


class Service:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.task: dict[str, Any] = {
            "taskId": "task-1",
            "executionMode": "direct",
            "status": "running",
            "archiveStatus": "none",
            "roomId": ROOM,
            "assignedTo": {"userId": USER},
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer matrix-token"
        self.requests.append(request)
        if request.method == "GET" and request.url.path == "/v1/tasks/task-1":
            return httpx.Response(200, json=self.task)
        return httpx.Response(200, json={"saved": True})


@pytest.fixture
def service():
    return Service()


@pytest.fixture
async def invoke(service: Service, teams_config_text: str, tmp_path: Path):
    snapshot = parse_teams_config(teams_config_text.encode())
    client = TaskServiceClient(
        lambda _: "matrix-token",
        endpoint_provider=lambda: "https://app.example",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(service.handle)),
    )

    def make_tools(*, no_team=False, **changes):
        if no_team:
            changes.update(teams={}, default_team_name=None)
        worker = WorkerCollaboration(lambda: replace(snapshot, **changes), client, tmp_path)
        tools = {tool.name: tool for tool in worker.tools()}

        async def call(name, **kwargs):
            return await tools["agentteams_" + name].ainvoke(kwargs)

        return call

    try:
        yield make_tools
    finally:
        await client.aclose()


@pytest.mark.parametrize("scope", ["legacy", "team", "workspace"])
async def test_direct_writes_reload_before_each_call(scope, service, invoke, tmp_path):
    call = invoke(no_team=scope == "workspace")
    if scope != "workspace":
        service.task["teamId"] = "tm-42"
    service.task["status"] = "pending"
    with _context(scope):
        assert (await call("start_task", **TASK))["ok"]
        service.task["status"] = "running"
        assert (await call("report_task_progress", **TASK, content={"step": 1}))["ok"]
        assert (await call("write_task_file", **TASK, path="result/a", content="hello"))["ok"]
        (tmp_path / "local.bin").write_bytes(b"binary")
        assert (
            await call("write_task_file_from_path", **TASK, path="result/b", local_path="local.bin")
        )["ok"]
        assert (await call("submit_task_result", **TASK, summary="done", file_refs=["a"]))["ok"]

    assert len(service.requests) == 10
    for get in service.requests[::2]:
        assert get.method == "GET" and get.url.path == "/v1/tasks/task-1"
    start, progress, inline, upload, result = service.requests[1::2]
    assert [req.url.path for req in (start, progress, inline, upload, result)] == [
        f"/v1/tasks/task-1/{action}" for action in ("start", "events", "files", "files", "results")
    ]
    related = {"relatedRoomMessageId": "$event"}
    assert json.loads(start.content) == related
    assert json.loads(progress.content) == {
        **related,
        "type": "task_progressed",
        "content": {"step": 1},
    }
    assert json.loads(result.content) == {**related, "summary": "done", "fileRefs": ["a"]}
    assert all(req.method == "POST" for req in (start, progress, result))
    assert len({req.headers["idempotency-key"] for req in (start, progress, result)}) == 3
    assert inline.method == upload.method == "PUT"
    assert inline.url.params["path"] == "result/a" and b"hello" in inline.content
    assert upload.url.params["path"] == "result/b" and b"binary" in upload.content


@pytest.mark.parametrize("scope", ["legacy", "workspace"])
async def test_progress_orders_nested_fields_but_preserves_array_order(scope, service, invoke):
    call = invoke(no_team=scope == "workspace")
    if scope == "legacy":
        service.task["teamId"] = "tm-42"
    counts = {"done": 2, "total": 3}
    reversed_counts = {"total": 3, "done": 2}
    with _context(scope):
        for steps in (
            [counts, "next"],
            [reversed_counts, "next"],
            [{"done": 3, "total": 3}, "next"],
            ["next", counts],
        ):
            assert (await call("report_task_progress", **TASK, content={"steps": steps}))["ok"]

    first, retry, changed, reordered = [r for r in service.requests if r.method == "POST"]
    key = first.headers["idempotency-key"]
    assert retry.headers["idempotency-key"] == key
    assert retry.content == first.content
    assert json.loads(first.content)["content"] == {"steps": [counts, "next"]}
    assert changed.headers["idempotency-key"] != key
    assert reordered.headers["idempotency-key"] != key
    assert list(reversed_counts) == ["total", "done"]


@pytest.mark.parametrize("action", ["block", "fail"])
async def test_problem_is_idempotent_per_event(action, service, invoke):
    call = invoke()
    keys = []
    for event in ("$one", "$one", "$two"):
        with _context("workspace", event):
            assert (
                await call(action + "_task", **TASK, reason="missing input", evidence={"key": 1})
            )["ok"]
        request = service.requests[-1]
        assert request.url.path == "/v1/tasks/task-1/" + action
        assert json.loads(request.content) == {
            "content": {"reason": "missing input", "evidence": {"key": 1}},
            "relatedRoomMessageId": event,
        }
        keys.append(request.headers["idempotency-key"])
    assert keys[0] == keys[1] != keys[2]


@pytest.mark.parametrize(
    "scope,changes",
    [
        ("team", {"teamId": None}),
        ("workspace", {"teamId": "tm-42"}),
        ("workspace", {"taskScope": "team"}),
        ("team", {"executionMode": "orchestrated"}),
        ("workspace", {"assignedTo": {"userId": "@worker-a:another-workspace"}}),
        ("team", {"assignedTo": None}),
        ("workspace", {"roomId": "!another:matrix.example.com"}),
        ("team", {"taskId": "task-2"}),
    ],
)
async def test_rejects_mismatched_direct_assignment(scope, changes, service, invoke):
    if scope == "team":
        service.task["teamId"] = "tm-42"
    service.task.update(changes)
    call = invoke()
    with _context(scope):
        assert (await call("submit_task_result", **TASK, summary="done"))["code"] == DENIED
        if scope == "workspace":
            assert (await call("get_task", **TASK))["code"] == DENIED
            assert (await call("list_results", **TASK))["code"] == DENIED
    assert all(
        req.url.path == "/v1/tasks/task-1" and req.method == "GET" for req in service.requests
    )


async def test_start_only_pending_and_changes_only_running(service, invoke):
    call = invoke()
    with _context("workspace"):
        for status in ("running", "pending", "blocked", "completed", "pending_review"):
            service.task["status"] = status
            tool = "report_task_progress" if status == "pending" else "start_task"
            result = await call(tool, **TASK, content={"step": 2})
            assert result["code"] == "COLLABORATION_TASK_CONFLICT"
        service.task.update(status="running", archiveStatus="archived")
        assert (await call("fail_task", **TASK, reason="x"))[
            "code"
        ] == "COLLABORATION_TASK_CONFLICT"
    assert all(req.method == "GET" for req in service.requests)


async def test_workspace_history_and_room_binding(service, invoke):
    call = invoke(no_team=True)
    with _context("workspace"):
        service.task.pop("roomId")
        response = await call("get_task", **TASK)
        assert response["code"] == "COLLABORATION_TASK_UNAVAILABLE" and response["retryable"]
        service.task["roomId"] = ROOM
        assert (await call("get_task", **TASK))["data"] == service.task
        for tool in ("list_results", "list_task_events", "list_task_files"):
            assert (await call(tool, **TASK))["ok"]
            assert service.requests[-2].url.path == "/v1/tasks/task-1"
    assert len(service.requests) == 8


async def test_workspace_never_falls_back_to_single_team(service, invoke):
    call = invoke()
    with _context("workspace"):
        identity = (await call("get_team_context"))["data"]
        assert identity == {
            "member": {"name": "worker-a", "runtimeName": "worker-a", "matrixUserId": USER},
            "teams": [],
        }
        for tool in (
            "list_tasks",
            "get_subtask",
            "list_subtasks",
            "ack_subtask",
            "heartbeat_subtask",
            "list_subtask_files",
            "write_subtask_file",
            "submit_subtask_result",
            "filesync_push",
            "download_room_file",
            "send_room_file",
            "list_results",
            "list_task_events",
            "start_task",
            "get_task",
        ):
            assert (await call(tool, **TASK, subtask_id="sub-1"))["code"] == DENIED
        for missing in ("self_matrix_user_id", "matrix_token_env"):
            assert (await invoke(**{missing: None})("get_task", **TASK))["code"] == DENIED
    assert not service.requests
