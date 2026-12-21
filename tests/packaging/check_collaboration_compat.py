"""Run each case with one published wheel first on PYTHONPATH (see ci.yml)."""

import base64
import json
from unittest.mock import AsyncMock

import pytest

from agentcore.collaboration import Collaboration, CollaborationTurnContext
from agentcore.collaboration.errors import CollaborationContextError


def _headers(**fields):
    payload = {
        "version": 1,
        "roomKind": "task",
        "roomId": "!room:matrix.example.com",
        "eventId": "$event",
        **fields,
    }
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    return {"X-AgentCore-Collaboration-Context": encoded}


async def test_old_collaboration_cannot_fall_back_to_a_team(teams_config_path):
    client = AsyncMock()
    worker = Collaboration(teams_path=teams_config_path, task_client=client).worker()
    tools = {t.name: t for t in worker.tools()}
    assert "agentteams_start_task" not in tools
    with worker.request_context(_headers(taskScope="workspace")):
        for name in ("get_team_context", "get_task", "filesync_push", "ack_subtask"):
            result = await tools["agentteams_" + name].ainvoke(
                {"task_id": "task", "subtask_id": "sub"}
            )
            assert result["code"] == "COLLABORATION_TASK_UNAUTHORIZED"
    assert not client.mock_calls
    with worker.request_context(_headers(teamId="team-alpha")):
        assert (await tools["agentteams_get_team_context"].ainvoke({}))["ok"]


async def test_old_base_keeps_team_support_and_rejects_workspace(teams_config_path):
    assert not hasattr(CollaborationTurnContext, "task_scope")
    client = AsyncMock()
    client.get_subtask.return_value = {"taskId": "task"}
    client.get_task.return_value = {
        "taskId": "task",
        "roomId": "!room:matrix.example.com",
        "executionMode": "direct",
        "assignedTo": {"userId": "@worker-a:matrix.example.com"},
        "teamId": "tm-42",
        "status": "pending",
    }
    worker = Collaboration(teams_path=teams_config_path, task_client=client).worker()
    tools = {t.name: t for t in worker.tools()}
    with worker.request_context(_headers(teamId="team-alpha")):
        assert (await tools["agentteams_ack_subtask"].ainvoke({"subtask_id": "sub"}))["ok"]
        assert (await tools["agentteams_start_task"].ainvoke({"task_id": "task"}))["ok"]
    client.ack_subtask.assert_awaited_once()
    client.start_task.assert_awaited_once()
    with pytest.raises(CollaborationContextError), worker.request_context(
        _headers(taskScope="workspace")
    ):
        pytest.fail("the old base SDK accepted a teamless Task")
