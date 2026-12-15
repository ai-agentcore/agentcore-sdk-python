"""Keep optional model backends out of the base installation."""

import sys
from importlib.metadata import requires

import pytest
from packaging.requirements import Requirement

from agentcore.model import AsyncModelClient


def _requirements(extra):
    return [
        requirement
        for value in requires("alibabacloud-agentcore-sdk") or []
        if (requirement := Requirement(value)).marker is None
        or requirement.marker.evaluate({"extra": extra})
    ]


def test_base_does_not_install_litellm_or_exclude_openai_three():
    requirements = _requirements("")
    assert not any(requirement.name == "litellm" for requirement in requirements)
    openai = next(requirement for requirement in requirements if requirement.name == "openai")
    assert "2.54.0" in openai.specifier
    assert "3.16.2" in openai.specifier


@pytest.mark.parametrize("extra", ["litellm", "google-adk", "crewai"])
def test_model_extras_install_litellm(extra):
    assert any(requirement.name == "litellm" for requirement in _requirements(extra))


def test_google_adk_does_not_enable_unrelated_extensions():
    adk = next(r for r in _requirements("google-adk") if r.name == "google-adk")
    assert not adk.extras


def test_direct_model_reports_missing_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)
    with pytest.raises(ImportError, match=r"alibabacloud-agentcore-sdk\[litellm\]"):
        AsyncModelClient.direct(model="m", base_url="https://model.example.com/v1")


async def test_direct_model_defers_import_and_preserves_dependency_errors(monkeypatch, tmp_path):
    monkeypatch.delitem(sys.modules, "litellm", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "litellm.py").write_text("import missing_litellm_dependency\n")

    client = AsyncModelClient.direct(model="m", base_url="https://model.example.com/v1")
    assert "litellm" not in sys.modules
    with pytest.raises(ModuleNotFoundError) as exc:
        await client.completion([{"role": "user", "content": "hello"}])
    assert exc.value.name == "missing_litellm_dependency"
