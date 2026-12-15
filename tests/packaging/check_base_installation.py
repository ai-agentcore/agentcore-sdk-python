"""Run only in the clean base-installation CI job (without model extras)."""

from importlib.metadata import version
from importlib.util import find_spec


def test_base_wheel_does_not_install_litellm():
    assert find_spec("litellm") is None


def test_base_and_collaboration_import_without_litellm():
    from agentcore_collaboration import Collaboration

    from agentcore import AgentCore, BaseModel

    assert AgentCore is not None
    assert BaseModel is not None
    assert Collaboration is not None


def test_wheel_and_imported_package_versions_match():
    import agentcore

    assert agentcore.__version__ == version("alibabacloud-agentcore-sdk")


if __name__ == "__main__":
    test_base_wheel_does_not_install_litellm()
    test_base_and_collaboration_import_without_litellm()
    test_wheel_and_imported_package_versions_match()
