"""Exercise the Docker Hub cleanup script embedded in the workflow, offline."""

from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import yaml

WORKFLOW = Path(__file__).parents[2] / ".github/workflows/cleanup-images.yml"
CONFIG = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
JOB = CONFIG["jobs"]["cleanup-dockerhub"]


@pytest.fixture
def registry(monkeypatch):
    step = next(s for s in JOB["steps"] if s.get("name") == "Create cleanup script")
    source = step["run"].split("\n", 1)[1].removesuffix("EOF\n")
    script = ModuleType("cleanup_docker_hub")
    exec(compile(source, str(WORKFLOW), "exec"), script.__dict__)

    client = Mock()
    client.post.return_value.json.return_value = {"token": "test"}
    client.delete.return_value.status_code = 204
    monkeypatch.setattr(script, "requests", client)
    monkeypatch.setenv("DOCKER_USERNAME", "test")
    monkeypatch.setenv("DOCKER_PASSWORD", "test")
    monkeypatch.setenv("DOCKER_REPOSITORY", "test/images")
    monkeypatch.setenv("DRY_RUN", "false")
    for name in ("KEEP_VERSIONS", "KEEP_MINOR_FLOATERS", "FORCE_DELETE_TAGS"):
        monkeypatch.delenv(name, raising=False)

    def run(*names, **inputs):
        for key, value in inputs.items():
            monkeypatch.setenv(key, value)
        client.get.return_value.json.return_value = {
            "results": [{"name": name} for name in names],
            "next": None,
        }
        script.main()

    return run, client


def deleted(client):
    return [call.args[0].split("/")[-2] for call in client.delete.call_args_list]


def test_new_patch_without_base_is_retained(registry):
    run, client = registry
    run("latest", "14.1.1-slim", "14.1.0", "14.1.0-slim")
    client.delete.assert_not_called()


def test_numeric_retention_by_version_includes_all_variants(registry):
    run, client = registry
    run(
        "latest", "slim", "main", "stable", "14", "buildcache", "sha-abc",
        "14.1.10-slim", "14.1.10-quality-cpu", "14.1.9", "14.1.8", "14.1.7",
        "14.1.6", "14.1.6-slim", "14.1.5", "14.1.5-slim",
        "14.10-slim", "14.9", "14.8", "14.8-slim", "14.7", "14.7-slim",
    )
    assert sorted(deleted(client)) == ["14.1.5", "14.1.5-slim", "14.7", "14.7-slim"]


def test_force_delete_only_touches_named_tags(registry):
    run, client = registry
    run(
        "latest", "1.0.0", "2.0.0", "2.0.0-slim",
        KEEP_VERSIONS="1", FORCE_DELETE_TAGS="latest, 2.0.0, missing, latest",
    )
    assert sorted(deleted(client)) == ["2.0.0", "latest"]


@pytest.mark.parametrize("inputs", [
    {"KEEP_VERSIONS": "0"}, {"KEEP_VERSIONS": "-1"},
    {"KEEP_MINOR_FLOATERS": "0"}, {"KEEP_MINOR_FLOATERS": "-1"},
    {"KEEP_MINOR_FLOATERS": "no"}, {"KEEP_VERSIONS": ""},
    {"FORCE_DELETE_TAGS": " , "}, {"FORCE_DELETE_TAGS": "latest,../other"},
    {"DRY_RUN": "typo"},
])
def test_bad_input_stops_before_any_deletion(registry, inputs):
    run, client = registry
    with pytest.raises(SystemExit) as error:
        run("latest", "1.0.0", **{"FORCE_DELETE_TAGS": "latest", **inputs})
    assert error.value.code != 0
    client.post.assert_not_called()
    client.delete.assert_not_called()


@pytest.mark.parametrize("force", ["", "1.0.0"])
def test_preview_lists_candidate_without_delete(registry, capsys, force):
    run, client = registry
    run("1.0.0", "2.0.0", KEEP_VERSIONS="1", DRY_RUN="true", FORCE_DELETE_TAGS=force)
    client.delete.assert_not_called()
    assert "[DRY RUN] would delete: 1.0.0" in capsys.readouterr().out


def test_manual_dispatch_defaults_to_preview():
    inputs = CONFIG["on"]["workflow_dispatch"]["inputs"]
    assert inputs["dry_run"]["default"] == "true"
    assert inputs["keep_versions"]["default"] == "5"
    assert inputs["keep_minor_floaters"]["default"] == "3"
    assert inputs["force_delete_tags"]["default"] == ""


def test_canonical_job_fails_on_missing_credentials(registry):
    run, client = registry
    assert JOB.get("if") == "github.repository == 'doobidoo/mcp-memory-service'"
    assert "SKIP_DOCKER_CLEANUP" not in WORKFLOW.read_text()
    with pytest.raises(SystemExit) as error:
        run("latest", DOCKER_PASSWORD="")
    assert error.value.code != 0
    client.post.assert_not_called()


def test_delete_failure_fails_the_run(registry):
    run, client = registry
    client.delete.return_value.status_code = 403
    with pytest.raises(SystemExit) as error:
        run("1.0.0", "2.0.0", KEEP_VERSIONS="1")
    assert error.value.code != 0


def test_v_aliases_share_a_retention_slot(registry):
    run, client = registry
    run(
        "v14.2.0", "14.2.0-slim", "14.1.0", "14.0.0",
        "14.2", "v14.2-slim", "14.1", "14.0",
        KEEP_VERSIONS="2", KEEP_MINOR_FLOATERS="2",
    )
    assert sorted(deleted(client)) == ["14.0", "14.0.0"]
