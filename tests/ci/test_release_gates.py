"""Offline release and Cloudflare gates. All external endpoints are fixtures."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts/release"


def jobs(workflow):
    path = ROOT / ".github/workflows" / workflow
    return yaml.safe_load(path.read_text())["jobs"]


def stub(path, script):
    path.write_text("#!/bin/bash\nset -eu\n" + script)
    path.chmod(0o755)


def test_broken_demo_blocks_upload(tmp_path):
    checks = jobs("site.yml")["localized-site"]["steps"][-1]["run"]
    for name in ("scripts/maintenance", "tests/ci", "site/demo"):
        (tmp_path / name).mkdir(parents=True)
    for name in (
        "scripts/maintenance/generate_localized_site.py",
        "scripts/maintenance/site_locales",
        "tests/ci/test_localized_site.py",
    ):
        (tmp_path / name).symlink_to(ROOT / name)
    # Run the real demo tests against the broken page in this fixture.
    page = tmp_path / "site/demo/index.html"
    valid = (ROOT / "site/demo/index.html").read_text()
    page.write_text(valid.replace("wait for my OK", "go ahead"))
    demo_test = "tests/ci/test_demo_page.py"
    shutil.copy(ROOT / demo_test, tmp_path / demo_test)
    result = subprocess.run(
        ["bash", "-e", "-c", checks], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "FAIL: test_agent_asks_before_it_acts" in result.stderr


def test_deploy_requires_checks_on_main():
    deploy = jobs("deploy-site.yml")
    assert deploy["deploy"]["needs"] == "checks"
    assert deploy["checks"]["uses"] == "./.github/workflows/site.yml"
    assert "refs/heads/main" in deploy["deploy"]["if"]
    assert deploy["deploy"]["concurrency"]["cancel-in-progress"] is False


@pytest.fixture
def site_history(tmp_path):
    def git(*args):
        return subprocess.check_output(
            [
                "git", "-c", "user.name=Fixture", "-c", "user.email=ci@example.invalid",
                "-c", "commit.gpgsign=false", *args,
            ],
            cwd=tmp_path, text=True,
        ).strip()

    git("init", "-q", "-b", "main")
    git("remote", "add", "origin", ".")
    (tmp_path / "site").mkdir()
    commits = []
    for name in ("site/index.html", "generator.py", "site/index.html"):
        (tmp_path / name).write_text(str(len(commits)))
        git("add", name)
        git("commit", "-q", "-m", name)
        commits.append(git("rev-parse", "HEAD"))
    return commits


def test_site_push_uses_one_validation_workflow():
    workflows = ROOT / ".github/workflows"
    site = yaml.load((workflows / "site.yml").read_text(), Loader=yaml.BaseLoader)
    deploy = yaml.load((workflows / "deploy-site.yml").read_text(), Loader=yaml.BaseLoader)
    assert "push" not in site["on"]
    paths = deploy["on"]["push"]["paths"]
    assert "scripts/maintenance/generate_localized_site.py" in paths
    assert "site/**" in paths
    assert "needs.checks.outputs.changed" in deploy["jobs"]["deploy"]["if"]


def test_generator_only_push_validates_without_redeploying(tmp_path, site_history):
    steps = jobs("site.yml")["localized-site"]["steps"]
    changes = next(step["run"] for step in steps if step.get("id") == "changes")
    first, generator, update = site_history
    for before, after, changed in (
        (first, generator, "false"), (first, update, "true")
    ):
        result = subprocess.run(
            ["bash", "-e", "-c", changes],
            cwd=tmp_path, capture_output=True, text=True, check=True,
            env=dict(os.environ, BEFORE=before, GITHUB_SHA=after,
                     GITHUB_OUTPUT="/dev/stdout", GIT_ALLOW_PROTOCOL="file"),
        )
        assert f"changed={changed}" in result.stdout


def deployment_guards():
    deploy = jobs("deploy-site.yml")["deploy"]
    runs = [step["run"] for step in deploy["steps"] if "run" in step]
    upload = next(i for i, run in enumerate(runs) if "wrangler" in run)
    return runs[upload - 1], runs[upload + 1]


def test_site_rejects_stale_head_and_stale_live_marker(tmp_path, site_history):
    first, generator, update = site_history
    env = dict(
        os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}",
        GITHUB_SHA=first, GIT_ALLOW_PROTOCOL="file",
    )
    stub(tmp_path / "curl", 'echo "$GITHUB_SHA"')
    stub(tmp_path / "sleep", "exit 0")

    def run(script):
        return subprocess.run(
            ["bash", "-e", "-c", script], cwd=tmp_path, env=env, timeout=5
        ).returncode

    before, after = deployment_guards()
    # The checked site differs from main, then only the generator differs.
    assert run(before) != 0
    subprocess.run(
        ["git", "update-ref", "refs/heads/main", generator, update],
        cwd=tmp_path, check=True,
    )
    assert run(before) == 0
    assert (tmp_path / "site/deployment.txt").read_text().strip() == first
    assert run(after) == 0
    stub(tmp_path / "curl", "echo stale")
    assert run(after) != 0


@pytest.fixture
def release(tmp_path):
    def git(*args):
        return subprocess.check_output(
            [
                "git", "-c", "user.name=Fixture", "-c", "user.email=ci@example.invalid",
                "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args,
            ],
            cwd=tmp_path,
            text=True,
        ).strip()

    git("init", "-q", "-b", "main")
    package = tmp_path / "src/mcp_memory_service"
    package.mkdir(parents=True)
    (tmp_path / "pyproject-lite.toml").write_text(
        '[project]\nname = "mcp-memory-service-lite"\nversion = "0.1.0"\n'
    )
    for version in ("1.9.0", "1.10.0"):
        (package / "_version.py").write_text(f'__version__ = "{version}"\n')
        (tmp_path / "pyproject.toml").write_text(
            f'[project]\nname = "mcp-memory-service"\nversion = "{version}"\n'
        )
        git("add", ".")
        git("commit", "-q", "-m", version)
        git("tag", "-a", f"v{version}", "-m", version)
    git("update-ref", "refs/remotes/origin/main", "HEAD")

    def gate(ref, sha="HEAD", event="push", recovery=""):
        if ref == "refs/tags/v1.10.1":
            git("tag", "v1.10.1")  # mismatched version
        step = jobs("release.yml")["test"]["steps"][1]
        assert "release_gate.py" in step["run"]
        output = tmp_path / "outputs"
        output.write_text("")
        env = dict(
            os.environ, GITHUB_REF=ref, GITHUB_EVENT_NAME=event,
            GITHUB_SHA=git("rev-parse", sha), GITHUB_OUTPUT=str(output),
            PYPI_VERSION=recovery, GITHUB_REPOSITORY="doobidoo/mcp-memory-service",
        )
        result = subprocess.run(
            [sys.executable, SCRIPTS / "release_gate.py"], env=env, cwd=tmp_path
        )
        return result.returncode, dict(
            line.split("=", 1) for line in output.read_text().splitlines()
        )

    return gate


@pytest.mark.parametrize(
    "ref",
    ["refs/tags/v1.10.1", "refs/tags/v1.9.0", "refs/tags/v1.10.0-rc", "refs/heads/main"],
)
def test_reject_wrong_version_or_target(release, ref):
    status, outputs = release(ref)
    assert status != 0 and not outputs


def test_dispatch_requires_explicit_pypi_target(release):
    ref = "refs/heads/main"
    assert release(ref, event="workflow_dispatch")[0] != 0
    status, outputs = release(ref, event="workflow_dispatch", recovery="1.9.0")
    assert status == 0 and outputs["version"] == "1.9.0"


@pytest.mark.parametrize("job,commit,command", [
    ("test", "steps.ver.outputs.commit", 'python3 -m pip install -e ".[sqlite]"'),
    ("publish-pypi", "needs.test.outputs.commit", "python3 -m build"),
])
def test_recovery_bootstraps_before_switching_to_older_release(job, commit, command):
    steps = jobs("release.yml")[job]["steps"]
    checkout = steps[0]["with"]
    assert checkout["ref"] == "main" and checkout["fetch-depth"] == 0
    assert checkout["persist-credentials"] is False
    commands = "\n".join(step.get("run", "") for step in steps)
    switch = 'git checkout --detach "${{ ' + commit + ' }}"'
    before, found, after = commands.partition(switch)
    assert found and "python3 scripts/ci/bootstrap_pip.py --cert" in before
    assert "bootstrap_pip.py" not in after and command in after


def test_docker_rechecks_history_on_job_rerun(release):
    status, current = release("refs/tags/v1.10.0")
    assert status == 0 and current["historical"] == "false"
    for target in ("v1.9.0", "v1.9.0^{commit}"):
        status, old = release("refs/tags/v1.9.0", target)
        assert status == 0 and old["historical"] == "true"


def test_docker_serializes_publication_and_guards_every_push():
    docker = jobs("release.yml")["publish-docker"]
    assert docker["concurrency"]["cancel-in-progress"] is False
    assert "release_gate.py" in docker["steps"][1]["run"]
    pushes = [step for step in docker["steps"] if "--push" in step.get("run", "")]
    assert pushes and all(
        step["if"] == "steps.ver.outputs.historical == 'false'" for step in pushes
    )


def run_artifact_check(tmp_path, historical, missing, digest):
    stub(tmp_path / "sleep", "exit 0")
    stub(tmp_path / "curl", r"""
url="${!#}"
echo "$url" >> requests
case "$url" in
    */1.9.0/json) echo '{"info":{"version":"1.9.0"}}' ;;
    */json) echo '{"info":{"version":"1.10.0"}}' ;;
    */tags/*)
        tag="${url##*/}"
        if [[ "$MISSING" == 1 && "$tag" == "$VERSION-slim" ]]; then exit 22; fi
        printf '{"name":"%s","digest":%s}' "$tag" "$DIGEST" ;;
esac
""")
    version = "1.9.0" if historical else "1.10.0"
    args = ["bash", SCRIPTS / "verify_artifacts.sh", version, "--timeout", "0"]
    if historical:
        args.append("--historical")
    return subprocess.run(
        args, cwd=tmp_path, capture_output=True, text=True, timeout=10,
        env=dict(
            os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}",
            VERSION=version, MISSING=str(int(missing)), DIGEST=json.dumps(digest),
        ),
    )


@pytest.mark.parametrize("digest", [None, "sha256:short", "sha256:" + "g" * 64])
def test_matching_invalid_digests_are_not_evidence(tmp_path, digest):
    result = run_artifact_check(tmp_path, False, False, digest)
    assert result.returncode == 1
    assert "FAIL  Docker latest digest == 1.10.0 digest" in result.stdout


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_verify_artifacts(tmp_path, historical, missing):
    result = run_artifact_check(tmp_path, historical, missing, "sha256:" + "a" * 64)
    version = "1.9.0" if historical else "1.10.0"
    assert result.returncode == int(missing), result.stderr
    if missing:
        assert f"FAIL  Docker tag {version}-slim" in result.stdout
    assert_artifact_urls((tmp_path / "requests").read_text().splitlines(), historical)


def assert_artifact_urls(urls, historical):
    if historical:
        assert len(urls) == 4
        assert all(url.endswith(("/1.9.0/json", "/1.9.0", "/1.9.0-slim")) for url in urls)
    else:
        assert any(url.endswith("/latest") for url in urls)


def test_verification_follows_both_publishers():
    verify = jobs("release.yml")["verify-artifacts"]
    assert {"publish-pypi", "publish-docker"} <= set(verify["needs"])
    assert "verify_artifacts.sh" in verify["steps"][-1]["run"]
    assert "--historical" in verify["steps"][-1]["run"]
