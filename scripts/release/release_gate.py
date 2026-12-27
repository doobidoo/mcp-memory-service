"""Resolve one merged release tag before testing, publishing or verifying it."""

import ast
import os
import re
import subprocess
import tomllib

TAG = re.compile(r"v((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))")


def git(*args: str) -> str:
    """Read from the full checkout without contacting the remote."""
    return subprocess.check_output(["git", *args], text=True).strip()


def requested_tag() -> str:
    """Allow stable tag pushes and explicit PyPI recovery from main."""
    if os.environ["GITHUB_REPOSITORY"] != "doobidoo/mcp-memory-service":
        raise SystemExit("Unexpected release repository")
    ref = os.environ["GITHUB_REF"]
    event = os.environ["GITHUB_EVENT_NAME"]
    if event == "push" and ref.startswith("refs/tags/"):
        tag = ref.removeprefix("refs/tags/")
    elif event == "workflow_dispatch" and ref == "refs/heads/main":
        tag = "v" + os.environ["PYPI_VERSION"]
    else:
        raise SystemExit("Use a tag push or explicit PyPI recovery from main")

    if not TAG.fullmatch(tag):
        raise SystemExit("Expected a stable vX.Y.Z tag")
    return tag


def release_commit(tag: str, merged: list[str]) -> str:
    """Resolve a merged tag and confirm that a push still names its target."""
    if tag not in merged:
        raise SystemExit("Release tag is missing or outside main")
    commit = git("rev-parse", f"refs/tags/{tag}^{{commit}}")
    # An annotated tag has an object ID distinct from its peeled commit.
    if os.environ["GITHUB_EVENT_NAME"] == "push" and os.environ["GITHUB_SHA"] not in {
        commit,
        git("rev-parse", f"refs/tags/{tag}"),
    }:
        raise SystemExit("Tag target differs from the pushed commit")

    return commit


def package_versions(commit: str) -> list[str]:
    """Read literal version assignments without importing the release package."""
    source = git("show", f"{commit}:src/mcp_memory_service/_version.py")
    return [
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
    ]


def check_packages(commit: str, version: str) -> None:
    """Confirm the canonical version and both PyPI project names."""
    project = tomllib.loads(git("show", f"{commit}:pyproject.toml"))["project"]
    lite = tomllib.loads(git("show", f"{commit}:pyproject-lite.toml"))["project"]
    if package_versions(commit) != [version] or project["version"] != version:
        raise SystemExit("Tag, _version.py and pyproject.toml must agree")
    # The lite package receives this same validated version before its build.
    if (project["name"], lite["name"]) != (
        "mcp-memory-service",
        "mcp-memory-service-lite",
    ):
        raise SystemExit("Unexpected PyPI target")



def main() -> None:
    """Expose only validated release targets to the publishing jobs."""
    tag = requested_tag()
    version = tag.removeprefix("v")
    merged = git("tag", "--merged", "origin/main", "--list", "v*").splitlines()
    commit = release_commit(tag, merged)
    check_packages(commit, version)

    newest = max(
        (candidate for candidate in merged if TAG.fullmatch(candidate)),
        key=lambda candidate: tuple(map(int, candidate[1:].split("."))),
    )
    historical = tag != newest
    if historical:
        print(f"Historical tag {tag}. Leaving Docker images and aliases unchanged.")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as outputs:
        print(f"commit={commit}", file=outputs)
        print(f"version={version}", file=outputs)
        print(f"historical={str(historical).lower()}", file=outputs)


if __name__ == "__main__":
    main()
