"""Run TLC on Delta.tla and compare its state dump with the Python resolver."""

import argparse
import hashlib
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp_memory_service.storage.sync import apply

HERE = Path(__file__).resolve().parent
# Not v1.8.0: upstream rebuilds that release's JAR, so its digest changes.
TLC_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
# Each deliberate fault must produce the expected violation, not a generic error.
CONTROLS = {
    "EmptyIsLegacy": "CorrectStatus",
    "AnyDelete": "CorrectStatus",
    "StaleDelete": "CorrectStatus",
    "NoAnchor": "CorrectStatus",
    "AllowTie": "CorrectStatus",
    "LastWrite": "OrderIndependent",
}


def _event(clock: int, eid: str, op: str, **payload: object) -> apply._LivenessEvent:
    return apply._LivenessEvent(clock, 0, "a", eid, op, "one-hash", payload)


# Event numbers match Delta.tla. The bootstrap renamed d2 but kept its clock.
EVENTS = {
    1: _event(10, "d1", "delete", deleted_at=101),
    2: _event(20, "bl-d2", "delete", deleted_at=202),
    3: _event(5, "old", "create"),
    4: _event(20, "tie", "create", recreate_of="bl-d2"),
    5: _event(25, "legacy", "create"),
    6: _event(30, "stale", "create", recreate_of="d1"),
    7: _event(35, "valid", "create", recreate_of="d2", recreate_of_hlc=[20, 0, "a"]),
    8: _event(40, "empty", "create", recreate_of=""),
    9: _event(45, "null", "create", recreate_of=None),
    10: _event(50, "edit", "update", recreate_of="d2", recreate_of_hlc=[20, 0, "a"]),
}


def _run_tlc(work: Path, fault: str = "None") -> None:
    config = (HERE / "Delta.cfg").read_text(encoding="utf-8")
    (work / "Delta.cfg").write_text(
        config.replace('Fault = "None"', f'Fault = "{fault}"'), encoding="utf-8"
    )
    args = [
        "java", "-Xmx512m", "-XX:+UseParallelGC", f"-Duser.home={work}",
        "-jar", "tla2tools.jar", "-workers", "1",
    ]
    if fault == "None":
        args.extend(["-dump", "snapshot"])
    result = subprocess.run(
        [*args, "Delta"], cwd=work, text=True, timeout=60, check=False,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if fault == "None":
        if result.returncode == 0 and "Model checking completed" in result.stdout:
            return
    else:
        violation = f"Invariant {CONTROLS[fault]} is violated."
        if result.returncode == 12 and violation in result.stdout:
            print(f"Detected {fault} ({CONTROLS[fault]})")
            return
    raise RuntimeError(f"Unexpected TLC result for {fault}\n{result.stdout}")


def _read_dump(path: Path) -> dict[frozenset[int], tuple[str, int | None]]:
    """Require one state for every possible subset of the event catalogue."""
    model = {}
    records = re.split(r"(?m)^State \d+:\s*", path.read_text(encoding="utf-8"))
    for record in records[1:]:
        fields = dict(re.findall(r"(?m)^/\\ (\w+) = (.+)$", record))
        seen = frozenset(map(int, re.findall(r"\d+", fields["seen"])))
        if seen in model or not seen.issubset(EVENTS):
            raise ValueError(f"Unexpected or duplicate state for {seen}")
        model[seen] = (fields["status"].strip('"'), int(fields["deletedAt"]) or None)
    if len(model) != 2 ** len(EVENTS):
        raise ValueError(f"Incomplete TLC dump ({len(model)} states)")
    return model


def _compare(path: Path) -> None:
    model = _read_dump(path)
    checked = 0
    for seen in model:
        ordered = sorted(seen)
        # Include duplicate deliveries as well as every possible next event.
        traces = [ordered, ordered[::-1], *(ordered + [i] for i in EVENTS)]
        for trace in traces:
            actual = apply.recompute_liveness([EVENTS[i] for i in trace])
            expected = model[frozenset(trace)]
            if actual != expected:
                raise AssertionError(f"{trace} gave {actual}, expected {expected}")
            checked += 1
    print(f"{len(model)} event sets, {checked} Python calls, 0 mismatches")


def main() -> None:
    """Verify the TLC release, the resolver and the model's negative controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jar", type=Path, help="tla2tools.jar from release v1.7.4")
    args = parser.parse_args()
    source = HERE.parents[1] / "src/mcp_memory_service/storage/sync/apply.py"
    if Path(apply.__file__).resolve() != source:
        raise RuntimeError(f"Expected an editable install from this checkout: {source}")
    with TemporaryDirectory() as directory:
        work = Path(directory)
        jar = work / "tla2tools.jar"
        shutil.copyfile(args.jar, jar)
        if hashlib.sha256(jar.read_bytes()).hexdigest() != TLC_SHA256:
            raise ValueError("Unexpected SHA-256 for tla2tools.jar (v1.7.4)")
        shutil.copyfile(HERE / "Delta.tla", work / "Delta.tla")
        _run_tlc(work)
        _compare(work / "snapshot.dump")
        for fault in CONTROLS:
            _run_tlc(work, fault)


if __name__ == "__main__":
    main()
