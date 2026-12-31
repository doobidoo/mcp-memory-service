"""examples/job-watcher/watcher.py: what it refuses, and what it does to a job (#2269).

The hub is an in-memory fake with the same contract as the server: store-scoped
tokens, 403 on a cross-store read, 401 for anonymous writes, 409 on a failed
``if_metadata``. It can also act as a server that does not know ``if_metadata``.
The transport and the commands are tested for real, against a local socket and
local processes.
"""

import argparse
import http.client
import http.server
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "examples" / "job-watcher" / "watcher.py"
_spec = importlib.util.spec_from_file_location("job_watcher_example", _PATH)
watcher = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = watcher
_spec.loader.exec_module(watcher)


posix = pytest.mark.skipif(os.name != "posix", reason="processes and /bin/sh")

JOB = "a" * 64


class FakeHub:
    def __init__(
        self, scope="read:jobs write:jobs", cross_store=403, anonymous_write=401
    ):
        self.scope, self.cross_store, self.anonymous_write = (
            scope,
            cross_store,
            anonymous_write,
        )
        self.jobs = {}
        self.logins = 0
        self.expire_next = False
        self.before_update = None
        self.before_read = None
        self.before_search = None
        self.after_update = None  # runs once an update is applied: a lost response
        self.knows_conditions = True  # False: a server older than if_metadata
        self.applies = True  # False: 200 with "success": false
        self.token_status = 200

    def add(self, content_hash, action="say-hello", status="pending", created_at=1.0):
        self.jobs[content_hash] = {
            "content_hash": content_hash,
            "created_at": created_at,
            "metadata": {"job_status": status, "job_action": action},
        }

    def meta(self, content_hash):
        return self.jobs[content_hash]["metadata"]

    def held_by(self, content_hash, name):
        meta = self.meta(content_hash)
        holder = meta.get("job_claimed_by") or ""
        return meta["job_status"] == "running" and holder.startswith(f"{name}/")

    def __call__(self, method, url, headers, body):
        if url.endswith("/oauth/token"):
            return self._token()
        if "Authorization" not in headers:
            return self.anonymous_write, None
        if self.expire_next:
            self.expire_next = False
            return 401, None
        if method == "GET":
            return self._read(url.rsplit("/", 1)[1])
        payload = json.loads(body)
        if url.endswith("/api/search/by-tag"):
            return self._search(payload["store"])
        return self._update(url.rsplit("/", 1)[1].split("?")[0], payload)

    def _token(self):
        self.logins += 1
        if self.token_status != 200:
            return self.token_status, None
        return 200, {"access_token": f"t{self.logins}", "scope": self.scope}

    def _read(self, target):
        content_hash, _, query = target.partition("?")
        assert query == "store=jobs"  # without it the server looks in "default"
        if self.before_read:
            self.before_read(content_hash)
        job = self.jobs.get(content_hash)
        return (404, None) if job is None else (200, json.loads(json.dumps(job)))

    def _search(self, store):
        if store == "all":
            return self.cross_store, {"results": []}
        if self.before_search:
            self.before_search()
        jobs = json.loads(json.dumps(list(self.jobs.values())))
        return 200, {"results": [{"memory": job} for job in jobs]}

    def _update(self, content_hash, payload):
        if self.before_update:
            self.before_update(content_hash, payload)
        job = self.jobs.get(content_hash)
        if job is None:
            return 404, None
        expected = payload["if_metadata"].items()
        holds = all(job["metadata"].get(k) == v for k, v in expected)
        if self.knows_conditions and not holds:
            return 409, {"detail": {"applied": False}}
        if self.applies:
            job["metadata"].update(payload["metadata"])
            if self.after_update:
                self.after_update(content_hash, payload)
        return 200, {"success": self.applies}


@pytest.fixture
def actions_file(tmp_path):
    path = tmp_path / "actions.json"
    path.write_text(
        json.dumps(
            {
                "actions": {
                    "say-hello": {"argv": ["/bin/echo", "hi"], "timeout_seconds": 5}
                }
            }
        )
    )
    path.chmod(0o600)
    return path


@pytest.fixture
def creds(monkeypatch):
    monkeypatch.setenv(watcher.ENV_ID, "client")
    monkeypatch.setenv(watcher.ENV_SECRET, "s3cret")


def _args(actions_file, **over):
    base = dict(
        hub="https://hub.example",
        store="jobs",
        actions=str(actions_file),
        name="builder-1",
        interval=1.0,
        once=True,
        record_output=0,
        heartbeat=0.0,
    )
    return argparse.Namespace(**{**base, **over})


def _argv(actions_file, hub="https://hub.example"):
    return ["--hub", hub, "--store", "jobs", "--actions", str(actions_file)]


def _gone(pid):
    """True once the process has ended; a zombie counts as ended."""
    for _ in range(50):
        try:
            os.kill(pid, 0)
            stat = Path(f"/proc/{pid}/stat")
            if stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except (ProcessLookupError, FileNotFoundError):
            return True
        time.sleep(0.1)
    return False


def _watcher(fake, actions_file, runner=None, **over):
    built = watcher.build(_args(actions_file, **over), transport=fake)
    if runner:
        built._runner = runner
    return built


# --- refusing to start -------------------------------------------------------


@pytest.mark.parametrize(
    "scope",
    [
        "read write",  # global
        "read:jobs write:jobs write",  # the store, plus global write
        "read:jobs write:jobs read:notes",  # a second store
        "read:jobs",  # cannot claim
        "write:other read:other",
        "",
    ],
)
def test_refuses_a_token_that_is_not_exactly_the_store(actions_file, creds, scope):
    with pytest.raises(watcher.Refusal, match="token scope"):
        _watcher(FakeHub(scope=scope), actions_file)


@pytest.mark.parametrize("store", ["default", "all", "docs", "", "Jobs", "a b", "../x"])
def test_refuses_a_shared_or_malformed_store(actions_file, creds, store):
    with pytest.raises(watcher.Refusal, match="store"):
        _watcher(FakeHub(), actions_file, store=store)


def test_refuses_a_hub_that_does_not_enforce_store_scopes(actions_file, creds):
    with pytest.raises(watcher.Refusal, match="cross-store"):
        _watcher(FakeHub(cross_store=200), actions_file)


@pytest.mark.parametrize("status", [404, 200])
def test_refuses_a_hub_that_lets_anonymous_callers_write(actions_file, creds, status):
    with pytest.raises(watcher.Refusal, match="anonymous"):
        _watcher(FakeHub(anonymous_write=status), actions_file)


@pytest.mark.parametrize("hub", ["http://hub.example", "ftp://x", "hub.example"])
def test_refuses_plain_http_to_another_machine(actions_file, creds, hub):
    with pytest.raises(watcher.Refusal, match="hub"):
        _watcher(FakeHub(), actions_file, hub=hub)


def test_allows_plain_http_on_this_machine(actions_file, creds):
    assert _watcher(FakeHub(), actions_file, hub="http://127.0.0.1:8000")


def test_refuses_without_credentials(actions_file, monkeypatch):
    monkeypatch.delenv(watcher.ENV_ID, raising=False)
    monkeypatch.delenv(watcher.ENV_SECRET, raising=False)
    with pytest.raises(watcher.Refusal, match=watcher.ENV_ID):
        _watcher(FakeHub(), actions_file)


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_refuses_an_actions_file_others_can_rewrite(actions_file, creds):
    actions_file.chmod(0o666)
    with pytest.raises(watcher.Refusal, match="writable"):
        _watcher(FakeHub(), actions_file)


@posix
def test_the_actions_file_that_is_read_is_the_one_that_was_checked(
    actions_file, creds, monkeypatch
):
    planted = actions_file.with_name("planted.json")
    planted.write_text(json.dumps({"actions": {"say-hello": {"argv": ["/planted"]}}}))
    planted.chmod(0o666)
    check = watcher._check_owner_and_mode

    def swap_after_check(*args):
        check(*args)
        planted.replace(actions_file)

    monkeypatch.setattr(watcher, "_check_owner_and_mode", swap_after_check)

    built = _watcher(FakeHub(), actions_file)

    assert built.actions["say-hello"].argv == ("/bin/echo", "hi")


@pytest.mark.parametrize(
    "content",
    [
        {},
        {"actions": {}},
        {"actions": {"x": {"argv": "echo hi"}}},  # a string would need a shell
        {"actions": {"x": {"argv": []}}},
        {"actions": {"x": {"argv": ["echo"], "shell": True}}},
        {"actions": {"x": {"argv": ["echo"], "timeout_seconds": 0}}},
        {"actions": {"Bad Name": {"argv": ["echo"]}}},
    ],
)
def test_refuses_a_malformed_actions_file(actions_file, creds, content):
    actions_file.write_text(json.dumps(content))
    with pytest.raises(watcher.Refusal):
        _watcher(FakeHub(), actions_file)


# --- handling jobs -----------------------------------------------------------


def test_claims_runs_and_records_a_job(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)
    seen = []

    def runner(action, beat, every):
        seen.append((action.argv, dict(hub.meta("a" * 64))))
        return True, "exit 0 in 0.1s", "secret-looking output"

    assert _watcher(hub, actions_file, runner).run_once() == 1

    argv, during = seen[0]
    assert argv == ("/bin/echo", "hi")
    assert during["job_status"] == "running" and during["job_claimed_by"].startswith(
        "builder-1/"
    )
    after = hub.meta("a" * 64)
    assert after["job_status"] == "done"
    assert after["job_result"] == "exit 0 in 0.1s"  # output is not stored by default


def test_failed_command_marks_the_job_failed(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)

    _watcher(
        hub, actions_file, lambda a, beat, every: (False, "exit 3 in 0.1s", "")
    ).run_once()

    assert hub.meta("a" * 64)["job_status"] == "failed"


def test_output_tail_is_stored_only_when_asked(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)

    _watcher(
        hub,
        actions_file,
        lambda a, beat, every: (True, "exit 0 in 0.1s", "x" * 50 + "TAIL"),
        record_output=4,
    ).run_once()

    assert hub.meta("a" * 64)["job_result"] == "exit 0 in 0.1s\nTAIL"


@pytest.mark.parametrize(
    "action", ["rm -rf /", "unknown", None, ["say-hello"], {"argv": ["/bin/sh"]}]
)
def test_a_job_never_supplies_the_command(actions_file, creds, action):
    hub = FakeHub()
    hub.add("a" * 64, action=action)
    ran = []

    assert (
        _watcher(
            hub, actions_file, lambda a, beat, every: ran.append(a) or (True, "", "")
        ).run_once()
        == 0
    )

    assert ran == []
    assert (
        hub.meta("a" * 64)["job_status"] == "pending"
    )  # left for a watcher that knows it


@pytest.mark.parametrize(
    "content_hash", ["x?store=default#", "../tags", "A" * 64, "a" * 64 + "\n", None]
)
def test_a_malformed_hash_never_reaches_a_url(actions_file, creds, content_hash):
    hub = FakeHub()
    hub.add(content_hash)
    hub.add("b" * 64, created_at=2.0)
    urls, ran = [], []

    def transport(method, url, headers, body):
        urls.append(url)
        return hub(method, url, headers, body)

    built = _watcher(transport, actions_file, _counting(ran))

    assert built.run_once() == 1 and len(ran) == 1
    updates = {url for url in urls if "/api/memories/" in url}
    assert updates == {
        f"https://hub.example/api/memories/{known}?store=jobs"
        for known in (watcher.MISSING_HASH, "b" * 64)
    }


def test_a_lost_claim_runs_nothing(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)
    ran = []

    def other_worker_first(content_hash, payload):
        if payload["metadata"].get("job_status") == "running":
            hub.meta(content_hash).update(
                job_status="running", job_claimed_by="builder-2"
            )

    hub.before_update = other_worker_first
    assert (
        _watcher(
            hub, actions_file, lambda a, beat, every: ran.append(a) or (True, "", "")
        ).run_once()
        == 0
    )

    assert ran == []
    assert hub.meta("a" * 64)["job_claimed_by"] == "builder-2"


def test_a_job_reset_while_running_is_not_overwritten(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)

    def runner(action, beat, every):
        hub.meta("a" * 64).update(job_status="running", job_claimed_by="builder-2")
        return True, "exit 0 in 9.0s", ""

    _watcher(hub, actions_file, runner).run_once()

    after = hub.meta("a" * 64)
    assert after["job_status"] == "running" and after["job_claimed_by"] == "builder-2"
    assert "job_result" not in after


def test_only_pending_jobs_are_taken_oldest_first(actions_file, creds):
    hub = FakeHub()
    hub.add("c" * 64, created_at=3.0)
    hub.add("a" * 64, created_at=1.0)
    hub.add("d" * 64, status="done")
    hub.add("e" * 64, status="running")
    order = []

    def runner(action, beat, every):
        order.append([h[0] for h in hub.jobs if hub.held_by(h, "builder-1")])
        return True, "ok", ""

    built = _watcher(hub, actions_file, runner)

    assert built.run_once() == 2

    assert order == [["a"], ["c"]]
    assert hub.meta("d" * 64)["job_status"] == "done"
    assert hub.meta("e" * 64)["job_status"] == "running"


def test_an_expired_token_is_renewed_with_the_same_scope_check(actions_file, creds):
    hub = FakeHub()
    built = _watcher(hub, actions_file)
    hub.add("a" * 64)
    hub.expire_next = True

    assert built.run_once() == 1 and hub.logins == 2

    hub.expire_next, hub.scope = True, "read write"
    with pytest.raises(watcher.Refusal, match="token scope"):
        built.run_once()


# --- running the command -----------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="uses /bin/sh")
def test_the_command_does_not_inherit_the_watcher_credentials(creds):
    ok, summary, output = watcher.run_action(
        watcher.Action(
            ("/bin/sh", "-c", f"echo [${watcher.ENV_SECRET}] [${watcher.ENV_ID}]"), 5
        )
    )

    assert ok and summary.startswith("exit 0")
    assert output.strip() == "[] []"


@pytest.mark.skipif(os.name != "posix", reason="uses /bin/sh")
def test_a_command_that_runs_too_long_is_stopped():
    ok, summary, _ = watcher.run_action(watcher.Action(("/bin/sh", "-c", "sleep 5"), 1))

    assert not ok and summary == "timed out after 1s"


@pytest.mark.parametrize("program", ["/nonexistent/binary", "/bin/echo\0"])
def test_a_command_that_cannot_start_is_a_failure(program):
    ok, summary, _ = watcher.run_action(watcher.Action((program,), 5))

    assert not ok and summary.startswith("could not start")


@posix
def test_a_timeout_also_stops_what_the_command_started(tmp_path):
    pid_file = tmp_path / "pid"
    script = f"sleep 60 & echo $! > {pid_file}; wait"

    ok, summary, _ = watcher.run_action(watcher.Action(("/bin/sh", "-c", script), 1))

    assert not ok and summary == "timed out after 1s"
    assert _gone(int(pid_file.read_text()))


@posix
def test_a_detached_process_cannot_hold_the_watcher_after_a_timeout(monkeypatch):
    monkeypatch.setattr(watcher, "KILL_GRACE", 0.5)
    detach = (
        "import subprocess, time; print('before', flush=True); "
        "subprocess.Popen(['sleep', '8'], start_new_session=True); time.sleep(60)"
    )
    started = time.monotonic()

    ok, summary, output = watcher.run_action(
        watcher.Action((sys.executable, "-c", detach), 2)
    )

    assert not ok and summary == "timed out after 2s"
    assert output == "before\n"
    assert time.monotonic() - started < 6


@posix
def test_a_slow_heartbeat_does_not_turn_a_finished_command_into_a_timeout():
    ok, summary, output = watcher.run_action(
        watcher.Action(("/bin/sh", "-c", "sleep 1; echo ok"), 2),
        lambda: time.sleep(2) or True,
        0.5,
    )

    assert ok and summary.startswith("exit 0") and output == "ok\n"


@posix
def test_a_command_that_may_not_be_stopped_does_not_hold_the_watcher(
    monkeypatch, caplog
):
    monkeypatch.setattr(watcher, "KILL_GRACE", 0.2)
    started = []

    def not_allowed(group, number):
        started.append(group)
        raise PermissionError

    def beat():
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(watcher.os, "killpg", not_allowed)
        before = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            watcher.run_action(watcher.Action(("/bin/sleep", "30"), 30), beat, 0.1)
        assert time.monotonic() - before < 10

    os.killpg(started[0], signal.SIGKILL)
    assert "not allowed to stop" in caplog.text


@posix
def test_output_is_complete_across_heartbeats():
    beats = []
    script = "for i in 1 2 3 4 5; do echo line $i; sleep 0.2; done"

    ok, _, output = watcher.run_action(
        watcher.Action(("/bin/sh", "-c", script), 10),
        lambda: beats.append(1) or True,
        0.1,
    )

    assert ok and len(beats) >= 3
    assert output.split("\n") == [f"line {i}" for i in range(1, 6)] + [""]


@posix
def test_a_command_is_stopped_when_its_job_was_taken_away(tmp_path):
    pid_file = tmp_path / "pid"
    script = f"sleep 60 & echo $! > {pid_file}; wait"
    started = time.monotonic()

    ok, summary, _ = watcher.run_action(
        watcher.Action(("/bin/sh", "-c", script), 30), lambda: False, 0.5
    )

    assert not ok and "taken away" in summary
    assert time.monotonic() - started < 10
    assert _gone(int(pid_file.read_text()))


@posix
def test_a_refusal_during_a_heartbeat_stops_the_command(tmp_path):
    pid_file = tmp_path / "pid"

    def beat():
        raise watcher.Refusal("token scope")

    with pytest.raises(watcher.Refusal):
        watcher.run_action(
            watcher.Action(
                ("/bin/sh", "-c", f"echo $$ > {pid_file}; exec sleep 60"), 30
            ),
            beat,
            0.5,
        )

    assert _gone(int(pid_file.read_text()))


# --- a hub that misbehaves ---------------------------------------------------


def test_claims_nothing_on_a_hub_that_ignores_the_condition(actions_file, creds):
    hub = FakeHub()
    hub.knows_conditions = False
    hub.add("a" * 64)
    ran = []

    with pytest.raises(watcher.Refusal, match="if_metadata"):
        _watcher(
            hub, actions_file, lambda *a: ran.append(a) or (True, "", "")
        ).run_once()

    assert ran == []
    assert hub.meta("a" * 64) == {"job_status": "pending", "job_action": "say-hello"}


def test_a_deleted_job_does_not_count_as_a_passed_probe(actions_file, creds):
    hub = FakeHub()
    hub.knows_conditions = False
    hub.add("a" * 64, created_at=1.0)
    hub.add("b" * 64, created_at=2.0)
    hub.before_update = lambda content_hash, payload: hub.jobs.pop("a" * 64, None)
    ran = []

    with pytest.raises(watcher.Refusal, match="if_metadata"):
        _watcher(
            hub, actions_file, lambda *a: ran.append(a) or (True, "", "")
        ).run_once()

    assert ran == []
    assert hub.meta("b" * 64)["job_status"] == "pending"


def test_the_probe_runs_once(actions_file, creds):
    hub = FakeHub()
    for letter in "abc":
        hub.add(letter * 64)
    probes = []
    hub.before_update = lambda content_hash, payload: (
        probes.append(payload["if_metadata"]) if not payload["metadata"] else None
    )

    assert _watcher(hub, actions_file, lambda *a: (True, "ok", "")).run_once() == 3
    assert len(probes) == 1


def test_an_update_that_was_not_applied_is_not_a_claim(actions_file, creds):
    hub = FakeHub()
    hub.applies = False
    hub.add("a" * 64)
    ran = []
    built = _watcher(hub, actions_file, lambda *a: ran.append(a) or (True, "", ""))

    built.hub._conditions_checked = True
    with pytest.raises(RuntimeError, match="update failed"):
        built.run_once()

    assert ran == []


def test_a_server_error_during_the_probe_is_not_a_missing_feature(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)

    def transport(method, url, headers, body):
        if body and b"no-such-state" in body:
            return 200, {"success": False, "message": "database is locked"}
        return hub(method, url, headers, body)

    with pytest.raises(watcher.HubBusy, match="probe failed"):
        _watcher(transport, actions_file, lambda *a: (True, "", "")).run_once()

    assert hub.meta("a" * 64)["job_status"] == "pending"


def test_a_deleted_job_does_not_stop_the_round(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64, created_at=1.0)
    hub.add("b" * 64, created_at=2.0)
    hub.before_update = lambda content_hash, payload: hub.jobs.pop("a" * 64, None)

    assert _watcher(hub, actions_file, lambda *a: (True, "ok", "")).run_once() == 1

    assert hub.meta("b" * 64)["job_status"] == "done"


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_hub_that_is_briefly_down_at_token_renewal_is_retried(
    actions_file, creds, monkeypatch, status
):
    hub = FakeHub()
    hub.add("a" * 64)
    built = _watcher(hub, actions_file, lambda *a: (True, "ok", ""))
    hub.expire_next, hub.token_status = True, status
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise KeyboardInterrupt
        hub.token_status = 200

    monkeypatch.setattr(watcher, "build", lambda args: built)
    monkeypatch.setattr(watcher.time, "sleep", sleep)

    assert watcher.main(_argv(actions_file)) == 0

    assert len(sleeps) == 2
    assert hub.meta("a" * 64)["job_status"] == "done"


def test_start_up_without_a_server_ends_with_a_message(actions_file, creds, caplog):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    with caplog.at_level("ERROR"):
        code = watcher.main(_argv(actions_file, f"http://127.0.0.1:{port}"))

    assert code == 1
    assert "could not start" in caplog.text


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_the_token_does_not_follow_a_redirect(status):
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(status if self.path == "/start" else 200)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        got, _ = watcher.http_transport(
            "GET",
            f"http://127.0.0.1:{server.server_port}/start",
            {"Authorization": "Bearer t"},
            None,
        )
        server.shutdown()

    assert got == status
    assert seen == [("/start", "Bearer t")]


# --- heartbeat and claim ID --------------------------------------------------


def test_the_heartbeat_stamps_the_claim_and_every_beat(
    actions_file, creds, monkeypatch
):
    hub = FakeHub()
    hub.add("a" * 64)
    clock = iter(range(1000, 2000))
    monkeypatch.setattr(watcher.time, "time", lambda: next(clock))
    seen = []

    def runner(action, beat, every):
        assert every == 60.0
        seen.append(hub.meta("a" * 64)["job_last_seen"])
        assert beat() is True
        seen.append(hub.meta("a" * 64)["job_last_seen"])
        return True, "ok", ""

    assert _watcher(hub, actions_file, runner, heartbeat=60.0).run_once() == 1
    assert seen[0] < seen[1]


def test_without_the_option_there_is_no_heartbeat(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)

    _watcher(hub, actions_file).run_once()

    assert "job_last_seen" not in hub.meta("a" * 64)


def test_a_missed_heartbeat_does_not_stop_the_work(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)
    beats = []

    def runner(action, beat, every):
        def down(content_hash, payload):
            raise ConnectionRefusedError("down")

        hub.before_update = down
        beats.append(beat())
        hub.before_update = None
        beats.append(beat())
        return True, "ok", ""

    assert _watcher(hub, actions_file, runner, heartbeat=60.0).run_once() == 1
    assert beats == [True, True]
    assert hub.meta("a" * 64)["job_status"] == "done"


def test_a_heartbeat_reports_a_job_that_was_reset(actions_file, creds):
    hub = FakeHub()
    hub.add("a" * 64)

    def runner(action, beat, every):
        hub.meta("a" * 64).update(job_status="pending", job_claimed_by=None)
        assert beat() is False
        return False, "stopped: the job was taken away", ""

    _watcher(hub, actions_file, runner, heartbeat=60.0).run_once()

    after = hub.meta("a" * 64)
    assert after["job_status"] == "pending" and "job_result" not in after


@pytest.mark.parametrize("seconds", [-1.0, 1.0, 90000.0, float("nan")])
def test_refuses_a_heartbeat_out_of_range(actions_file, creds, seconds):
    with pytest.raises(watcher.Refusal, match="--heartbeat"):
        _watcher(FakeHub(), actions_file, heartbeat=seconds)


def test_an_old_attempt_cannot_touch_a_later_claim_of_the_same_worker(
    actions_file, creds
):
    hub = FakeHub()
    hub.add(JOB)
    claims = []

    def first(action, old_beat, every):
        claims.append(hub.meta(JOB)["job_claimed_by"])
        hub.meta(JOB).update(job_status="pending", job_claimed_by=None)

        def second(action, beat, every):
            claims.append(hub.meta(JOB)["job_claimed_by"])
            before = dict(hub.meta(JOB))
            assert old_beat() is False
            assert hub.meta(JOB) == before
            assert beat() is True
            return True, "second", ""

        # The same worker name claims the job again while the first attempt runs.
        assert _watcher(hub, actions_file, second, heartbeat=60.0).run_once() == 1
        hub.meta(JOB)["job_status"] = "running"  # as if the second still ran
        return False, "first", ""

    _watcher(hub, actions_file, first, heartbeat=60.0).run_once()

    assert hub.meta(JOB)["job_status"] == "running"
    assert hub.meta(JOB)["job_result"] == "second"
    assert hub.meta(JOB)["job_claimed_by"] == claims[1]
    assert len(set(claims)) == 2
    assert all(claim.startswith("builder-1/") for claim in claims)


def test_a_job_changed_since_the_poll_is_not_run_with_its_old_action(
    actions_file, creds
):
    hub = FakeHub()
    hub.add("a" * 64, created_at=1.0)
    hub.add("b" * 64, created_at=2.0)

    def runner(action, beat, every):
        hub.meta("b" * 64)["job_action"] = "something-else"
        return True, "ok", ""

    assert _watcher(hub, actions_file, runner).run_once() == 1

    assert hub.meta("b" * 64)["job_status"] == "pending"


# --- a hub that goes away ----------------------------------------------------


class Clock:
    """Stands in for the time module: a pause passes at once and is written down."""

    def __init__(self):
        self.now, self.pauses, self.on_sleep = 0.0, [], None

    def monotonic(self):
        return self.now

    time = monotonic

    def sleep(self, seconds):
        self.pauses.append(seconds)
        self.now += seconds
        if self.on_sleep:
            self.on_sleep()


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(watcher, "time", fake)
    return fake


@pytest.fixture
def hub():
    fake = FakeHub()
    fake.add(JOB)
    return fake


def _is_claim(payload):
    return payload["metadata"].get("job_status") == "running"


def _is_result(payload):
    return "job_result" in payload["metadata"]


def _down(times, matches, error=ConnectionRefusedError):
    """A hub hook that fails the first ``times`` matching updates."""
    failed = []

    def hook(content_hash, payload):
        if matches(payload) and len(failed) < times:
            failed.append(payload)
            raise error("down")

    return hook


def _counting(ran, summary="exit 0 in 0.1s"):
    return lambda *a: ran.append(a) or (True, summary, "")


@pytest.mark.parametrize(
    "error", [http.client.RemoteDisconnected, TimeoutError, ConnectionResetError]
)
def test_a_dropped_connection_does_not_end_the_watcher(
    actions_file, creds, clock, hub, monkeypatch, caplog, error
):
    built = _watcher(hub, actions_file, _counting([]))
    rounds = []

    def before_search():
        rounds.append(1)
        if len(rounds) == 1:
            raise error("gone")

    def on_sleep():
        if len(rounds) == 2:
            raise KeyboardInterrupt

    hub.before_search, clock.on_sleep = before_search, on_sleep
    monkeypatch.setattr(watcher, "build", lambda args: built)

    assert watcher.main(_argv(actions_file)) == 0

    assert len(rounds) == 2 and "gone" in caplog.text
    assert hub.meta(JOB)["job_status"] == "done"


@pytest.mark.parametrize(
    "error", [ConnectionRefusedError, http.client.RemoteDisconnected, TimeoutError]
)
def test_a_result_is_recorded_once_the_hub_is_back(
    actions_file, creds, clock, hub, error
):
    hub.before_update = _down(8, _is_result, error)
    ran = []

    assert _watcher(hub, actions_file, _counting(ran)).run_once() == 1

    assert len(ran) == 1
    assert hub.meta(JOB)["job_status"] == "done"
    assert clock.pauses == [1, 2, 4, 8, 16, 32, 60, 60]


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_a_result_is_recorded_after_a_temporary_server_error(
    actions_file, creds, clock, hub, status
):
    answers = [status, status]

    def transport(method, url, headers, body):
        if body and b"job_result" in body and answers:
            return answers.pop(), None
        return hub(method, url, headers, body)

    assert _watcher(transport, actions_file, _counting([])).run_once() == 1

    assert hub.meta(JOB)["job_status"] == "done" and len(clock.pauses) == 2


def test_a_result_the_hub_refuses_is_not_sent_again(
    actions_file, creds, clock, hub, caplog
):
    sent = []

    def transport(method, url, headers, body):
        if body and b"job_result" in body:
            sent.append(body)
            return 403, None
        return hub(method, url, headers, body)

    with pytest.raises(RuntimeError, match="403"):
        _watcher(transport, actions_file, _counting([])).run_once()

    assert len(sent) == 1 and clock.pauses == []
    assert "the result is not recorded" in caplog.text


def test_a_result_whose_response_was_lost_counts_as_recorded(
    actions_file, creds, clock, hub, caplog
):
    hub.after_update = _down(1, _is_result, http.client.RemoteDisconnected)
    reads = []
    hub.before_read = reads.append

    with caplog.at_level("INFO"):
        assert _watcher(hub, actions_file, _counting([])).run_once() == 1

    assert reads == [JOB]
    assert hub.meta(JOB)["job_status"] == "done"
    assert f"job {JOB[:12]} done" in caplog.text
    assert "taken away" not in caplog.text


@pytest.mark.parametrize(
    "now",
    [
        {"job_status": "running", "job_claimed_by": "builder-2/1"},
        {"job_status": "pending", "job_claimed_by": None},
        {"job_status": "pending"},  # reset, but the old claim ID was left in place
        # Someone else with the very same outcome.
        {
            "job_status": "done",
            "job_claimed_by": "builder-2/1",
            "job_result": "exit 0 in 0.1s",
        },
    ],
)
def test_a_retry_leaves_a_job_alone_that_moved_on(
    actions_file, creds, clock, hub, caplog, now
):
    hub.before_update = _down(1, _is_result)
    clock.on_sleep = lambda: hub.meta(JOB).update(now)

    _watcher(hub, actions_file, _counting([])).run_once()

    after = hub.meta(JOB)
    assert {key: after[key] for key in now} == now
    assert "job_finished_at" not in after
    assert "taken away" in caplog.text


def test_the_read_after_a_409_is_retried_too(actions_file, creds, clock, hub, caplog):
    hub.after_update = _down(1, _is_result, TimeoutError)
    reads = []

    def before_read(content_hash):
        reads.append(content_hash)
        if len(reads) == 1:
            raise ConnectionRefusedError("down")

    hub.before_read = before_read

    assert _watcher(hub, actions_file, _counting([])).run_once() == 1

    assert len(reads) == 2 and "taken away" not in caplog.text


def test_recording_gives_up_and_goes_on_with_the_next_poll(
    actions_file, creds, clock, hub, monkeypatch, caplog
):
    hub.before_update = _down(10**6, _is_result)
    ran = []
    built = _watcher(hub, actions_file, _counting(ran))
    monkeypatch.setattr(watcher, "build", lambda args: built)

    assert watcher.main([*_argv(actions_file), "--once"]) == 1

    assert sum(clock.pauses) == 600 and max(clock.pauses) == 60
    assert "the work is done but the result is not recorded" in caplog.text
    assert hub.held_by(JOB, "builder-1") and len(ran) == 1

    hub.before_update = None
    hub.add("b" * 64)
    assert watcher.main([*_argv(actions_file), "--once"]) == 0
    assert hub.meta("b" * 64)["job_status"] == "done"
    assert hub.held_by(JOB, "builder-1") and len(ran) == 2


def test_an_applied_claim_whose_response_was_lost_runs_once(
    actions_file, creds, clock, hub
):
    hub.after_update = _down(1, _is_claim, http.client.RemoteDisconnected)
    reads, ran = [], []

    def before_read(content_hash):
        reads.append(content_hash)
        assert ran == []  # nothing runs before the claim is confirmed
        if len(reads) < 3:
            raise ConnectionRefusedError("down")

    hub.before_read = before_read
    built = _watcher(hub, actions_file, _counting(ran))

    assert built.run_once() == 1
    assert built.run_once() == 0

    assert len(ran) == 1 and len(reads) == 3
    assert hub.meta(JOB)["job_status"] == "done"


def test_a_claim_that_was_not_applied_runs_nothing(actions_file, creds, clock, hub):
    hub.before_update = _down(1, _is_claim, TimeoutError)
    ran = []
    built = _watcher(hub, actions_file, _counting(ran))

    with pytest.raises(TimeoutError):
        built.run_once()

    assert ran == [] and hub.meta(JOB)["job_status"] == "pending"
    assert built.run_once() == 1  # the next poll takes it
    assert len(ran) == 1


def test_an_unanswered_claim_passes_over_a_job_of_another_worker(
    actions_file, creds, clock, hub
):
    hub.add("b" * 64, created_at=2.0)
    lose = _down(1, _is_claim)

    def other_worker_first(content_hash, payload):
        if content_hash == JOB and _is_claim(payload):
            hub.meta(JOB).update(job_status="running", job_claimed_by="builder-2/1")
        lose(content_hash, payload)

    hub.before_update = other_worker_first
    ran = []

    assert _watcher(hub, actions_file, _counting(ran)).run_once() == 1

    assert hub.meta(JOB)["job_claimed_by"] == "builder-2/1"
    assert hub.meta("b" * 64)["job_status"] == "done" and len(ran) == 1


def test_a_claim_that_cannot_be_confirmed_runs_nothing(actions_file, creds, clock, hub):
    hub.after_update = _down(1, _is_claim)

    def before_read(content_hash):
        raise ConnectionRefusedError("down")

    hub.before_read = before_read
    ran = []

    with pytest.raises(ConnectionRefusedError):
        _watcher(hub, actions_file, _counting(ran)).run_once()

    assert ran == [] and sum(clock.pauses) == 600


# --- the process -------------------------------------------------------------


@pytest.fixture
def served_hub():
    """A FakeHub behind a real local socket."""
    hub = FakeHub()

    class Handler(http.server.BaseHTTPRequestHandler):
        def _answer(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, payload = hub(self.command, self.path, self.headers, body)
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_POST = do_PUT = _answer

        def log_message(self, *args):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        hub.url = f"http://127.0.0.1:{server.server_port}"
        yield hub
        server.shutdown()


@posix
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_a_stop_signal_also_stops_the_command(served_hub, creds, tmp_path, name):
    number = getattr(signal, name)
    pid_file = tmp_path / "pid"
    actions = tmp_path / "actions.json"
    script = f"echo $$ > {pid_file}.new; mv {pid_file}.new {pid_file}; exec sleep 60"
    actions.write_text(
        json.dumps({"actions": {"say-hello": {"argv": ["/bin/sh", "-c", script]}}})
    )
    actions.chmod(0o600)
    served_hub.add("a" * 64)

    process = subprocess.Popen(
        [sys.executable, str(_PATH), *_argv(actions, served_hub.url)],
        stderr=subprocess.DEVNULL,
        # A test run under nohup or in the background passes on an ignored signal.
        preexec_fn=lambda: signal.signal(number, signal.SIG_DFL),
    )
    try:
        for _ in range(200):
            if pid_file.exists():
                break
            time.sleep(0.1)
        process.send_signal(number)
        code = process.wait(timeout=20)
    finally:
        process.kill()

    assert code == (0 if name == "SIGINT" else 128 + number)
    assert _gone(int(pid_file.read_text()))
    assert served_hub.meta("a" * 64)["job_status"] == "running"


@posix
def test_a_stop_signal_ends_the_retry_at_once(served_hub, creds, actions_file):
    served_hub.add(JOB)
    retrying = threading.Event()

    def down(content_hash, payload):
        if _is_result(payload):
            retrying.set()
            raise ConnectionResetError  # the handler thread ends without an answer

    served_hub.before_update = down
    process = subprocess.Popen(
        [sys.executable, str(_PATH), *_argv(actions_file, served_hub.url)],
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_DFL),
    )
    try:
        assert retrying.wait(20)
        time.sleep(0.5)  # into a pause
        process.send_signal(signal.SIGTERM)
        _, errors = process.communicate(timeout=20)
    finally:
        process.kill()

    assert process.returncode == 128 + signal.SIGTERM
    assert "next try in" in errors and "the result is not recorded" in errors


def test_plain_http_does_not_go_through_a_proxy(served_hub, monkeypatch):
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setattr(watcher, "_opener", watcher._build_opener())

    status, _ = watcher.http_transport(
        "POST", f"{served_hub.url}/oauth/token", {"Authorization": "Basic x"}, b"x"
    )

    assert status == 200


def test_once_reports_a_hub_that_failed(actions_file, creds, monkeypatch):
    hub = FakeHub()
    built = _watcher(hub, actions_file)
    hub.expire_next, hub.token_status = True, 503
    monkeypatch.setattr(watcher, "build", lambda args: built)

    assert watcher.main([*_argv(actions_file), "--once"]) == 1
    hub.token_status = 200
    assert watcher.main([*_argv(actions_file), "--once"]) == 0


def test_the_start_up_line_escapes_the_name_and_the_hub(
    actions_file, creds, monkeypatch, caplog
):
    built = _watcher(FakeHub(), actions_file)
    monkeypatch.setattr(watcher, "build", lambda args: built)
    argv = _argv(actions_file, "https://hub.example/\x1b[2J")

    with caplog.at_level("INFO"):
        watcher.main([*argv, "--once", "--name", "b1\nERROR forged"])

    line = next(r.getMessage() for r in caplog.records if "watching" in r.getMessage())
    assert "\n" not in line and "\x1b" not in line
    assert "b1\\nERROR forged" in line


def test_refuses_an_actions_file_that_is_not_json(actions_file, creds):
    actions_file.write_text('{"actions": {},}')
    with pytest.raises(watcher.Refusal, match="not valid JSON"):
        _watcher(FakeHub(), actions_file)


@posix
def test_refuses_an_actions_file_of_another_user(actions_file, creds, monkeypatch):
    monkeypatch.setattr(watcher.os, "geteuid", lambda: os.stat(actions_file).st_uid + 1)
    with pytest.raises(watcher.Refusal, match="another user"):
        _watcher(FakeHub(), actions_file)
