#!/usr/bin/env python3
# Copyright 2026 The mcp-memory-service authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reference job watcher for the pattern in docs/agents/jobs.md.

Polls one store for memories tagged ``job``, claims a pending one with a
conditional update, runs the local command its ``job_action`` names, and
writes the outcome back.

What it will not do:

* run anything that is not in the local actions file. A job names an action;
  it never supplies a command, arguments or environment.
* start with a credential that reaches more than the one store, or against a
  hub that does not enforce store scopes or accepts anonymous writes.
* claim a job on a hub that ignores the condition of a conditional update.

Standard library only. Credentials come from the environment
(JOB_WATCHER_CLIENT_ID, JOB_WATCHER_CLIENT_SECRET), never from arguments.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import logging
import math
import os
import re
import secrets
import signal
import socket
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger("job-watcher")

STORE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
CONTENT_HASH = re.compile(r"[0-9a-f]{64}")
ACTION_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
SHARED_STORES = {"default", "all", "docs"}
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
MISSING_HASH = "0" * 64
ENV_ID = "JOB_WATCHER_CLIENT_ID"
ENV_SECRET = "JOB_WATCHER_CLIENT_SECRET"
KILL_GRACE = 5  # seconds to collect the output of a stopped command
RETRY_FOR = 600  # seconds to keep trying to record a result or confirm a claim
RETRY_PAUSE_MAX = 60  # the pauses in between grow from 1 second to this
NO_CONDITIONS = "this hub's storage backend does not support conditional updates"

# What a call to a hub that is down, restarting or overloaded can raise.
HUB_TROUBLE = (RuntimeError, OSError, http.client.HTTPException)


class HubBusy(RuntimeError):
    """An answer that says nothing about the job; the same call may work later."""


# The part of it that is worth another try within the same job.
TEMPORARY = (HubBusy, OSError, http.client.HTTPException)

# (method, url, headers, body) -> (status, parsed JSON or None)
Transport = Callable[[str, str, Dict[str, str], Optional[bytes]], Tuple[int, Any]]


class Refusal(Exception):
    """The watcher will not start, or will not go on, in this configuration."""


@dataclass(frozen=True)
class Action:
    argv: Tuple[str, ...]
    timeout_seconds: int = 600
    cwd: Optional[str] = None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the token to an address nobody checked."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _build_opener() -> urllib.request.OpenerDirector:
    """Plain http is only ever this machine, so it must not go through a proxy."""
    proxies = urllib.request.getproxies()
    https_only = {k: v for k, v in proxies.items() if k == "https"}
    return urllib.request.build_opener(
        _NoRedirect, urllib.request.ProxyHandler(https_only)
    )


_opener = _build_opener()


def http_transport(
    method: str, url: str, headers: Dict[str, str], body: Optional[bytes]
) -> Tuple[int, Any]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with _opener.open(request, timeout=30) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, None


def check_hub_url(hub: str) -> str:
    parts = urllib.parse.urlsplit(hub)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise Refusal(f"hub must be an http(s) URL, got {hub!r}")
    if parts.scheme == "http" and parts.hostname not in LOOPBACK:
        raise Refusal("hub must use https unless it is on this machine")
    return hub.rstrip("/")


def check_store(store: str) -> str:
    if not STORE_NAME.fullmatch(store or ""):
        raise Refusal("store must be a lowercase name such as 'jobs'")
    if store in SHARED_STORES:
        raise Refusal(f"store {store!r} is shared; jobs need a store of their own")
    return store


def _check_argv(name: str, argv: Any) -> Tuple[str, ...]:
    if isinstance(argv, list) and argv:
        if all(isinstance(part, str) and part for part in argv):
            return tuple(argv)
    raise Refusal(f"action {name!r} needs 'argv': a non-empty list of strings")


def _check_timeout(name: str, timeout: Any) -> int:
    is_int = isinstance(timeout, int) and not isinstance(timeout, bool)
    if not is_int or not 1 <= timeout <= 86400:
        raise Refusal(f"action {name!r}: timeout_seconds must be 1..86400")
    return timeout


def _check_action(name: str, spec: Any) -> Action:
    if not ACTION_NAME.fullmatch(name):
        raise Refusal(f"action name {name!r} is not allowed")
    spec = spec if isinstance(spec, dict) else {}
    argv = _check_argv(name, spec.get("argv"))
    timeout = _check_timeout(name, spec.get("timeout_seconds", 600))
    cwd = spec.get("cwd")
    if cwd is not None and not isinstance(cwd, str):
        raise Refusal(f"action {name!r}: cwd must be a string")
    unknown = set(spec) - {"argv", "timeout_seconds", "cwd"}
    if unknown:
        raise Refusal(f"action {name!r}: unknown keys {sorted(unknown)}")
    return Action(argv, timeout, cwd)


def _check_owner_and_mode(path: str, info: os.stat_result) -> None:
    if info.st_uid not in (0, os.geteuid()):
        raise Refusal(f"{path!r} belongs to another user")
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise Refusal(f"{path!r} is writable by group or others; chmod go-w it")


def load_actions(path: str) -> Dict[str, Action]:
    """Read the actions file. It decides what this machine will run, so it is
    refused if it belongs to another user (root is accepted) or if its mode lets
    group or others write. The directory it is in is not checked."""
    with open(path, encoding="utf-8") as handle:
        if os.name == "posix":  # the open file, not whatever the path names by now
            _check_owner_and_mode(path, os.fstat(handle.fileno()))
        try:
            raw = json.load(handle)
        except ValueError as error:
            raise Refusal(f"{path!r} is not valid JSON: {error}") from None
    entries = raw.get("actions") if isinstance(raw, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise Refusal(f"{path!r} must contain a non-empty 'actions' object")
    return {name: _check_action(name, spec) for name, spec in entries.items()}


def _error(what: str, status: int) -> RuntimeError:
    """The exception for an answer that is not one of the expected ones."""
    # 200 here means a body that is not the confirmation it should be.
    temporary = status in (200, 408, 425, 429) or status >= 500
    return (HubBusy if temporary else RuntimeError)(f"{what} (HTTP {status})")


def _keep_trying(call: Callable[[], Any], what: str) -> Any:
    """Repeat ``call`` while the hub is in trouble, for at most RETRY_FOR seconds.

    A stop signal interrupts the pauses. Raises the last error when time is up.
    """
    deadline = time.monotonic() + RETRY_FOR
    pause = 1.0
    while True:
        try:
            return call()
        except TEMPORARY as error:
            left = deadline - time.monotonic()
            if left <= 0:
                raise
            pause = min(pause, left)
            log.warning("%s failed, next try in %.0fs: %s", what, pause, error)
        time.sleep(pause)
        pause = min(pause * 2, RETRY_PAUSE_MAX)


def _field(job: dict, name: str) -> Any:
    return (job.get("metadata") or {}).get(name)


def _matches(job: dict, wanted: dict, *names: str) -> bool:
    return all(_field(job, name) == wanted[name] for name in names)


def _created_at(job: dict) -> float:
    return job.get("created_at") or 0.0


class Hub:
    """The calls the watcher makes, with a store-scoped token."""

    def __init__(
        self,
        base: str,
        store: str,
        client_id: str,
        client_secret: str,
        transport: Transport = http_transport,
    ):
        self.base, self.store = base, store
        self._id, self._secret = client_id, client_secret
        self._transport = transport
        self._token: Optional[str] = None
        self._conditions_checked = False

    def login(self) -> None:
        """Fetch a token and refuse it unless it covers exactly this store."""
        basic = base64.b64encode(f"{self._id}:{self._secret}".encode()).decode()
        status, body = self._transport(
            "POST",
            f"{self.base}/oauth/token",
            {
                "Authorization": f"Basic {basic}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            b"grant_type=client_credentials",
        )
        if status == 429 or status >= 500:
            raise HubBusy(f"hub cannot issue a token right now (HTTP {status})")
        if status != 200 or not isinstance(body, dict) or not body.get("access_token"):
            raise Refusal(f"could not get a token from the hub (HTTP {status})")
        granted = set(str(body.get("scope") or "").split())
        wanted = {f"read:{self.store}", f"write:{self.store}"}
        if granted != wanted:
            # The scope names are not secret; the token is never logged.
            raise Refusal(
                f"token scope is {sorted(granted)}, need exactly {sorted(wanted)}. "
                "Register a client for this watcher with only those two scopes."
            )
        self._token = body["access_token"]

    def _call(
        self, method: str, path: str, payload: Any = None, *, auth: bool = True
    ) -> Tuple[int, Any]:
        def send() -> Tuple[int, Any]:
            headers = {"Content-Type": "application/json"}
            if auth:
                headers["Authorization"] = f"Bearer {self._token}"
            body = None if payload is None else json.dumps(payload).encode()
            return self._transport(method, f"{self.base}{path}", headers, body)

        status, body = send()
        if status == 401 and auth:  # expired token: log in again, same checks
            self.login()
            status, body = send()
        return status, body

    def check_enforcement(self) -> None:
        """Refuse a hub on which the store means nothing.

        Both probes are harmless: a cross-store read, and an update of a hash
        that cannot exist. They catch a hub without store scopes and a hub that
        lets anonymous callers write. They cannot see who else holds a global
        'write' (the API key, clients registered without a scope, sync peers);
        that part is on the operator. See docs/agents/jobs.md, "Trust".
        """
        status, _ = self._call(
            "POST", "/api/search/by-tag", {"tags": ["job"], "store": "all"}
        )
        if status != 403:
            raise Refusal(
                f"hub answered a cross-store search with HTTP {status}, expected 403"
            )
        status, _ = self._call(
            "PUT",
            f"/api/memories/{MISSING_HASH}?store={self.store}",
            {"metadata": {"job_watcher_probe": True}},
            auth=False,
        )
        if status not in (401, 403):
            raise Refusal(
                f"hub let an anonymous caller attempt a write (HTTP {status}), "
                "expected 401 or 403"
            )

    def pending_jobs(self) -> List[dict]:
        status, body = self._call(
            "POST", "/api/search/by-tag", {"tags": ["job"], "store": self.store}
        )
        if status != 200 or not isinstance(body, dict):
            raise _error("job search failed", status)
        jobs = [hit.get("memory") or {} for hit in body.get("results") or []]
        pending = [job for job in jobs if _field(job, "job_status") == "pending"]
        return sorted(pending, key=_created_at)

    def check_conditions(self, content_hash: str) -> None:
        """Refuse a hub that ignores ``if_metadata`` instead of checking it.

        A server older than the field answers 200 and applies the update, so two
        workers would both get the job. The probe names a state no job is in and
        changes nothing either way. It needs an existing memory, so it runs
        before the first claim and not at start-up.
        """
        if self._conditions_checked:
            return
        status, body = self._call(
            "PUT",
            f"/api/memories/{content_hash}?store={self.store}",
            {"metadata": {}, "if_metadata": {"job_status": "no-such-state"}},
        )
        if status == 200 and isinstance(body, dict) and body.get("success") is True:
            raise Refusal(
                "hub ignored if_metadata, so a job could run twice; "
                "it needs a newer server"
            )
        if status == 501:
            raise Refusal(NO_CONDITIONS)
        if status not in (404, 409):
            raise _error("probe failed", status)
        self._conditions_checked = status == 409  # a 404 (job deleted) proves nothing

    def update_if(self, content_hash: str, metadata: dict, expected: dict) -> bool:
        """Conditional update. True if applied, False if the job has moved on."""
        status, body = self._call(
            "PUT",
            f"/api/memories/{content_hash}?store={self.store}",
            {"metadata": metadata, "if_metadata": expected},
        )
        if status == 200 and isinstance(body, dict) and body.get("success") is True:
            return True
        if status in (404, 409):  # deleted, or no longer in the expected state
            return False
        if status == 501:
            raise Refusal(NO_CONDITIONS)
        raise _error("update failed", status)

    def read(self, content_hash: str) -> dict:
        """The job as it is now, empty if it was deleted."""
        status, body = self._call(
            "GET", f"/api/memories/{content_hash}?store={self.store}"
        )
        if status == 200 and isinstance(body, dict):
            return body
        if status == 404:
            return {}
        raise _error("reading the job failed", status)


def _kill(process: subprocess.Popen) -> None:
    """Stop the command, on POSIX with its process group."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            # It runs as another user (sudo). macOS also says this about a zombie.
            log.warning("not allowed to stop process group %d", process.pid)
    else:
        process.kill()


def _wait(
    process: subprocess.Popen,
    timeout: int,
    beat: Callable[[], bool],
    every: float,
) -> Tuple[Optional[str], bytes]:
    """Wait for the command. Returns (why it has to be stopped or None, output)."""
    deadline = time.monotonic() + timeout
    while True:
        left = deadline - time.monotonic()
        # At least a second at the end: a slow beat may have used up the time of a
        # command that has finished meanwhile.
        wait = min(left, every) if left > 1 else 1.0
        try:
            return None, process.communicate(timeout=wait)[0]
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                return f"timed out after {timeout}s", b""
            if not beat():
                return "stopped: the job was taken away", b""


def _stop(process: subprocess.Popen) -> bytes:
    """Kill the command and return the output it wrote until then."""
    _kill(process)
    try:
        return process.communicate(timeout=KILL_GRACE)[0]
    except subprocess.TimeoutExpired as expired:
        # Something it started left the process group and holds the pipe open.
        return expired.output or b""


def run_action(
    action: Action, beat: Callable[[], bool] = lambda: True, every: float = 0.0
) -> Tuple[bool, str, str]:
    """Run the command. Returns (succeeded, summary, output).

    With ``every`` above 0, ``beat`` is called at that interval while the
    command runs; the command is stopped as soon as it returns False.
    """
    env = {k: v for k, v in os.environ.items() if k not in (ENV_ID, ENV_SECRET)}
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            list(action.argv),
            cwd=action.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except (OSError, ValueError) as error:  # ValueError: a NUL byte in argv or cwd
        return False, f"could not start: {error.__class__.__name__}", ""
    try:
        stopped, output = _wait(
            process, action.timeout_seconds, beat, every if every > 0 else math.inf
        )
    except BaseException:  # Ctrl-C, or a refusal while renewing the token
        _stop(process)
        raise
    if stopped is not None:
        return False, stopped, _stop(process).decode(errors="replace")
    elapsed = time.monotonic() - started
    summary = f"exit {process.returncode} in {elapsed:.1f}s"
    return process.returncode == 0, summary, output.decode(errors="replace")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Watcher:
    def __init__(
        self,
        hub: Hub,
        actions: Dict[str, Action],
        name: str,
        record_output: int = 0,
        heartbeat: float = 0.0,
        runner: Callable[..., Tuple[bool, str, str]] = run_action,
    ):
        self.hub, self.actions, self.name = hub, actions, name
        self.record_output, self.heartbeat = record_output, heartbeat
        self._runner = runner
        self._skipped: set = set()

    def run_once(self) -> int:
        """Handle every pending job with a known action. Returns how many ran."""
        return sum(self._handle(job) for job in self.hub.pending_jobs())

    def _handle(self, job: dict) -> bool:
        """Claim one job, run its action and record the outcome. True if it ran."""
        content_hash = job.get("content_hash")
        action_name = _field(job, "job_action")
        action = self.actions.get(action_name) if isinstance(action_name, str) else None
        # The hash becomes part of a URL, and a sync peer can store any string there.
        if not CONTENT_HASH.fullmatch(str(content_hash)):
            self._skip(content_hash, "its hash is malformed")
            return False
        if action is None:
            # Left pending: another watcher on this queue may know the action.
            self._skip(content_hash, "no local action for it")
            return False
        self.hub.check_conditions(content_hash)
        # New for every claim, so an earlier attempt of this same worker whose job
        # was reset no longer passes the holder check.
        held = {
            "job_status": "running",
            "job_claimed_by": f"{self.name}/{secrets.token_hex(4)}",
        }
        claim = {**held, "job_claimed_at": _now(), **self._seen()}
        # The list may be old by now. Naming the action too means a job that was
        # changed since then is not run with the action it had before.
        expected = {"job_status": "pending", "job_action": action_name}
        if not self._claim(content_hash, claim, expected):
            log.info("job %s was claimed or changed meanwhile", content_hash[:12])
            return False
        log.info("claimed job %s, running action %s", content_hash[:12], action_name)
        succeeded, summary, output = self._runner(
            action, lambda: self._beat(content_hash, held), self.heartbeat
        )
        self._finish(content_hash, held, succeeded, summary, output)
        return True

    def _skip(self, content_hash: Any, reason: str) -> None:
        key = str(content_hash)
        if key not in self._skipped:
            self._skipped.add(key)
            log.warning("skipping job %r: %s", key[:12], reason)

    def _claim(self, content_hash: str, claim: dict, expected: dict) -> bool:
        """True only if the hub confirmed that this attempt holds the job.

        An error does not say whether the claim was applied, so the job is read.
        """
        try:
            return self.hub.update_if(content_hash, claim, expected)
        except HUB_TROUBLE as error:
            log.warning("claim of job %s not confirmed: %s", content_hash[:12], error)
            unanswered = error
        job = _keep_trying(
            lambda: self.hub.read(content_hash),
            f"reading job {content_hash[:12]} after its claim",
        )
        if _matches(job, claim, "job_status", "job_claimed_by"):
            return True
        if _field(job, "job_status") == "pending":
            raise unanswered  # not applied: end this round, the next poll tries again
        return False

    def _seen(self) -> dict:
        return {"job_last_seen": int(time.time())} if self.heartbeat > 0 else {}

    def _beat(self, content_hash: str, held: dict) -> bool:
        """Stamp the running job. False once this attempt no longer holds it."""
        try:
            return self.hub.update_if(content_hash, self._seen(), held)
        except HUB_TROUBLE as error:  # a missed heartbeat is no reason to stop the work
            log.warning("heartbeat for job %s failed: %s", content_hash[:12], error)
            return True

    def _finish(
        self, content_hash: str, held: dict, succeeded: bool, summary: str, output: str
    ) -> None:
        status = "done" if succeeded else "failed"
        result = summary
        if self.record_output > 0 and output:
            result += "\n" + output[-self.record_output :]
        outcome = {
            "job_status": status,
            "job_result": result,
            "job_finished_at": _now(),
        }
        short = content_hash[:12]
        try:
            recorded = _keep_trying(
                lambda: self._record(content_hash, held, outcome),
                f"recording the result of job {short}",
            )
        except BaseException:  # out of time, refused by the hub, or a stop signal
            log.error(
                "job %s: the work is done but the result is not recorded (%s: %s)",
                short,
                status,
                summary,
            )
            raise
        if recorded:
            log.info("job %s %s: %s", short, status, summary)
        else:
            log.warning(
                "job %s was taken away while it ran; result not recorded (%s)",
                short,
                summary,
            )

    def _record(self, content_hash: str, held: dict, outcome: dict) -> bool:
        """Write the outcome. False if this attempt no longer holds the job."""
        if self.hub.update_if(content_hash, outcome, held):
            return True
        # Also the answer when an earlier try was applied and its response got lost.
        ours = {**held, **outcome}
        job = self.hub.read(content_hash)
        return _matches(job, ours, "job_claimed_by", "job_status", "job_result")


def build(args: argparse.Namespace, transport: Transport = http_transport) -> Watcher:
    """Every start-up check. Raises Refusal before anything is polled or run."""
    base = check_hub_url(args.hub)
    store = check_store(args.store)
    actions = load_actions(args.actions)
    client_id, client_secret = os.environ.get(ENV_ID), os.environ.get(ENV_SECRET)
    if not client_id or not client_secret:
        raise Refusal(f"set {ENV_ID} and {ENV_SECRET} in the environment")
    if not 0 <= args.record_output <= 4000:
        raise Refusal("--record-output must be 0..4000")
    if args.heartbeat != 0 and not 10 <= args.heartbeat <= 86400:
        raise Refusal("--heartbeat must be 0 (off) or 10..86400 seconds")
    hub = Hub(base, store, client_id, client_secret, transport)
    hub.login()
    hub.check_enforcement()
    return Watcher(hub, actions, args.name, args.record_output, args.heartbeat)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--hub",
        required=True,
        help="base URL of the one node that takes claims for this queue",
    )
    parser.add_argument(
        "--store", required=True, help="the dedicated jobs store to watch"
    )
    parser.add_argument(
        "--actions",
        required=True,
        help="JSON file mapping action names to local commands",
    )
    parser.add_argument(
        "--name",
        default=socket.gethostname(),
        help="worker name written to job_claimed_by",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=30.0,
        help="seconds between polls (default 30)",
    )
    parser.add_argument(
        "--once", action="store_true", help="handle what is pending now, then exit"
    )
    parser.add_argument(
        "--heartbeat",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="write job_last_seen at this interval while a command runs "
        "(default 0: off)",
    )
    parser.add_argument(
        "--record-output",
        type=int,
        default=0,
        metavar="CHARS",
        help="also store the last CHARS of command output in job_result. "
        "At most 4000. Off by default: everyone who can read the store can read it",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        watcher = build(args)
        log.info(
            "watching store %s on %r as %r; actions: %s",
            args.store,
            args.hub,
            args.name,
            ", ".join(sorted(watcher.actions)),
        )
        while True:
            code = 0
            try:
                watcher.run_once()
            except HUB_TROUBLE as error:  # try again at the next poll
                log.error("hub: %s", error)
                code = 1
            if args.once:
                return code
            time.sleep(max(1.0, args.interval))
    except Refusal as refusal:
        log.error("refusing to run: %s", refusal)
        return 2
    except HUB_TROUBLE as error:  # only at start-up; later ones are retried above
        log.error("could not start: %s", error)
        return 1
    except KeyboardInterrupt:
        return 0


def _exit_on_signals() -> None:
    """Turn a stop signal into SystemExit, so that a running command is stopped.

    A signal that is already ignored, as under nohup, stays ignored.
    """
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) is signal.SIG_DFL:
            signal.signal(number, lambda received, _: sys.exit(128 + received))


if __name__ == "__main__":
    _exit_on_signals()
    sys.exit(main())
