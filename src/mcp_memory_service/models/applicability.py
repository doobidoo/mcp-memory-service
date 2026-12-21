# Copyright 2024 Heinrich Krupp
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

"""
Applicability evidence for candidate remedy edges (#1580).

A ``fixes`` edge that inference drew is a claim: this memory remedies that
one. It says nothing about the conditions under which that held. These are
the pieces that let a caller tell the two apart:

- the ``applicability_v1`` namespace kept in an edge's metadata,
- the vocabulary its facts are written in,
- a matcher that is a pure function of a namespace and a caller's context.

A match means a success was recorded under exactly the caller's conditions.
It does not mean the remedy will work. A record made under other conditions
is neither a failure observation nor a contradiction, and a stored report
stays an attributed observation: storing it does not verify it.
"""

import re
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, List, Optional

NAMESPACE = "applicability_v1"
SCHEMA_VERSION = 1

OUTCOMES = ("success", "failure", "partial", "uncertain", "not attempted")

# Facts a report and a context may name, with the values each one takes. The
# two extended codes are what the RFC's SQLite case produces: SQLITE_BUSY
# under a writer that holds the transaction, SQLITE_BUSY_SNAPSHOT when a
# read snapshot has gone stale.
FACT_VOCABULARY: Dict[str, FrozenSet[str]] = {
    "sqlite.extended_code": frozenset({"5", "517"}),
    "sqlite.transaction_phase": frozenset({
        "writer_held_at_begin", "stale_read_snapshot",
    }),
}

MATCHES = "matches"
MISMATCHES = "mismatches"
UNKNOWN = "unknown"
CONTEXT_MISSING = "context missing"

MAX_ID_LENGTH = 128
MAX_TEXT_LENGTH = 1024
_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")


class ApplicabilityError(ValueError):
    """A report or context the contract refuses."""


def normalize_fact(value: Any) -> str:
    """The stored spelling of a fact value. 517 and "517" are one value."""
    if isinstance(value, bool):
        raise ApplicabilityError("a fact value is a string or an integer")
    if isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        raise ApplicabilityError("a fact value is a string or an integer")
    return value.strip()


def validate_facts(facts: Any, what: str = "facts") -> Dict[str, str]:
    """Check fact names and values against the vocabulary.

    Returns the facts in their stored spelling. An empty set is valid: it is
    the bare error message, and the matcher reports it as context missing.
    """
    if not isinstance(facts, dict):
        raise ApplicabilityError(f"{what} must be an object from fact name to value")
    checked: Dict[str, str] = {}
    for name, value in facts.items():
        allowed = FACT_VOCABULARY.get(name)
        if allowed is None:
            known = ", ".join(sorted(FACT_VOCABULARY))
            raise ApplicabilityError(f"{what}: unknown fact '{name}'. Known: {known}")
        try:
            stored = normalize_fact(value)
        except ApplicabilityError:
            raise ApplicabilityError(
                f"{what}: '{name}' has a value that is not a string or an integer"
            ) from None
        if stored not in allowed:
            known = ", ".join(sorted(allowed))
            raise ApplicabilityError(
                f"{what}: '{stored}' is not a value of '{name}'. Known: {known}"
            )
        checked[name] = stored
    return checked


def _text(value: Any, field: str, *, required: bool) -> str:
    """A single line of bounded length, or an empty string when optional."""
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise ApplicabilityError(f"{field} must be a string")
    text = value.strip()
    if not text and not required:
        return ""
    if not text:
        raise ApplicabilityError(f"{field} is required")
    if len(text) > MAX_TEXT_LENGTH or "\n" in text or "\r" in text:
        raise ApplicabilityError(
            f"{field} must be one line of at most {MAX_TEXT_LENGTH} characters"
        )
    return text


def build_observation(
    *,
    observation_id: Any,
    outcome: Any,
    conditions: Any,
    evidence_ref: Any,
    observed_at: Any,
    environment: Any = None,
) -> Dict[str, Any]:
    """Validate one report and return it in its stored form.

    The caller gives the time of the attempt, not the time of the call, so
    sending the same report again is the same content.
    """
    if not isinstance(observation_id, str) or len(observation_id) > MAX_ID_LENGTH:
        raise ApplicabilityError(
            f"observation_id must be a string of at most {MAX_ID_LENGTH} characters"
        )
    observation_id = observation_id.strip()
    if not _ID_PATTERN.fullmatch(observation_id):
        raise ApplicabilityError(
            "observation_id must start with a letter or digit and use only "
            "letters, digits, '.', '_', ':' and '-'"
        )
    if outcome not in OUTCOMES:
        raise ApplicabilityError(f"outcome must be one of: {', '.join(OUTCOMES)}")
    checked = validate_facts(conditions, what="conditions")
    if not checked:
        raise ApplicabilityError(
            "conditions must name at least one fact that was checked"
        )

    if not isinstance(observed_at, str):
        raise ApplicabilityError("observed_at must be an ISO 8601 time")
    try:
        text = observed_at.strip().replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ApplicabilityError("observed_at must be an ISO 8601 time") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    utc = parsed.astimezone(timezone.utc).isoformat(timespec="seconds")
    stored_at = utc.replace("+00:00", "Z")

    return {
        "id": observation_id,
        "outcome": outcome,
        "conditions": checked,
        "evidence_ref": _text(evidence_ref, "evidence_ref", required=True),
        "observed_at": stored_at,
        "environment": _text(environment, "environment", required=False),
    }


def new_namespace(remedy_hash: str, error_hash: str) -> Dict[str, Any]:
    """An empty namespace for one edge, with its ordered hashes."""
    return {
        "version": SCHEMA_VERSION,
        "remedy_hash": remedy_hash,
        "error_hash": error_hash,
        "observations": {},
    }


def readable_namespace(
    raw: Any,
    remedy_hash: Optional[str] = None,
    error_hash: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """The namespace if this version can evaluate it, else None.

    Absent, malformed and later-version records all give None. A later
    version stays opaque metadata: nothing here evaluates or rewrites it.

    With the ordered hashes of the edge being read, a record that names
    another pair gives None too. That is what keeps a reverse edge from
    implying the reverse remedy was ever attempted.
    """
    if not isinstance(raw, dict) or raw.get("version") != SCHEMA_VERSION:
        return None
    if not isinstance(raw.get("observations"), dict):
        return None
    if remedy_hash is not None and raw.get("remedy_hash") != remedy_hash:
        return None
    if error_hash is not None and raw.get("error_hash") != error_hash:
        return None
    return raw


def evaluate(
    raw: Any,
    facts: Dict[str, str],
    remedy_hash: Optional[str] = None,
    error_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """Three-state verdict for one edge's record against a caller's facts.

    ``matches``: a success or a partial success was recorded under exactly
    these conditions. ``mismatches``: every report under these conditions
    that has a result failed. ``unknown``: anything else, which covers no
    facts, no record, a record this version cannot read or that names
    another pair, and records that were only made under other conditions,
    that need a fact the caller did not give, or that have no result.

    Returns ``{"verdict", "observations": [{"id", "outcome"}], "note"}``.
    """
    def result(verdict: str, observations: List[Dict[str, Any]], note: str):
        return {"verdict": verdict, "observations": observations, "note": note}

    empty: List[Dict[str, Any]] = []
    if not facts:
        return result(UNKNOWN, empty, CONTEXT_MISSING)

    namespace = readable_namespace(raw, remedy_hash, error_hash)
    if namespace is None:
        return result(UNKNOWN, empty, "no readable record")
    observations = namespace["observations"]
    if not observations:
        return result(UNKNOWN, empty, "no observation recorded")

    matching: List[Dict[str, Any]] = []
    lacks_a_fact = False
    for observation_id in sorted(observations):
        observation = observations[observation_id]
        if not isinstance(observation, dict):
            continue
        conditions = observation.get("conditions")
        if not isinstance(conditions, dict) or not conditions:
            continue
        if any(name not in facts for name in conditions):
            lacks_a_fact = True
            continue
        if all(facts[name] == conditions[name] for name in conditions):
            matching.append(
                {"id": observation_id, "outcome": observation.get("outcome")}
            )

    if not matching:
        note = (
            "a recorded condition is missing from the context"
            if lacks_a_fact
            else "no observation under these conditions"
        )
        return result(UNKNOWN, empty, note)

    succeeded = [o for o in matching if o["outcome"] in ("success", "partial")]
    failed = [o for o in matching if o["outcome"] == "failure"]
    if succeeded and failed:
        return result(MATCHES, matching, "outcomes conflict")
    if succeeded:
        return result(MATCHES, matching, "")
    if failed:
        return result(
            MISMATCHES, matching, "recorded as failing under these conditions"
        )
    return result(UNKNOWN, empty, "recorded only as uncertain or not attempted")
