"""Parity with the scalar scoring paths and bounds on per-candidate work."""

import math

import numpy as np
import pytest

from mcp_memory_service.consolidation import belief_service
from mcp_memory_service.consolidation.belief_service import BeliefService
from mcp_memory_service.storage.resonance_db import ResonanceDB
from mcp_memory_service.web.api.memories import _score_resonance_candidates


def _items(vectors):
    return [(str(i), 0.8, "", 1, v) for i, v in enumerate(vectors)]


def test_distinct_beliefs_skip_scalar_pair_comparisons(monkeypatch):
    def unexpected(*args):
        pytest.fail("unambiguous cosines should be compared in bulk")

    monkeypatch.setattr(belief_service, "_cosine", unexpected)
    items = _items(np.eye(64).tolist())
    assert BeliefService._group_by_cosine(items, 0.9) == []


@pytest.mark.parametrize("cap", [None, 1])
@pytest.mark.parametrize("threshold", [0.0, 0.9, 1.0, -0.1])
def test_groups_match_scalar_at_boundaries(cap, threshold):
    vectors = np.random.default_rng(28).normal(size=(40, 8)).tolist()
    vectors.extend([vectors[3], vectors[8], [0.0] * 8])
    for x in [1, 0.9, math.nextafter(0.9, 0), math.nextafter(0.9, 1)]:
        vectors.append([x, math.sqrt(1 - x * x)] + [0.0] * 6)
    items = _items(vectors)
    used = set()
    expected = []
    for i, item in enumerate(items):
        if item[0] in used:
            continue
        group = BeliefService._members_from_seed(items, i, used, threshold)
        if len(group) > 1:
            expected.append(group)
            used.update(m[0] for m in group)
            if len(expected) == cap:
                break
    assert BeliefService._group_by_cosine(items, threshold, cap) == expected


def test_mixed_dimensions_and_nonfinite_beliefs_preserve_scalar_rules():
    items = _items([[1], [1, 0], [float("nan")], [], [2], [2, 0]])
    assert BeliefService._group_by_cosine(items, 0.9) == [
        [items[0], items[4]], [items[1], items[5]]
    ]


@pytest.mark.parametrize("mode", ["resonance", "phase", "hybrid"])
def test_resonance_shortlist_matches_full_search(monkeypatch, mode):
    vectors = np.random.default_rng(12).normal(size=(1004, 32)).astype("<f4")
    vectors[0] = vectors[1002]
    vectors[4] = 0
    query = vectors[0].tolist()
    rows = [(str(i), v.tobytes()) for i, v in enumerate(vectors)]
    expected = []
    for start in (0, 1000):
        db = ResonanceDB(32)
        for i in range(start, min(start + 1000, len(rows))):
            db.add(str(i), vectors[i].tolist())
        expected.extend(db.search(query, top_k=10, mode=mode))
    expected.sort(key=lambda hit: -hit["score"])

    calls = []
    original = ResonanceDB.add

    def track_add(self, key, vector):
        calls.append(key)
        return original(self, key, vector)

    monkeypatch.setattr(ResonanceDB, "add", track_add)
    actual, count = _score_resonance_candidates(rows, query, 32, 10, mode)
    assert count == len(rows)
    assert actual == expected[:10]
    assert len(calls) <= 14


@pytest.mark.parametrize("mode", ["resonance", "phase", "hybrid"])
def test_resonance_constant_vectors_and_ties(mode):
    blob = np.ones(8, dtype="<f4").tobytes()
    rows = [(str(i), blob) for i in range(32)] + [("empty", b""), ("1", blob)]
    hits, count = _score_resonance_candidates(rows, [0.0] * 8, 8, 3, mode)
    assert count == 32
    assert [hit["content_hash"] for hit in hits] == ["0", "1", "2"]
    assert all(hit["score"] == 1.0 for hit in hits)
