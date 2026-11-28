"""Retrieval precision must not move: every selection and score in the fixed
scenarios matches the snapshot (0.4.1 scoring, plus 0.5.0's no-match
default and word families; see precision_scenarios)."""
import json
from pathlib import Path

from tests.precision_scenarios import snapshot

GOLDEN = Path(__file__).parent / "golden" / "precision.json"


def test_selection_and_scores_match_snapshot():
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(snapshot(), sort_keys=True))
    assert actual.keys() == expected.keys()
    for kind in expected:
        diff = sorted(
            k for k in expected[kind].keys() | actual[kind].keys()
            if expected[kind].get(k) != actual[kind].get(k)
        )
        assert not diff, f"{kind}: {len(diff)} case(s) changed, e.g. {diff[:3]}"
