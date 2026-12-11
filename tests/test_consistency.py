"""Regression cases for model output repair and integer box boundaries."""
from copy import deepcopy

import pytest

from lab25.geometry import box_errors
from lab25.pipeline import enforce_consistency


@pytest.mark.parametrize("box", [
    [0, 0, 40, 50.1],
    [0, 0, 1000, 899.9],
])
def test_rounding_must_not_emit_box_at_excluded_area_boundary(box):
    assert box_errors(box) == []
    out = enforce_consistency({"decision": "APPROVE", "abstain": False}, box)
    assert out["decision"] == "ABSTAIN"
    assert out["abstain"] is True
    assert out["abstain_reason"] == "MISSING_EVIDENCE"
    assert out["box_norm1000"] is None
    assert out["consistency_fix"]


@pytest.mark.parametrize("fields", [
    {"decision": "APPROVE", "abstain": True, "abstain_reason": "occlusion"},
    {"decision": "abstain", "abstain": False, "abstain_reason": "OCCLUDED"},
])
def test_either_abstention_signal_overrides_other_fields(fields):
    box = [100, 100, 500, 500]
    original_fields = deepcopy(fields)
    out = enforce_consistency(fields, box)
    assert out["decision"] == "ABSTAIN"
    assert out["abstain"] is True
    assert out["abstain_reason"] == "OCCLUDED"
    assert out["box_norm1000"] is None
    assert out["consistency_fix"]
    assert fields == original_fields
    assert box == [100, 100, 500, 500]


@pytest.mark.parametrize("reason", [None, "LAZY", [], 123])
def test_invalid_abstention_reason_is_replaced(reason):
    out = enforce_consistency({"decision": "ABSTAIN", "abstain": True, "abstain_reason": reason}, None)
    assert out["abstain_reason"] == "MISSING_EVIDENCE"
    assert out["consistency_fix"]


@pytest.mark.parametrize("abstain", ["false", "true", 0, 1, [], {}])
def test_non_boolean_abstain_is_not_treated_as_true(abstain):
    out = enforce_consistency({"decision": "REJECT", "abstain": abstain}, [100, 100, 500, 500])
    assert out["decision"] == "REJECT"
    assert out["abstain"] is False
    assert out["abstain_reason"] is None
    assert out["consistency_fix"]


def test_non_abstaining_reason_is_cleared_and_rationale_kept():
    fields = {"decision": "reject", "abstain": False, "abstain_reason": "blurry", "rationale": "No damage"}
    out = enforce_consistency(fields, (100.4, 100, 500, 500.6))
    assert out["decision"] == "REJECT"
    assert out["abstain"] is False
    assert out["abstain_reason"] is None
    assert out["box_norm1000"] == [100, 100, 500, 501]
    assert out["rationale"] == "No damage"
    assert out["consistency_fix"]
    assert fields["abstain_reason"] == "blurry"


@pytest.mark.parametrize("fields", [None, [], {}, {"decision": [], "rationale": None}])
def test_malformed_fields_produce_valid_abstention(fields):
    out = enforce_consistency(fields, None)
    assert out["decision"] == "ABSTAIN"
    assert out["abstain"] is True
    assert out["abstain_reason"] == "MISSING_EVIDENCE"
    assert out["box_norm1000"] is None
    assert isinstance(out["rationale"], str)
    assert out["consistency_fix"]
