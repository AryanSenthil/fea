"""``FeaError.to_dict()`` is what every interface puts on the wire: it must be plain JSON data (review finding 12)."""

import json
from enum import StrEnum
from pathlib import Path

import numpy as np

from fea.core.errors import FeaError, InputError, MeshError


class _Colour(StrEnum):
    RED = "red"


def test_numpy_values_in_details_become_plain_numbers():
    err = InputError("bad element", details={
        "element": np.int64(42), "ratio": np.float32(0.5), "ok": np.bool_(True), "ids": np.array([1, 2, 3], dtype=np.int32),
        "matrix": np.eye(2), "nested": {"where": (np.int64(1), np.float64(2.5)), "set": {3, 1, 2}},
        np.int64(7): "numpy key", "path": Path("a") / "b.h5", "kind": _Colour.RED, "none": None,
    })
    out = err.to_dict()
    text = json.dumps(out)  # the standard encoder, with no fallback: this raised TypeError before the fix
    back = json.loads(text)["details"]
    assert back["element"] == 42 and isinstance(out["details"]["element"], int)
    assert back["ratio"] == 0.5 and back["ok"] is True and back["ids"] == [1, 2, 3] and back["matrix"] == [[1.0, 0.0], [0.0, 1.0]]
    assert back["nested"] == {"where": [1, 2.5], "set": [1, 2, 3]}
    assert back["7"] == "numpy key" and back["path"] == str(Path("a") / "b.h5") and back["kind"] == "red" and back["none"] is None


def test_plain_details_pass_through_unchanged_and_the_error_keeps_its_own():
    details = {"faces": [1, 2], "value": 2.5, "name": "top", "flag": False, "deep": {"a": [{"b": 1}]}}
    err = MeshError("no triangles", code="unknown_face", hint="pick another face", details=details)
    out = err.to_dict()
    assert out == {"code": "unknown_face", "message": "no triangles", "hint": "pick another face", "details": details}
    assert json.loads(json.dumps(out)) == out
    out["details"]["faces"].append(99)  # a caller's edit of the report must not reach the error
    assert err.details["faces"] == [1, 2] and err.details is details


def test_an_error_without_details_or_hint():
    assert FeaError("boom").to_dict() == {"code": "fea_error", "message": "boom"}
    assert InputError("x", details={}).to_dict() == {"code": "invalid_input", "message": "x"}


def test_an_object_json_does_not_know_is_reported_as_text():
    class Thing:
        def __repr__(self) -> str:
            return "Thing(3)"

    out = InputError("x", details={"thing": Thing(), "bytes": b"\x00\x01"}).to_dict()
    assert json.loads(json.dumps(out))["details"]["thing"] == "Thing(3)"
