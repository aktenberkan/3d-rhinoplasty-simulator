import copy
import json
from pathlib import Path

import pytest
from jsonschema import ValidationError

from geometry.deform import LIMITS
from services.api.schemas import validate_contract

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name):
    return json.loads((FIXTURES / (name + ".valid.json")).read_text())


@pytest.mark.parametrize("name", ["model", "changes"])
def test_fixtures_and_required_fields(name):
    obj = fixture(name)
    validate_contract(name, obj)
    with pytest.raises(ValidationError):
        validate_contract(name, json.loads((FIXTURES / (name + ".invalid.json")).read_text()))
    for key in obj:
        bad = copy.deepcopy(obj)
        del bad[key]
        with pytest.raises(ValidationError):
            validate_contract(name, bad)
    for key, value in [
        ("coordinate_system", "Z_UP"),
        ("subject_id", ""),
        ("surprise", 1),
        ("created_at", "yesterday"),
    ]:
        with pytest.raises(ValidationError):
            validate_contract(name, {**obj, key: value})
    validate_contract(name, {**obj, "created_at": "2026-12-05T12:00:00Z"})
    for scale in (
        None,
        {**obj["scale"], "source": "unknown"},
        {**obj["scale"], "mm_to_world": 1},
        {**obj["scale"], "mm_to_world": -1},
        {**obj["scale"], "source": "calibrated_reference"},
    ):
        with pytest.raises(ValidationError):
            validate_contract(name, {**obj, "scale": scale})
    valid = {
        **obj,
        "scale": {
            "unit": "mm_estimated",
            "mm_to_world": 0.1,
            "source": "calibrated_reference",
            "notes": "Synthetic test reference only",
        },
    }
    validate_contract(name, valid)


def test_optional_app_version():
    obj = fixture("changes")
    validate_contract("changes", obj)
    validate_contract("changes", {**obj, "app_version": "0.1.0"})
    with pytest.raises(ValidationError):
        validate_contract("changes", {**obj, "app_version": ""})


@pytest.mark.parametrize("name,bounds", LIMITS.items())
def test_parameter_ranges(name, bounds):
    for value in (bounds[0], bounds[1]):
        obj = fixture("changes")
        obj["modifications"][name] = value
        validate_contract("changes", obj)
    for value in (bounds[0] - 0.1, bounds[1] + 0.1, True):
        obj = fixture("changes")
        obj["modifications"][name] = value
        with pytest.raises(ValidationError):
            validate_contract("changes", obj)
    with pytest.raises(ValueError):
        obj["modifications"][name] = float("nan")
        validate_contract("changes", obj)
