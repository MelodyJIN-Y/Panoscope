"""Every schema sent to a model stays inside what structured outputs accept."""
import inspect

import pytest

from panoscope.agents import outputs

MODELS = [m for _, m in inspect.getmembers(outputs, inspect.isclass)
          if issubclass(m, outputs.Typed) and m is not outputs.Typed]
UNSUPPORTED = {"oneOf", "not", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
               "maxItems", "uniqueItems", "nullable", "prefixItems"}


def walk(node, path=""):
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}/{i}")


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_wire_schema(model):
    anthropic = pytest.importorskip("anthropic")
    for path, node in walk(anthropic.transform_schema(model)):
        if path.endswith("/properties"):
            continue
        assert not UNSUPPORTED & set(node), path
        assert node.get("minItems", 0) in (0, 1), path
        if node.get("type") == "object":
            assert node["additionalProperties"] is False, path
            assert set(node["required"]) == set(node["properties"]), f"{path}: an optional field can be skipped"


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_a_list_never_ends_on_long_free_text(model):
    """Documented: an array can stop after its first item when each item ends in long free text."""
    last = list(model.model_fields.values())[-1]
    assert last.annotation is not str or model.__name__ in {"PositionChange", "ReviewItem"}
