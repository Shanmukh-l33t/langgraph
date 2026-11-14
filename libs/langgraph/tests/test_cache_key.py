from __future__ import annotations

from typing import Any

import pytest
from langgraph.cache.memory import InMemoryCache

from langgraph._internal._cache import default_cache_key
from langgraph.func import entrypoint, task
from langgraph.types import CachePolicy


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({}, []),
        ({"a": 1}, [("a", 1)]),
        ({"a": [1, 2]}, {"a": (1, 2)}),
    ],
)
def test_default_cache_key_distinguishes_mappings_from_sequences(
    left: Any, right: Any
) -> None:
    """A mapping and a sequence with the same contents must not share a key."""
    assert default_cache_key(selector=left) != default_cache_key(selector=right)


def test_default_cache_key_ignores_mapping_key_order() -> None:
    """Mappings are order-independent, including when nested."""
    assert default_cache_key(selector={"a": 1, "b": 2}) == default_cache_key(
        selector={"b": 2, "a": 1}
    )


def test_cached_task_keeps_dict_and_list_arguments_apart() -> None:
    """Calls with a mapping and a sequence argument must hit their own entries."""
    calls: list[Any] = []

    @task(cache_policy=CachePolicy())
    def retrieve(*, selector: Any) -> list[str]:
        calls.append(selector)
        return ["doc-1"] if isinstance(selector, dict) else list(selector)

    @entrypoint(cache=InMemoryCache())
    def workflow(selector: Any) -> list[str]:
        return retrieve(selector=selector).result()

    assert workflow.invoke({}) == ["doc-1"]
    assert workflow.invoke([]) == []
    # Repeating each call must reuse its own entry instead of recomputing.
    assert workflow.invoke({}) == ["doc-1"]
    assert workflow.invoke([]) == []
    assert calls == [{}, []]
