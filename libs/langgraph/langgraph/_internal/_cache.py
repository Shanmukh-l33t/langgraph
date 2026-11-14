from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from enum import Enum
from typing import Any


class _FrozenContainer(Enum):
    """Tags a frozen value with the container it came from."""

    MAPPING = "mapping"
    SEQUENCE = "sequence"


def _freeze(obj: Any, depth: int = 10) -> Hashable:
    if isinstance(obj, Hashable) or depth <= 0:
        # already hashable, no need to freeze
        return obj
    elif isinstance(obj, Mapping):
        # tag the container type so e.g. {} and [] don't freeze to the same value
        # sort keys so {"a":1,"b":2} == {"b":2,"a":1}
        return (
            _FrozenContainer.MAPPING,
            tuple(sorted((k, _freeze(v, depth - 1)) for k, v in obj.items())),
        )
    elif isinstance(obj, Sequence):
        return (
            _FrozenContainer.SEQUENCE,
            tuple(_freeze(x, depth - 1) for x in obj),
        )
    # numpy / pandas etc. can provide their own .tobytes()
    elif hasattr(obj, "tobytes"):
        return (
            type(obj).__name__,
            obj.tobytes(),
            obj.shape if hasattr(obj, "shape") else None,
        )
    return obj  # strings, ints, dataclasses with frozen=True, etc.


def default_cache_key(*args: Any, **kwargs: Any) -> str | bytes:
    """Default cache key function that uses the arguments and keyword arguments to generate a hashable key."""
    import pickle

    # protocol 5 strikes a good balance between speed and size
    return pickle.dumps((_freeze(args), _freeze(kwargs)), protocol=5, fix_imports=False)
