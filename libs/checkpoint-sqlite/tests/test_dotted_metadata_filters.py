"""Regressions for literal dotted metadata filter keys (issue #9686).

``InMemorySaver`` compares a metadata filter key literally
(``metadata.get(query_key)``), so ``{"experiment.label": "trial"}`` matches a
checkpoint whose metadata *contains the key* ``"experiment.label"``. The SQLite
savers translate the same filter key into a JSON path
(``json_extract(metadata, '$.experiment.label')``), which SQLite evaluates as a
*nested* lookup, so the literal key is invisible and a nested
``{"experiment": {"label": "trial"}}`` object is matched instead.

These tests pin down both halves of the contract on both SQLite code paths:
literal dotted keys must match (parity with ``InMemorySaver``), and the
documented nested-path behaviour must keep working.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import CheckpointMetadata, empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.checkpoint.sqlite.utils import _metadata_predicate

THREAD_ID = "thread-dotted-metadata"


def _config() -> RunnableConfig:
    return {"configurable": {"thread_id": THREAD_ID, "checkpoint_ns": ""}}


def _seed(
    saver: InMemorySaver | SqliteSaver | AsyncSqliteSaver,
    name: str,
    metadata: CheckpointMetadata,
) -> None:
    """Store one checkpoint under ``name`` with the given metadata."""
    checkpoint = empty_checkpoint()
    checkpoint["id"] = name
    saver.put(_config(), checkpoint, metadata, {})


@contextmanager
def _saver(kind: str) -> Generator[InMemorySaver | SqliteSaver, None, None]:
    if kind == "memory":
        yield InMemorySaver()
    else:
        with SqliteSaver.from_conn_string(":memory:") as saver:
            yield saver


@asynccontextmanager
async def _async_saver(
    kind: str,
) -> AsyncGenerator[InMemorySaver | AsyncSqliteSaver, None]:
    if kind == "memory":
        yield InMemorySaver()
    else:
        async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
            yield saver


class TestLiteralDottedKeySync:
    @pytest.mark.parametrize("kind", ["memory", "sqlite"])
    def test_literal_dotted_key_is_matched(self, kind: str) -> None:
        """A filter key naming a literal metadata key must find that checkpoint."""
        with _saver(kind) as saver:
            _seed(saver, "literal", {"experiment.label": "trial"})
            _seed(saver, "other", {"experiment.label": "control"})
            _seed(saver, "none", {"unrelated": "control"})

            results = list(saver.list(_config(), filter={"experiment.label": "trial"}))

            assert [r.checkpoint["id"] for r in results] == ["literal"]

    @pytest.mark.parametrize("kind", ["memory", "sqlite"])
    def test_nested_path_is_still_matched(self, kind: str) -> None:
        """The documented SQLite nested-path behaviour must be preserved."""
        with _saver(kind) as saver:
            _seed(saver, "nested", {"experiment": {"label": "trial"}})
            _seed(saver, "other", {"experiment": {"label": "control"}})

            results = list(saver.list(_config(), filter={"experiment.label": "trial"}))

            if kind == "memory":
                # InMemorySaver only ever compares literal keys.
                assert results == []
            else:
                assert [r.checkpoint["id"] for r in results] == ["nested"]

    @pytest.mark.parametrize("kind", ["memory", "sqlite"])
    def test_literal_key_takes_precedence_over_nested_path(self, kind: str) -> None:
        """When both forms exist, the literal key wins (parity with memory)."""
        with _saver(kind) as saver:
            _seed(
                saver,
                "literal",
                {"experiment.label": "trial", "experiment": {"label": "nested-trial"}},
            )
            _seed(saver, "nested", {"experiment": {"label": "trial"}})

            results = list(saver.list(_config(), filter={"experiment.label": "trial"}))

            expected = ["literal"]
            if kind == "sqlite":
                # Backwards compatibility: nested-only metadata still matches.
                expected.append("nested")
            assert sorted(r.checkpoint["id"] for r in results) == expected


class TestLiteralDottedKeyAsync:
    @pytest.mark.parametrize("kind", ["memory", "sqlite"])
    async def test_literal_dotted_key_is_matched(self, kind: str) -> None:
        async with _async_saver(kind) as saver:
            await _async_seed(saver, "literal", {"experiment.label": "trial"})
            await _async_seed(saver, "other", {"experiment.label": "control"})

            results = [
                r
                async for r in saver.alist(
                    _config(), filter={"experiment.label": "trial"}
                )
            ]

            assert [r.checkpoint["id"] for r in results] == ["literal"]

    @pytest.mark.parametrize("kind", ["memory", "sqlite"])
    async def test_nested_path_is_still_matched(self, kind: str) -> None:
        async with _async_saver(kind) as saver:
            await _async_seed(saver, "nested", {"experiment": {"label": "trial"}})

            results = [
                r
                async for r in saver.alist(
                    _config(), filter={"experiment.label": "trial"}
                )
            ]

            if kind == "memory":
                assert results == []
            else:
                assert [r.checkpoint["id"] for r in results] == ["nested"]


async def _async_seed(
    saver: InMemorySaver | AsyncSqliteSaver, name: str, metadata: CheckpointMetadata
) -> None:
    checkpoint = empty_checkpoint()
    checkpoint["id"] = name
    await saver.aput(_config(), checkpoint, metadata, {})


def test_sqlite_connection_is_usable_after_filter() -> None:
    """Sanity check that filtering does not leave a broken statement behind."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    saver = SqliteSaver(conn)
    _seed(saver, "literal", {"experiment.label": "trial"})
    assert len(list(saver.list(_config(), filter={"experiment.label": "trial"}))) == 1


def test_plain_key_predicate_is_unchanged() -> None:
    """Keys without dots keep the exact predicate they had before the fix."""
    assert _metadata_predicate({"source": "input"}) == (
        ["json_extract(CAST(metadata AS TEXT), '$.source') = ?"],
        ["input"],
    )


def test_dotted_key_predicate_prefers_literal_label() -> None:
    """A dotted key is matched literally first, with the nested path as fallback."""
    assert _metadata_predicate({"experiment.label": "trial"}) == (
        [
            "COALESCE(json_extract(CAST(metadata AS TEXT), '$.\"experiment.label\"'), "
            "json_extract(CAST(metadata AS TEXT), '$.experiment.label')) = ?"
        ],
        ["trial"],
    )
