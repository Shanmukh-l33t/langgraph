"""Primitive channel values must go through a non-default serializer (#10150).

`put` keeps `None`, `str`, `int`, `float` and `bool` inline in the checkpoint's
JSONB `channel_values` so reads skip a blob lookup. That is only safe for the
default `JsonPlusSerializer`; with `EncryptedSerializer` or any custom
`SerializerProtocol` the values were written in plaintext and the serializer
never saw them.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    empty_checkpoint,
)
from langgraph.checkpoint.base.id import uuid6
from langgraph.checkpoint.serde.base import CipherProtocol
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from psycopg import Connection
from psycopg.rows import dict_row

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from tests.conftest import DEFAULT_URI

VALUES: dict[str, Any] = {
    "ssn": "123-45-6789",
    "pin": 4829,
    "ratio": 0.5,
    "flag": True,
    "nothing": None,
    "notes": ["encrypted in checkpoint_blobs"],
}
PRIMITIVE_KEYS = ("ssn", "pin", "ratio", "flag", "nothing")


class _ReverseCipher(CipherProtocol):
    """Stand-in cipher; encrypting is not the point, being called is."""

    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]:
        return "reverse", plaintext[::-1]

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes:
        assert ciphername == "reverse"
        return ciphertext[::-1]


def _checkpoint(
    values: dict[str, Any], versions: dict[str, str], step: int
) -> Checkpoint:
    cp: Checkpoint = empty_checkpoint()
    cp["id"] = str(uuid6(clock_seq=step))
    cp["channel_values"] = dict(values)
    cp["channel_versions"] = dict(versions)
    return cp


def _metadata(step: int) -> CheckpointMetadata:
    return {"source": "loop", "step": step, "parents": {}}


def _config(thread_id: str, checkpoint_id: str | None = None) -> dict[str, Any]:
    configurable: dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": ""}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _raw_state(thread_id: str) -> tuple[dict[str, Any], dict[str, str]]:
    with Connection.connect(DEFAULT_URI, autocommit=True, row_factory=dict_row) as conn:
        row = conn.execute(
            "SELECT checkpoint -> 'channel_values' AS cv FROM checkpoints "
            "WHERE thread_id = %s ORDER BY checkpoint_id DESC LIMIT 1",
            (thread_id,),
        ).fetchone()
        blobs = conn.execute(
            "SELECT channel, type FROM checkpoint_blobs WHERE thread_id = %s",
            (thread_id,),
        ).fetchall()
    assert row is not None
    return row["cv"], {b["channel"]: b["type"] for b in blobs}


def test_postgres_saver_serializes_primitive_channels() -> None:
    thread_id = str(uuid4())
    serde = EncryptedSerializer(_ReverseCipher())
    with Connection.connect(
        DEFAULT_URI, autocommit=True, prepare_threshold=0, row_factory=dict_row
    ) as conn:
        saver = PostgresSaver(conn, serde=serde)
        saver.setup()
        versions = {k: "1" for k in VALUES}
        saver.put(
            _config(thread_id),
            _checkpoint(VALUES, versions, 1),
            _metadata(0),
            versions,
        )

        channel_values, blob_types = _raw_state(thread_id)
        for key in PRIMITIVE_KEYS:
            assert key not in channel_values, f"{key} stored inline in plaintext"
            assert blob_types[key].endswith("+reverse")
        assert blob_types["notes"].endswith("+reverse")

        loaded = saver.get_tuple(_config(thread_id))
        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == VALUES


def test_postgres_saver_inlines_primitives_with_default_serializer() -> None:
    thread_id = str(uuid4())
    with Connection.connect(
        DEFAULT_URI, autocommit=True, prepare_threshold=0, row_factory=dict_row
    ) as conn:
        saver = PostgresSaver(conn)
        saver.setup()
        versions = {k: "1" for k in VALUES}
        saver.put(
            _config(thread_id),
            _checkpoint(VALUES, versions, 1),
            _metadata(0),
            versions,
        )

        channel_values, blob_types = _raw_state(thread_id)
        for key in PRIMITIVE_KEYS:
            assert key in channel_values
            assert key not in blob_types

        loaded = saver.get_tuple(_config(thread_id))
        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == VALUES


def test_postgres_saver_migrates_legacy_inline_values() -> None:
    """A thread saved inline before switching to an encrypted serializer keeps
    its unchanged primitive channels and stops carrying them in plaintext."""
    thread_id = str(uuid4())
    with Connection.connect(
        DEFAULT_URI, autocommit=True, prepare_threshold=0, row_factory=dict_row
    ) as conn:
        plain = PostgresSaver(conn)
        plain.setup()
        legacy_config = plain.put(
            _config(thread_id),
            _checkpoint(
                {"ssn": "123-45-6789", "notes": ["a"]}, {"ssn": "1", "notes": "1"}, 0
            ),
            _metadata(0),
            {"ssn": "1", "notes": "1"},
        )

        saver = PostgresSaver(conn, serde=EncryptedSerializer(_ReverseCipher()))
        values = {"ssn": "123-45-6789", "notes": ["a"], "pin": 4829}
        versions = {"ssn": "1", "notes": "1", "pin": "2"}
        saver.put(
            _config(thread_id),
            _checkpoint(values, versions, 1),
            _metadata(1),
            {"pin": "2"},
        )

        channel_values, blob_types = _raw_state(thread_id)
        for key in ("ssn", "pin"):
            assert key not in channel_values
            assert blob_types[key].endswith("+reverse")

        legacy = saver.get_tuple(legacy_config)
        assert legacy is not None
        assert legacy.checkpoint["channel_values"] == {
            "ssn": "123-45-6789",
            "notes": ["a"],
        }

        loaded = saver.get_tuple(_config(thread_id))
        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == values


@pytest.mark.asyncio
async def test_async_postgres_saver_serializes_primitive_channels() -> None:
    thread_id = str(uuid4())
    serde = EncryptedSerializer(_ReverseCipher())
    async with AsyncPostgresSaver.from_conn_string(DEFAULT_URI, serde=serde) as saver:
        await saver.setup()
        versions = {k: "1" for k in VALUES}
        await saver.aput(
            _config(thread_id),
            _checkpoint(VALUES, versions, 1),
            _metadata(0),
            versions,
        )

        channel_values, blob_types = _raw_state(thread_id)
        for key in PRIMITIVE_KEYS:
            assert key not in channel_values, f"{key} stored inline in plaintext"
            assert blob_types[key].endswith("+reverse")

        loaded = await saver.aget_tuple(_config(thread_id))
        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == VALUES
