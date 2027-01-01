"""Test configuration."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import aioresponses.core
import pytest
from aiohttp import ClientResponse


class _MockedResponse(ClientResponse):
    """aioresponses 0.7.9 does not pass the argument aiohttp 3.14 requires.

    Remove this once https://github.com/pnuckowski/aioresponses/issues/289 is released.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("stream_writer", Mock(output_size=0))
        super().__init__(*args, **kwargs)


aioresponses.core.ClientResponse = _MockedResponse


@pytest.fixture
def write_toml(tmp_path: Path):
    def _write(content: str, name: str = "config.toml") -> Path:
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        return p
    return _write
