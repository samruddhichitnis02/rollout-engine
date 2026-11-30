"""Tests for the README report builder's text handling."""

from __future__ import annotations

import pytest

from rollout_engine.report import md_table, update_blocks


def test_markdown_table() -> None:
    assert md_table(["a", "b"], [[1, "x"]]) == "| a | b |\n|---|---|\n| 1 | x |"


def test_update_blocks_replaces_only_the_marked_body() -> None:
    text = "intro\n<!-- report:t -->\nold\n<!-- /report:t -->\noutro\n"
    new = update_blocks(text, {"t": "new | table"})
    assert new == "intro\n<!-- report:t -->\nnew | table\n<!-- /report:t -->\noutro\n"
    assert update_blocks(new, {"t": "new | table"}) == new  # idempotent
    with pytest.raises(ValueError, match="no block"):
        update_blocks(text, {"missing": "x"})
