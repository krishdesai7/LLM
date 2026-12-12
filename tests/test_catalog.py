from __future__ import annotations

import pytest

from llm import catalog


@pytest.mark.parametrize("bad", ["../escape", "a/b", "..\\x", "..", ".", ""])
def test_cache_file_rejects_unsafe_provider_names(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid provider name"):
        catalog._cache_file(bad)
