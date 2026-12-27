from __future__ import annotations

import pytest

from openai._utils import removesuffix


@pytest.mark.parametrize(
    "string, suffix",
    [
        ("", ""),
        ("alpha", ""),
        ("caf\u00e9\u2615", ""),
        ("alpha", "ha"),
        ("alpha", "beta"),
        ("alpha", "alpha"),
        ("", "alpha"),
        ("caf\u00e9\u2615", "\u2615"),
    ],
)
def test_removesuffix_matches_str_removesuffix(string: str, suffix: str) -> None:
    assert removesuffix(string, suffix) == string.removesuffix(suffix)
