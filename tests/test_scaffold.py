"""Scaffold smoke tests — no model load."""

import pytest

from deliberation_judge import __version__
from deliberation_judge.cli import main


def test_version():
    assert __version__ == "0.1.0"


def test_cli_exits_with_message_until_m5():
    with pytest.raises(SystemExit, match="not implemented yet"):
        main()
