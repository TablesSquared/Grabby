import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jamesarm import config


@pytest.fixture
def cfg(tmp_path):
    return config.load(overrides={"data_dir": str(tmp_path), "log_dir": str(tmp_path / "logs"), "hand": {"settle_s": 0.0}, "experimental": {"hold": False}})
