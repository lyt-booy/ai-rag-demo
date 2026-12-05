import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from config import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_are_applied(tmp_path):
    settings = Settings(_env_file=None, DASHSCOPE_API_KEY="k",
                        LOG_DIR=str(tmp_path / "logs"))
    assert settings.DASHSCOPE_API_KEY == "k"
    assert settings.EMBEDDING_MODEL == "text-embedding-v3"
    assert settings.GENERATOR_MODEL == "qwen-plus"
    assert settings.EVALUATOR_MODEL == "qwen-turbo"
    assert settings.CHROMA_PATH == "./chroma_data"
    assert settings.RATE_LIMIT_PER_MIN == 10
    assert settings.LOG_LEVEL == "INFO"


def test_api_key_is_required(monkeypatch, tmp_path):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, LOG_DIR=str(tmp_path / "logs"))
    assert "DASHSCOPE_API_KEY" in str(exc.value)


def test_values_can_come_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "env-key")
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "2")

    settings = Settings(_env_file=None, LOG_DIR=str(tmp_path / "logs"))
    assert settings.DASHSCOPE_API_KEY == "env-key"
    assert settings.TOP_K == 3
    assert settings.RATE_LIMIT_PER_MIN == 2


def test_invalid_values_are_rejected(tmp_path):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, DASHSCOPE_API_KEY="k", CHUNK_SIZE=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, DASHSCOPE_API_KEY="   ")


def test_chunk_and_retrieval_defaults(tmp_path):
    settings = Settings(_env_file=None, DASHSCOPE_API_KEY="k",
                        LOG_DIR=str(tmp_path / "logs"))

    assert settings.CHUNK_STRATEGY == "recursive"
    assert settings.CHUNK_SIZE == 500
    assert settings.CHUNK_OVERLAP == 50
    assert settings.TOP_K == 4
    assert settings.SIMILARITY_THRESHOLD == 0.3
    assert settings.DISTANCE_METRIC == "cosine"


def test_overlap_must_be_smaller_than_chunk_size(tmp_path):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, DASHSCOPE_API_KEY="k", CHUNK_SIZE=100,
                 CHUNK_OVERLAP=100)


def test_missing_api_key_exits_immediately_without_env_file(tmp_path):
    """验收：无 .env 且无环境变量时，导入配置即报错退出。"""
    env = {k: v for k, v in os.environ.items() if k != "DASHSCOPE_API_KEY"}
    env["PYTHONPATH"] = str(ROOT)

    result = subprocess.run(
        [sys.executable, "-c", "import config"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )

    assert result.returncode != 0
    assert "DASHSCOPE_API_KEY" in result.stderr
