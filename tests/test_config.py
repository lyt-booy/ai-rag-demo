import pytest
from pydantic import ValidationError

from config import Settings


def test_defaults_are_applied(tmp_path):
    settings = Settings(_env_file=None, dashscope_api_key="k",
                        log_dir=str(tmp_path / "logs"))
    assert settings.gen_model == "qwen-plus"
    assert settings.evaluator_model == "qwen-turbo"
    assert settings.top_k == 5
    assert settings.rate_limit_per_min == 10
    assert settings.api_key == "k"


def test_api_key_is_required(monkeypatch, tmp_path):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_dir=str(tmp_path / "logs"))


def test_values_can_come_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "env-key")
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "2")

    settings = Settings(_env_file=None, log_dir=str(tmp_path / "logs"))
    assert settings.api_key == "env-key"
    assert settings.top_k == 3
    assert settings.rate_limit_per_min == 2


def test_invalid_values_are_rejected(tmp_path):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, dashscope_api_key="k", chunk_size=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, dashscope_api_key="   ")


def test_secret_is_masked_in_repr():
    settings = Settings(_env_file=None, dashscope_api_key="super-secret")
    assert "super-secret" not in repr(settings)
