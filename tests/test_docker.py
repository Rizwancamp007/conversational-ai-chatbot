"""Tests for the Docker setup — checked without Docker itself.

Docker is not installed where tests run, so these check the files that
define the image and prove the app boots the way gunicorn would load it.
"""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("gunicorn")

ROOT = Path(__file__).resolve().parent.parent


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_dockerfile_builds_and_serves_the_app():
    text = _read("Dockerfile")
    assert "FROM python:3.12" in text
    assert "pip install" in text and "requirements.txt" in text
    assert "scripts/setup_nltk.py" in text
    assert "scripts/train.py" in text  # model is trained at build time
    assert "EXPOSE 8000" in text
    assert 'CMD ["gunicorn", "-c", "gunicorn.conf.py", "wsgi:app"]' in text


def test_gunicorn_config_binds_one_worker():
    config = runpy.run_path(str(ROOT / "gunicorn.conf.py"))
    assert config["bind"] == "0.0.0.0:8000"
    # Sessions live in memory, so one worker keeps a conversation whole.
    assert config["workers"] == 1
    assert config["threads"] >= 1


def test_dockerignore_keeps_secrets_and_models_out():
    text = _read(".dockerignore")
    assert "models" in text
    assert ".env" in text
    assert "venv" in text
    assert "logs" in text


def test_app_boots_under_gunicorn_config():
    """--check-config loads wsgi:app without serving — the Docker-free
    boot test: the image's entrypoint would start from here."""
    result = subprocess.run(
        [sys.executable, "-m", "gunicorn", "--check-config",
         "-c", "gunicorn.conf.py", "wsgi:app"],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-500:]
