"""Tests for the one-step retrain command (lint gate only — no training).

The full train path is covered by the training tests; these check that
retrain refuses to train on bad data and passes clean data through.
"""

import json

from scripts.retrain import check_dataset, main as retrain_main


def _intent(tag, patterns):
    return {"tag": tag, "patterns": patterns,
            "responses": ["ok", "sure"],
            "required_slots": [], "slot_prompts": {}}


def _base_intents():
    """The required intents, each with enough distinct patterns."""
    return [
        _intent("greeting", [f"hello number {i}" for i in range(15)]),
        _intent("goodbye", [f"bye number {i}" for i in range(15)]),
        _intent("fallback", [f"unknown thing {i}" for i in range(15)]),
    ]


def _write_dataset(tmp_path, extra):
    path = tmp_path / "intents.json"
    path.write_text(json.dumps(
        {"intents": _base_intents() + [_intent(t, p) for t, p in extra]}),
        encoding="utf-8")
    return path


def test_check_dataset_passes_clean_data(tmp_path):
    path = _write_dataset(tmp_path, [
        ("fees", [f"fee question {i}" for i in range(15)]),
    ])
    errors, warnings = check_dataset(path)
    assert errors == []
    assert warnings == []


def test_check_dataset_flags_conflicting_patterns(tmp_path):
    path = _write_dataset(tmp_path, [
        ("fees", ["fees kitni hai"] + [f"fee question {i}" for i in range(14)]),
        ("admissions", ["fee kitni hai"] + [f"admission question {i}" for i in range(14)]),
    ])
    errors, warnings = check_dataset(path)
    assert any("admissions" in e for e in errors)


def test_retrain_lint_only_passes_real_dataset():
    assert retrain_main(["--lint-only"]) == 0


def test_retrain_lint_only_fails_on_conflict(tmp_path):
    path = _write_dataset(tmp_path, [
        ("fees", ["fees kitni hai"] + [f"fee question {i}" for i in range(14)]),
        ("admissions", ["fee kitni hai"] + [f"admission question {i}" for i in range(14)]),
    ])
    assert retrain_main(["--data", str(path), "--lint-only"]) == 1


def test_retrain_lint_only_fails_on_empty_pattern(tmp_path):
    path = _write_dataset(tmp_path, [
        ("fees", ["the"] + [f"fee question {i}" for i in range(14)]),
    ])
    assert retrain_main(["--data", str(path), "--lint-only"]) == 1


def test_retrain_fails_on_missing_file(tmp_path):
    assert retrain_main(["--data", str(tmp_path / "nope.json"),
                         "--lint-only"]) == 1
