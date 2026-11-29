"""Tests for the dataset lint."""

from chatbot.dataset import DEFAULT_PATH, load_intents
from chatbot.lint import lint_dataset


def _dataset(intents):
    return {"intents": [
        {"tag": tag, "patterns": patterns, "responses": ["ok"],
         "required_slots": [], "slot_prompts": {}}
        for tag, patterns in intents]}


def _by_level(findings, level):
    return [f for f in findings if f["level"] == level]


def test_real_dataset_has_no_lint_errors():
    findings = lint_dataset(load_intents(DEFAULT_PATH))
    assert _by_level(findings, "error") == []


def test_empty_after_preprocessing_is_an_error():
    data = _dataset([("greeting", ["hello", "the", "hi"])])
    findings = lint_dataset(data)
    errors = _by_level(findings, "error")
    assert len(errors) == 1
    assert errors[0]["code"] == "empty_pattern"
    assert "the" in errors[0]["message"]


def test_same_pattern_in_two_intents_is_an_error():
    data = _dataset([
        ("fees", ["fees kitni hai", "what is the fee"]),
        ("admissions", ["fee kitni hai", "how to apply"]),
    ])
    findings = lint_dataset(data)
    errors = _by_level(findings, "error")
    assert len(errors) == 1
    assert errors[0]["code"] == "conflicting_pattern"
    assert "fees" in errors[0]["message"]
    assert "admissions" in errors[0]["message"]


def test_same_pattern_twice_in_one_intent_is_a_warning():
    data = _dataset([("greeting", ["salam", "aoa", "hello"])])
    findings = lint_dataset(data)
    assert _by_level(findings, "error") == []
    warnings = _by_level(findings, "warning")
    assert len(warnings) == 1
    assert warnings[0]["code"] == "duplicate_pattern"


def test_pattern_contained_in_another_intent_is_a_warning():
    data = _dataset([
        ("tests", ["test kab hai", "when is the test"]),
        ("fee_discount", ["scholarship test kab hai", "any discount"]),
    ])
    findings = lint_dataset(data)
    assert _by_level(findings, "error") == []
    warnings = _by_level(findings, "warning")
    assert len(warnings) == 1
    assert warnings[0]["code"] == "contained_pattern"


def test_clean_dataset_has_no_findings():
    data = _dataset([
        ("greeting", ["hello there", "good morning"]),
        ("fees", ["what is the fee", "how much is the fee"]),
    ])
    assert lint_dataset(data) == []


def test_bad_dataset_shape_is_an_error():
    findings = lint_dataset({"nope": []})
    assert len(findings) == 1
    assert findings[0]["level"] == "error"
    assert findings[0]["code"] == "bad_dataset"
