"""Tests for the conversation log, redaction, stats and unknown list."""

import json

from chatbot.analytics import (
    ConversationLog,
    redact_message,
    redact_slots,
)


def _log(**kwargs):
    return ConversationLog(**kwargs)


def test_redact_message_scrubs_phone_email_and_name():
    message = ("my name is Ahmed Khan, call me at 0300-1234567 "
               "or ahmed@example.com")
    redacted = redact_message(message)
    assert "Ahmed Khan" not in redacted
    assert "0300-1234567" not in redacted
    assert "ahmed@example.com" not in redacted
    assert "[redacted]" in redacted
    assert "call me at" in redacted


def test_redact_message_uses_entity_spans():
    message = "my name is ahmed khan, call 03001234567"
    entities = [
        {"type": "student_name", "text": "ahmed khan",
         "start": message.index("ahmed khan"),
         "end": message.index("ahmed khan") + len("ahmed khan")},
        {"type": "phone", "text": "03001234567",
         "start": message.index("03001234567"),
         "end": message.index("03001234567") + len("03001234567")},
    ]
    redacted = redact_message(message, entities)
    assert "ahmed khan" not in redacted
    assert "03001234567" not in redacted
    assert redacted.count("[redacted]") == 2


def test_redact_message_keeps_non_personal_details():
    message = "what is the fee for FSc 9th class"
    assert redact_message(message) == message


def test_redact_message_does_not_scrub_i_am_in_class():
    # "I am in 9th class" is a class answer, not a name.
    message = "I am in 9th class"
    assert redact_message(message) == message


def test_redact_slots_keeps_course_but_scrubs_personal():
    slots = {"course": "fsc", "class_level": "9th",
             "student_name": "Ahmed", "phone": "+923001234567",
             "email": "ahmed@example.com"}
    redacted = redact_slots(slots)
    assert redacted["course"] == "fsc"
    assert redacted["class_level"] == "9th"
    assert redacted["student_name"] == "[redacted]"
    assert redacted["phone"] == "[redacted]"
    assert redacted["email"] == "[redacted]"


def test_record_hashes_session_id():
    log = _log()
    turn = log.record("session-abc", "hello", "greeting", 0.9)
    assert turn["session"] != "session-abc"
    assert len(turn["session"]) == 12
    again = log.record("session-abc", "hello", "greeting", 0.9)
    assert again["session"] == turn["session"]
    other = log.record("session-xyz", "hello", "greeting", 0.9)
    assert other["session"] != turn["session"]


def test_record_appends_jsonl_file(tmp_path):
    path = tmp_path / "logs" / "conversations.jsonl"
    log = _log(path=str(path))
    log.record("s1", "my name is Ahmed, 03001234567", "results", 0.8,
               slots={"student_name": "Ahmed", "phone": "03001234567"})
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    stored = json.loads(lines[0])
    assert stored["intent"] == "results"
    assert "Ahmed" not in stored["message"]
    assert "03001234567" not in stored["message"]
    assert "Ahmed" not in json.dumps(stored["slots"])
    assert "03001234567" not in json.dumps(stored["slots"])


def test_record_never_fails_on_unwritable_path(tmp_path):
    path = tmp_path / "nope" / "deep" / "log.jsonl"
    path.parent.mkdir(parents=True)
    path.parent.chmod(0o500)
    log = _log(path=str(path))
    turn = log.record("s1", "hello", "greeting", 0.9)
    assert turn["intent"] == "greeting"
    assert len(log.turns) == 1


def test_stats_counts_intents_fallback_rate_and_sessions():
    log = _log()
    log.record("s1", "hello", "greeting", 0.95)
    log.record("s1", "what is the bitcoin price", "fallback", 0.2)
    log.record("s2", "blabla unknown", "fallback", 0.1, handoff=True)
    log.record("s2", "fees?", "fees", 0.9)
    stats = log.stats()
    assert stats["total_turns"] == 4
    assert stats["sessions"] == 2
    assert stats["intents"] == {"greeting": 1, "fallback": 2, "fees": 1}
    assert stats["fallback_turns"] == 2
    assert stats["fallback_rate"] == 0.5
    assert stats["handoff_requests"] == 1
    assert stats["avg_confidence"] == 0.537  # (0.95 + 0.2 + 0.1 + 0.9) / 4
    assert stats["top_unknown"]


def test_stats_empty_log():
    stats = _log().stats()
    assert stats["total_turns"] == 0
    assert stats["sessions"] == 0
    assert stats["intents"] == {}
    assert stats["fallback_rate"] == 0.0
    assert stats["avg_confidence"] is None
    assert stats["top_unknown"] == []


def test_unknown_messages_groups_same_question():
    log = _log()
    log.record("s1", "What is the bitcoin price?", "fallback", 0.2)
    log.record("s2", "what is the bitcoin price", "fallback", 0.15)
    log.record("s1", "hello", "greeting", 0.95)
    log.record("s2", "how to cook biryani?", "fallback", 0.3)
    unknown = log.unknown_messages()
    assert len(unknown) == 2
    assert unknown[0]["count"] == 2
    assert "bitcoin" in unknown[0]["message"]
    assert unknown[1]["count"] == 1
    assert "biryani" in unknown[1]["message"]


def test_unknown_messages_respects_limit():
    log = _log()
    for i in range(5):
        log.record(f"s{i}", f"unknown question {i}", "fallback", 0.1)
    assert len(log.unknown_messages(limit=2)) == 2
    assert len(log.unknown_messages(limit=100)) == 5
