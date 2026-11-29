"""Conversation log, admin stats and the unknown-message review list.

Every chat turn is recorded so the bot can be improved from real use:
which intents people ask about, how often the bot falls back, and which
messages it could not answer (the review list for new training patterns).

Privacy: nothing personal is kept. Phone numbers, emails and student names
are replaced with placeholders before a turn is stored — from the entities
the bot already found, plus a regex sweep as a backstop. Slot values that
identify a person (student_name, phone, email) are stored as "[redacted]",
and the session id is stored as a short hash, not the id itself. The log
lives in memory and, when a path is given, as one JSON line per turn in a
file under logs/ (gitignored, never committed).
"""

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from chatbot.nlp.preprocess import normalize_text

# Slot values that identify a person — never stored as-is.
PERSONAL_SLOTS = {"student_name", "phone", "email"}

# Entity types that identify a person — their spans are scrubbed.
PERSONAL_ENTITY_TYPES = {"student_name", "phone", "email"}

REDACTED = "[redacted]"

PHONE_RE = re.compile(r"\+?\d[\d\s\-()]{6,}\d")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# "my name is Ahmed Khan" / "mera naam Ahmed" — the name itself is
# capitalised in practice; lowercase words after "I am" are not names
# ("I am in 9th class"), so only capitalised words are scrubbed here.
NAME_CUE_RE = re.compile(
    r"\b([Mm]y name is|[Mm]era naam(?: hai)?|[Ii] am|[Ii]'m)"
    r"\s+([A-Z][a-z]+(?: [A-Z][a-z]+)?)"
)


def _hash_session(session_id):
    return hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()[:12]


def _group_key(message):
    """Group key for the same question asked different ways."""
    clean = re.sub(r"[^a-z0-9 ]+", "", normalize_text(message or ""))
    return re.sub(r"\s+", " ", clean).strip()


def redact_message(message, entities=None):
    """Replace personal details in a message with placeholders."""
    text = message or ""
    spans = []
    for entity in entities or []:
        if entity.get("type") not in PERSONAL_ENTITY_TYPES:
            continue
        try:
            start, end = int(entity["start"]), int(entity["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= start < end <= len(text):
            spans.append((start, end, REDACTED))
    # Replace right to left so earlier spans keep their offsets.
    for start, end, replacement in sorted(spans, reverse=True):
        text = text[:start] + replacement + text[end:]
    text = PHONE_RE.sub(REDACTED, text)
    text = EMAIL_RE.sub(REDACTED, text)
    text = NAME_CUE_RE.sub(r"\1 " + REDACTED, text)
    return text


def redact_slots(slots):
    """Keep useful slot values, scrub the ones that identify a person."""
    return {key: (REDACTED if key in PERSONAL_SLOTS else value)
            for key, value in (slots or {}).items()}


class ConversationLog:
    """In-memory log of chat turns, optionally mirrored to a JSONL file."""

    def __init__(self, path=None, clock=None):
        self.path = Path(path) if path else None
        self.turns = []
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def record(self, session_id, message, intent, confidence,
               slots=None, entities=None, handoff=False):
        """Store one turn, scrubbed. Logging never breaks a chat reply."""
        turn = {
            "at": self._clock().isoformat(),
            "session": _hash_session(session_id),
            "message": redact_message(message, entities),
            "intent": intent or "fallback",
            "confidence": (round(float(confidence), 3)
                           if confidence is not None else None),
            "slots": redact_slots(slots),
            "handoff": bool(handoff),
        }
        self.turns.append(turn)
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(turn, ensure_ascii=False) + "\n")
            except OSError:
                pass  # a failed write must not fail the chat reply
        return turn

    def stats(self):
        """Intent mix, fallback rate and handoffs across all turns."""
        total = len(self.turns)
        intents = Counter(turn["intent"] for turn in self.turns)
        fallback = intents.get("fallback", 0)
        confidences = [turn["confidence"] for turn in self.turns
                       if turn["confidence"] is not None]
        return {
            "total_turns": total,
            "sessions": len({turn["session"] for turn in self.turns}),
            "intents": dict(intents.most_common()),
            "fallback_turns": fallback,
            "fallback_rate": round(fallback / total, 3) if total else 0.0,
            "handoff_requests": sum(1 for turn in self.turns
                                    if turn["handoff"]),
            "avg_confidence": (round(sum(confidences) / len(confidences), 3)
                               if confidences else None),
            "top_unknown": self.unknown_messages(limit=5),
        }

    def unknown_messages(self, limit=20):
        """Messages the bot could not answer, grouped and most common first.

        Each entry is the redacted example text, how many times it was
        asked, and when it was last seen — the review list for new
        training patterns.
        """
        grouped = {}
        for turn in self.turns:
            if turn["intent"] != "fallback":
                continue
            key = _group_key(turn["message"]) or turn["message"]
            entry = grouped.get(key)
            if entry is None:
                entry = {"message": turn["message"], "count": 0,
                         "last_seen": turn["at"]}
                grouped[key] = entry
            entry["count"] += 1
            if turn["at"] > entry["last_seen"]:
                entry["last_seen"] = turn["at"]
        return sorted(grouped.values(),
                      key=lambda e: (e["count"], e["last_seen"]),
                      reverse=True)[:max(1, limit)]
