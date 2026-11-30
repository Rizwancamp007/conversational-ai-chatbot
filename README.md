# Conversational AI Chatbot

An NLP chatbot for an academy helpdesk. It understands what a student or parent is asking (admissions, courses, fees, timetable, tests, results, online classes, contact), pulls out details like the course or class, keeps track of the conversation across turns, and asks a follow-up when something is missing.

Built with Python, NLTK, TensorFlow (Keras) and Flask. The training data is a plain JSON file, so the same bot can be retrained for another domain (a clinic, a shop) by swapping one file.

## Status

Finished. What it does:

- Project layout, Flask app with `/health`
- Academy helpdesk dataset in `data/intents.json` (18 intents, 348 patterns, English + common Roman Urdu spellings)
- Dataset checker and dataset lint (duplicate/conflicting patterns, patterns that teach the model nothing)
- Text preprocessing with NLTK (tokenise, lowercase, lemmatise, keep question words, fix common misspellings and Roman Urdu words)
- Intent classifier (Keras text model, trained on the dataset, with a confidence threshold and a fallback intent for anything outside the domain)
- Entity extraction (course/subject, class level, day/date/time, phone, email, student name, amount — gazetteers + regex + NLTK name chunking, with normalisation like "kal" → a date and "10 baje" → "10:00")
- Multi-turn dialogue: per-session state, slot filling with follow-up questions, context carry-over ("and for ICS?"), topic switching mid-conversation, cancel/reset, session expiry after 30 minutes, small talk that doesn't lose the current question, and human handoff
- Chat API and web chat UI: `POST /api/chat` (reply, intent, confidence, entities, quick-reply chips), `POST /api/session/reset`, input validation and length limits, per-client rate limiting, CORS limited to `CLIENT_URL`, and a mobile-friendly chat page with bubbles, a typing indicator, quick-reply chips and a New chat button
- Training data tools: `python scripts/lint_dataset.py` flags duplicate/conflicting patterns and patterns that teach the model nothing; `python scripts/retrain.py` checks the data, then retrains and re-evaluates in one step (stops before training when the data has errors)
- Admin stats: `GET /api/admin/stats` (intent mix, fallback rate, handoffs) and `GET /api/admin/unknown` (messages the bot could not answer, most common first), guarded by `ADMIN_TOKEN`; every chat turn is logged with phone numbers, emails and names scrubbed out
- Docker: `Dockerfile` trains the model at build time and serves with gunicorn (`gunicorn.conf.py`, one worker so in-memory sessions stay whole)

## Project layout

```
app/                 Flask app (chat API, chat UI, admin endpoints)
chatbot/analytics.py conversation log, admin stats, unknown-message list
chatbot/dataset.py   loading and checking the dataset
chatbot/lint.py      dataset lint (duplicates, conflicts, empty patterns)
chatbot/nlp/         preprocessing (and the intent model / entity extraction)
chatbot/dialogue/    conversation state and flow
data/intents.json    training data
scripts/             setup, dataset check, lint, training, retraining
tests/               pytest
Dockerfile           image (trains the model at build time)
gunicorn.conf.py     production server config
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python scripts/setup_nltk.py
cp .env.example .env            # fill in your own values
```

## Run

```bash
python scripts/validate_dataset.py
python scripts/train.py          # trains the intent model, saves it under models/
python scripts/evaluate.py      # accuracy and per-intent scores on held-out data
python wsgi.py                  # http://127.0.0.1:5000/ (chat UI) and /health
pytest
```

## Chat API

`POST /api/chat` takes a JSON body and returns the bot's reply plus what it
understood:

```bash
curl -X POST http://127.0.0.1:5000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id": "demo-1", "message": "I want admission in FSc"}'
```

```json
{
  "session_id": "demo-1",
  "reply": "Which class or level is the student in?",
  "intent": "admissions",
  "confidence": 1.0,
  "entities": [{"type": "course", "value": "fsc", "text": "FSc", "start": 20, "end": 23, "confidence": 0.9}],
  "slots": {"course": "fsc"},
  "pending_slot": "class_level",
  "handoff_requested": false,
  "quick_replies": ["9th", "10th", "1st year", "2nd year"]
}
```

`session_id` is optional — one is generated when it is missing. Keep sending
the same id to continue a conversation. `POST /api/session/reset` with
`{"session_id": "..."}` forgets a conversation (the New chat button in the
UI). Messages are limited to 500 characters, each client is limited to 30
chat requests a minute (`RATE_LIMIT_PER_MINUTE`), and the API only answers
cross-origin requests from `CLIENT_URL`. Bad input gets a JSON
`{"error": "..."}` with a 400 status.

The web chat UI at `/` is a plain page (bubbles, typing indicator,
quick-reply chips, New chat button, mobile layout) that talks to the same
API. No account or login is needed to use it.

## Train the model

`python scripts/train.py` trains the intent classifier on `data/intents.json`
(80/20 stratified split, fixed seed so runs repeat) and saves the model,
label list and metrics under `models/` — that folder is gitignored, so the
trained files are never committed. `python scripts/evaluate.py` re-scores the
saved model on the same held-out split and prints accuracy, per-intent
precision/recall/F1 and the confusion matrix. Anything the model is unsure
about (confidence below `CONFIDENCE_THRESHOLD`, default 0.6) falls back to
the `fallback` intent.

## Evaluation

`python scripts/evaluate.py` scores the saved model on a held-out split
(20% of the patterns, stratified, fixed seed). Latest run:

- Held-out accuracy: **0.851** (57 of 67)
- Strongest intents: greeting, online classes, results, teacher info, thanks, timetable and tests — all 1.00 precision and recall on the held-out set
- Admissions: precision 1.00, recall 0.86
- Weakest: contact (precision 0.50, recall 0.33 — only 3 held-out samples, and two short phrasings read as small talk) and fee discount (recall 0.60 — discount questions still land on plain fees sometimes)

The dataset is small (348 patterns), so these numbers move a few points when the split changes — treat them as a guide, not a guarantee. The honest limit stays: strong inside its domain, falls back outside it. It is a trained classifier on a custom dataset, not a general chatbot.

## Retrain for a new domain

The bot is not tied to academies. To teach it another domain (a clinic, a shop):

1. Copy `data/intents.json` and replace the intents with the new domain's — same shape: `tag`, `patterns` (at least 15 per intent, in the words people actually use), `responses`, `required_slots` and `slot_prompts`.
2. Check the new file: `python scripts/validate_dataset.py` and `python scripts/lint_dataset.py`.
3. Retrain: `python scripts/retrain.py` — it checks, trains and re-evaluates in one step.
4. Check the held-out numbers in the output. If an intent scores low, add more varied patterns for it — that is what fixed admissions here, where short wordings like "want join academy" kept landing on other intents until the dataset had more of them.
5. Update the response templates in the new dataset and, if the domain needs new details (a doctor's name, a product), add the extraction in `chatbot/nlp/entities.py`.

The model file is rebuilt from the dataset each time, so nothing from the old domain carries over.

## Training data tools

After editing `data/intents.json`, check it before training:

```bash
python scripts/validate_dataset.py   # shape: tags, slots, prompts
python scripts/lint_dataset.py       # what the model sees: duplicates,
                                      # conflicts, empty patterns
```

The lint flags patterns that collapse to the same thing after normalising
("salam" and "aoa" are the same to the model), the same pattern under two
intents, patterns with no words left after preprocessing, and a pattern
sitting whole inside another intent's pattern — the last two are the ones
that confuse the model. Warnings are listed but do not fail the run; errors do.
The current dataset lints clean: 0 errors, 17 warnings, all spelling variants
or harmless substring notes.

`python scripts/retrain.py` does the whole loop in one command: check +
lint, then train, then re-evaluate. It stops before training when the data
has errors, so a bad edit can never silently ship a worse model.
`--lint-only` checks the data without training, and `--epochs`,
`--test-size` and `--seed` work the same as in `train.py`.

## Admin stats

Every chat turn is logged (in memory, plus one JSON line per turn in
`logs/conversations.jsonl` — gitignored) with personal details scrubbed:
phone numbers, emails and student names are replaced with `[redacted]`,
personal slot values are stored the same way, and the session id is stored
as a short hash. Nothing in the log can be traced back to a person.

With `ADMIN_TOKEN` set in the environment, two endpoints read that log
(send `Authorization: Bearer <token>`):

```bash
curl http://127.0.0.1:5000/api/admin/stats \
  -H 'Authorization: Bearer <token>'
# {"total_turns": 42, "sessions": 9, "intents": {"fees": 12, ...},
#  "fallback_turns": 3, "fallback_rate": 0.071, "handoff_requests": 1,
#  "avg_confidence": 0.93, "top_unknown": [...]}

curl 'http://127.0.0.1:5000/api/admin/unknown?limit=10' \
  -H 'Authorization: Bearer <token>'
# {"unknown_messages": [{"message": "...", "count": 4,
#   "last_seen": "2026-11-29T..."}, ...]}
```

`unknown` is the review list for new training patterns: the messages the
bot could not answer, most common first. Without a token the endpoints
answer 503 (off); with a wrong token, 401.

## Docker

```bash
docker build -t chatbot .
docker run -p 8000:8000 \
  -e FLASK_SECRET_KEY=<your key> \
  -e CLIENT_URL=https://your-site.example \
  -e ADMIN_TOKEN=<your token> \
  chatbot
```

The build installs the dependencies, downloads the NLTK data and trains
the model, so the container boots ready to chat. Gunicorn serves it
(`gunicorn.conf.py`): one worker on purpose, because sessions live in
memory and a single worker keeps a whole conversation on one process.
The log file lives at `logs/conversations.jsonl` inside the container
(`CONVERSATION_LOG_PATH` moves it, e.g. to a mounted volume).

## Entity extraction

`chatbot/nlp/entities.py` pulls the details out of a message:

```python
from chatbot.nlp.entities import extract_entities, extract_slots

extract_entities("FSc physics ki fee kal kitni hai, Rs 5000?")
# subject: physics, course: fsc, date: <tomorrow's ISO date>, amount: 5000
extract_slots("my name is Ahmed, 9th class, call 03001234567")
# {"student_name": "Ahmed", "class_level": "9th", "phone": "+923001234567"}
```

Each entity carries its span in the original message and a confidence
score. Values are normalised: "kal"/"tomorrow" become an ISO date (counted
from today, or from the `reference_date` you pass in), "10 baje" becomes
"10:00", phone numbers become "+92..." form, "Rs 5,000" becomes `5000`.
Names come from "my name is ..." / "mera naam ..." cues first, with NLTK
named-entity chunking as a fallback. The slot names match the dataset's
`required_slots`, so the dialogue manager can fill them straight from
these results.

## Multi-turn dialogue

`chatbot/dialogue/manager.py` runs one conversation per session id:

```python
from chatbot.dialogue.manager import DialogueManager

bot = DialogueManager()
bot.handle("session-1", "I want admission")
# "Which course or program are you interested in?"
bot.handle("session-1", "FSc")
# "Which class or level is the student in?"
bot.handle("session-1", "9th class")
# "Admissions are open for fsc (9th). You can register at the front desk..."
bot.handle("session-1", "and for ICS?")
# "Admissions are open for ics (9th). ..."
```

It asks a follow-up question for each missing slot (the questions come from
`slot_prompts` in the dataset), keeps the topic when the user just adds a
detail, switches topic when the user clearly asks something else, and
answers small talk ("thanks", "hello") without losing the question it was
waiting on. "cancel" / "start over" drops the current topic; "talk to a
human" flags the session for handoff. Sessions live in memory and expire
after 30 minutes of quiet.

A short answer ("FSc") is read as the answer to the question just asked,
even though the intent model on its own would guess a topic for it — the
manager checks the words left over after the slot value is taken out, so a
full question ("what is the timetable for ICS") still switches topic.

## Dataset format

Each intent in `data/intents.json` has:

- `tag` – snake_case name
- `patterns` – example messages (at least 15)
- `responses` – replies; `{slot}` placeholders are filled from the conversation
- `required_slots` – details the bot must have before answering (e.g. `course`)
- `slot_prompts` – the question to ask when a slot is missing

Run `python scripts/validate_dataset.py` after editing it. It catches duplicate tags or patterns, the same pattern under two intents, unknown slots, missing follow-up questions and placeholders that aren't slots.

## Environment variables

See `.env.example`: `FLASK_SECRET_KEY`, `CLIENT_URL`, `ADMIN_TOKEN`, `CONFIDENCE_THRESHOLD`, plus `MAX_MESSAGE_LENGTH` (default 500), `RATE_LIMIT_PER_MINUTE` (default 30, 0 turns the limit off) and `CONVERSATION_LOG_PATH` (default `logs/conversations.jsonl`).
