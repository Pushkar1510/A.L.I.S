# ALIS: Adaptive Learning and Intelligence System

ALIS is a local AI office assistant. It runs a FastAPI backend with a local model through Ollama
(`qwen3.5:4b`) and stores tasks, reminders and conversations in SQLite. The model classifies
requests and words replies. Python decides everything else: dates, validation, which database
operation runs, and whether it runs at all.

## Quick start

```bash
# Requirements: Python 3.12+, uv, and Ollama running locally with the model pulled
ollama pull qwen3.5:4b

uv sync                                    # install dependencies
cp .env.example .env                       # optional: adjust settings
uv run uvicorn app.main:app --reload       # migrates the database on startup, serves on :8000
```

```bash
uv run pytest                              # unit + API tests (no model needed)
uv run pytest -m integration               # live tests against Ollama (slow)
```

Interactive API documentation is at http://localhost:8000/docs.

## Architecture

```
POST /api/chat
  -> date/time resolution    app/nlu/dates.py        deterministic, app clock + timezone
  -> intent rules            app/nlu/intents.py      keyword rules win over the model
  -> model extraction        app/nlu/extraction.py   intent, title, target words (JSON schema)
  -> validation / proposal   app/nlu/proposals.py    Python decides what is missing or invalid
  -> clarification           app/nlu/clarification.py
  -> execution               app/services/*          tasks and reminders only, transactional
  -> reply                   app/nlu/replies.py      templates for every action

REST /api/tasks, /api/reminders, ...  ->  the same services
```

- **The model never runs SQL or code.** It returns an intent and some words. Every operation
  goes through a Pydantic schema (`app/services/schemas.py`) and a service method that
  parameterises every query.
- **Local data changes happen straight away and can be undone.** A complete, valid request to
  create, update, complete or cancel a task, or to create or change a reminder, is executed
  immediately and written to the history. **Deleting a task always asks for a "yes" first.**
  Email and calendar requests remain proposals only.
- **ALIS never guesses which task you mean.** It acts on its own only when exactly one record
  contains every word you used. Several matches, or a partial match, produce a numbered list
  to choose from.
- **Reminders are stored, not delivered.** There is no notification system yet. A reminder's
  status stays `pending`, and ALIS never says a reminder was shown or triggered.
- **Untrusted text can't change data.** Summarising an email never runs operations. Any message
  longer than `ALIS_MAX_DIRECT_ACTION_CHARS` needs an explicit "yes" before it can change data.

## Database

SQLite through SQLAlchemy 2.x, with schema migrations managed by Alembic (`alembic/`). The
connection uses WAL mode, foreign keys enabled and a 15-second busy timeout.

| Table | Purpose | Key columns |
|---|---|---|
| `conversations` | one row per chat | `id` (client or UUID), `owner_id`, `title`, `status` (active/archived), timestamps |
| `messages` | chat history | `conversation_id` → conversations (cascade), `role` (user/assistant), `content`, `intent`, `metadata` JSON, `request_id` (unique per conversation) |
| `tasks` | to-dos | `title`, `description`, `status` (pending/in_progress/completed/cancelled), `priority` (low/normal/high/urgent), `due_date` + `due_time` (local) + `timezone`, `due_at` (UTC), `completed_at`, `request_id` |
| `reminders` | scheduled reminders | `task_id` → tasks (SET NULL on delete), `title`, `scheduled_at` (UTC) + `timezone`, `status` (pending/triggered/dismissed/cancelled) |
| `pending_proposals` | clarifications awaiting an answer | `conversation_id` → conversations, `intent`, `payload` (validated JSON), `missing_fields`, `status` (pending/consumed/expired/cancelled), `created_at`, `expires_at` |
| `operations` | audit log and undo | `entity_type`, `entity_id`, `action` (create/update/complete/cancel/delete), `before`/`after` JSON snapshots, `undone_at` |

Allowed values are enforced with CHECK constraints. The tables are indexed on owner + status,
owner + due date, reminder owner + status + scheduled time, and conversation + time.

**Time handling.** Every timestamp is stored in UTC, and naive datetimes are rejected. Due dates
are kept as the user's local calendar date and time plus an IANA timezone, because "due Friday"
is a local-calendar idea. Reminders store the UTC instant plus the timezone they were set in.
A local time that doesn't exist because of a daylight-saving change is rejected.

**Ownership.** Every top-level row has an `owner_id`, which is `"local"` today, and every query
filters on it. Another owner's records behave as if they don't exist (404). Adding
authentication later means building owner-scoped services in `app/api/routes/deps.py`, with no
schema change.

**Undo.** A change and its history row are written in the same transaction. Undo works only if
the change hasn't already been undone, it's the latest change to that record, and the record
hasn't been modified since. Otherwise it returns 409 and changes nothing.

**Waiting proposals.** These are persisted, so they survive a restart. They expire after
`ALIS_PENDING_TTL_MINUTES` (15) and are good for the next message only. An expired one is never
reused.

### Configuration

| Variable | Default |
|---|---|
| `ALIS_DATABASE_URL` | `sqlite:///<project>/data/alis.db` |
| `ALIS_DATABASE_ECHO` | `false` (log SQL) |
| `ALIS_TIMEZONE` | `Asia/Kolkata` |
| `ALIS_PENDING_TTL_MINUTES` | `15` |
| `ALIS_CHAT_HISTORY_MESSAGES` | `10` |
| `ALIS_MAX_DIRECT_ACTION_CHARS` | `400` |
| `ALIS_OLLAMA_HOST` / `ALIS_OLLAMA_MODEL` | `http://localhost:11434` / `qwen3.5:4b` |

The database file, its WAL and SHM files, and `data/` are git-ignored.

### Migrations

The app runs `alembic upgrade head` on startup. To manage migrations by hand:

```bash
uv run alembic upgrade head                                   # apply migrations
uv run alembic current                                        # show current revision
uv run alembic check                                          # models vs schema drift
uv run alembic revision --autogenerate -m "describe change"   # after changing app/db/models.py
uv run alembic downgrade -1                                   # roll back one revision
```

Alembic uses `ALIS_DATABASE_URL`, so prefix a command to point it at another database,
for example: `ALIS_DATABASE_URL=sqlite:////tmp/x.db uv run alembic upgrade head`.

## API

Errors always have the shape `{"status": "error", "detail": ...}`. The status codes are:
- 404: not found, or owned by someone else
- 409: invalid in the record's current state, such as completing a completed task or a refused undo
- 422: validation error, including past or nonexistent reminder times
- 503: the database or the model is unavailable

### Chat

```bash
curl -s localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"message": "Add a task to finish the project report by Friday.", "conversation_id": "work", "request_id": "msg-001"}'
```

The response contains `reply`, `model`, `status`, `conversation_id`, `intent`, `proposal`,
`data` (the records the reply describes), `operation_id` (set when something changed) and
`duplicate`. If you resend the same `request_id`, you get the first reply back and nothing is
executed again.

Examples:
- "Show my pending tasks."
- "Mark the report task as completed." (lists the options if several tasks match)
- "Change the report deadline to Monday."
- "Make the deployment task urgent."
- "What do I need to finish this week?"
- "Remind me tomorrow at 9 AM to call Rahul."
- "Remind me one day before my project deadline." (uses the stored due date, then asks for a time)
- "Show my upcoming reminders."
- "Cancel my Rahul reminder."
- "undo"

### Tasks

```bash
curl -s -X POST localhost:8000/api/tasks -H 'content-type: application/json' \
  -d '{"title": "Deploy v2", "priority": "high", "due_date": "2027-01-04", "due_time": "17:00", "request_id": "t-1"}'
curl -s 'localhost:8000/api/tasks?status=pending&priority=urgent&due_to=2027-01-03'
curl -s localhost:8000/api/tasks/1
curl -s -X PATCH localhost:8000/api/tasks/1 -H 'content-type: application/json' -d '{"due_date": "2027-01-05"}'
curl -s -X PUT localhost:8000/api/tasks/1/priority -H 'content-type: application/json' -d '{"priority": "urgent"}'
curl -s -X POST localhost:8000/api/tasks/1/complete
curl -s -X POST localhost:8000/api/tasks/1/cancel
curl -s -X DELETE localhost:8000/api/tasks/1
```

### Reminders

A naive `scheduled_at` is the local wall-clock time in `timezone` (default `ALIS_TIMEZONE`).
An offset-aware value is used as given.

```bash
curl -s -X POST localhost:8000/api/reminders -H 'content-type: application/json' \
  -d '{"title": "Call Rahul", "scheduled_at": "2026-12-30T09:00:00", "task_id": 1}'
curl -s localhost:8000/api/reminders                      # upcoming (pending, in the future)
curl -s 'localhost:8000/api/reminders?upcoming=false'     # everything
curl -s -X PATCH localhost:8000/api/reminders/1 -H 'content-type: application/json' -d '{"scheduled_at": "2026-12-30T10:00:00"}'
curl -s -X POST localhost:8000/api/reminders/1/cancel
curl -s -X DELETE localhost:8000/api/reminders/1
```

### History, upcoming and undo

```bash
curl -s localhost:8000/api/conversations
curl -s localhost:8000/api/conversations/work/messages
curl -s 'localhost:8000/api/upcoming?days=7'              # open tasks due (overdue included) + reminders
curl -s localhost:8000/api/operations                     # change history
curl -s -X POST localhost:8000/api/operations/12/undo     # undo one change (409 if not safely reversible)
curl -s -X POST localhost:8000/api/undo                   # undo the most recent change
```

## Model benchmark

See [benchmarks/REPORT.md](benchmarks/REPORT.md). `qwen3.5:4b` was selected for reliability,
structured-output accuracy and memory use on a 15 GB, CPU-only laptop.

## Current limitations

- **Reminders aren't delivered.** There are no notifications, scheduler, voice or desktop UI yet.
- **Single process, single user.** Per-conversation ordering uses an in-process lock, so running
  several uvicorn workers could interleave messages within one conversation. There's no
  authentication: anyone who can reach the server can use it, so keep it on localhost.
  Conversation IDs supplied by the client are accepted as they are.
- **Matching tasks by name is word-based**, with basic plural and "-ing" handling. Synonyms
  such as "deck" for "presentation" aren't understood, so ALIS asks instead.
- **Recurring tasks and reminders aren't supported.** "Snooze" isn't supported either.
- **Undo covers one change at a time** and only while it's still safely reversible. There's no
  redo.
- **History context for ordinary chat** is the last 10 messages, with no summarisation.
- **Email and calendar** aren't connected. Those requests return proposals or drafts only.
