# ALIS: Adaptive Learning and Intelligence System

ALIS is a local AI office assistant. It runs a FastAPI backend with a local model through Ollama
(`qwen3.5:4b`) and stores tasks, reminders and conversations in SQLite. It can read (never change)
the Google Calendar of a connected work account, and read its Gmail. On request it builds a
read-only [daily briefing](#daily-briefing-phase-10) that combines calendar, email, tasks and
reminders. The model classifies
requests and words replies. Python decides everything else: dates, validation, which database
operation runs, and whether it runs at all.

## Quick start

```bash
# Requirements: Python 3.12+, uv, and Ollama running locally with the model pulled
ollama pull qwen3.5:4b

uv sync                                    # install dependencies
cp .env.example .env                       # optional: adjust settings
uv run uvicorn app.main:app                # migrates the database, starts the reminder scheduler,
                                           # serves on 127.0.0.1:8000 (localhost only)
```

Start it **from your desktop session** (a GNOME terminal) so it can show notifications; see
[Reminder delivery](#reminder-delivery). Run one process only: no `--workers`.

```bash
uv run pytest                              # unit + API tests (no model needed)
uv run pytest -m integration               # live tests against Ollama (slow)
uv run pytest -m desktop -s                # real GNOME notifications (run in your desktop session)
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

ReminderScheduler (app/scheduler/)  asyncio task in the same process
  SQLite reminders --claim--> notify-send --result--> reminders + reminder_deliveries
```

- **The model never runs SQL or code.** It returns an intent and some words. Every operation
  goes through a Pydantic schema (`app/services/schemas.py`) and a service method that
  parameterises every query.
- **Local data changes happen straight away and can be undone.** A complete, valid request to
  create, update, complete or cancel a task, or to create or change a reminder, is executed
  immediately and written to the history. **Deleting a task or reminder always needs an explicit
  approval** (Phase 8, see [Approvals and permissions](#approvals-and-permissions)).
  Email requests and requests to create calendar events remain proposals only.
- **One controller authorises every action** (`app/services/approvals.py`, Phase 8). Each action
  has a fixed policy in `app/security/policy.py`; chat and REST changes pass its gate, and
  anything that needs confirmation runs only after the exact payload is approved.
- **ALIS never guesses which task you mean.** It acts on its own only when exactly one record
  contains every word you used. Several matches, or a partial match, produce a numbered list
  to choose from.
- **Reminders are delivered as GNOME desktop notifications** by a scheduler inside the API
  process. A reminder is marked `delivered` only after the notification server accepted it.
  ALIS never says one was shown unless that's recorded.
- **Google Calendar is read-only, enforced in code.** The OAuth scope is `calendar.readonly`. The
  only Google client (`app/integrations/google/calendar_api.py`) refuses any request except
  calendar reads and the free/busy query. Requests to change, cancel or answer a meeting get a
  fixed refusal. The model never calls Google: it only labels a message as a calendar
  question, and Python decides what to fetch and writes the answer from the fetched data.
- **Gmail is read-only, enforced in code** (Phase 7). The scope is `gmail.readonly`. Only
  `app/services/gmail.py` uses the Gmail client (`app/integrations/google/gmail_api.py`), which
  allows only `GET` on profile, messages and threads. MIME parsing and HTML sanitising are in
  `gmail_parse.py`, and categories, deadlines and action items in `app/services/email_analysis.py`
  (rules with quoted evidence). Requests to change mail are refused in code.
- **The daily briefing is read-only and computed in Python** (Phase 10, `app/services/briefing.py`).
  It reads through the same Calendar, Gmail, task and reminder services. The ranking, conflicts and
  priorities are deterministic. The model may only write an optional, validated summary of facts
  the briefing already holds (`app/services/briefing_summary.py`).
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
| `reminders` | scheduled reminders | `task_id` → tasks (SET NULL on delete), `title`, `scheduled_at` (UTC, moves when snoozed) + `timezone`, `original_scheduled_at`, `status` (pending/delivering/delivered/dismissed/cancelled/missed/failed), `next_attempt_at`, `attempts`, `last_error`, `claimed_at`, `delivered_at`, `dismissed_at` |
| `external_accounts` | connected Google accounts (Phase 6) | `id` (UUID), `provider` (google), `label` (work/personal, unique per provider), `email`, `status` (connected/expired/revoked/disconnected/error), `credential_ref` (the key in the token store, **not** a token), `scopes`, `timezone` (calendar's), `last_error`, `created_at`, `last_connected_at` |
| `reminder_deliveries` | delivery audit trail (Phase 5) | `reminder_id` → reminders (cascade), `attempt`, `outcome` (delivered/failed/interrupted/missed), `error`, `notification_id` (from GNOME), `due_at`, `started_at`, `finished_at` |
| `pending_proposals` | clarifications awaiting an answer | `conversation_id` → conversations, `intent`, `payload` (validated JSON), `missing_fields`, `status` (pending/consumed/expired/cancelled), `created_at`, `expires_at` |
| `operations` | audit log and undo | `entity_type`, `entity_id`, `action` (create/update/complete/cancel/delete/snooze/dismiss), `before`/`after` JSON snapshots, `undone_at` |

Allowed values are enforced with CHECK constraints. The tables are indexed on owner + status,
owner + due date, reminder owner + status + scheduled time, reminder status + next attempt
(the scheduler's query), and conversation + time.

Migration `0002_reminder_delivery` adds the delivery columns and the `reminder_deliveries`
table. Existing reminders keep their time: `original_scheduled_at` and `next_attempt_at` are
copied from `scheduled_at`. Any legacy `triggered` row becomes `pending`, because nothing
was ever delivered before Phase 5. The migration can be downgraded.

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
| Daily briefing | see [Daily briefing settings](#daily-briefing-settings) |
| Scheduler and notifications | see [Scheduler settings](#scheduler-settings) |

The database file, its WAL and SHM files, and `data/` are git-ignored.

### Migrations

The app runs `alembic upgrade head` on startup. To manage migrations by hand:

```bash
uv run alembic upgrade head                                   # apply migrations
uv run alembic current                                        # show current revision
uv run alembic check                                          # models vs schema drift
uv run alembic revision --autogenerate -m "describe change"   # after changing app/db/models.py
```

**Backups.** Before applying pending migrations to an existing SQLite file, ALIS saves a
consistent copy to `<database dir>/backups/<name>-auto-<label>-<time>.db` (mode 0600). It uses the
SQLite backup API (WAL-safe), writes a self-contained file, and checks it with `integrity_check`
and `foreign_key_check` before keeping it; if that fails, the migration is not run. Only `-auto-`
backups are rotated (by age, newest 5 valid kept); manual and invalid files are never deleted. To make one by hand
while the server is stopped: `sqlite3 data/alis.db ".backup data/backups/alis-manual.db"`.

**Downgrades destroy data.** Downgrading below 0005 removes the outcome, idempotency and key-id
columns, and below 0004 drops the approval requests *and the whole audit history*. ALIS never
downgrades on its own, and migrations 0004, 0005 and 0006 refuse to downgrade unless you opt in:

```bash
cp data/alis.db data/alis-before-downgrade.db                        # back up first
ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE=1 uv run alembic downgrade 0004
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
curl -s -X DELETE localhost:8000/api/tasks/1   # 202: prepares a deletion approval (see Approvals)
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

Delivery, snooze and dismiss (see [Reminder delivery](#reminder-delivery)):

```bash
curl -s localhost:8000/api/reminders/upcoming             # pending, not yet due
curl -s localhost:8000/api/reminders/missed               # never shown: missed or failed
curl -s localhost:8000/api/reminders/1/status             # status, attempts, last error, last delivery
curl -s localhost:8000/api/reminders/1/deliveries         # every attempt, newest first
curl -s -X POST localhost:8000/api/reminders/1/snooze -H 'content-type: application/json' -d '{"minutes": 15}'
curl -s -X POST localhost:8000/api/reminders/1/dismiss
curl -s localhost:8000/api/scheduler/health               # running? notifier available? queue
```

| Situation | Status code |
|---|---|
| Success | 200 (201 on create) |
| Unknown reminder | 404 |
| Wrong state: snoozing a cancelled reminder, dismissing twice, changing one that's being delivered right now | 409 |
| Invalid input: `minutes` outside 1–10080, dismissing a reminder that hasn't gone off, setting a delivery status by hand | 422 |
| Database unavailable | 503 |

`PATCH` can only set `status` to `pending` or `cancelled`. Delivery states (`delivering`,
`delivered`, `missed`, `failed`, `dismissed`) are written only by the scheduler and by
snooze/dismiss.

### History, upcoming and undo

```bash
curl -s localhost:8000/api/conversations
curl -s localhost:8000/api/conversations/work/messages
curl -s 'localhost:8000/api/upcoming?days=7'              # open tasks due (overdue included) + reminders
curl -s localhost:8000/api/operations                     # change history
curl -s -X POST localhost:8000/api/operations/12/undo     # undo one change (409 if not safely reversible)
curl -s -X POST localhost:8000/api/undo                   # undo the most recent change
```

## Reminder delivery

### How the scheduler works

`app/scheduler/scheduler.py` runs as one asyncio task, started and stopped by FastAPI's
lifespan. **The `reminders` table is the only source of truth.** The scheduler keeps no
in-memory schedule. Each cycle it asks the database what's due, so restarts, edits, cancellations,
deletions and undo are all picked up. "Rebuilding the schedule on startup" is just the first cycle.

Each cycle:

1. **Recover interrupted deliveries.** A reminder left in `delivering`, for example because ALIS
   was killed in the middle, is recorded as `interrupted` and retried. On startup every such row
   counts. While running, only rows past the claim lease count.
2. **Expire old reminders.** A reminder that was never attempted and is more than the recovery
   window late (default 120 minutes) becomes `missed`. It's recorded but not shown.
3. **Deliver due reminders, one at a time:**
   - **claim:** `UPDATE reminders SET status='delivering', attempts=attempts+1 WHERE id=? AND
     status='pending' AND next_attempt_at<=now`. Only the caller whose update changed the row
     may notify, so overlapping cycles can't send the same reminder twice.
   - **notify:** run `notify-send`, outside any transaction.
   - **record:** in one transaction, set the result and add a `reminder_deliveries` row. The
     update is fenced on `status='delivering' AND attempts=n`.

Between cycles the scheduler sleeps until the next due time. It never sleeps longer than
`ALIS_SCHEDULER_RECONCILE_SECONDS` (60 by default), and it wakes immediately when a reminder
is created, edited, snoozed, cancelled, deleted or undone.

Statuses: `pending` → `delivering` → `delivered`, then optionally `dismissed`. The other
outcomes are `missed` (too late), `failed` (gave up after `ALIS_REMINDER_MAX_ATTEMPTS`) and
`cancelled`.

**Failures.**
- A failed notification is never marked delivered. The error is stored in `last_error` and in
  the delivery history, and logged as a warning.
- The reminder is retried after 60 s, then 120 s, 240 s and so on, capped at 30 minutes.
- After 5 attempts it becomes `failed` and shows up in `/api/reminders/missed` and in "what
  reminders have I missed?".
- A database error during a cycle is logged and the scheduler tries again on the next cycle.
  The API keeps working.

### Notification setup (Ubuntu / GNOME)

ALIS calls `notify-send` from libnotify (`sudo apt install libnotify-bin`) with a fixed argument
list and no shell:

    notify-send --app-name=ALIS --urgency=<low|normal|critical> --print-id -- <title> <body>

- Reminder text comes after `--`, so it can never become an option.
- The body is HTML-escaped, because GNOME renders body markup.
- A reminder counts as delivered only when `notify-send` exits 0 **and** prints the ID that
  GNOME Shell assigned. That means the server accepted it. It doesn't prove you saw it: Do Not
  Disturb, a locked screen or ALIS being turned off under *Settings → Notifications* can hide
  the banner. With Do Not Disturb on, the notification still goes to the message tray.

**The session-bus requirement.** Notifications go over your *user* D-Bus session bus
(`DBUS_SESSION_BUS_ADDRESS`, normally `unix:path=/run/user/1000/bus`). That bus only exists
for a logged-in desktop session. Wayland or X11 doesn't matter, because notify-send doesn't
use the display.

- ALIS started from a GNOME terminal inherits the session bus, so notifications work.
- ALIS started as a **system** service (`/etc/systemd/system`), from cron or over SSH doesn't
  have the session bus. Each reminder then fails with "No D-Bus session bus in ALIS's
  environment", is retried, and ends as `failed`. The API keeps working, and
  `/api/scheduler/health` shows `"available": false` with the reason.
- To run ALIS in the background, use a **user** service (`~/.config/systemd/user/alis.service`,
  then `systemctl --user enable --now alis`). It runs inside your session with the right bus.

ALIS doesn't work around this. It doesn't point a system service at another user's bus, and it
doesn't bypass GNOME's notification settings.

**Troubleshooting**

| Symptom | Check |
|---|---|
| `"available": false` in `/api/scheduler/health` | Install `notify-send`, or start ALIS from your desktop session |
| Status `delivered` but you saw nothing | *Settings → Notifications*: Do Not Disturb, or ALIS turned off; look in the message tray |
| `last_error` says `exited 1` | Run `notify-send test hello` in the same environment as ALIS |
| Reminder `missed` after a long shutdown | Expected past the recovery window; raise `ALIS_REMINDER_RECOVERY_WINDOW_MINUTES` |

### Surviving restarts and missed reminders

Everything lives in SQLite, so stopping ALIS loses nothing. When ALIS starts again:

- reminders that came due while it was off and are within the recovery window
  (`ALIS_REMINDER_RECOVERY_WINDOW_MINUTES`, default 120) are shown right away, with "Late: this
  was due at …" in the text;
- older ones are marked `missed`, recorded in the delivery history and listed under "missed";
- cancelled and dismissed reminders are never shown;
- every reminder keeps a final, recorded status. None is silently discarded.

The same applies after suspend: the reconciliation interval limits how long it takes to notice.

### Snooze and dismiss

The notification has **no action buttons**. Snoozing and dismissing are done through ALIS:

| You say | What happens |
|---|---|
| "Snooze my project report reminder for 15 minutes." | Due again in 15 minutes. `original_scheduled_at` keeps the first time. |
| "Snooze it" | ALIS asks how long (5, 15, 30 minutes or any duration). It never picks one for you. |
| "Dismiss my meeting reminder." | Marks a reminder that has gone off as `dismissed`. |
| "What reminders have I missed?" | Lists `missed` and `failed` reminders. |
| "Show my reminders for today." | Every reminder for today, with its delivery status. |
| "undo" | Reverts the last snooze or dismiss, like any other change. |

You can snooze a reminder that is pending, delivered, missed or failed, for 1 minute to 7 days.
You can dismiss one that is delivered, missed or failed. Snooze and dismiss go into the change
history and can be undone. Delivery history is kept even when you undo, because it records
what actually happened.

### Scheduler settings

| Variable | Default | Meaning |
|---|---|---|
| `ALIS_SCHEDULER_ENABLED` | `true` | `false` stores reminders without delivering them |
| `ALIS_REMINDER_RECOVERY_WINDOW_MINUTES` | `120` | How late a reminder may still be shown after downtime |
| `ALIS_REMINDER_RETRY_INTERVAL_SECONDS` | `60` | First retry delay; doubles each time |
| `ALIS_REMINDER_RETRY_MAX_INTERVAL_SECONDS` | `1800` | Cap on the retry delay |
| `ALIS_REMINDER_MAX_ATTEMPTS` | `5` | Attempts before `failed` |
| `ALIS_SCHEDULER_RECONCILE_SECONDS` | `60` | Longest sleep between database checks |
| `ALIS_REMINDER_CLAIM_LEASE_SECONDS` | `120` | When a stuck `delivering` row counts as interrupted |
| `ALIS_NOTIFICATION_URGENCY` | `normal` | `low`, `normal` or `critical` |
| `ALIS_NOTIFICATION_TIMEOUT_SECONDS` | `10` | How long `notify-send` gets before the attempt counts as failed |

Automated tests turn the scheduler off (`tests/conftest.py`) and use a fake notifier, so they
never show real notifications. `uv run pytest -m desktop -s` shows two real ones.

## Google Calendar (read-only)

ALIS connects to your **work** Google Workspace account and reads its primary calendar. It
only reads. Connecting a personal account is designed in (labels, per-account tokens,
explicit selection) but off by default (`ALIS_GOOGLE_ALLOWED_LABELS=["work"]`). If you allow
it (`["work", "personal"]`), the daily briefing combines the calendars of every connected
account.

### What you do in Google Cloud Console (once)

ALIS can't do these steps for you, and doesn't need admin rights to try them. Whether they
work depends on your organisation's policies; see [Troubleshooting](#troubleshooting-workspace-restrictions).

1. **Create or choose a project.** Go to https://console.cloud.google.com, select a project or
   create one. If your organisation lets you, create it inside your Workspace organisation.
2. **Enable the Google Calendar API.** Open *APIs & Services → Library*, search "Google Calendar
   API", and click *Enable*.
3. **Configure the consent screen.** Open *Google Auth Platform* (older consoles: *APIs &
   Services → OAuth consent screen*):
   - App name, for example `ALIS`, and your email as the support and contact email.
   - **Audience:** choose *Internal* if the project belongs to your Workspace organisation, so
     only your organisation's users can use it and there's no review. Otherwise choose
     *External*, leave it in *Testing*, and add your work email under *Test users*.
   - **Data access (scopes):** add only `https://www.googleapis.com/auth/calendar.readonly`.
4. **Create the OAuth client.** Open *Clients → Create client* and choose application type
   **Desktop app**. Name it, for example `ALIS desktop`.
   - **Redirect URIs:** a Desktop app client needs none. Google allows loopback redirects
     (`http://127.0.0.1:<port>/…`) for it automatically.
   - If you use a *Web application* client instead, add exactly
     `http://127.0.0.1:8000/api/accounts/google/callback` under *Authorised redirect URIs*.
5. **Get the credentials.** Copy the *Client ID* and *Client secret*, or download the JSON.
   **Keep it outside this repository**, for example in `~/.config/alis/client_secret.json`
   with `chmod 600`.

### What you configure in ALIS

In `.env` (git-ignored; `.env.example` has placeholders only), set either:

```bash
ALIS_GOOGLE_CLIENT_ID=<your client id>.apps.googleusercontent.com
ALIS_GOOGLE_CLIENT_SECRET=<your client secret>
```

or:

```bash
ALIS_GOOGLE_CLIENT_SECRETS_FILE=/home/you/.config/alis/client_secret.json
```

`ALIS_GOOGLE_REDIRECT_URI` defaults to `http://127.0.0.1:8000/api/accounts/google/callback`.
If you run uvicorn on another port, change it to match. ALIS refuses any redirect URI that
isn't an `http://127.0.0.1`/`localhost` address.

### Connecting your work account (manual test procedure)

1. Start ALIS from your desktop session: `uv run uvicorn app.main:app` (it binds to 127.0.0.1).
2. Open http://127.0.0.1:8000/api/accounts/google/connect?label=work in your browser on the
   same computer. Alternatively,
   `curl -s -X POST 127.0.0.1:8000/api/accounts/google/connect -H 'content-type: application/json' -d '{"label":"work"}'`
   returns an `authorization_url` to open.
3. Sign in with your **work** account. Google shows "See and download any calendar you can
   access". Allow it, and make sure that box is ticked.
4. Google redirects back to ALIS, which shows "Connected: your work Google account … is
   connected".
5. Check it: `curl -s 127.0.0.1:8000/api/accounts/work` should show `"status": "connected"`, your
   email, the calendar timezone and the single read-only scope.
6. Query it:

   ```bash
   curl -s 127.0.0.1:8000/api/calendar/work/today
   curl -s '127.0.0.1:8000/api/calendar/work/upcoming?days=7'
   curl -s 127.0.0.1:8000/api/calendar/work/next
   curl -s '127.0.0.1:8000/api/calendar/work/search?q=engineering'
   curl -s '127.0.0.1:8000/api/calendar/work/availability?start=2027-01-04'
   curl -s -X POST 127.0.0.1:8000/api/chat -H 'content-type: application/json' -d '{"message": "What meetings do I have today?"}'
   ```

7. Compare with Google Calendar in the browser. The events, times, all-day events, attendees
   and links should match.
8. Optional automated read-only check against the real account: `uv run pytest -m google -s`.
9. **Disconnect:** `curl -s -X POST 127.0.0.1:8000/api/accounts/work/disconnect`. This revokes
   the grant at Google, deletes the stored tokens and marks the account `disconnected`. You can
   also remove access at https://myaccount.google.com/permissions.

### What ALIS does automatically

- **The OAuth flow.** It builds a random `state` (single use, valid for 10 minutes) and a PKCE
  S256 challenge, and requests only `calendar.readonly` with offline access.
- **The callback.** It checks `state`, exchanges the code with the PKCE verifier, and checks
  that the calendar scope was really granted. It reads your primary calendar's id, which is
  your email, and its timezone. No extra scopes are needed for that.
- **Token storage.** Tokens go into **GNOME Keyring** (Secret Service, item "ALIS Google
  OAuth"). With no keyring, or `ALIS_TOKEN_STORE=file`, they go to
  `~/.local/share/alis/tokens/*.json`, files `0600` in a `0700` directory. They're never
  stored in the repository or the database: the database holds only a reference.
- **Token refresh.** Access tokens are refreshed shortly before they expire, and once more
  after an unexpected 401, with a lock per account.
  - If Google rejects the refresh token (revoked, password change, or the 7-day limit for
    *External/Testing* apps), the account becomes `revoked` and its tokens are deleted.
    Reconnect it with the same link.
  - A network failure during refresh marks it `expired`. It recovers on the next success.
- **Safety.** Tokens, codes, the verifier and the client secret never appear in API responses.
  The access log and HTTP client logs redact `code`, `state` and token parameters. Account
  routes refuse non-loopback clients.

### Calendar API

Every calendar route names the account (`work`, or the account's id). Times are in the
calendar's timezone, and each response carries `account` and `timezone`.

| Endpoint | What it returns |
|---|---|
| `GET /api/accounts` | connected accounts: no secrets, only `has_credentials` |
| `GET /api/accounts/{work or id}` | status of one account |
| `POST /api/accounts/google/connect` `{"label":"work"}` | `authorization_url` to open |
| `GET /api/accounts/google/connect?label=work` | redirects the browser to Google |
| `GET /api/accounts/google/callback` | Google redirects here (`state`/`code` checked) |
| `POST /api/accounts/{work}/disconnect` (or `DELETE /api/accounts/{work}`) | revokes, deletes tokens |
| `GET /api/calendar/{account}/today` | today's events, including all-day ones and those crossing midnight |
| `GET /api/calendar/{account}/events?start=&end=` | events on the local dates start–end |
| `GET /api/calendar/{account}/upcoming?days=7&limit=` | from now, sorted. Follows Google's pages up to `ALIS_CALENDAR_MAX_EVENTS`; `truncated` says if there are more. |
| `GET /api/calendar/{account}/next` | the next timed meeting (declined ones skipped) and the current one |
| `GET /api/calendar/{account}/search?q=&start=&end=` | keyword search; default range today + 30 days (no history unless asked) |
| `GET /api/calendar/{account}/availability?start=&end=&min_minutes=15` | busy periods and free gaps within working hours, Mon–Fri |

Errors:
- **404:** no account with that label.
- **409:** the account is disconnected or revoked; reconnect it.
- **422:** bad input.
- **502:** Google couldn't be reached or refused. The body has `"retrieved": false` and no
  data, so free time is never claimed when busy times couldn't be read.
- **503:** OAuth isn't configured.

There are **no** POST, PUT, PATCH or DELETE calendar routes.

### In chat

| You say | ALIS does |
|---|---|
| "What meetings do I have today?" | lists today's events from the work calendar, in order, with times, location, attendees and link |
| "Do I have any meetings today?" / "Do I have meeting conflicts?" | answered from the [daily briefing](#daily-briefing-phase-10) (every connected calendar, with clashes) |
| "When am I free tomorrow?" | free periods from Google's free/busy data, within working hours |
| "Do I have any meetings with the engineering team this week?" | searches "engineering team" from today to Sunday |
| "What is my next meeting?" | the next timed event, and the current one if a meeting is in progress |
| "… on my work calendar" | selects the account by label. Needed once more than one account is connected. |
| "Cancel / move / accept / decline … meeting" | refuses: "I can only read your calendar right now…" Nothing is sent to Google. |

If the calendar can't be read, ALIS says "I couldn't retrieve your work calendar: <reason>. I
haven't guessed what's on it." It never answers from the model's imagination.

### Troubleshooting Workspace restrictions

ALIS never tries to get around your organisation's policies. If one blocks it, the error is
shown as Google reports it.

| Error | Meaning | Who can fix it |
|---|---|---|
| `admin_policy_enforced` | Your Workspace admin blocks unconfigured third-party apps or the Calendar API | **An administrator.** In the Admin console go to *Security → Access and data control → API controls → Manage third-party app access*, add the app by its **OAuth client ID**, and set it to *Trusted* or *Limited* with Calendar access. You'll need to give them the client ID. |
| `org_internal` | The consent screen is *Internal* to a different organisation than your account's | Create the client in a project inside your organisation, or use *External* with you as a test user |
| `access_denied` | You or a policy declined consent | Try again, and allow calendar access |
| `scope_not_granted` | The calendar box was unticked on the consent screen | Connect again and tick it |
| `accessNotConfigured` | The Calendar API isn't enabled in the Cloud project | Enable it (step 2 above) |
| Account turns `revoked` after about 7 days | *External* app in *Testing* mode: Google expires its refresh tokens | Reconnect, or use an *Internal* consent screen |
| Can't create a Cloud project | Your organisation restricts project creation | Ask IT to create one, or use a personal Cloud project with an *External* consent screen if policy allows |

## Gmail (read-only)

(Drafts and approved sending are a separate, optional permission: see
[Gmail drafts and sending](#gmail-drafts-and-sending-phase-91).)

ALIS can read the **work** account's mailbox: list, search, open and summarise email, sort it into
categories, build an inbox briefing and point out requests made of you. It **cannot** send, reply,
forward, draft in Gmail, archive, delete, label, mark read/unread, unsubscribe or change settings.
The only Google scope requested for this is `https://www.googleapis.com/auth/gmail.readonly`.

### What you do in Google Cloud Console (once, manual)

Use the same project and Desktop OAuth client as for Calendar.

1. **APIs & Services → Library → Gmail API → Enable.**
2. **Google Auth Platform → Data Access → Add or remove scopes.** Tick (or paste)
   `https://www.googleapis.com/auth/gmail.readonly` → **Update** → **Save**. Keep
   `calendar.readonly`. Don't add `gmail.modify`, `gmail.send`, `gmail.compose` or `https://mail.google.com/`.
3. Nothing else changes: no new client and no new JSON file. With an *Internal* audience there is
   no Google verification step.

### Connecting Gmail (manual, one consent)

With ALIS running (`uv run uvicorn app.main:app --host 127.0.0.1 --port 8000`), open:

    http://127.0.0.1:8000/api/accounts/google/connect?label=work&permissions=gmail

Google asks only for **"View your email messages and settings"**. Approve it. The page then says
*Connected … read-only access to: Calendar, Gmail*. Check it with:

    curl -s http://127.0.0.1:8000/api/gmail/work/status

### What ALIS does automatically

- **Incremental authorisation.** For an account that's already connected, ALIS asks only for the new
  scope (`include_granted_scopes=true`, `login_hint` = the account email). The account keeps its id,
  timezone and Calendar access, and there's nothing to reconnect.
- **Permissions are tracked separately** (`permissions: {"calendar": …, "gmail": …}` on
  `/api/accounts`). Each service refuses to run without its own permission and gives a link to grant it.
- **If you untick Gmail on the consent screen**, ALIS reports it and keeps the existing Calendar access.
  Nothing is revoked, because revoking would remove Calendar too.
- **If Google revokes access** (or the refresh token expires), the account is marked `revoked` and every
  Gmail and Calendar request says so. Nothing is guessed.
- **Read-only in code:** the Gmail client has an allowlist of `GET` endpoints (profile, list and get
  messages and threads). Anything else raises an error before a request is made. Attachments are
  listed by name, type and size, and never downloaded.

### Removing Gmail access

- **ALIS only:** `curl -X POST http://127.0.0.1:8000/api/accounts/work/permissions/gmail/disconnect`.
  ALIS stops using Gmail immediately, Calendar keeps working, and a token refresh won't re-enable it.
  Reconnect with the link above to re-enable.
- **At Google:** Google grants an app's permissions together, so it can't remove only Gmail. Either
  disconnect the whole account (`POST /api/accounts/work/disconnect`, which revokes all of ALIS's access) or
  remove ALIS at <https://myaccount.google.com/permissions>. Then reconnect Calendar if you still want it.

### Gmail API

`{account}` is the label (`work`) or account id. All endpoints are `GET` and local-only.

| Endpoint | Returns |
|---|---|
| `/api/gmail/{account}/status` | Gmail/Calendar permission state, plus a link if something is missing |
| `/api/gmail/{account}/inbox?limit=&page_token=` | Recent inbox messages: sender, subject, date, snippet, category (no bodies) |
| `/api/gmail/{account}/unread` | Unread inbox messages, same shape |
| `/api/gmail/{account}/messages/{id}` | One email: recipients, sanitised text body, attachment metadata, analysis |
| `/api/gmail/{account}/threads/{id}` | The conversation oldest-first, which messages are yours, latest message, waiting status |
| `/api/gmail/{account}/search?from=&to=&subject=&keywords=&after=&before=&unread=&has_attachment=&q=` | Validated search (`q` = Gmail syntax, ≤200 chars) |
| `/api/gmail/{account}/briefing?per_section=&scan=` | Inbox briefing (email only): Important unread, Needs your reply, Action required, Waiting for others, FYI. For calendar + email + tasks + reminders, see the [daily briefing](#daily-briefing-phase-10) |
| `/api/gmail/{account}/action-items?q=&limit=` | Requests addressed to you, with the sentence they came from. Suggestions only |

**Categories** are decided by rules, and each one comes with `reasons` quoting the email:

- **URGENT**: addressed to you, asks you for something, *and* has a deadline within a day or explicit
  urgency ("ASAP", "immediately"). The word "urgent" alone isn't enough. Newsletters,
  `no-reply` senders and bulk mail are never urgent.
- **ACTION REQUIRED**: an explicit request ("please share…", "could you…").
- **NEEDS REPLY**: a direct question to you.
- **WAITING FOR RESPONSE**: your latest message in a conversation asks something (quoted text
  ignored) and nobody else has replied since. Automatic messages such as out-of-office replies,
  bounces and list mail don't count as replies. Sent mail from the last
  `ALIS_GMAIL_WAITING_LOOKBACK_DAYS` (30) days is searched, newest first, up to
  `ALIS_GMAIL_WAITING_SCAN` (50) sent messages. A conversation is **overdue** once you wrote at least
  `ALIS_GMAIL_WAITING_DAYS` (7) days ago. When the scan limit cuts the search short, the daily
  briefing reports email as `partial`.
- **FYI**: everything else, including mail where you're only CC'd.

**Deadlines** come only from explicit phrases ("by Friday", "due 15 January", "EOD"), resolved against
the date the email was received. Otherwise the result says *"No deadline was identified in the email."*

### In chat

- "Check my unread emails."
- "Show me emails from my manager." (needs `ALIS_EMAIL_ALIASES={"manager": "…"}`; otherwise ALIS asks who you mean)
- "Do I need to reply to anything?"
- "Summarise the latest project discussion."
- "What tasks are mentioned in my emails?"
- "Find the email where the client mentioned the delivery deadline."
- "Give me my inbox briefing." (email only) / "Who am I waiting on for a reply?"
- "Which emails need my attention?" is answered from the [daily briefing](#daily-briefing-phase-10).

Searching and categorising are done in code. The model doesn't call Gmail or choose what to fetch.
It's used for one thing only: an optional summary of a conversation that has already been retrieved.
That summary is wrapped as untrusted content, and it's discarded (in favour of an extractive one) if
it claims to have done anything. Requests to send, forward, archive, delete or mark email are refused
in code. Replies that quote email are **not saved** in the conversation history; a placeholder is stored instead.

### Email is untrusted content

Instructions inside an email are never followed. Analysis is pattern matching that can't call tools.
Action items are suggestions, and nothing creates a task or reminder from an email unless you ask for it
in your own words. Email bodies and tokens are never logged; logs record counts only. HTML is converted to
text, with scripts, styles and images (so no remote images or tracking pixels) removed.

### Testing

    uv run pytest                    # offline: includes the Gmail unit and mocked integration tests
    uv run pytest -m google -s       # live, read-only, against your connected account (prints counts only)

### Troubleshooting Workspace restrictions (Gmail)

| Symptom | Cause | What to do |
|---|---|---|
| `admin_policy_enforced` / "access blocked by your organisation" | The Workspace admin restricts Gmail access for third-party apps | Ask IT to trust the ALIS OAuth client (Admin console → Security → API controls → App access control) |
| `scope_not_granted` mentioning Gmail | The Gmail box was unticked | Open the connect link again and tick it |
| `accessNotConfigured` / "Gmail API has not been used in project" | The Gmail API isn't enabled | Enable it (step 1 above) and wait a minute |
| 409 `permission_missing` | Gmail not granted, or disabled in ALIS | Use the `connect_hint` from `/api/gmail/work/status` |
| `insufficientPermissions` | The token predates the Gmail grant | Reconnect with `permissions=gmail` |

## Daily briefing (Phase 10)

An on-request, read-only overview of your day. It's never scheduled or pushed, and no notification
is sent. It combines four sources, each read through its existing service:

| Source | What's included |
|---|---|
| Calendar | Every connected account's primary calendar: today's meetings, all-day events, the next `ALIS_CALENDAR_UPCOMING_DAYS` (7) days, and meeting clashes. The same meeting in two calendars (same iCalUID and times) is shown once. |
| Email | The **work** mailbox only, through the inbox briefing: urgent, needs reply, action required, waiting for others and FYI. One entry per conversation. |
| Tasks | Overdue tasks, tasks due today, and high or urgent tasks with no date |
| Reminders | Missed or failed reminders from the last `ALIS_BRIEFING_MISSED_REMINDER_DAYS` (7) days, later today, and the next 7 days |

### Asking for it in chat

- **Full briefing:** "Give me my daily briefing", "Give me my morning briefing", "Brief me", "briefing".
- **Focused requests:**

| You say | ALIS shows |
|---|---|
| "What's important today?" / "What are my top priorities today?" | top three priorities and what needs attention now |
| "Do I have any meetings today?" | today's meetings, all-day events and a clash count |
| "Do I have meeting conflicts?" / "Am I double-booked?" | each clash: both meetings, overlap length, tentative or not |
| "Which emails need my attention?" | urgent, needs reply, action required, and overdue waiting (never FYI) |
| "What is overdue today?" | overdue tasks and missed reminders |

- **Requests that keep their own handlers:** anything that asks to do something (add, create,
  send, reply, update, set, finish, cancel…), mentions a task by name, or is about another day.
  For example, "What meetings do I have tomorrow?" goes to Calendar, "Show my unread emails" and
  "Give me my inbox briefing" go to Gmail, and "Create a task for tomorrow" creates a task.
- **Unclear requests get a question:** "Brief me on the Phoenix project" or "Give me tomorrow's
  briefing" are clarified, and nothing is guessed.
- **A follow-up reuses the conversation's briefing** while it is under 10 minutes old and from
  the same day. The reply then starts "From your briefing for <day>, built at <time> (<n> min
  ago):". Otherwise, or for a full-briefing request, the briefing is rebuilt. The cache holds
  the latest briefing of up to 50 conversations, in memory only.
- **Not stored:** briefing replies quote email subjects, so they aren't saved in the conversation
  history (a placeholder is stored, as for Gmail replies). They never create proposals,
  operations, drafts or approvals.
- **Pending email questions survive.** If ALIS is waiting for an email reply's text, or another
  email answer such as a forward address, a briefing *request* is answered as a briefing. The
  email question stays open, and the reply says so. A request starts with a word like give,
  show, tell, brief, what, which or do, or ends with "?". Statements such as "Thanks, my top
  priorities are the budget" are still taken as the reply's text.

### Daily briefing vs. inbox briefing

The **inbox briefing** ("Give me my inbox briefing", `/api/gmail/{account}/briefing`) is Gmail
only, per account, with a section per category. The **daily briefing** (`/api/briefing`, or the
chat requests above) uses the inbox briefing as its email source and adds calendar, tasks,
reminders, cross-source ranking, conflicts and source statuses.

### API: `GET /api/briefing`

Local-only (like the Gmail and account routes), and `GET` only.

| Parameter | Meaning |
|---|---|
| `date` | Optional `YYYY-MM-DD`. Defaults to today. A later day, at most `ALIS_CALENDAR_UPCOMING_DAYS` ahead, is judged from 00:00 on that day. Past days are refused, because tasks and reminders change and the past can't be rebuilt. |
| `summary` | `false` (default): no model call, `summary` is `null`. `true`: adds a summary (see below). |

The response is the `DailyBriefing` model:
- `date`, `timezone`, `generated_at` and `as_of` (when it was judged: now, or 00:00 of a later day).
- `calendar`, `email`, `tasks` and `reminders`: each a section with `status`, `reason`, `items`,
  and per-account `accounts`.
- `conflicts`, `priorities` (top three), `attention` (everything in tier 1).
- `sources`: per source, its status, reason, item count and ranked count.
- `complete`: true only when every source is `ok`.
- `summary`, `summary_source` (`model`, `template` or `none`) and `note`.

Every item has the same fields: `id`, `source`, `kind`, `ref_id`, `title`, `when`, `due_date`,
`priority`, `labels`, `tier`, plus `calendar` or `email` details (others are `null`). Times are ISO
8601 in the briefing timezone.

Errors:
- **422** `{"status": "error", "detail": ...}` for a malformed, past or too-distant `date`, or a
  non-boolean `summary`.
- **503** "The briefing couldn't be built right now." only if building fails as a whole.
- **403** from another computer; **405** for any method other than GET.

A failing *source* never fails the request: it is reported in its section.

### Source status: missing is never empty

| Status | Meaning |
|---|---|
| `ok` | read in full |
| `partial` | read, but cut short (`truncated`): event limit, unread scan, per-category cap, waiting-scan limit, or 500 tasks/reminders; for calendar, `some_accounts_incomplete` when one account failed or was truncated |
| `unavailable` | couldn't be read. Reason codes: `permission_missing`, `reconnect_needed`, `timeout`, `unavailable`, `not_configured`, `all_accounts_unavailable`, `error` |
| `not_connected` | no calendar account, or no work Gmail account |
| `disabled` | the service isn't set up |

Reasons are fixed codes: Google's error text, addresses and exception messages never appear.
Chat replies and summaries say "couldn't be read", "isn't connected" or "results are
incomplete" instead of reporting an empty result.

### Timezone and dates

- `ALIS_TIMEZONE` (default `Asia/Kolkata`) is authoritative for the whole briefing. Meeting
  times, email received times and task times are converted to it, and "today" means today in
  that zone.
- A task with only a due date is overdue or due today by the briefing's calendar, whatever zone it
  was set in. It is labelled "date only", plus "set in <zone>" when that zone differs.
- All-day events keep their own dates (`start_date`, inclusive `end_date`) and are never shown
  as timed.
- Email deadlines are used only when the analysis resolved an explicit date. An unresolvable
  phrase is labelled "deadline unclear", and no date is invented.

### Conflict detection

Two events clash only if both are:
- timed (all-day events never clash);
- not cancelled and not declined by you;
- not marked "free" (transparent). A missing transparency field counts as busy.

They must also overlap by **at least one minute**, with the end time exclusive: 10:00–11:00 and
11:00–12:00 don't clash, but 10:59–12:00 does. Tentative events do clash, and the clash is
labelled tentative. Each pair is reported once, events crossing midnight work, and different
timezone offsets are compared as instants.

### Priority ranking (high level)

| Tier | What |
|---|---|
| 1. Needs attention now | an overdue urgent task, a missed or failed reminder, a meeting starting within `ALIS_BRIEFING_SOON_MINUTES` (60), a clash still ahead today, an urgent email |
| 2. Today | other overdue tasks, high or urgent tasks due today, reminders later today, reply or action emails with a deadline today or earlier |
| 3. Context | other meetings today (including ones under way), normal or low tasks due today, high or urgent undated tasks, other reply or action emails, overdue waiting threads |

Not ranked (listed only): ended, declined or cancelled meetings, upcoming days, all-day events,
upcoming reminders, FYI email and waiting threads that aren't overdue yet.

Within a tier, items are ordered by time: the meeting start, the task due time (or the end of
its due day), the reminder time, or the email deadline (otherwise when it arrived). Ties go to
calendar, then reminder, then task, then email, then the ID. The order never depends on the
order sources return data. Each item appears once. `priorities` is the first three;
`attention` is all of tier 1.

### Optional summary (local model)

With `summary=true` (API) or a full briefing in chat, ALIS asks the local model for four short
highlights: overview, calendar, email and reminders. Python stays authoritative:

- **Written from the briefing itself, never by the model:**
  - the "Needs attention now" and "Top priorities" lines;
  - a "Note:" naming every partial, unavailable or unconnected source;
  - the fixed line for a source that couldn't be read.
- **The model sees only:** the date and timezone, source statuses, today's meetings and
  conflicts, email subjects with their categories, task and reminder titles and deadlines, and
  the ranked items. Never bodies, snippets, any email address, links, IDs or tokens.
- **Titles are untrusted data:** cut to one line of at most 100 characters, with `<` and `>`
  neutralised, inside a delimited `<briefing_data>` block. The prompt says to ignore
  instructions found there.
- **Output is rejected** if it:
  - isn't the expected JSON, is empty, or has a field longer than 320 characters;
  - claims an action ("I've sent…", "ALIS approved…");
  - contains a link, an email address or markup;
  - mentions a time that isn't in the briefing;
  - calls the day clear while a source is missing.
- **On rejection, a timeout (`ALIS_BRIEFING_SUMMARY_TIMEOUT_SECONDS`) or a model error,** a
  deterministic template is used (`summary_source: "template"`). If even that fails, `summary`
  is `null` and `summary_source` is `none`, and the briefing is still returned.
- **The summary never changes the briefing.** It's set on a copy, and nothing in it is acted on.

### Read-only guarantees

Building a briefing makes only `GET` requests to Google. It creates no drafts, sends nothing,
changes no calendar event and writes no tasks, reminders or operations. There are no new tables
or migrations. Email subjects and event titles are untrusted text: they are displayed, never
followed, and can't change permissions, approvals or policy. Logs record counts, account IDs
and error type names only.

### Daily briefing settings

| Variable | Default | Range | Purpose |
|---|---|---|---|
| `ALIS_BRIEFING_MISSED_REMINDER_DAYS` | `7` | 1–90 | how far back missed or failed reminders are shown |
| `ALIS_BRIEFING_SOON_MINUTES` | `60` | 1–1440 | a meeting starting within this needs attention now |
| `ALIS_BRIEFING_SUMMARY_TIMEOUT_SECONDS` | `90` | >0–120 | how long the summary may take before the template is used |
| `ALIS_GMAIL_WAITING_DAYS` | `7` | 1–60 | a waiting conversation becomes overdue after this many days |
| `ALIS_GMAIL_WAITING_LOOKBACK_DAYS` | `30` | 1–365 | how far back sent mail is searched for waiting conversations (never less than `ALIS_GMAIL_WAITING_DAYS`) |
| `ALIS_GMAIL_WAITING_SCAN` | `50` | 1–200 | at most this many sent messages are examined; more makes the result `partial` |

These existing settings also apply: `ALIS_CALENDAR_UPCOMING_DAYS` (7), `ALIS_CALENDAR_MAX_EVENTS`
(250), `ALIS_GMAIL_BRIEFING_SCAN` (40 unread messages) and `ALIS_GMAIL_BRIEFING_SECTION_LIMIT` (5 per
category).

### Testing and what has been verified

`uv run pytest` runs the briefing tests offline. They use a fake Google, a fixed clock and fake
model clients, and cover: selection and timezone rules, conflicts, ranking, failures, the API,
the summary validators, chat routing, follow-ups and pending email questions. No live Google
data was used for the briefing.

A live summary check was run once during the Phase 10.8 audit, using the local `qwen3.5:4b` on
fake Google data with no Google writes. The model's output passed validation 3 times out of 3.
It took about 70 s on the first (cold) call and about 21 s warm, on a CPU-only laptop. The default
`ALIS_BRIEFING_SUMMARY_TIMEOUT_SECONDS` is therefore 90 s, enough for a cold start. A full briefing
with a summary can take that long before the template is used. Lower it, within the 0–120 range,
if you'd rather get the template sooner.

## Approvals and permissions

Phase 8 adds a central approval and permission controller (`app/services/approvals.py`). It's
the one place that decides whether an action may run. The policy for each action is fixed in
code (`app/security/policy.py`). Neither the model nor any email, event or document text can
change it.

### Action classification

| Policy | Actions | Behaviour |
|---|---|---|
| Automatic (local, reversible) | create/edit/complete/cancel task; create/edit/snooze/dismiss/cancel reminder; undo | Run at once through the gate, audited, with undo |
| Explicit confirmation | delete task, delete reminder; send/reply/forward email; create/modify/cancel calendar event; accept/decline invitation; delete external data | Prepared as an approval request; run only after you approve the exact payload and then execute it |
| Read-only | read/search Gmail, read/search Calendar, availability, briefings, reading tasks | No approval; nothing changes |
| Prohibited | changing a policy, granting an approval as an action, modifying the audit trail; anything in `ALIS_PROHIBITED_ACTIONS`; any unknown action | Never runs |

`ALIS_PROHIBITED_ACTIONS` (a JSON list such as `["email.*", "calendar.cancel_event"]`) can only make
policy stricter. `GET /api/approvals/policies` lists every action and its current decision.

### Approval lifecycle

```
propose -> pending -> approve(payload_hash) -> approved -> execute -> executing -> executed | failed
              |                                   |                                |
              +-> rejected / cancelled / expired   +-> cancelled / expired          +-> outcome_unknown
                                                                                          | resolve / reconcile
                                                                                          +-> executed | failed
```

1. **Propose:** `POST /api/approvals`. ALIS validates the payload against a strict model (unknown
   fields are rejected) and adds the facts it knows: the sender address, and a snapshot of the
   task or reminder being deleted. It stores the request and runs nothing.
2. **Review:** `GET /api/approvals/{id}`, or the page at `/approvals/{id}`. These show the action,
   the account, the complete message (all recipients and the full body) or the event changes,
   whether it's reversible, when it expires, and the `payload_hash`.
3. **Approve:** `POST /api/approvals/{id}/approve` with `{"payload_hash": "...", "confirm": true}`.
   This is a separate call from execution and runs nothing.
4. **Execute:** `POST /api/approvals/{id}/execute` with `{"confirm": true}`. It runs once and
   records `executed` with its result, `failed` when the action **definitely** did not happen,
   or `outcome_unknown` when ALIS can't tell (see below). A failure is never reported as success.
5. **Reject or cancel:** `/reject` (pending) and `/cancel` (pending or approved). Neither
   changes anything.

Other endpoints: `GET /api/approvals` (pending and outcome-unknown), `/api/approvals/history`,
`/api/approvals/audit`, `GET /api/approvals/key/status`, and for unknown outcomes
`POST /api/approvals/{id}/resolve` (`{"outcome": "happened" | "did_not_happen", "confirm": true}`)
and `POST /api/approvals/{id}/reconcile` (`{"confirm": true}`).

### Execution outcomes and crash recovery (Phase 8.2)

- **Local deletions** (task, reminder) run in **one database transaction**: the claim, the
  snapshot check, the delete, its undo record, the final status and the audit event commit or
  roll back together. A crash at any point leaves the resource, the undo history and the approval
  exactly as they were before, and the approval can simply be executed again.
- **External actions** commit `executing` before the executor runs. An executor raises
  `ExecutionFailed` only when it knows nothing happened (`failed`, `may_have_happened: false`).
  Any other error (timeout, connection reset), or a crash after the executor ran but before the
  result was recorded, gives `outcome_unknown` with `may_have_happened: true`. At startup, a
  request still `executing` becomes `outcome_unknown`.
- `outcome_unknown` is **never retried automatically**, execute is refused, and an identical
  request (same action, account and payload) can't be prepared again, **or executed even if it
  was already approved**, until it's settled. This is checked inside the execution transaction and
  enforced by a partial unique index (migration 0006), so it holds across concurrent calls and
  restarts. You
  check (for example your Sent folder) and record what really happened with *It happened* /
  *It did not happen* on the review page, or `/resolve`. `/reconcile` asks the executor.
- **Idempotency for future executors:** every request has a stable `idempotency_key`
  (`alis-<approval id>`) passed to the executor. A real executor must make a repeat with the same
  key harmless (Calendar: a client-chosen event id). Gmail has no such key and replaces a client's
  `Message-ID`, so the Gmail executor instead records Gmail's own ids before its single send, and
  `reconcile` looks for those. The simulated executor returns the key and reconciles as
  `unknown`.

### Approval key

- `approval.key` (32 bytes) lives in `ALIS_TOKEN_DIR` (directory 0700, file 0600). It is opened
  with `O_NOFOLLOW` and checked with `fstat`: a symlink, a non-regular file, another owner, any
  group/other permission bits or a wrong size are refused. It's created atomically (temporary
  file, then a hard link), so concurrent starts end up with one key.
- ALIS **never silently replaces** the key. If it's missing while signed records exist, or it has
  changed while open requests were signed with another key, every approval write is refused
  (HTTP 503 "Approvals are unavailable: …", never showing the key), reads show
  `integrity: "unverifiable"`, and the open requests are left untouched. Restoring the original
  file restores everything.
- To replace it deliberately (server stopped): `uv run python -m app.security.keytool reset --yes`.
  The old file is kept as `approval.key.retired-xxxx`; pending and approved requests are cancelled
  and executing ones become `outcome_unknown`. `keytool status` reports whether the key is usable and the database's migration revision; it is
  strictly read-only (no migration, no backup, no key creation). A key that signed none of the
  existing records, and wasn't set by an explicit reset, is reported as replaced outside ALIS.
  Records from before 0005 show `integrity: "legacy"` (older format, unusable, not tampering);
  their final payloads are still redacted by the sweep, without being re-signed.

```bash
A=$(curl -s -X DELETE localhost:8000/api/tasks/1)                        # prepare
ID=$(echo "$A" | jq -r .id); H=$(echo "$A" | jq -r .payload_hash)
curl -s -X POST localhost:8000/api/approvals/$ID/approve -H 'content-type: application/json' \
  -d "{\"payload_hash\": \"$H\", \"confirm\": true}"
curl -s -X POST localhost:8000/api/approvals/$ID/execute -H 'content-type: application/json' -d '{"confirm": true}'
```

In chat, "delete the report task" asks "Delete the task …? Reply yes or no." and prepares the
approval at that moment. Your "yes", as the very next message in that conversation, approves
exactly that request and runs it. "No", anything else, or the 15-minute expiry cancels it.
Ordinary chat ("looks good", "approve <id>", "execute all pending") never approves anything.

### Payload binding

- `payload_hash` = SHA-256 of the canonical JSON (sorted keys, UTC times, lower-cased addresses)
  of `{action, account id, payload, approval id, random nonce}`. Changing any recipient, the
  subject, the body, an attachment hash, an event field, the account or the action type gives a
  different hash. Because the id and nonce are included, a hash from one approval can't approve
  another, even one with an identical payload.
- Every approval record carries an HMAC-SHA256 signature (Phase 8.1) over **all** of its stored
  fields: action, account, payload, payload hash, approval id, nonce, owner, conversation,
  summary, reversible and external flags, status, version, timestamps, result and failure reason.
  The key is a per-installation `approval.key` (0600) in `ALIS_TOKEN_DIR`, outside the repository
  and the database. Only ALIS re-signs a record, and only as part of a legitimate state
  transition. That transition is a conditional update on the previous status, version *and*
  signature, so a valid signature is never applied to a record that was changed outside ALIS.
- So a direct database change to any of those fields is detected, even when the payload hash is
  recomputed. That includes forging `status = approved`, rewriting the summary shown on the review
  page, moving a request to another conversation, or bumping its version. The integrity check
  runs before ALIS acts on the stored status. An altered request is marked `failed`, audited as
  `integrity_failed`, shown with `integrity: "invalid"`, and its review page has no controls.
- **What this doesn't protect against:** a process running as your Linux user can read
  `approval.key` and so sign anything. The signature detects tampering by anything that can
  write the database but not read the key. It's no defence against your own account being
  compromised.
- Before approving and again before executing, ALIS checks the signature and the payload hash,
  the expiry, the policy (so a newly prohibited action is stopped), and that the account is
  still the same connected account.
- A deletion also checks that the task or reminder is unchanged since it was reviewed.
- Every status change is a conditional update (`WHERE status = … AND version = …`). Of several
  concurrent approve or execute calls exactly one wins, so nothing runs twice and replays are
  refused. A crash mid-execution is handled as described under *Execution outcomes*.
- A task deletion's snapshot covers the task **and the reminders linked to it**; the check and the
  delete happen in the same transaction, so a stale approval can't delete a modified resource.

### Local API protection

Phase 8.1 adds `app/api/guard.py`, a check that runs before every route, so a refused request
never reaches code that reads or changes data:

- **Client address:** only loopback clients (`ALIS_TRUSTED_CLIENTS`, default `127.0.0.1` and `::1`).
- **Host header, on every request including GET:** it must name `127.0.0.1`, `localhost` or
  `[::1]` (`ALIS_TRUSTED_HOSTS`), with any port. A DNS-rebinding page reaches ALIS under the
  attacker's own hostname, so it's refused here. It can't read Gmail, Calendar or approvals,
  and can't drive `/api/chat`.
- **POST, PUT, PATCH and DELETE:** if present, `Sec-Fetch-Site` must be `same-origin` or `none`
  (cross-site, and same-site such as another localhost port, are refused). If present, `Origin`
  must be exactly ALIS's own origin (`http://<Host>`); `Origin: null` is refused. This covers
  bodyless and form POSTs (undo, complete, cancel, dismiss, account disconnect), which browsers
  send without a CORS preflight. ALIS doesn't rely on CORS for this.
- **Missing Origin policy:** a request with neither `Origin` nor `Sec-Fetch-Site` is treated as a
  non-browser local client (curl, scripts) and allowed. Modern browsers always send `Origin` on
  cross-origin state-changing requests, and `Sec-Fetch-Site` on every request, so a web page
  can't send one. Approval changes additionally require a JSON body.
- The review page sends a nonce-based CSP, `X-Frame-Options: DENY`, `nosniff` and `no-store`.
  Every `/api/` and `/approvals/` response also carries `Cache-Control: no-store` and
  `Pragma: no-cache`, so approvals, message bodies and email content aren't kept in a browser cache.
- Database errors are logged as a class only (for example `Database error: IntegrityError
  (sqlite3.IntegrityError)`). The engine uses `hide_parameters=True`, so bound values such as
  recipients, subjects, bodies or payloads never appear in logs or exception text.
- Tests set `ALIS_TRUSTED_HOSTS` and `ALIS_TRUSTED_CLIENTS` to include Starlette's test names
  (`testserver`, `testclient`). The production defaults never include them, and wildcards are
  rejected.

### Expiry

Requests expire `ALIS_APPROVAL_TTL_MINUTES` after they're prepared (default 15). Expiry is
checked on every read and call, and covers approved-but-not-executed requests too. A background
sweep (at startup and every `ALIS_APPROVAL_SWEEP_SECONDS`, default 300) also expires requests
nobody looks at again and redacts final payloads; the status and audit history are kept.

### Audit history

`audit_events` records each step: proposed, policy decision or denial, approval requested,
granted, rejected, expired, cancelled, execution started, succeeded or failed, integrity failures,
outcome unknown and resolved, key resets, and every automatic local change (`auto_executed`, with
its operation id) or refused one (`auto_failed`). Each entry has the account id,
conversation id and a UTC timestamp. It never contains tokens, passwords, email bodies or
attachment contents.

The table is append-only: the application has no update or delete path, and SQLite triggers
reject `UPDATE` and `DELETE`. Undo writes new history and never touches the audit trail. Once a
request is final, its email body and any calendar event description are replaced by a SHA-256.

`auto_executed` is written **in the same transaction** as the change and its undo record: if the
audit row can't be written, the change is rolled back and the request fails (503), so a success
is never reported as a failure and nothing changes without an audit entry. `auto_failed` (for a
change that did not happen) is best-effort and never masks the original error.

### Undo behaviour

Automatic local changes keep the existing undo (`/api/undo`, "undo" in chat). An approved
deletion goes through the normal task or reminder service, so it's also undoable. External
actions are marked `reversible: false`, because no genuine safe reversal exists for a sent email.

### What is implemented, and what is reserved

- **Implemented:** the registry, approvals with payload binding, expiry, concurrency protection,
  the audit trail, the review page and API, local deletions through approvals, (Phase 9.1) Gmail
  drafts and sending approved drafts, and (Phase 9.2) replies, reply-all and forwards of one email.
  See [Gmail drafts and sending](#gmail-drafts-and-sending-phase-91) and
  [replies and forwards](#gmail-replies-reply-all-and-forwards-phase-92).
- **Real only when switched on:** sending an approved Gmail draft (new email, reply, reply-all or
  forward), if `ALIS_GMAIL_SEND_ENABLED=true` and the account has the `gmail_write` permission.
  Otherwise sending is simulated.
- **Simulated:** every calendar change and external delete. They return
  `"simulated": true, "external_call_made": false` and make no network call.
- **Not yet supported:** Calendar writes, attachments, HTML email, bulk or automatic email, and
  personal accounts.

### Testing approvals

`uv run pytest tests/unit/test_approvals.py tests/unit/test_approval_reliability.py` covers policy, the lifecycle, tampering, wrong
account or action, replay, concurrency (threads), forged ids, cross-site requests, prompt
injection and chat bypass attempts, undo and the audit trail, plus (8.2) crash injection,
outcome resolution, forced audit failures, key-file attacks, concurrent startup and the sweep. All of it runs against the fake
Google API, and each test checks that no write request was made.

## Gmail drafts and sending (Phase 9.1)

ALIS can create Gmail drafts and send a draft **after you approve that exact message**. Nothing is
ever sent automatically, in bulk, or from chat. Replies, reply-all and forwards are in the next section.

### Permission

Drafts and sending use one extra Google scope, `gmail.compose`, shown as the `gmail_write`
permission ("Gmail drafts and approved sending"), separate from read-only Gmail and Calendar. It's
the narrowest Gmail scope that covers drafts; ALIS never asks for `gmail.modify`, `mail.google.com`
or any Calendar write scope. It's added incrementally to a connected work account that already
reads Gmail (your account, Calendar and read-only Gmail stay as they are):

```bash
xdg-open "http://127.0.0.1:8000/api/accounts/google/connect?label=work&permissions=gmail_write"
curl -s http://127.0.0.1:8000/api/gmail/work/write-status        # what's granted; is sending on?
```

If you untick the box on Google's screen, nothing changes. To stop ALIS using it:
`POST /api/accounts/work/permissions/gmail_write/disconnect` (read-only Gmail and Calendar keep
working; turning off read-only Gmail turns this off too). Google keeps the grant until you
disconnect the account or remove ALIS at https://myaccount.google.com/permissions.

**Real sending is off by default.** With `ALIS_GMAIL_SEND_ENABLED=false`, approved sends are
simulated. Set it to `true` in `.env` and restart when you want approved drafts to be sent.

### Workflow

1. **Draft** (sends nothing): `POST /api/gmail/work/drafts` with `{"to": [...], "cc": [...],
   "bcc": [...], "subject": "...", "body": "..."}`, or in chat: *"Draft an email to
   ana@corp.example about the revised quote"*. Plain text only. Recipients must be full addresses
   on the first line of your request; ALIS never guesses them, and addresses in pasted text are
   ignored. The draft goes to your Gmail Drafts folder; the attempt is audited (recipient count and
   a body hash, never the content).
2. **Look**: `GET /api/gmail/work/drafts/{draft_id}`, or *"show me the draft"*.
3. **Prepare the send**: `POST /api/gmail/work/drafts/{draft_id}/send`, or *"send this email"*. This
   only creates an approval bound to the account, To, Cc, Bcc, subject, exact body and draft id (it
   also carries ALIS's own Message-ID, `<alis.send.<approval id>@<your domain>>`, which Gmail
   replaces; see below). Chat then gives you the
   review link; replying "yes", "approved" or "send it" in chat does nothing.
4. **Review and approve** at `/approvals/{id}` (the complete message and every recipient), then
   **run it** there or with `POST /api/approvals/{id}/approve` and `/execute`.

When it runs, ALIS re-reads the draft and refuses (nothing sent) if anything differs from what you
approved, rewrites it with exactly the approved content, reads it back and verifies every field
again, records the Message-ID Gmail assigned (before sending), and calls Gmail's `drafts.send`
once. A draft with attachments or without a plain-text part can't be sent through
ALIS. The only code that can call Gmail's send is the approval controller's executor
(`app/services/gmail_send.py`); `app/integrations/google/gmail_write.py` allows only drafts
(create, get, update, send) and has no `messages.send`.

### Duplicate sends and uncertain outcomes

- **What Google guarantees:** Gmail removes a draft when it is sent, so one draft can't be sent
  twice. Gmail has no idempotency key for sending and doesn't keep a client's Message-ID, so
  **ALIS can't guarantee exactly-once delivery**. It guarantees at most one send
  *attempt* per approval and per draft, and never retries.
- Only one send per draft can be in flight (`executing` or `outcome_unknown`) at a time, enforced in
  the claim transaction and by the database's unique index; editing the draft doesn't get around it.
- Anything that fails before the send request goes out, and any refusal by Google (4xx), is
  `failed`: nothing was sent. A timeout, lost connection or 5xx *after* the request was sent is
  `outcome_unknown` ("may have happened"); it's never retried automatically.
- **Reconcile** (`POST /api/approvals/{id}/reconcile`) runs only when you ask. It is read-only, never
  resends, and works the same after a restart. Startup recovery only marks an interrupted send
  `outcome_unknown`. See "How an uncertain send is reconciled" below. If the result stays unknown,
  check Gmail's Sent folder yourself and record what happened with *It happened* / *It did not
  happen*.

### Gmail replaces the Message-ID

Gmail replaces the `Message-ID` header that ALIS puts on a draft with one of its own (for example
`<CA…@mail.gmail.com>`) whenever the draft is created or updated. The first controlled live send
found this: ALIS required its own id to survive, so it refused, and nothing was sent. Now:

- ALIS doesn't rely on its own Message-ID surviving. After rewriting the draft it reads it back
  and verifies independently, field by field, everything you approved: account, sender, To, Cc,
  Bcc, subject, exact body, no attachments, the draft id, and for replies and forwards the original
  message, thread and reply headers.
- It then reads the Message-ID Gmail assigned to that exact version. It must be a single,
  well-formed id, or nothing is sent.
- **Before sending**, ALIS records that Message-ID and the draft's Gmail message id in an
  append-only `send_prepared` audit event, tied to the approval, account and draft. The event holds
  identifiers only, never the body, tokens or credentials. If it can't be recorded, nothing is sent.
  The signed approval is never changed afterwards to add these ids.
- **Gmail replaces the ids again when it sends.** The second live send confirmed it: the sent copy
  had a new Message-ID *and* a new Gmail message id, and the draft's message was gone. So no
  Message-ID, ALIS's or Gmail's, is proof that an email was sent. ALIS still never retries a send,
  and exactly-once delivery still isn't guaranteed.

### How an uncertain send is reconciled

ALIS reads the thread recorded before the send (`format=raw`, read-only) and decodes each message with
the same parser used to check the draft.

**Confirmed sent** only if the recorded draft no longer exists (Gmail removes a draft when it sends
it) and exactly one message in that thread meets all of these:
- it is labelled SENT and not DRAFT;
- Gmail's `internalDate` for it is no earlier than the start of the attempt, minus 30 seconds for
  clock differences. The start is the approval's first `execution_started` audit event. A message
  with no usable date, or from before the attempt, never counts;
- the sender matches;
- To, Cc and Bcc are exactly the approved sets (a Bcc that Gmail doesn't show counts as a mismatch);
- the subject matches;
- the body matches after canonicalisation: CRLF and CR become LF, and at most one trailing newline is
  dropped. Any other difference, such as whitespace, a word, a number, a date or a truncation, is a
  mismatch;
- it has no attachments or HTML;
- it follows the rules for its action:
  - **Reply or reply-all:** it is in the original's conversation, with In-Reply-To and References
    exactly as approved.
  - **Forward:** it is in its own new thread, has no reply headers, and contains the forwarded
    original. A message in the original's thread is never evidence for a forward.
  - **New email:** it has no reply headers.

In addition, no message in the thread may be labelled both SENT and DRAFT.

**Confirmed not sent** only if no message matches, the same draft still exists holding the same
recorded message, it is still an unsent draft, and at least 10 minutes have passed since the attempt.
Gmail removes a draft when it sends it.

**Still unknown** in every other case, including:
- no pre-send record, or one without a thread, or no recorded start time;
- a matching message while the recorded draft still exists (contradictory evidence);
- two or more matches;
- conflicting labels;
- a match that isn't visible yet;
- a draft that vanished with no match (that proves nothing);
- a draft edited since the attempt;
- too soon to tell.

A matching subject or recipient alone is never enough. Each attempt appends a `reconcile_evidence`
audit event: the thread id, the candidate message ids, the names of the checks each one failed, and
the decision. It never holds content.

## Gmail replies, reply-all and forwards (Phase 9.2)

ALIS can prepare a **reply**, a **reply-all** or a **forward** of one email, as a Gmail draft plus an
approval. These go through the same approval controller, executor and protections as a new email:
nothing is sent until you approve the exact message and then run it, as two separate steps.

### Permissions: read-only vs compose

| Permission | Google scope | What ALIS can do with it |
|---|---|---|
| `gmail` (read-only Gmail) | `gmail.readonly` | Read and search mail, briefings, find the email to answer |
| `gmail_write` (drafts and approved sending) | `gmail.compose` | Create and update drafts in your Drafts folder; send a draft only through an approved request |

Replies and forwards need **both**: read-only Gmail to fetch the original, compose for the draft. No
other scope is used (no `gmail.modify`, `mail.google.com` or Calendar write scopes). Connect them as
described above (`...connect?label=work&permissions=gmail` then `...&permissions=gmail_write`) and
check with `GET /api/gmail/work/write-status`. To stop drafting and sending, disconnect only the
compose permission: `POST /api/accounts/work/permissions/gmail_write/disconnect` (reading keeps
working). **Sending stays off by default** (`ALIS_GMAIL_SEND_ENABLED=false`): approved requests are then
*simulated* and nothing reaches Gmail's send.

### Preparing a message

| Kind | Chat (examples; variations work) | API |
|---|---|---|
| New email | "Draft an email to ana@corp.example about the quote", then "send this email" | `POST /api/gmail/work/drafts`, then `POST .../drafts/{id}/send` |
| Reply | "Reply to this email saying I'll send the report tomorrow", "Draft a response to Rahul's email", "Tell them I'll review it" | `POST /api/gmail/work/messages/{message_id}/reply` `{"body": "...", "expected_thread_id"?, "quote"?, "list_choice"?}` |
| Reply all | "Reply all and say the time works for me", "Respond to everyone that I'll join" | `POST .../messages/{message_id}/reply-all` (same body) |
| Forward | "Forward this to lee@corp.example with the note: please handle", "Forward this email to my manager" | `POST .../messages/{message_id}/forward` `{"to": [...], "cc"?, "bcc"?, "intro"?}` |

Then, for the API: `POST /api/gmail/work/drafts/{draft_id}/send` with
`{"action": "email.reply" | "email.reply_all" | "email.forward", "original_message_id": "..."}`.
Chat prepares the draft and the approval in one go and gives you the review link.

How ALIS decides (in code, never by the model):

- **Which email**: "this email" means the one in ALIS's last email answer (the latest message of a
  conversation it showed you). A named sender ("Rahul's email") triggers a fresh Gmail search. Several
  matches give you a numbered choice; none, or a view with no single email (a briefing, an empty
  search), makes ALIS ask. A choice is valid only for your very next message. Message and thread ids
  come only from Gmail.
- **Recipients**: a reply goes to Reply-To, otherwise From (replying to your own email goes to its
  recipients). Reply-all adds the original To and Cc, removes your own address, removes duplicates
  (ignoring case and display names) and never copies Bcc. A mailing-list email whose replies aren't
  directed to the list makes ALIS ask: "the list" or "just the sender". A forward goes only to
  addresses you typed, or to a role you configured in `ALIS_EMAIL_ALIASES` (e.g. `{"manager":
  "boss@corp.example"}`); otherwise ALIS asks. "Reply" never becomes reply-all.
- **Wording**: the model turns *your* words into the email body. The original is given to it as
  untrusted content; it can't change recipients, the kind of message, or anything else. If you didn't
  say what to write, ALIS asks. If the model fails, your words are used as they are.
- **Threading**: replies carry `In-Reply-To` and `References` from the original and are created in its
  Gmail thread; forwards start a new thread with no reply headers, and include the original's From,
  Date, Subject, To, Cc and full text below your introduction.
- **Checks**: the original is fetched again from your mailbox before drafting, every draft is read
  back and compared field by field, and preparing the approval re-checks that the draft is exactly that
  kind of message for that original and that the original hasn't changed since the draft was created.

### Reviewing, approving and running

Open the link (`/approvals/{id}`). The page shows the kind (New email / Reply / Reply all / Forward),
the original's sender, subject, date, Gmail id, Message-ID and conversation, who a reply is addressed
to (sender, Reply-To or mailing list), every To, Cc and **Bcc**, the subject, and the complete body,
split into what you wrote and what is quoted or forwarded (the parts together are exactly what is
sent). Email content is shown as inert text.

1. **Approve exactly this** (the page sends the payload hash it shows). Nothing is sent yet.
2. **Run it now**: the executor re-checks the original in your mailbox, the draft's recipients,
   subject, body, thread and reply headers against the approval, rewrites the draft with the approved
   content, reads it back and verifies it again, records the Message-ID Gmail assigned, and calls
   Gmail's `drafts.send` once. Any difference stops it before sending.

Chat never approves or runs anything: "yes", "approved", "looks good" or "send it" only get you the
link again. Ask "did it send?" in chat, or `GET /api/gmail/work/sends/{approval_id}`, for the recorded
state:

- `pending` / `approved`: not sent. `rejected` / `cancelled`: not sent.
- `expired` (15 minutes): not sent; prepare it again.
- `executed`: with sending off, *simulated* (nothing sent); with sending on, Gmail accepted it.
- `failed`: not sent; the reason is shown (e.g. the draft or the original changed).
- `outcome_unknown`: Gmail may have sent it. It is **never retried**. Check your Sent folder, or run
  `POST /api/approvals/{id}/reconcile`, which applies the strict checks in "How an uncertain send is
  reconciled". It doesn't search by Message-ID. Then record what happened with *It happened* / *It
  did not happen* on the page.

To check yourself whether something was sent, look in Sent: open the conversation whose
`thread_id` is in the approval's `send_prepared` audit event (`GET /api/approvals/audit?approval_id=<id>`)
and compare the recipients, subject and body. Message-ID searches don't work, because Gmail replaces
ALIS's id on the draft and replaces the draft's id again when it sends.

### Known limitations of sending

- A real timeout followed by reconciliation has not been exercised on a real Gmail account. It is
  covered only by tests against the fake Gmail, because causing one on purpose isn't safe.
- Bcc in your sent copy is untested with a non-empty Bcc. If Gmail doesn't show the Bcc there, such
  a send can never be confirmed automatically: it stays `outcome_unknown`.
- Long or complex forwards aren't fully validated against real Gmail. This includes re-encoded text
  and content that isn't plain text. One that Gmail alters can't be confirmed and stays
  `outcome_unknown`.
- Gmail doesn't offer exactly-once delivery, and ALIS doesn't claim it.
- Ambiguous evidence always stays `outcome_unknown`, and ALIS never retries a send. Check Sent
  yourself and record what happened.

### Not supported

Attachments (a forward of an email with attachments is refused, never sent without them), HTML
(messages are plain text), forwarding emails longer than 20,000 characters (refused, not cut),
bulk or automatic replies and forwards, auto-responders, personal accounts, and Calendar changes.

### Controlled live-send tests (by hand)

What has been run against a real Gmail account:
- The first new-email attempt was refused safely, because Gmail replaced the draft's Message-ID.
  Nothing was sent.
- After the fix, **all four actions were sent through real Gmail**, each to an address you control:
  a new email, a reply, a reply-all (with a Cc) and a forward.
- Each resulting message then passed the production reconciliation checks, run read-only.
- The sends showed that Gmail replaces both ids at send, and can move a forward to a new thread
  when ALIS rewrites its draft. ALIS records the thread after that rewrite.
- Running an executed approval again was refused (409) for the reply-all and the forward.
- The **timeout and recovery path** (an `outcome_unknown` followed by reconciliation) has been
  tested only against the fake Gmail.

To repeat the test, by hand:

1. Set `ALIS_GMAIL_SEND_ENABLED=true` in `.env` and restart ALIS.
2. `GET /api/gmail/work/write-status`: confirm the account address and `sending_enabled: true`.
3. Prepare a message addressed **only to your own address** (a new email, then a reply to it).
4. Open the review page; check every field and the complete body.
5. Approve, then run it.
6. Check the audit (`GET /api/approvals/audit?approval_id=<id>`): a `send_prepared` event (ids and
   thread only) should come before `execution_succeeded`. Then check that Sent holds exactly one
   message in that thread, with the approved content.
7. Try to run it again (must be refused). Then set `ALIS_GMAIL_SEND_ENABLED=false` again and restart.

## Model benchmark

See [benchmarks/REPORT.md](benchmarks/REPORT.md). `qwen3.5:4b` was selected for reliability,
structured-output accuracy and memory use on a 15 GB, CPU-only laptop.

## Current limitations

- **Notifications need your desktop session**, and have no buttons. Use chat or the API to
  snooze or dismiss. "Delivered" means GNOME accepted the notification, not that you read it.
  There's no voice or desktop UI yet.
- **One process only.** The reminder scheduler and the per-conversation lock both live inside
  the process. The atomic claim stops two schedulers sending the same reminder at the same
  time, but **several workers or several ALIS instances on one database aren't supported**.
- **A crash right after a notification is shown, but before it's recorded, sends it again on
  restart** (recorded as `interrupted`). Sending twice was chosen over losing the reminder.
- **Single user.** There's no
  authentication: anyone who can reach the server can use it, so keep it on localhost.
  Conversation IDs supplied by the client are accepted as they are.
- **Matching tasks by name is word-based**, with basic plural and "-ing" handling. Synonyms
  such as "deck" for "presentation" aren't understood, so ALIS asks instead.
- **Recurring tasks and reminders aren't supported.** "Snooze until 3 PM" isn't understood.
  Give a duration instead.
- **Calendar actions are simulated only**, and so are email sends unless `ALIS_GMAIL_SEND_ENABLED=true`:
  approving records the request and returns a simulated result; nothing reaches Google. Real sending
  has been tested by hand against a real mailbox (see "Controlled live-send tests" above).
- **Approval is local-only, with no login.** Browsers are kept out by the request guard (see
  [Local API protection](#local-api-protection)), but any local process running as you can call
  the API, and can read the approval key.
- **Undo covers one change at a time** and only while it's still safely reversible. There's no
  redo.
- **History context for ordinary chat** is the last 10 messages, with no summarisation.
- **Gmail is work-account only.** Without the optional `gmail_write` permission it's read-only.
  With it, ALIS creates plain-text drafts and sends a draft only after you approve it (and only
  if `ALIS_GMAIL_SEND_ENABLED=true`). Replies, reply-all and forwards of one email at a time work the
  same way (Phase 9.2). It never changes labels or deletes, and can't send attachments or HTML. Exactly-once delivery can't be guaranteed (see the Gmail drafts
  section). Categories, deadlines and action items are rule-based, so
  implicit requests, sarcasm or non-English mail may be missed (they fall back to FYI). The
  briefing examines up to `ALIS_GMAIL_BRIEFING_SCAN` unread messages, and "waiting for response"
  searches `ALIS_GMAIL_WAITING_LOOKBACK_DAYS` days of sent mail (up to `ALIS_GMAIL_WAITING_SCAN`
  messages) and marks a conversation overdue after `ALIS_GMAIL_WAITING_DAYS`.
- **Replies and forwards are understood from fixed patterns.** Unusual phrasing may not be recognised
  (ALIS then answers normally or asks; it never acts on a guess). A named sender is found by Gmail's
  sender search, offering at most 5 choices. Mailing lists are recognised only by the standard
  `List-Id`/`List-Post` headers. Reply approvals made before the reply target was recorded show "Not
  recorded … not verified" on the review page.
- **People named by role** ("my manager") need `ALIS_EMAIL_ALIASES`. A thread search with
  "with Rahul" matches messages *from* Rahul.
- **Removing only Gmail at Google isn't possible.** Google revokes an app's permissions together;
  ALIS's per-permission disconnect is enforced in ALIS only.
- **The calendar is read-only and uses the primary calendar only.** Other calendars in your
  list, and shared calendars, aren't queried. Creating, editing, cancelling or responding to
  events isn't possible.
- **Only the work account can be connected**, one account per label.
- **OAuth sign-in starts over if ALIS restarts during it.** The 10-minute sign-in state is
  kept in memory only.
- **Availability uses fixed working hours, Mon–Fri** (`ALIS_CALENDAR_WORKDAY_START/END`). Local
  holidays aren't known. Busy times are exactly what Google's free/busy query returns.
- **Daily briefing limitations:**
  - It reads Google live on every request, with no caching except the 10-minute chat follow-up
    cache (in memory, per process).
  - Past dates aren't supported, and chat briefings are for today only.
  - Only primary calendars are read.
  - If one part of the Gmail read fails, for example the waiting search, the whole email
    section is `unavailable` rather than `partial`.
  - A human reply that is only "thanks" ends a wait.
  - Wording outside the recognised phrases isn't treated as a briefing request.
  - The summary validator catches invented times, but not every invented fact. The priority
    and source-status lines are always deterministic.
- **Chat searches use Google's keyword matching** (`q`), which covers titles, descriptions,
  locations and attendees.
