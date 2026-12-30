# ALIS: Adaptive Learning and Intelligence System

ALIS is a local AI office assistant. It runs a FastAPI backend with a local model through Ollama
(`qwen3.5:4b`) and stores tasks, reminders and conversations in SQLite. It can read (never change)
the Google Calendar of a connected work account. The model classifies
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
  immediately and written to the history. **Deleting a task always asks for a "yes" first.**
  Email requests and requests to create calendar events remain proposals only.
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
| Scheduler and notifications | see [Scheduler settings](#scheduler-settings) |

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
explicit selection) but switched off for now (`ALIS_GOOGLE_ALLOWED_LABELS=["work"]`).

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
| `/api/gmail/{account}/briefing?per_section=&scan=` | Morning briefing: Important unread, Needs your reply, Action required, Waiting for others, FYI |
| `/api/gmail/{account}/action-items?q=&limit=` | Requests addressed to you, with the sentence they came from. Suggestions only |

**Categories** are decided by rules, and each one comes with `reasons` quoting the email:

- **URGENT**: addressed to you, asks you for something, *and* has a deadline within a day or explicit
  urgency ("ASAP", "immediately"). The word "urgent" alone isn't enough. Newsletters,
  `no-reply` senders and bulk mail are never urgent.
- **ACTION REQUIRED**: an explicit request ("please share…", "could you…").
- **NEEDS REPLY**: a direct question to you.
- **WAITING FOR RESPONSE**: you wrote last in a conversation in the last `ALIS_GMAIL_WAITING_DAYS` days.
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
- "Give me my inbox briefing." / "Who am I waiting on for a reply?"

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
- **Undo covers one change at a time** and only while it's still safely reversible. There's no
  redo.
- **History context for ordinary chat** is the last 10 messages, with no summarisation.
- **Gmail is read-only and work-account only.** ALIS can't send or change mail. Drafts are
  text in chat, not Gmail drafts. Categories, deadlines and action items are rule-based, so
  implicit requests, sarcasm or non-English mail may be missed (they fall back to FYI). The
  briefing examines up to `ALIS_GMAIL_BRIEFING_SCAN` unread messages, and "waiting for response"
  looks back `ALIS_GMAIL_WAITING_DAYS` days.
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
- **Chat searches use Google's keyword matching** (`q`), which covers titles, descriptions,
  locations and attendees.
