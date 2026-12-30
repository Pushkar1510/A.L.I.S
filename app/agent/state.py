"""In-memory store of proposals awaiting clarification, per conversation.

- Entries expire after `ttl` (measured on the application clock), so a stale proposal is
  never revived by an answer that arrives much later.
- Each entry is keyed by its own conversation id; there is no cross-conversation lookup.
- Single-process only. It is behind a small interface so SQLite can replace it.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta

from app.nlu.proposals import ActionProposal


@dataclass
class _Entry:
    proposal: ActionProposal
    stored_at: datetime


class PendingStore:
    def __init__(self, ttl: timedelta = timedelta(minutes=15), max_items: int = 1000) -> None:
        self.ttl = ttl
        self._items: OrderedDict[str, _Entry] = OrderedDict()
        self._max = max_items

    def get(self, conversation_id: str, now: datetime) -> ActionProposal | None:
        entry = self._items.get(conversation_id)
        if entry is None:
            return None
        if now - entry.stored_at > self.ttl or now < entry.stored_at:
            del self._items[conversation_id]  # expired (or clock went backwards): never reuse
            return None
        return entry.proposal.model_copy(deep=True)

    def set(self, conversation_id: str, proposal: ActionProposal, now: datetime) -> None:
        self._items[conversation_id] = _Entry(proposal.model_copy(deep=True), now)
        self._items.move_to_end(conversation_id)
        while len(self._items) > self._max:
            self._items.popitem(last=False)

    def clear(self, conversation_id: str) -> None:
        self._items.pop(conversation_id, None)

    def __len__(self) -> int:
        return len(self._items)
