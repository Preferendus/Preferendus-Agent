import time
from typing import Any


class _Entry:
    __slots__ = ("value", "expires_at")

    def __init__(self, value: Any, expires_at: float) -> None:
        self.value = value
        self.expires_at = expires_at


class PromptCache:
    """Thread-safe* in-memory cache with configurable TTL.

    Keys are plain strings; values are any Python object.  Stale entries are
    evicted lazily on the next read of that key.

    (*) Not thread-safe by default — add a threading.Lock if concurrent
    access from multiple threads is required.)
    """

    def __init__(self, ttl_seconds: int = 300) -> None:
        self._ttl = ttl_seconds
        self._store: dict[str, _Entry] = {}

    @property
    def ttl_seconds(self) -> int:
        return self._ttl

    def get(self, key: str) -> Any | None:
        """Return the cached value for *key*, or ``None`` if missing/expired."""
        entry: _Entry | None = self._store.get(key)
        if entry is None:
            return None
        if time.monotonic() > entry.expires_at:
            del self._store[key]
            return None
        return entry.value

    def set(self, key: str, value: Any) -> None:
        """Store *value* under *key* with the configured TTL."""
        self._store[key] = _Entry(value, time.monotonic() + self._ttl)

    def invalidate(self, prefix: str | None = None) -> None:
        """Remove cache entries.

        Args:
            prefix: When given, only entries whose key starts with *prefix*
                    are removed.  Pass ``None`` to clear the entire cache.

        """
        if prefix is None:
            self._store.clear()
        else:
            for key in [k for k in self._store if k.startswith(prefix)]:
                del self._store[key]

    def __len__(self) -> int:
        return len(self._store)
