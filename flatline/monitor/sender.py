"""Sends records out once per second from a background thread.

Always writes a JSONL recording (1 JSON object per line). If a collector URL is
given (Step 3), it also POSTs the same batch there. Training never waits on it.
"""

import json
import os
import queue
import threading


class Sender:
    def __init__(self, path, collector_url=None, interval=1.0, append=False):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.url, self.interval = path, collector_url, interval
        self._q = queue.SimpleQueue()
        self._stop = threading.Event()
        self._file = open(path, "a" if append else "w", buffering=1)  # new run = fresh file
        self._thread = threading.Thread(target=self._loop, daemon=True, name="flatline-sender")
        self._thread.start()
        self.sent = 0

    def put(self, record):
        self._q.put(record)  # never blocks

    def _drain(self):
        batch = []
        while True:
            try:
                batch.append(self._q.get_nowait())
            except queue.Empty:
                return batch

    def _flush(self):
        batch = self._drain()
        if not batch:
            return
        self._file.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in batch))
        self._file.flush()
        self.sent += len(batch)
        if self.url:
            try:
                import requests
                requests.post(self.url, json=batch, timeout=2)
            except Exception:
                pass  # the JSONL file is the backup, so a down collector never loses data

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._flush()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self._flush()
        self._file.close()
