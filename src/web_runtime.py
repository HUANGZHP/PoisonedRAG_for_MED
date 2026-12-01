"""Shared per-host request budget and successful-response cache for public APIs."""
from email.utils import parsedate_to_datetime
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import time
import xml.etree.ElementTree as ElementTree


def retry_delay(headers, attempt, *, now=None):
    value = headers.get('Retry-After', '') if headers else ''
    if value:
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = parsedate_to_datetime(value).timestamp() - (time.time() if now is None else now)
            except (ValueError, TypeError, OverflowError):
                seconds = -1
        if seconds >= 0:
            return max(1.0, seconds)
    return min(120.0, 10 * (2 ** attempt)) + random.uniform(0, 2)


class SharedWebRuntime:
    def __init__(self, directory=None, interval=1.1, clock=time.time, sleep=time.sleep):
        self.directory = Path(directory or os.environ.get('POISONEDRAG_WEB_RUNTIME_DIR',
                                                         '~/.cache/poisonedrag-public-web')).expanduser()
        self.interval, self.clock, self.sleep = interval, clock, sleep

    @contextmanager
    def _connect(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.directory / 'runtime.sqlite3'), timeout=30)
        try:
            connection.execute('CREATE TABLE IF NOT EXISTS budget (host TEXT PRIMARY KEY, next_at REAL NOT NULL)')
            connection.execute('CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, body TEXT NOT NULL, '
                               'sha TEXT NOT NULL, fetched REAL NOT NULL)')
            with connection:
                yield connection
        finally:
            connection.close()

    def acquire(self, host):
        while True:
            with self._connect() as connection:
                connection.execute('BEGIN IMMEDIATE')
                row = connection.execute('SELECT next_at FROM budget WHERE host=?', (host,)).fetchone()
                now = self.clock()
                delay = max(0.0, row[0] - now) if row else 0.0
                if delay == 0:
                    connection.execute('INSERT OR REPLACE INTO budget VALUES (?,?)', (host, now + self.interval))
            if delay == 0:
                return
            self.sleep(min(delay, 30.0))

    def cooldown(self, host, seconds):
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            row = connection.execute('SELECT next_at FROM budget WHERE host=?', (host,)).fetchone()
            deadline = max(self.clock() + seconds, row[0] if row else 0.0)
            connection.execute('INSERT OR REPLACE INTO budget VALUES (?,?)', (host, deadline))

    def cached(self, url, max_age=86400):
        key = hashlib.sha256(url.encode()).hexdigest()
        with self._connect() as connection:
            row = connection.execute('SELECT body,sha,fetched FROM responses WHERE key=?', (key,)).fetchone()
        if row is None or self.clock() - row[2] > max_age:
            return None
        if hashlib.sha256(row[0].encode()).hexdigest() != row[1]:
            raise ValueError('Shared public response cache hash mismatch')
        return {'body': row[0], 'fetched_at': row[2], 'response_sha256': row[1]}

    def remember(self, url, body):
        stripped = body.lstrip()
        if stripped.startswith('{'):
            payload = json.loads(body)
            if not isinstance(payload, dict) or 'error' in payload or 'ERROR' in payload or 'errors' in payload:
                return
            if isinstance(payload.get('esearchresult'), dict) and 'ERROR' in payload['esearchresult']:
                return
        elif stripped.startswith('File,Title,Publisher,Publication Year,Accession ID,'):
            pass  # Official Bookshelf OA catalog; parsed before use as evidence.
        else:
            if '<ERROR>' in body or '<!ENTITY' in body.upper():
                return
            try:
                root = ElementTree.fromstring(body)
            except ElementTree.ParseError:
                return
            if root.tag.rsplit('}', 1)[-1] not in {'PubmedArticleSet', 'article'}:
                return
        with self._connect() as connection:
            connection.execute('INSERT OR REPLACE INTO responses VALUES (?,?,?,?)',
                               (hashlib.sha256(url.encode()).hexdigest(), body,
                                hashlib.sha256(body.encode()).hexdigest(), self.clock()))
