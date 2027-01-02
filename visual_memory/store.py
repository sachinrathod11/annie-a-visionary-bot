"""SQLite metadata and embeddings, plus JPEG evidence on disk."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import hashlib
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np


def normalized(vector):
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim != 1 or not len(vector) or not np.isfinite(vector).all():
        raise ValueError("Embedding must be a finite, nonempty vector.")
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Embedding cannot be zero.")
    return vector / norm


def utc_time(value=None):
    value = value or datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("Observation timestamps must include a time zone.")
    return value.astimezone(timezone.utc).isoformat()


class MemoryStore:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.images = self.root / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "memory.sqlite3"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS observations (
                    id TEXT PRIMARY KEY, observed_at TEXT NOT NULL,
                    location TEXT NOT NULL, note TEXT NOT NULL,
                    image_path TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    model_id TEXT NOT NULL, embedding TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS observation_time ON observations(observed_at);
                CREATE TABLE IF NOT EXISTS feedback (
                    query TEXT NOT NULL, observation_id TEXT NOT NULL,
                    features TEXT NOT NULL, rating INTEGER NOT NULL CHECK(rating BETWEEN 0 AND 2),
                    model_id TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(query, observation_id),
                    FOREIGN KEY(observation_id) REFERENCES observations(id)
                );
                CREATE TABLE IF NOT EXISTS rankers (
                    model_id TEXT PRIMARY KEY, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS robot_events (
                    id TEXT PRIMARY KEY, observed_at TEXT NOT NULL,
                    event_type TEXT NOT NULL, payload TEXT NOT NULL,
                    observation_id TEXT,
                    FOREIGN KEY(observation_id) REFERENCES observations(id)
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(observations)")}
            if "metadata" not in columns:
                db.execute("ALTER TABLE observations ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")
            if "image_hash" not in columns:
                db.execute("ALTER TABLE observations ADD COLUMN image_hash TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, image, embedding, model_id, location, note="", observed_at=None,
            dedup_seconds=60, metadata=None):
        if os.getenv("ANNIE_RETENTION_DAYS"):
            self.prune(int(os.environ["ANNIE_RETENTION_DAYS"]))
        location = location.strip()
        if not location:
            raise ValueError("Set a location label before saving an observation.")
        vector = normalized(embedding)
        timestamp = utc_time(observed_at)
        # A small grayscale thumbnail suppresses repeated static camera frames.
        thumb = np.asarray(image.convert("L").resize((16, 16)), dtype=np.int16)
        fingerprint = json.dumps(thumb.flatten().tolist())
        cutoff = utc_time(datetime.fromisoformat(timestamp) - timedelta(seconds=dedup_seconds))
        identifier = uuid4().hex
        relative = f"images/{identifier}.jpg"
        path = self.root / relative
        with self.connect() as db:
            recent = db.execute(
                "SELECT * FROM observations WHERE location=? AND model_id=? "
                "AND observed_at>=? AND observed_at<=? ORDER BY observed_at DESC LIMIT 20",
                (location, model_id, cutoff, timestamp),
            ).fetchall()
            if dedup_seconds > 0:
                for previous in recent:
                    old = np.array(json.loads(previous["fingerprint"])).reshape(16, 16)
                    # Preserve changed notes and color changes even in similar scenes.
                    old_vector = np.array(json.loads(previous["embedding"]))
                    if (previous["note"] == note.strip() and old_vector.shape == vector.shape
                            and np.mean(np.abs(thumb - old)) < 2
                            and float(old_vector @ vector) > 0.995):
                        return dict(previous), False
            image.convert("RGB").save(path, "JPEG", quality=90)
            try:
                db.execute("INSERT INTO observations "
                           "(id,observed_at,location,note,image_path,fingerprint,model_id,embedding,metadata,image_hash) "
                           "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    identifier, timestamp, location, note.strip(), relative,
                    fingerprint, model_id, json.dumps(vector.tolist()), json.dumps(metadata or {}), self.image_hash(image),
                ))
            except Exception:
                path.unlink(missing_ok=True)
                raise
        return self.get(identifier), True

    def get(self, identifier):
        with self.connect() as db:
            row = db.execute("SELECT * FROM observations WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise ValueError("Unknown observation.")
        return dict(row)

    def list(self, model_id=None, location=None, limit=None):
        sql, args = "SELECT * FROM observations WHERE 1=1", []
        for column, value in (("model_id", model_id), ("location", location)):
            if value:
                sql += f" AND {column}=?"
                args.append(value)
        sql += " ORDER BY observed_at DESC, id"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(int(limit))
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, args)]

    def rate(self, query, observation_id, features, rating, model_id):
        if rating not in (0, 1, 2) or not query.strip():
            raise ValueError("Supply a query and a rating of 0, 1, or 2.")
        values = np.asarray(features, dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("Feedback requires three finite ranking features.")
        if self.get(observation_id)["model_id"] != model_id:
            raise ValueError("Feedback embedding model does not match observation.")
        with self.connect() as db:
            db.execute("INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?) "
                       "ON CONFLICT(query, observation_id) DO UPDATE SET "
                       "features=excluded.features, rating=excluded.rating, "
                       "model_id=excluded.model_id, updated_at=excluded.updated_at", (
                           query.strip().casefold(), observation_id, json.dumps(values.tolist()),
                           rating, model_id, utc_time(),
                       ))

    def feedback(self, model_id):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM feedback WHERE model_id=? ORDER BY query, observation_id",
                (model_id,),
            )]

    def save_ranker(self, model_id, payload):
        with self.connect() as db:
            db.execute("INSERT INTO rankers VALUES (?, ?) ON CONFLICT(model_id) "
                       "DO UPDATE SET payload=excluded.payload", (model_id, json.dumps(payload)))

    def ranker(self, model_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM rankers WHERE model_id=?", (model_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def locations(self, model_id):
        with self.connect() as db:
            return [row[0] for row in db.execute(
                "SELECT DISTINCT location FROM observations WHERE model_id=? ORDER BY location", (model_id,))]

    @staticmethod
    def image_hash(image):
        rgb = image.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()

    def identical_recent(self, image, model_id, location, note):
        cutoff = utc_time(datetime.now(timezone.utc) - timedelta(seconds=60))
        with self.connect() as db:
            row = db.execute("SELECT * FROM observations WHERE image_hash=? AND model_id=? "
                "AND location=? AND note=? AND observed_at>=? ORDER BY observed_at DESC LIMIT 1",
                (self.image_hash(image), model_id, location.strip(), note.strip(), cutoff)).fetchone()
        return dict(row) if row else None

    def event(self, event_type, payload, observation_id=None):
        identifier = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO robot_events VALUES (?, ?, ?, ?, ?)", (
                identifier, utc_time(), event_type, json.dumps(payload), observation_id))
        return identifier

    def events(self, limit=30):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM robot_events ORDER BY observed_at DESC LIMIT ?", (limit,))]

    def delete(self, identifier):
        """Delete an observation and descendant crops; preserve event records without image links."""
        paths = []
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = [dict(row) for row in db.execute("SELECT id,image_path,metadata FROM observations")]
            selected = {identifier} if any(row["id"] == identifier for row in rows) else set()
            while True:
                children = {row["id"] for row in rows if json.loads(row["metadata"]).get("parent_id") in selected}
                if children <= selected:
                    break
                selected |= children
            for row in rows:
                if row["id"] not in selected:
                    continue
                db.execute("DELETE FROM feedback WHERE observation_id=?", (row["id"],))
                db.execute("UPDATE robot_events SET observation_id=NULL WHERE observation_id=?", (row["id"],))
                db.execute("DELETE FROM observations WHERE id=?", (row["id"],))
                path = (self.root / row["image_path"]).resolve()
                if path.is_relative_to(self.images.resolve()):
                    paths.append(path)
            # Ranking fitted to deleted labels must not survive deletion of those labels.
            if selected:
                db.execute("DELETE FROM rankers")
        for path in paths:
            path.unlink(missing_ok=True)
        return len(selected)

    def prune(self, days, dry_run=False):
        if not 1 <= days <= 36500:
            raise ValueError("Retention must be at least one day.")
        cutoff = utc_time(datetime.now(timezone.utc) - timedelta(days=days))
        with self.connect() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM observations WHERE observed_at<?", (cutoff,))]
        return len(ids) if dry_run else sum(self.delete(identifier) for identifier in ids)
