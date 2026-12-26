from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from threading import Lock
from uuid import uuid4


class Database:
    SCHEMA_VERSION = 10

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._initialized = False
        self._initialize_lock = Lock()

    def model_package_path(self, stored: Path, *subdirectories: str) -> Path:
        """Find a workspace-owned model after a move, keeping external paths intact."""
        relative = Path("models", *subdirectories, stored.name)
        if relative.is_absolute() or ".." in relative.parts or not stored.name:
            return stored
        if Path(*stored.parts[-len(relative.parts):]) != relative:
            return stored
        workspace = self.path.resolve().parent
        if stored.is_absolute() and stored.parents[len(relative.parts) - 1].name != workspace.name:
            return stored
        local = workspace / relative
        return local if local.is_dir() else stored

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._initialize_lock:
            if self._initialized:
                return
            self._initialize_schema()
            self._initialized = True

    def _initialize_schema(self) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > self.SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema {version} is newer than this SiteTune-STM build "
                    f"(supports {self.SCHEMA_VERSION})"
                )
            if version == self.SCHEMA_VERSION:
                self._create_archive_table(connection)
                return

            self._create_current_tables(connection)
            if version < 5:
                self._ensure_column(connection, "bias_points", "contour_json", "TEXT")
            if version < 1:
                self._migrate_unversioned_schema(connection)
            self._create_indexes(connection)
            if version < 1:
                self._migrate_unscoped_data(connection)
            self._create_archive_table(connection)
            if version < 9:
                # Some external experiments supply paired Z frames without an I–V record.
                connection.execute("""CREATE TABLE IF NOT EXISTS imported_scan_pairs (
                    before_scan_id TEXT PRIMARY KEY NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
                    after_scan_id TEXT NOT NULL UNIQUE REFERENCES scans(id) ON DELETE CASCADE,
                    label TEXT NOT NULL,
                    CHECK (before_scan_id != after_scan_id)
                )""")
            if version < 10:
                connection.execute("""CREATE TABLE corral_runs (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL, state TEXT NOT NULL, plan_json TEXT NOT NULL
                )""")
                connection.execute("CREATE INDEX corral_session ON corral_runs(session_id, created_at)")
                connection.execute("""CREATE TABLE corral_events (
                    number INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES corral_runs(id) ON DELETE CASCADE,
                    event_json TEXT NOT NULL
                )""")
                connection.execute("CREATE INDEX corral_event_run ON corral_events(run_id, number)")
                connection.execute("""CREATE TABLE corral_coordinate_reset (
                    id INTEGER PRIMARY KEY CHECK (id=1), checked_at TEXT NOT NULL)""")
            if version < 6:
                # Only the actual saved reference click is a label. Never turn
                # points projected onto other molecules into training truth.
                connection.execute("""INSERT OR IGNORE INTO bias_point_labels
                    (annotation_id, session_id, class_id, u, v, box_x, box_y,
                     box_width, box_height, source, contour_json)
                    SELECT a.id, p.session_id, a.class_id,
                           a.x + p.u_fraction*a.width, a.y + p.v_fraction*a.height,
                           a.x, a.y, a.width, a.height, 'legacy', p.contour_json
                    FROM bias_points p JOIN annotations a
                      ON a.id = p.annotation_id AND a.class_id = p.class_id
                    JOIN scans s ON s.id = a.scan_id
                    WHERE p.session_id = '' OR s.session_id = p.session_id""")
            connection.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")

    @staticmethod
    def _create_archive_table(connection: sqlite3.Connection) -> None:
        # Additive v4 migration; numbering survives restarts and deletions.
        connection.execute("""CREATE TABLE IF NOT EXISTS iv_archive_entries (
            number INTEGER PRIMARY KEY AUTOINCREMENT,
            iv_id TEXT NOT NULL UNIQUE REFERENCES iv_sweeps(id) ON DELETE CASCADE,
            relative_folder TEXT NOT NULL UNIQUE
        )""")

    @staticmethod
    def _create_current_tables(connection: sqlite3.Connection) -> None:
        statements = (
            """CREATE TABLE IF NOT EXISTS tip_recovery_events (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                state TEXT NOT NULL,
                evidence_json TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS bias_point_settings (
                session_id TEXT PRIMARY KEY,
                method TEXT NOT NULL CHECK(method IN ('centroid_pca', 'learned')),
                offset REAL NOT NULL,
                unit TEXT NOT NULL CHECK(unit IN ('nm', 'px'))
            )""",
            """CREATE TABLE IF NOT EXISTS bias_point_labels (
                annotation_id TEXT PRIMARY KEY REFERENCES annotations(id) ON DELETE CASCADE,
                session_id TEXT NOT NULL,
                class_id TEXT NOT NULL REFERENCES molecule_classes(id) ON DELETE CASCADE,
                u REAL NOT NULL, v REAL NOT NULL,
                box_x REAL NOT NULL, box_y REAL NOT NULL,
                box_width REAL NOT NULL, box_height REAL NOT NULL,
                source TEXT NOT NULL CHECK(source IN ('manual', 'legacy')),
                contour_json TEXT
            )""",
            """CREATE TABLE IF NOT EXISTS bias_point_models (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                class_id TEXT NOT NULL REFERENCES molecule_classes(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                state TEXT NOT NULL,
                package_path TEXT NOT NULL,
                details_json TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS bias_points (
                session_id TEXT NOT NULL,
                class_id TEXT NOT NULL REFERENCES molecule_classes(id) ON DELETE CASCADE,
                annotation_id TEXT NOT NULL REFERENCES annotations(id) ON DELETE CASCADE,
                u_fraction REAL NOT NULL CHECK(u_fraction >= 0 AND u_fraction <= 1),
                v_fraction REAL NOT NULL CHECK(v_fraction >= 0 AND v_fraction <= 1),
                contour_json TEXT,
                PRIMARY KEY(session_id, class_id)
            )""",
            """CREATE TABLE IF NOT EXISTS annotation_regions (
                id TEXT PRIMARY KEY,
                scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
                x REAL NOT NULL, y REAL NOT NULL,
                width REAL NOT NULL CHECK(width > 0),
                height REAL NOT NULL CHECK(height > 0),
                completed INTEGER NOT NULL DEFAULT 0
            )""",
            """CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                target_class TEXT NOT NULL DEFAULT '1'
            )""",
            """CREATE TABLE IF NOT EXISTS scans (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                zarr_path TEXT NOT NULL,
                config_json TEXT NOT NULL,
                channel_names_json TEXT NOT NULL,
                session_id TEXT REFERENCES sessions(id),
                role TEXT NOT NULL DEFAULT 'initial'
            )""",
            """CREATE TABLE IF NOT EXISTS molecule_classes (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE
            )""",
            """CREATE TABLE IF NOT EXISTS annotations (
                id TEXT PRIMARY KEY,
                scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
                class_id TEXT NOT NULL REFERENCES molecule_classes(id),
                x REAL NOT NULL,
                y REAL NOT NULL,
                width REAL NOT NULL,
                height REAL NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                state TEXT NOT NULL,
                annotation_fingerprint TEXT NOT NULL,
                package_path TEXT,
                metrics_json TEXT NOT NULL,
                session_id TEXT REFERENCES sessions(id)
            )""",
            """CREATE TABLE IF NOT EXISTS iv_sweeps (
                id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                target_order INTEGER NOT NULL,
                target_index INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                coarse_scan_id TEXT REFERENCES scans(id),
                before_scan_id TEXT REFERENCES scans(id),
                after_scan_id TEXT REFERENCES scans(id),
                target_class_id TEXT NOT NULL,
                target_class_name TEXT NOT NULL,
                detection_confidence REAL NOT NULL,
                classification_confidence REAL NOT NULL,
                target_bbox_json TEXT NOT NULL,
                local_bbox_json TEXT,
                selected_u REAL,
                selected_v REAL,
                physical_x REAL,
                physical_y REAL,
                config_json TEXT NOT NULL,
                points_json TEXT NOT NULL DEFAULT '[]',
                candidate_voltage_v REAL,
                candidate_score REAL,
                candidate_review TEXT NOT NULL DEFAULT 'pending',
                reviewed_voltage_v REAL,
                status TEXT NOT NULL DEFAULT 'running',
                error TEXT,
                ai_result TEXT,
                human_result TEXT,
                evidence_json TEXT NOT NULL DEFAULT '{}',
                session_id TEXT REFERENCES sessions(id)
            )""",
        )
        for statement in statements:
            connection.execute(statement)

    @classmethod
    def _migrate_unversioned_schema(cls, connection: sqlite3.Connection) -> None:
        cls._ensure_column(
            connection, "scans", "session_id", "TEXT REFERENCES sessions(id)"
        )
        cls._ensure_column(
            connection, "scans", "role", "TEXT NOT NULL DEFAULT 'initial'"
        )
        cls._ensure_column(
            connection, "models", "session_id", "TEXT REFERENCES sessions(id)"
        )
        cls._ensure_column(
            connection, "iv_sweeps", "session_id", "TEXT REFERENCES sessions(id)"
        )

        session_columns = cls._columns(connection, "sessions")
        if "target_class" not in session_columns:
            cls._ensure_column(
                connection, "sessions", "target_class", "TEXT NOT NULL DEFAULT '1'"
            )
            if "pulse_category" in session_columns:
                connection.execute(
                    """UPDATE sessions
                       SET target_class = COALESCE(NULLIF(pulse_category, ''), '1')"""
                )

        cls._rename_column_if_necessary(
            connection, "iv_sweeps", "pulse_u", "selected_u"
        )
        cls._rename_column_if_necessary(
            connection, "iv_sweeps", "pulse_v", "selected_v"
        )

        if cls.table_exists(connection, "experiments"):
            cls._ensure_column(
                connection,
                "experiments",
                "session_id",
                "TEXT REFERENCES sessions(id)",
            )
            cls._ensure_column(
                connection,
                "experiments",
                "coarse_scan_id",
                "TEXT REFERENCES scans(id)",
            )
            connection.execute("DROP INDEX IF EXISTS idx_experiments_session")
            connection.execute(
                "ALTER TABLE experiments RENAME TO pulse_experiment_archive"
            )

        if cls.table_exists(connection, "pulse_experiment_archive"):
            connection.execute(
                """UPDATE scans SET role = 'application'
                   WHERE id IN (
                       SELECT before_scan_id FROM pulse_experiment_archive
                   )"""
            )
            connection.execute(
                """UPDATE scans SET role = 'post'
                   WHERE id IN (
                       SELECT after_scan_id FROM pulse_experiment_archive
                   )"""
            )

    @staticmethod
    def _create_indexes(connection: sqlite3.Connection) -> None:
        connection.execute("CREATE INDEX IF NOT EXISTS idx_point_labels_scope "
                           "ON bias_point_labels(session_id, class_id)")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_point_models_scope "
                           "ON bias_point_models(session_id, class_id, created_at)")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_scans_session "
            "ON scans(session_id, created_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_models_session "
            "ON models(session_id, created_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_iv_sweeps_session_batch "
            "ON iv_sweeps(session_id, batch_id, target_order)"
        )
        if Database.table_exists(connection, "pulse_experiment_archive"):
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_pulse_archive_session "
                "ON pulse_experiment_archive(session_id, created_at)"
            )

    @classmethod
    def _migrate_unscoped_data(cls, connection: sqlite3.Connection) -> None:
        tables = ["scans", "models", "iv_sweeps"]
        if cls.table_exists(connection, "pulse_experiment_archive"):
            tables.append("pulse_experiment_archive")
        unscoped = sum(
            int(
                connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE session_id IS NULL"
                ).fetchone()[0]
            )
            for table in tables
        )
        if not unscoped:
            return

        existing = connection.execute(
            "SELECT id FROM sessions WHERE name IN ('歷史資料', 'Legacy data') ORDER BY created_at LIMIT 1"
        ).fetchone()
        legacy_id = str(existing["id"]) if existing is not None else uuid4().hex
        if existing is None:
            now = datetime.now(timezone.utc).isoformat()
            connection.execute(
                """INSERT INTO sessions (id, name, created_at, updated_at)
                   VALUES (?, ?, ?, ?)""",
                (legacy_id, "Legacy data", now, now),
            )
        for table in tables:
            connection.execute(
                f"UPDATE {table} SET session_id = ? WHERE session_id IS NULL",
                (legacy_id,),
            )

    @staticmethod
    def table_exists(connection: sqlite3.Connection, table: str) -> bool:
        return connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone() is not None

    @staticmethod
    def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
        return {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table})")
        }

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection, table: str, name: str, definition: str
    ) -> bool:
        columns = Database._columns(connection, table)
        if name not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
            return True
        return False

    @staticmethod
    def _rename_column_if_necessary(
        connection: sqlite3.Connection, table: str, old_name: str, new_name: str
    ) -> None:
        columns = Database._columns(connection, table)
        if old_name in columns and new_name not in columns:
            connection.execute(
                f"ALTER TABLE {table} RENAME COLUMN {old_name} TO {new_name}"
            )
