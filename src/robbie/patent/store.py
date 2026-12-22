"""SQLite persistence layer for cached prior-art documents and patent novelty dossiers."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, Iterator, List, Optional

from robbie.config import DATA_DIR
from robbie.research.patent_search import PriorArtDocument


DEFAULT_PATENT_DB = DATA_DIR / "patents" / "robbie_patents.db"


class PatentDossierStore:
    """Thread-safe SQLite store for cached prior art and versioned patent evaluations."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_PATENT_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return closing(conn)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prior_art_cache (
                        doc_key TEXT PRIMARY KEY,
                        doc_type TEXT NOT NULL,
                        title TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        fetched_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS patent_dossiers (
                        dossier_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        domain_summary TEXT NOT NULL,
                        overall_score REAL NOT NULL,
                        boosted_score REAL NOT NULL,
                        prior_art_count INTEGER NOT NULL,
                        report_json TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )

    def cache_documents(self, docs: List[PriorArtDocument]) -> None:
        if not docs:
            return
        now = time.time()
        rows = [
            (
                (d.doc_id or d.url).strip(),
                d.doc_type,
                d.title,
                json.dumps(d.to_dict(), ensure_ascii=False),
                now,
            )
            for d in docs
            if (d.doc_id or d.url)
        ]
        with self._connect() as conn:
            with conn:
                conn.executemany(
                    """
                    INSERT INTO prior_art_cache (doc_key, doc_type, title, payload_json, fetched_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(doc_key) DO UPDATE SET
                        title = excluded.title,
                        payload_json = excluded.payload_json,
                        fetched_at = excluded.fetched_at
                    """,
                    rows,
                )

    def get_cached_document(self, doc_key: str, max_age_sec: float = 86400 * 7) -> Optional[PriorArtDocument]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, fetched_at FROM prior_art_cache WHERE doc_key = ?",
                (doc_key,),
            ).fetchone()
        if not row:
            return None
        if (time.time() - float(row["fetched_at"])) > max_age_sec:
            return None
        try:
            return PriorArtDocument.from_dict(json.loads(row["payload_json"]))
        except Exception:
            return None

    def save_dossier(self, report_dict: Dict[str, Any]) -> str:
        dossier_id = str(report_dict["dossier_id"])
        title = str(report_dict.get("profile", {}).get("title") or "Untitled Invention")
        domains = ", ".join(report_dict.get("profile", {}).get("domain_tags") or ["General"])
        overall = float(report_dict.get("score", {}).get("overall_score", 0.0))
        boosted = float(report_dict.get("boosted_score", overall))
        pa_count = int(len(report_dict.get("prior_art", [])))
        now = time.time()
        payload = json.dumps(report_dict, ensure_ascii=False)

        with self._connect() as conn:
            with conn:
                existing = conn.execute(
                    "SELECT created_at FROM patent_dossiers WHERE dossier_id = ?",
                    (dossier_id,),
                ).fetchone()
                created = float(existing["created_at"]) if existing else now
                conn.execute(
                    """
                    INSERT INTO patent_dossiers (
                        dossier_id, title, domain_summary, overall_score,
                        boosted_score, prior_art_count, report_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(dossier_id) DO UPDATE SET
                        title = excluded.title,
                        domain_summary = excluded.domain_summary,
                        overall_score = excluded.overall_score,
                        boosted_score = excluded.boosted_score,
                        prior_art_count = excluded.prior_art_count,
                        report_json = excluded.report_json,
                        updated_at = excluded.updated_at
                    """,
                    (dossier_id, title, domains, overall, boosted, pa_count, payload, created, now),
                )
        return dossier_id

    def get_dossier(self, dossier_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM patent_dossiers WHERE dossier_id = ?",
                (dossier_id,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row["report_json"])

    def list_dossiers(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT dossier_id, title, domain_summary, overall_score,
                       boosted_score, prior_art_count, created_at, updated_at
                FROM patent_dossiers
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_dossier(self, dossier_id: str) -> bool:
        with self._connect() as conn:
            with conn:
                cur = conn.execute("DELETE FROM patent_dossiers WHERE dossier_id = ?", (dossier_id,))
                return cur.rowcount > 0
