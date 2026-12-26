"""Versioned Knowledge Graph, Model Registry, Audit Log & Rollback Store."""

from __future__ import annotations

from contextlib import closing
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from aether.core.exceptions import RollbackError, VerificationError
from aether.core.types import (
    AuditReport,
    CausalGraph,
    KnowledgeVersion,
    SystemGraph,
    VerificationStatus,
    WorldModelSummary,
)


class KnowledgeStore:
    """Persistent versioned store backed by SQLite metadata + immutable JSON snapshots."""

    def __init__(self, store_dir: str | Path = ".aether_store") -> None:
        self.store_dir = Path(store_dir)
        self.snapshots_dir = self.store_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "knowledge.sqlite3"
        self._init_db()

    def _connect(self) -> closing[sqlite3.Connection]:
        return closing(sqlite3.connect(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_versions (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_id TEXT UNIQUE NOT NULL,
                    parent_version_id TEXT,
                    created_at_utc TEXT NOT NULL,
                    status TEXT NOT NULL,
                    world_model_name TEXT NOT NULL,
                    causal_edge_count INTEGER NOT NULL,
                    entity_count INTEGER NOT NULL,
                    validation_score REAL NOT NULL,
                    dataset_sha256 TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    rolled_back_from TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audits (
                    audit_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dataset_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_audit(self, audit: AuditReport) -> None:
        with self._connect() as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO audits (audit_id, timestamp_utc, status, dataset_sha256, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    audit.audit_id,
                    audit.timestamp_utc,
                    audit.status.value,
                    audit.dataset_sha256,
                    audit.model_dump_json(),
                ),
            )
            conn.commit()

    def list_audits(self) -> list[AuditReport]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM audits ORDER BY timestamp_utc DESC"
            ).fetchall()
        return [AuditReport.model_validate_json(r[0]) for r in rows]

    def promote(
        self,
        system_graph: SystemGraph,
        causal_graph: CausalGraph,
        world_model: WorldModelSummary,
        audit: AuditReport,
        summary: str,
        allow_proposed: bool = False,
    ) -> KnowledgeVersion:
        """Promote a verified discovery snapshot into the versioned knowledge store."""
        self.save_audit(audit)
        if audit.status == VerificationStatus.REJECTED:
            raise VerificationError(
                f"Blocked knowledge promotion: audit '{audit.audit_id}' failed verification gates."
            )
        if audit.status == VerificationStatus.PROPOSED and not allow_proposed:
            raise VerificationError(
                f"Knowledge update '{audit.audit_id}' requires human approval prior to promotion."
            )

        latest = self.get_latest_validated()
        version_id = f"kv_{uuid.uuid4().hex[:8]}"
        passed_ratio = sum(1 for c in audit.checks if c.passed) / max(len(audit.checks), 1)

        version = KnowledgeVersion(
            version_id=version_id,
            parent_version_id=latest.version_id if latest else None,
            status=audit.status,
            world_model_name=world_model.selected_model_name,
            causal_edge_count=len(causal_graph.edges),
            entity_count=len(system_graph.entities),
            validation_score=round(passed_ratio, 4),
            dataset_sha256=audit.dataset_sha256,
            summary=summary,
        )

        snapshot = {
            "version": version.model_dump(),
            "system_graph": system_graph.model_dump(),
            "causal_graph": causal_graph.model_dump(),
            "world_model": world_model.model_dump(),
            "audit": audit.model_dump(),
        }
        snap_path = self.snapshots_dir / f"{version_id}.json"
        snap_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

        self._insert_version(version)
        return version

    def _insert_version(self, v: KnowledgeVersion) -> None:
        with self._connect() as conn, conn:
            conn.execute(
                """
                INSERT INTO knowledge_versions (
                    version_id, parent_version_id, created_at_utc, status,
                    world_model_name, causal_edge_count, entity_count,
                    validation_score, dataset_sha256, summary, rolled_back_from
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    v.version_id,
                    v.parent_version_id,
                    v.created_at_utc,
                    v.status.value,
                    v.world_model_name,
                    v.causal_edge_count,
                    v.entity_count,
                    v.validation_score,
                    v.dataset_sha256,
                    v.summary,
                    v.rolled_back_from,
                ),
            )
            conn.commit()

    def list_versions(self) -> list[KnowledgeVersion]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT version_id, parent_version_id, created_at_utc, status,
                       world_model_name, causal_edge_count, entity_count,
                       validation_score, dataset_sha256, summary, rolled_back_from
                FROM knowledge_versions
                ORDER BY seq DESC
                """
            ).fetchall()
        return [
            KnowledgeVersion(
                version_id=r[0],
                parent_version_id=r[1],
                created_at_utc=r[2],
                status=VerificationStatus(r[3]),
                world_model_name=r[4],
                causal_edge_count=r[5],
                entity_count=r[6],
                validation_score=r[7],
                dataset_sha256=r[8],
                summary=r[9],
                rolled_back_from=r[10],
            )
            for r in rows
        ]

    def get_latest_validated(self) -> KnowledgeVersion | None:
        for v in self.list_versions():
            if v.status == VerificationStatus.VALIDATED:
                return v
        return None

    def load_snapshot(self, version_id: str) -> dict[str, Any]:
        snap_path = self.snapshots_dir / f"{version_id}.json"
        if not snap_path.exists():
            raise RollbackError(f"Snapshot for version '{version_id}' does not exist.")
        return json.loads(snap_path.read_text(encoding="utf-8"))

    def rollback(self, target_version_id: str, reason: str) -> KnowledgeVersion:
        """Restore a prior validated knowledge snapshot as a new active version."""
        target_snap = self.load_snapshot(target_version_id)
        current = self.list_versions()
        from_id = current[0].version_id if current else None

        target_meta = KnowledgeVersion.model_validate(target_snap["version"])
        new_id = f"kv_{uuid.uuid4().hex[:8]}"
        restored = KnowledgeVersion(
            version_id=new_id,
            parent_version_id=target_version_id,
            status=VerificationStatus.VALIDATED,
            world_model_name=target_meta.world_model_name,
            causal_edge_count=target_meta.causal_edge_count,
            entity_count=target_meta.entity_count,
            validation_score=target_meta.validation_score,
            dataset_sha256=target_meta.dataset_sha256,
            summary=f"Rollback to {target_version_id}: {reason}",
            rolled_back_from=from_id,
        )

        new_snap = dict(target_snap)
        new_snap["version"] = restored.model_dump()
        (self.snapshots_dir / f"{new_id}.json").write_text(
            json.dumps(new_snap, indent=2), encoding="utf-8"
        )
        self._insert_version(restored)
        return restored
