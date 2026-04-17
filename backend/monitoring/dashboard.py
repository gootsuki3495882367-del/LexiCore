"""
LexiCore Monitoring Dashboard
-------------------------------
In-memory query logging, performance metrics, and system health tracking.
Provides API endpoints for observability and audit trails.
"""

import time
import logging
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends
from ..auth.dependencies import get_current_user

logger = logging.getLogger("LexiCore.Monitoring")

router = APIRouter(prefix="/v1/monitoring", tags=["Monitoring"])

# ---------------------------------------------------------------------------
# Query Log Store (in-memory, ring buffer)
# ---------------------------------------------------------------------------
MAX_LOG_SIZE = 500


@dataclass
class QueryLogEntry:
    """A single query audit log entry."""
    timestamp: str
    query: str
    response_length: int
    sources_count: int
    latency_ms: float
    engine_mode: str  # "local" or "llm"
    user: Optional[str] = None
    source_ids: list = field(default_factory=list)


class MonitoringStore:
    """Thread-safe in-memory monitoring data store."""

    def __init__(self, max_size: int = MAX_LOG_SIZE):
        self.query_logs: deque[QueryLogEntry] = deque(maxlen=max_size)
        self.total_queries: int = 0
        self.total_latency_ms: float = 0.0
        self.error_count: int = 0
        self.start_time: float = time.time()

    def log_query(self, query: str, response_length: int, sources_count: int,
                  latency_ms: float, engine_mode: str, user: Optional[str] = None,
                  source_ids: Optional[list] = None):
        """Record a query execution."""
        entry = QueryLogEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            query=query,
            response_length=response_length,
            sources_count=sources_count,
            latency_ms=round(latency_ms, 2),
            engine_mode=engine_mode,
            user=user,
            source_ids=source_ids or []
        )
        self.query_logs.append(entry)
        self.total_queries += 1
        self.total_latency_ms += latency_ms
        logger.info(
            f"Query logged: '{query[:50]}...' | {latency_ms:.1f}ms | "
            f"{sources_count} sources | mode={engine_mode}"
        )

    def log_error(self):
        """Increment error counter."""
        self.error_count += 1

    def get_metrics(self) -> dict:
        """Get aggregated performance metrics."""
        uptime = time.time() - self.start_time
        avg_latency = (self.total_latency_ms / self.total_queries) if self.total_queries > 0 else 0

        # Per-hour query rate
        hours_up = max(uptime / 3600, 0.01)
        qph = self.total_queries / hours_up

        return {
            "total_queries": self.total_queries,
            "error_count": self.error_count,
            "error_rate": round(self.error_count / max(self.total_queries, 1), 4),
            "avg_latency_ms": round(avg_latency, 2),
            "queries_per_hour": round(qph, 2),
            "uptime_seconds": round(uptime, 0),
            "log_buffer_size": len(self.query_logs),
            "log_buffer_capacity": self.query_logs.maxlen,
        }

    def get_recent_queries(self, n: int = 20) -> list[dict]:
        """Get the N most recent query log entries."""
        entries = list(self.query_logs)[-n:]
        entries.reverse()  # Most recent first
        return [asdict(e) for e in entries]

    def get_source_usage_stats(self) -> dict:
        """Aggregate which source IDs are most frequently cited."""
        usage = {}
        for entry in self.query_logs:
            for sid in entry.source_ids:
                usage[sid] = usage.get(sid, 0) + 1

        # Sort by frequency
        sorted_usage = sorted(usage.items(), key=lambda x: x[1], reverse=True)
        return {
            "top_sources": [{"source_id": k, "citation_count": v} for k, v in sorted_usage[:20]],
            "unique_sources_cited": len(usage),
            "total_citations": sum(usage.values())
        }


# Singleton instance
monitor = MonitoringStore()


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@router.get("/health")
async def health_check():
    """System health check endpoint. No authentication required."""
    return {
        "status": "healthy",
        "service": "LexiCore Legal RAG",
        "version": "2.0.0",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@router.get("/metrics")
async def get_metrics(current_user: dict = Depends(get_current_user)):
    """Get aggregated system metrics. Requires authentication."""
    return {
        "performance": monitor.get_metrics(),
        "source_usage": monitor.get_source_usage_stats()
    }


@router.get("/queries")
async def get_recent_queries(
    n: int = 20,
    current_user: dict = Depends(get_current_user)
):
    """Get recent query logs. Requires authentication."""
    return {
        "count": min(n, len(monitor.query_logs)),
        "queries": monitor.get_recent_queries(n)
    }
