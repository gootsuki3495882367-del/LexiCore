"""
LexiCore Task Manager — Async Background Processing
=====================================================
Lightweight in-process task queue for long-running operations
like PDF analysis and multi-document cross-referencing.

Uses FastAPI BackgroundTasks + in-memory state tracking.
No external dependencies (Redis, Celery) required.
"""

import time
import uuid
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from enum import Enum

logger = logging.getLogger("LexiCore.TaskManager")


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TaskRecord:
    """Tracks the state of a background task."""
    task_id: str
    task_type: str  # e.g. "file_analysis", "batch_ingest"
    status: TaskStatus = TaskStatus.PENDING
    progress_message: str = "排队中..."
    progress_pct: int = 0
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "status": self.status.value,
            "progress_message": self.progress_message,
            "progress_pct": self.progress_pct,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "elapsed_seconds": round(
                (self.completed_at or time.time()) - self.created_at, 2
            ),
            "metadata": self.metadata,
        }


class TaskManager:
    """
    Singleton in-memory task registry.
    Stores up to MAX_HISTORY tasks, auto-evicting oldest completed ones.
    """

    MAX_HISTORY = 50

    def __init__(self):
        self._tasks: Dict[str, TaskRecord] = {}

    def create_task(self, task_type: str, metadata: dict = None) -> TaskRecord:
        """Create and register a new task."""
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        task = TaskRecord(
            task_id=task_id,
            task_type=task_type,
            metadata=metadata or {},
        )
        self._tasks[task_id] = task
        self._evict_old()
        logger.info(f"Task created: {task_id} ({task_type})")
        return task

    def update(self, task_id: str, status: TaskStatus = None,
               message: str = None, pct: int = None,
               result: dict = None, error: str = None):
        """Update a task's progress."""
        task = self._tasks.get(task_id)
        if not task:
            logger.warning(f"Task not found: {task_id}")
            return

        if status:
            task.status = status
        if message:
            task.progress_message = message
        if pct is not None:
            task.progress_pct = pct
        if result is not None:
            task.result = result
        if error:
            task.error = error
            task.status = TaskStatus.FAILED
        if status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
            task.completed_at = time.time()

    def get(self, task_id: str) -> Optional[TaskRecord]:
        return self._tasks.get(task_id)

    def list_tasks(self, limit: int = 20) -> list:
        tasks = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)
        return [t.to_dict() for t in tasks[:limit]]

    def _evict_old(self):
        """Remove oldest completed tasks if over limit."""
        if len(self._tasks) <= self.MAX_HISTORY:
            return
        completed = [
            t for t in self._tasks.values()
            if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
        ]
        completed.sort(key=lambda t: t.created_at)
        while len(self._tasks) > self.MAX_HISTORY and completed:
            oldest = completed.pop(0)
            del self._tasks[oldest.task_id]


# Singleton instance
task_manager = TaskManager()
