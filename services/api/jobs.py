"""In-memory state with frozen terminal elapsed times and serialized inference."""

from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock, RLock
from time import perf_counter
from uuid import uuid4

STATES = ("queued", "validating", "reconstructing", "texturing", "ready", "failed")
TRANSITIONS = {
    "validating": {"queued", "failed"},
    "queued": {"reconstructing", "failed"},
    "reconstructing": {"texturing", "failed"},
    "texturing": {"ready", "failed"},
    "ready": set(),
    "failed": set(),
}


def now():
    return datetime.now(timezone.utc).isoformat()


class Jobs:
    def __init__(self):
        self.records = {}
        self.lock = RLock()
        self.worker_lock = Lock()

    def create(self, started=None):
        with self.lock:
            job_id = uuid4().hex
            self.records[job_id] = dict(
                job_id=job_id,
                status="validating",
                stage="validating",
                created_at=now(),
                updated_at=now(),
                elapsed_ms=0,
                error_code=None,
                error_message=None,
                error=None,
                output_metadata=None,
                _start=started if started is not None else perf_counter(),
                _end=None,
                history=["validating"],
            )
            return job_id

    def transition(self, job_id, state, error=None, output=None):
        with self.lock:
            row = self.records[job_id]
            if state not in TRANSITIONS[row["status"]]:
                raise ValueError("invalid job transition")
            row.update(status=state, stage=state, updated_at=now())
            row["history"].append(state)
            if state in ("failed", "ready"):
                row["_end"] = perf_counter()
            if error:
                row.update(
                    error=error,
                    error_code=error["code"],
                    error_message=error["message"],
                    stage=error["stage"],
                )
            if output is not None:
                row["output_metadata"] = deepcopy(output)

    def get(self, job_id):
        with self.lock:
            row = deepcopy(self.records[job_id])
        row["elapsed_ms"] = round(((row["_end"] or perf_counter()) - row["_start"]) * 1000)
        return {k: v for k, v in row.items() if not k.startswith("_")}
