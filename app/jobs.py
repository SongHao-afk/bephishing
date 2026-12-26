"""Bounded in-memory queue for slow full-page scans. Single process by design.

A scan submitted with ``explain`` and finished with usable XAI also gets a Vietnamese explanation, ready with the scan
result, which then carries ``explanation_url``. The RAG service is asked for sources afterwards on its own worker, so it
never delays the scan: until ``status`` is ``completed`` the explanation is there without them. If the RAG service
fails, the explanation stays, with ``sources_status`` ``unavailable``.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .explanation import apply_sign_check, build_explanation, merge_sources, sign_check_request, source_request

log = logging.getLogger(__name__)
SCREENSHOT_KEY = "_screenshot_jpeg"  # same as app.service.SCREENSHOT_KEY
MAX_STORED_SCREENSHOTS = 50  # newest scans keep their screenshot in memory, about 0.1-0.3 MB each


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class QueueFull(Exception):
    pass


class ScanManager:
    def __init__(self, service, capacity: int = 8, ttl_seconds: int = 3600, explainer=None, archive=None):
        self.service = service
        self.archive = archive  # app.archive.DriveArchive, or None: a copy of each finished scan goes to Drive
        self.explainer = explainer  # app.explanation.RagExplainer, or None
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upig_crawl")
        self.explain_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upig_explain")
        self._closed = False

    def submit(self, url: str, explain: bool = False, brand_lookup: bool = True) -> dict:
        with self.lock:
            if self._closed:
                raise RuntimeError("Scan service is stopping")
            self._prune()
            active = sum(j["status"] in ("queued", "running") for j in self.jobs.values())
            if active >= self.capacity:
                raise QueueFull("Too many active scans; retry later")
            job_id = uuid.uuid4().hex
            job = {
                "scan_id": job_id,
                "url": url,
                "status": "queued",
                "created_at": iso_now(),
                "started_at": None,
                "completed_at": None,
                "result": None,
                "error": None,
                "_updated": time.monotonic(),
                "_explain": explain,
            }
            self.jobs[job_id] = job
            self.executor.submit(self._run, job_id, url, explain, brand_lookup)
            return self._public(job)

    def _run(self, job_id: str, url: str, explain: bool = False, brand_lookup: bool = True):
        with self.lock:
            job = self.jobs[job_id]
            job.update(status="running", started_at=iso_now(), _updated=time.monotonic())
        try:
            options = ({'explain': True} if explain else {}) | ({} if brand_lookup else {'brand_lookup': False})
            result = self.service.scan_url(url, **options)
            shot = result.pop(SCREENSHOT_KEY, None) if isinstance(result, dict) else None
            checked = self._check_signs(result, job_id) if explain else result
            explanation, reason = self._build_explanation(checked, job_id) if explain else (None, None)
            with self.lock:
                if shot:
                    job["_screenshot"] = shot
                    result["screenshot_url"] = f"/api/v1/scans/{job_id}/screenshot"
                    self._limit_screenshots()
                ask = explanation is not None and self.explainer is not None and self.explainer.available()
                if explanation:
                    if not ask:
                        explanation["sources_status"] = "unavailable"
                    job["_explanation"] = {"status": "queued" if ask else "completed", "explanation": explanation,
                                           "error": None if ask else "RAG_EXPLAIN_URL is not configured"}
                    result["explanation_url"] = f"/api/v1/scans/{job_id}/explanation"
                elif reason:
                    job["_explanation_reason"] = reason
                job.update(status="completed", result=result, completed_at=iso_now(),
                           _updated=time.monotonic())
            if ask:     # the Drive copy waits for the sources, so it holds the finished explanation
                self.explain_executor.submit(self._add_sources, job_id, explanation, checked, (url, shot))
            elif self.archive is not None:
                self.archive.submit(job_id, url, result, shot, explanation)
        except Exception as exc:
            log.exception("U-PIG scan %s failed", job_id)
            with self.lock:
                job.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:150]}",
                           completed_at=iso_now(), _updated=time.monotonic())

    def _check_signs(self, result, job_id: str):
        """The scan with its keyword signs read again by the RAG service's LLM; unchanged when that is off or fails."""
        if not (self.explainer is not None and self.explainer.available()
                and getattr(self.explainer, "check_enabled", False)):
            return result
        try:
            request = sign_check_request(result or {})
            return apply_sign_check(result, self.explainer.check_signs(request)) if request else result
        except Exception as exc:
            log.warning("No LLM sign check for scan %s: %s", job_id, type(exc).__name__)
            return result

    @staticmethod
    def _build_explanation(result, job_id: str) -> tuple[dict | None, str | None]:
        xai = (result or {}).get("xai") or {}
        if xai.get("status") != "OK":
            return None, f"XAI is not available for this scan ({xai.get('status', 'missing')})"
        try:
            return build_explanation(result), "The scan result has no usable evidence"
        except Exception as exc:
            log.exception("Could not build the explanation for scan %s", job_id)
            return None, f"Could not build the explanation ({type(exc).__name__})"

    def _set_explanation(self, job_id: str, **state):
        with self.lock:
            job = self.jobs.get(job_id)
            if job and "_explanation" in job:
                job["_explanation"].update(state)

    def _add_sources(self, job_id: str, explanation: dict, result: dict | None = None,
                     archive: tuple | None = None):
        """Ask the RAG service for sources; then, if ``archive`` = (url, screenshot) is given, send the Drive copy.
        ``result`` is the scan after the LLM sign check. A page with no sign to source (a benign page) does not call
        the RAG service, but its Drive copy is still sent."""
        try:  # every failure, even in building the request, still ends the explanation and sends the Drive copy
            request = source_request(explanation, job_id, result)
            if request["items"]:
                self._set_explanation(job_id, status="running")
                sources = self.explainer.sources(request)
                self._set_explanation(job_id, status="completed", explanation=merge_sources(explanation, sources))
            else:
                self._set_explanation(job_id, status="completed",
                                      explanation={**explanation, "sources_status": "completed"})
        except Exception as exc:
            log.warning("No sources for the explanation of scan %s: %s", job_id, type(exc).__name__)
            self._set_explanation(job_id, status="completed", error=f"{type(exc).__name__}: {str(exc)[:150]}",
                                  explanation={**explanation, "sources_status": "unavailable"})
        if archive is not None and self.archive is not None:
            url, shot = archive
            with self.lock:
                final = (self.jobs.get(job_id) or {}).get("_explanation", {}).get("explanation") or explanation
            self.archive.submit(job_id, url, result, shot, final)

    def explanation(self, job_id: str) -> dict | None:
        """State of the scan's explanation; None if the scan is unknown or expired."""
        with self.lock:
            self._prune()
            job = self.jobs.get(job_id)
            if job is None:
                return None
            out = {"scan_id": job_id, "status": "unavailable", "explanation": None, "error": None, "reason": None}
            if "_explanation" in job:
                out.update(job["_explanation"])
            elif not job.get("_explain"):
                out["reason"] = 'The scan was submitted without "explain": true'
            elif job["status"] in ("queued", "running"):
                out["status"] = "queued"
                out["reason"] = "The scan is still running"
            else:
                out["reason"] = job.get("_explanation_reason") or job.get("error")
            return out

    def get(self, job_id: str) -> dict | None:
        with self.lock:
            self._prune()
            job = self.jobs.get(job_id)
            return self._public(job) if job else None

    def screenshot(self, job_id: str) -> bytes | None:
        """JPEG the crawler captured for this scan; None if there was none or it has expired."""
        with self.lock:
            self._prune()
            job = self.jobs.get(job_id)
            return job.get("_screenshot") if job else None

    def _limit_screenshots(self):
        with_shot = [j for j in self.jobs.values() if "_screenshot" in j]  # dict order = submit order
        for old in with_shot[:max(0, len(with_shot) - MAX_STORED_SCREENSHOTS)]:
            del old["_screenshot"]

    def counts(self) -> dict[str, int]:
        with self.lock:
            self._prune()
            active = sum(j["status"] in ("queued", "running") for j in self.jobs.values())
            return {"active": active, "capacity": self.capacity}

    def _prune(self):
        now = time.monotonic()
        for k in list(self.jobs):
            j = self.jobs[k]
            if j["status"] in ("completed", "failed") and now - j["_updated"] > self.ttl_seconds:
                del self.jobs[k]

    @staticmethod
    def _public(job: dict) -> dict:
        return {k: v for k, v in job.items() if not k.startswith("_")}

    def close(self):
        with self.lock:
            self._closed = True
        # Let completed current requests finish, but do not block shutdown indefinitely.
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.explain_executor.shutdown(wait=False, cancel_futures=True)
