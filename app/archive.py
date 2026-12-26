"""Keeps a copy of every finished scan in a Google Drive folder: one sub-folder per scan with ``data.txt``
(the detection result, for people), ``result.json`` (the same for programs, with the explanation),
``screenshot.jpg`` (when the crawler captured one) and the brand logos (``logo_1.png`` ...).

A scan can be read back from its folder (``DriveArchive.read``), so the web app can show an old scan in full after
this backend dropped it from memory. The Drive folder of each scan is remembered in a small JSON file
(``DRIVE_ARCHIVE_INDEX``); scans archived before that file existed cannot be read back.

Drive is reached through a small Google Apps Script web app that the Drive folder's owner deploys once
(``tools/drive_archive.gs``): it receives one JSON POST per scan and creates the folder and its files with the
owner's own Drive access, so this backend holds no Google credentials, only the web app's URL and a shared token
(``DRIVE_ARCHIVE_URL``, ``DRIVE_ARCHIVE_TOKEN``). Uploads run on their own worker thread and never delay or fail a
scan; a failed upload is logged and dropped.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlsplit

import requests

from .config import Settings

log = logging.getLogger(__name__)
MAX_WAITING = 50                      # uploads waiting for the worker; newer scans are skipped beyond this
MAX_SCREENSHOT_BYTES = 8 * 1024 * 1024
MAX_LOGOS = 3
MAX_LOGO_BYTES = 128 * 1024           # same bound as app.brand_lookup
MAX_RESULT_BYTES = 2 * 1024 * 1024
MAX_INDEXED = 5000                    # scans whose Drive folder is remembered; the oldest are forgotten first
MAX_CACHED = 16                       # scans read back from Drive and kept in memory
LOGO_TYPES = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}


class ArchiveError(Exception):
    """A scan could not be read back from Drive; the text is safe to show (no URL, no token)."""


def folder_name(job_id: str, url: str, result: dict, now: datetime | None = None) -> str:
    """20261219_114502_example.com_PHISHING_1a2b3c4d: sorts by time, readable, unique."""
    host = re.sub(r"[^a-z0-9.-]", "_", (urlsplit(url).hostname or "unknown").lower())[:60]
    label = result.get("prediction") if result.get("prediction") in ("PHISHING", "BENIGN") else "UNKNOWN"
    return f"{(now or datetime.now(timezone.utc)).strftime('%Y%m%d_%H%M%S')}_{host}_{label}_{job_id[:8]}"


def _line(label: str, value) -> str | None:
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    return f"{label}: {' '.join(str(value).split())}"          # one line each, whatever the page put in it


def data_text(job_id: str, url: str, result: dict, explanation: dict | None = None,
              now: datetime | None = None) -> str:
    """The detection data as readable lines, then the full result as JSON (without the bulky XAI arrays)."""
    brand = result.get("brand_analysis") if isinstance(result.get("brand_analysis"), dict) else {}
    bkb = brand.get("bkb") if isinstance(brand.get("bkb"), dict) else {}
    used = result.get("features_used") if isinstance(result.get("features_used"), dict) else {}
    lines = [
        _line("scan_id", job_id),
        _line("scanned_at_utc", (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M:%S")),
        _line("url", url),
        _line("final_url", result.get("final_url")),
        "",
        "[detection]",
        _line("prediction", result.get("prediction")),
        _line("phishing_probability", result.get("phishing_probability")),
        _line("threshold", result.get("threshold")),
        _line("model", result.get("model") or result.get("architecture")),
        _line("inputs_used", [name for name, on in used.items() if on]),
        _line("html_status", result.get("html_status")),
        _line("screenshot_status", result.get("screenshot_status")),
        _line("http_status", result.get("http_status")),
        "",
        "[brand]",
        _line("brand_status", brand.get("status")),
        _line("brand_name", brand.get("brand_name")),
        _line("organization", brand.get("organization")),
        _line("aliases", brand.get("aliases")),
        _line("official_domains", brand.get("official_domains")),
        _line("registered_domain", brand.get("registered_domain")),
        _line("domain_in_official_list", brand.get("domain_in_official_list")),
        _line("bkb_status", bkb.get("status")),
        _line("bkb_brand_id", bkb.get("brand_id")),
        _line("bkb_brand_name", bkb.get("brand_name")),
        _line("bkb_matched_by", bkb.get("matched_by")),
        _line("bkb_proposal_id", bkb.get("proposal_id")),
    ]
    if explanation:
        lines += ["", "[explanation]", _line("headline", explanation.get("headline")),
                  _line("summary", explanation.get("summary"))]
        for key in ("reasons", "facts"):
            lines += [_line(key[:-1], f"{e.get('title')}" + (f" | {e['seen']}" if e.get("seen") else ""))
                      for e in explanation.get(key) or [] if isinstance(e, dict)]
        lines += [_line("advice", item) for item in explanation.get("advice") or []]
    slim = {k: v for k, v in result.items() if k != "xai"}
    if isinstance(slim.get("brand_analysis"), dict):          # logos are images inside the JSON: not text data
        slim["brand_analysis"] = {k: v for k, v in slim["brand_analysis"].items() if k != "logos"}
    text = "\n".join(line for line in lines if line is not None)
    return text + "\n\n[result_json]\n" + json.dumps(slim, ensure_ascii=False, indent=1, default=str) + "\n"


def _logo_bytes(logo) -> tuple[str, bytes] | None:
    """(content type, image bytes) of a logo that carries its image, else None."""
    uri = logo.get("data_uri") if isinstance(logo, dict) else None
    match = re.fullmatch(r"data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=]+)", uri) if isinstance(uri, str) else None
    if not match:
        return None
    try:
        data = base64.b64decode(match[2], validate=True)
    except ValueError:
        return None
    return (match[1], data) if 0 < len(data) <= MAX_LOGO_BYTES else None


def result_files(job_id: str, url: str, result: dict, explanation: dict | None = None,
                 screenshot: bool = False, now: datetime | None = None) -> list[dict]:
    """result.json and the logo images: what read() needs to give the scan back. The logo images leave the JSON
    and become files; each logo entry keeps the name of its file."""
    slim = {k: v for k, v in result.items() if k not in ("xai", "screenshot_url", "explanation_url")}
    files = []
    brand = slim.get("brand_analysis")
    if isinstance(brand, dict):
        logos = []
        for logo in (brand.get("logos") if isinstance(brand.get("logos"), list) else [])[:MAX_LOGOS]:
            if not isinstance(logo, dict):
                continue
            entry = {k: v for k, v in logo.items() if k not in ("data_uri", "content_type")}
            image = _logo_bytes(logo)
            if image:
                entry["file"] = f"logo_{len(files) + 1}.{LOGO_TYPES[image[0]]}"
                entry["content_type"] = image[0]
                files.append({"name": entry["file"], "mime": image[0], "base64": base64.b64encode(image[1]).decode()})
            if "file" in entry or "url" in entry:
                logos.append(entry)
        slim["brand_analysis"] = {**brand, "logos": logos}
    stored = {"version": 1, "scan_id": job_id, "url": url,
              "scanned_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "screenshot": bool(screenshot), "result": slim, "explanation": explanation}
    return [{"name": "result.json", "mime": "text/plain", "text": json.dumps(stored, ensure_ascii=False, default=str)}] + files


class DriveArchive:
    def __init__(self, config: Settings, session=None):
        url = (config.drive_archive_url or "").strip()
        parts = urlsplit(url)
        if url and not (parts.scheme == "https" and parts.hostname and not parts.username):
            log.warning("DRIVE_ARCHIVE_URL is not an https URL; scans are not archived")
            url = ""
        self.url = url
        self.token = config.drive_archive_token
        self.timeout = config.drive_archive_timeout_seconds
        self._session = session
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upig_archive") if url else None
        self._waiting = 0
        self._lock = threading.Lock()
        self.saved = 0
        self.failed = 0
        self.last_error: str | None = None
        self.index_path = (getattr(config, "drive_archive_index", "") or "").strip()
        self._index: OrderedDict[str, str] = OrderedDict()          # scan id -> id of its Drive folder
        self._cache: OrderedDict[str, dict] = OrderedDict()
        if url and self.index_path:
            try:
                with open(self.index_path, encoding="utf-8") as handle:
                    saved = json.load(handle)
                if isinstance(saved, dict):
                    self._index.update((k, v) for k, v in saved.items() if isinstance(k, str) and isinstance(v, str))
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as exc:
                log.warning("Drive archive index could not be read (%s); older scans cannot be read back", type(exc).__name__)

    def available(self) -> bool:
        return bool(self.url)

    def stats(self) -> dict:
        return {"enabled": self.available(), "saved": self.saved, "failed": self.failed, "last_error": self.last_error,
                "readable": len(self._index)}

    def _remember(self, job_id: str, folder_id) -> None:
        """Keep the scan's Drive folder id (in memory and in the index file) so it can be read back."""
        if not isinstance(folder_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{10,100}", folder_id):
            return
        with self._lock:
            self._index[job_id] = folder_id
            self._index.move_to_end(job_id)
            while len(self._index) > MAX_INDEXED:
                self._index.popitem(last=False)
            snapshot = dict(self._index)
        if not self.index_path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.index_path)), exist_ok=True)
            temporary = f"{self.index_path}.tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(snapshot, handle)
            os.replace(temporary, self.index_path)
        except OSError as exc:
            log.warning("Drive archive index could not be written (%s)", type(exc).__name__)

    def archived(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._index

    def read(self, job_id: str) -> dict | None:
        """The archived scan: {scan_id, url, scanned_at, result, explanation, screenshot}. result.brand_analysis.logos
        carry their image again (data_uri) and screenshot is a data URI or None. None when this scan has no known
        Drive folder; ArchiveError when Drive cannot give it back."""
        with self._lock:
            folder_id = self._index.get(job_id)
            cached = self._cache.get(job_id)
        if not self.url or folder_id is None:
            return None
        if cached is not None:
            return cached
        try:
            get = (self._session or requests).get
            response = get(self.url, params={"action": "read", "token": self.token, "folder_id": folder_id}, timeout=self.timeout)
            response.raise_for_status()
            answer = response.json()
        except Exception as exc:                # the text of the exception can hold the URL and the token
            raise ArchiveError(f"Google Drive did not answer ({type(exc).__name__})") from None
        if not isinstance(answer, dict) or answer.get("ok") is not True:
            raise ArchiveError("Google Drive refused the request: " + str(answer.get("error") if isinstance(answer, dict) else "unexpected answer")[:120])
        if not isinstance(answer.get("files"), list):
            raise ArchiveError("The Apps Script web app is an older version without the read function: deploy the new tools/drive_archive.gs")
        files = {}
        for item in answer["files"][:12]:
            if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("base64"), str):
                try:
                    files[item["name"]] = base64.b64decode(item["base64"], validate=True)
                except ValueError:
                    continue
        raw = files.get("result.json")
        if raw is None or len(raw) > MAX_RESULT_BYTES:
            raise ArchiveError("This scan was archived before scans could be read back (its folder has no result.json)")
        try:
            stored = json.loads(raw.decode("utf-8"))
            result = stored["result"]
            if not isinstance(result, dict) or stored.get("scan_id") != job_id:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise ArchiveError("The archived result.json is not readable") from None
        brand = result.get("brand_analysis")
        if isinstance(brand, dict) and isinstance(brand.get("logos"), list):
            logos = []
            for logo in brand["logos"][:MAX_LOGOS]:
                if not isinstance(logo, dict):
                    continue
                entry = {k: v for k, v in logo.items() if k != "file"}
                data, kind = files.get(logo.get("file")) if isinstance(logo.get("file"), str) else None, logo.get("content_type")
                if data and kind in LOGO_TYPES and len(data) <= MAX_LOGO_BYTES:
                    entry["data_uri"] = f"data:{kind};base64,{base64.b64encode(data).decode()}"
                else:
                    entry.pop("content_type", None)
                if "data_uri" in entry or "url" in entry:
                    logos.append(entry)
            brand["logos"] = logos
        shot = files.get("screenshot.jpg")
        out = {"scan_id": job_id, "url": stored.get("url") if isinstance(stored.get("url"), str) else None,
               "scanned_at": stored.get("scanned_at") if isinstance(stored.get("scanned_at"), str) else None,
               "result": result, "explanation": stored.get("explanation") if isinstance(stored.get("explanation"), dict) else None,
               "screenshot": f"data:image/jpeg;base64,{base64.b64encode(shot).decode()}"
               if shot and shot[:3] == b"\xff\xd8\xff" and len(shot) <= MAX_SCREENSHOT_BYTES else None}
        with self._lock:
            self._cache[job_id] = out
            while len(self._cache) > MAX_CACHED:
                self._cache.popitem(last=False)
        return out

    def submit(self, job_id: str, url: str, result: dict, screenshot: bytes | None = None,
               explanation: dict | None = None):
        """Queue one finished scan. Returns at once; never raises."""
        if not self._executor or not isinstance(result, dict):
            return
        try:
            now = datetime.now(timezone.utc)
            keep_shot = bool(screenshot) and len(screenshot) <= MAX_SCREENSHOT_BYTES
            payload = {"token": self.token, "folder": folder_name(job_id, url, result, now), "files": [
                {"name": "data.txt", "mime": "text/plain", "text": data_text(job_id, url, result, explanation, now)},
                *result_files(job_id, url, result, explanation, keep_shot, now)]}
            if keep_shot:
                payload["files"].append({"name": "screenshot.jpg", "mime": "image/jpeg",
                                         "base64": base64.b64encode(screenshot).decode()})
            with self._lock:
                if self._waiting >= MAX_WAITING:
                    self.failed += 1
                    self.last_error = "too many uploads waiting"
                    return
                self._waiting += 1
            self._executor.submit(self._upload, payload, job_id)
        except Exception as exc:          # the archive must never break a scan
            log.warning("Scan %s was not archived (%s)", job_id, type(exc).__name__)

    def _upload(self, payload: dict, job_id: str | None = None):
        try:
            post = (self._session or requests).post
            # Apps Script answers a POST with a redirect to the result; requests follows it.
            response = post(self.url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            answer = response.json()
            if not isinstance(answer, dict) or answer.get("ok") is not True:
                raise ValueError(str(answer.get("error") if isinstance(answer, dict) else "unexpected answer")[:120])
            if job_id:
                self._remember(job_id, answer.get("folder_id"))
            with self._lock:
                self.saved += 1
            log.info("Scan archived to Drive: %s", payload["folder"])
        except Exception as exc:
            # Exception text can hold the web app URL: keep only its type, and the script's own short message.
            reason = f"{type(exc).__name__}" + (f": {exc}" if isinstance(exc, ValueError) else "")
            with self._lock:
                self.failed += 1
                self.last_error = reason
            log.warning("Drive archive failed for %s (%s)", payload["folder"], reason)
        finally:
            with self._lock:
                self._waiting -= 1

    def close(self):
        if self._executor:
            self._executor.shutdown(wait=False, cancel_futures=True)
