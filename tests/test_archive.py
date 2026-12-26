"""Copy of each finished scan in Google Drive (through the Apps Script web app)."""
import base64
import json
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock

from app import jobs
import pytest
from fastapi.testclient import TestClient

from app.archive import ArchiveError, DriveArchive, data_text, folder_name, result_files
from app.config import Settings

NOW = datetime(2026, 12, 19, 4, 5, 6, tzinfo=timezone.utc)
RESULT = {
    "model": "v10", "prediction": "PHISHING", "phishing_probability": 0.91, "threshold": 0.5,
    "final_url": "https://pay.example.com/login",
    "features_used": {"url": True, "html": True, "screenshot": False}, "html_status": "OK",
    "xai": {"status": "OK", "nodes": list(range(500))},
    "brand_analysis": {"status": "SUSPECTED_IMPERSONATION", "brand_name": "PayPal\nInc", "official_domains": ["paypal.com"],
                       "logos": [{"data_uri": "data:image/png;base64,AAAA"}],
                       "bkb": {"status": "IN_BKB", "brand_id": "lookup:Q483959", "brand_name": "PayPal", "matched_by": "name"}},
}
EXPLANATION = {"headline": "Nhiều khả năng là trang lừa đảo", "summary": "Mức nghi ngờ: cao.",
               "reasons": [{"title": "Đòi mật khẩu", "seen": "Trang viết: “Đăng nhập”"}], "facts": [], "advice": ["Đừng nhập."]}


def answer(data, status=200):
    response = MagicMock(status_code=status)
    response.json.return_value = data
    response.raise_for_status.side_effect = None if status < 400 else RuntimeError("http")
    return response


def archive(session, **settings):
    values = {"drive_archive_url": "https://script.google.com/macros/s/abc/exec", "drive_archive_token": "tok", "drive_archive_index": "", **settings}
    return DriveArchive(Settings(**values), session=session)


def wait(a, total):
    deadline = time.time() + 5
    while a.saved + a.failed < total and time.time() < deadline:
        time.sleep(.01)


def test_folder_name_and_text():
    assert folder_name("1a2b3c4d5e6f", "https://Pay.Example.com/x?y=1", RESULT, NOW) == "20261219_040506_pay.example.com_PHISHING_1a2b3c4d"
    assert folder_name("1a2b3c4d", "https://[::1]/", {}, NOW).endswith("___1_UNKNOWN_1a2b3c4d")
    text = data_text("1a2b3c4d5e6f", "https://pay.example.com/login", RESULT, EXPLANATION, NOW)
    for line in ("scan_id: 1a2b3c4d5e6f", "scanned_at_utc: 2026-12-19 04:05:06", "url: https://pay.example.com/login",
                 "prediction: PHISHING", "phishing_probability: 0.91", "model: v10", "inputs_used: url, html",
                 "brand_name: PayPal Inc", "official_domains: paypal.com", "bkb_status: IN_BKB", "bkb_brand_id: lookup:Q483959",
                 "headline: Nhiều khả năng là trang lừa đảo", "reason: Đòi mật khẩu | Trang viết: “Đăng nhập”", "advice: Đừng nhập."):
        assert line in text.splitlines(), line
    stored = json.loads(text.split("[result_json]\n", 1)[1])
    assert "xai" not in stored and "logos" not in stored["brand_analysis"] and stored["prediction"] == "PHISHING"
    assert "[explanation]" not in data_text("x", "https://a.b/", {"prediction": "BENIGN"}, None, NOW)


def test_upload():
    session = MagicMock()
    session.post.return_value = answer({"ok": True, "folder_url": "https://drive.google.com/x"})
    a = archive(session)
    assert a.available()
    a.submit("1a2b3c4d5e6f", "https://pay.example.com/login", RESULT, b"\xff\xd8jpeg", EXPLANATION)
    wait(a, 1)
    assert a.stats() == {"enabled": True, "saved": 1, "failed": 0, "last_error": None, "readable": 0}
    call = session.post.call_args
    assert call.args[0] == "https://script.google.com/macros/s/abc/exec" and call.kwargs["timeout"] == 60
    body = call.kwargs["json"]
    assert body["token"] == "tok" and body["folder"].endswith("_pay.example.com_PHISHING_1a2b3c4d")
    assert [f["name"] for f in body["files"]] == ["data.txt", "result.json", "logo_1.png", "screenshot.jpg"]
    assert "prediction: PHISHING" in body["files"][0]["text"] and base64.b64decode(body["files"][3]["base64"]) == b"\xff\xd8jpeg"
    a.submit("2", "https://a.example/", {"prediction": "BENIGN"})            # no screenshot: only the text file
    wait(a, 2)
    assert [f["name"] for f in session.post.call_args.kwargs["json"]["files"]] == ["data.txt", "result.json"]
    a.close()


def test_failures_are_counted_and_do_not_raise():
    session = MagicMock()
    session.post.side_effect = [answer({"ok": False, "error": "bad token"}), answer({}, 500), RuntimeError("https://secret-url")]
    a = archive(session)
    for i in range(3):
        a.submit(str(i), "https://a.example/", {"prediction": "BENIGN"})
    wait(a, 3)
    assert (a.saved, a.failed) == (0, 3) and "secret-url" not in (a.last_error or "")
    a.submit("x", "https://a.example/", "not a dict")                            # ignored
    assert a.failed == 3


def test_disabled_without_an_https_url():
    for url in ("", "http://script.google.com/x", "ftp://x", "https://user:pw@host/x", "not a url"):
        a = archive(MagicMock(), drive_archive_url=url)
        assert not a.available() and a.stats()["enabled"] is False
        a.submit("1", "https://a.example/", RESULT)                              # no worker, no error
    assert "tok" not in repr(Settings(drive_archive_token="tok", drive_archive_url="https://x/secret"))


def test_scan_manager_archives_each_finished_scan():
    service, store = MagicMock(), MagicMock()
    service.scan_url.return_value = {"prediction": "BENIGN", jobs.SCREENSHOT_KEY: b"jpg"}
    manager = jobs.ScanManager(service, archive=store)
    job = manager.submit("https://a.example/")
    deadline = time.time() + 5
    while manager.jobs[job["scan_id"]]["status"] != "completed" and time.time() < deadline:
        time.sleep(.01)
    args = store.submit.call_args.args
    assert args[0] == job["scan_id"] and args[1] == "https://a.example/" and args[2]["prediction"] == "BENIGN" and args[3] == b"jpg"
    service.scan_url.side_effect = RuntimeError("boom")                         # a failed scan is not archived
    failed = manager.submit("https://b.example/")
    while manager.jobs[failed["scan_id"]]["status"] != "failed" and time.time() < deadline:
        time.sleep(.01)
    assert store.submit.call_count == 1
    manager.close()


PNG = base64.b64encode(b"\x89PNG-logo").decode()
SHOT = b"\xff\xd8\xff-jpeg"
BRANDED = {**RESULT, "screenshot_url": "/api/v1/scans/x/screenshot", "explanation_url": "/api/v1/scans/x/explanation",
           "brand_analysis": {**RESULT["brand_analysis"], "logos": [
               {"url": "https://paypal.com/logo.png", "verified": True, "data_uri": f"data:image/png;base64,{PNG}", "content_type": "image/png"},
               {"url": "https://paypal.com/only-a-link.svg", "verified": False},
               {"data_uri": "data:image/svg+xml;base64,AAAA"}]}}          # not a raster image, no link: dropped


def test_result_files_keep_the_logos_as_files():
    files = result_files("1a2b", "https://pay.example.com/login", BRANDED, EXPLANATION, True, NOW)
    assert [f["name"] for f in files] == ["result.json", "logo_1.png"] and files[1] == {"name": "logo_1.png", "mime": "image/png", "base64": PNG}
    stored = json.loads(files[0]["text"])
    assert stored["scan_id"] == "1a2b" and stored["scanned_at"] == "2026-12-19T04:05:06Z" and stored["screenshot"] is True
    assert stored["explanation"]["headline"] == EXPLANATION["headline"]
    assert not {"xai", "screenshot_url", "explanation_url"} & set(stored["result"])
    assert stored["result"]["brand_analysis"]["logos"] == [
        {"url": "https://paypal.com/logo.png", "verified": True, "file": "logo_1.png", "content_type": "image/png"},
        {"url": "https://paypal.com/only-a-link.svg", "verified": False}]
    assert "data_uri" in BRANDED["brand_analysis"]["logos"][0]                # the scan result itself is untouched


def drive_answer(files):
    return answer({"ok": True, "files": [{"name": f["name"], "mime": f["mime"],
                                           "base64": f.get("base64") or base64.b64encode(f["text"].encode()).decode()} for f in files]})


def test_read_back_from_drive(tmp_path):
    index = tmp_path / "sub" / "index.json"
    session = MagicMock()
    session.post.return_value = answer({"ok": True, "folder_id": "folder_ABC-1234567"})
    a = archive(session, drive_archive_index=str(index))
    assert a.read("1a2b3c4d5e6f") is None and not a.archived("1a2b3c4d5e6f")       # not archived yet: Drive is not asked
    a.submit("1a2b3c4d5e6f", "https://pay.example.com/login", BRANDED, SHOT, EXPLANATION)
    wait(a, 1)
    assert a.archived("1a2b3c4d5e6f") and a.stats()["readable"] == 1 and json.loads(index.read_text()) == {"1a2b3c4d5e6f": "folder_ABC-1234567"}
    session.get.return_value = drive_answer(session.post.call_args.kwargs["json"]["files"])
    out = a.read("1a2b3c4d5e6f")
    call = session.get.call_args
    assert call.args[0].endswith("/exec") and call.kwargs["params"] == {"action": "read", "token": "tok", "folder_id": "folder_ABC-1234567"}
    assert out["scan_id"] == "1a2b3c4d5e6f" and out["url"] == "https://pay.example.com/login" and out["scanned_at"].endswith("Z")
    assert out["result"]["prediction"] == "PHISHING" and "xai" not in out["result"]
    assert out["result"]["brand_analysis"]["logos"] == [
        {"url": "https://paypal.com/logo.png", "verified": True, "content_type": "image/png", "data_uri": f"data:image/png;base64,{PNG}"},
        {"url": "https://paypal.com/only-a-link.svg", "verified": False}]
    assert out["explanation"]["headline"] == EXPLANATION["headline"]
    assert out["screenshot"] == "data:image/jpeg;base64," + base64.b64encode(SHOT).decode()
    assert a.read("1a2b3c4d5e6f") is out and session.get.call_count == 1                 # second time from memory
    a.close()
    again = archive(MagicMock(), drive_archive_index=str(index))                         # after a restart: the index file
    assert again.archived("1a2b3c4d5e6f")
    again.close()


def test_read_failures_are_explained_without_secrets(tmp_path):
    session = MagicMock()
    session.post.return_value = answer({"ok": True, "folder_id": "folder_ABC-1234567"})
    a = archive(session, drive_archive_index=str(tmp_path / "i.json"))
    a.submit("1a2b", "https://a.example/", {"prediction": "BENIGN"})
    wait(a, 1)
    files = session.post.call_args.kwargs["json"]["files"]
    other = [{**files[1], "text": files[1]["text"].replace('"1a2b"', '"ffff"')}]
    for reply, expected in ((RuntimeError("https://x/exec?token=tok"), "did not answer"),
                            (answer({"ok": False, "error": "bad token"}), "bad token"),
                            (answer({"ok": True, "service": "upig-drive-archive"}), "older version"),       # script not redeployed
                            (drive_answer([files[0]]), "no result.json"),                                  # folder of an older scan
                            (drive_answer(other), "not readable")):                                        # another scan's file
        session.get.side_effect = [reply]
        with pytest.raises(ArchiveError) as error:
            a.read("1a2b")
        assert expected in str(error.value) and "tok" not in str(error.value).replace("token", "")
    session.post.return_value = answer({"ok": True, "folder_id": "../bad id"})           # a folder id that is not one
    a.submit("2", "https://a.example/", {"prediction": "BENIGN"})
    wait(a, 2)
    assert not a.archived("2")
    a.close()


def test_archive_waits_for_the_explanation_sources():
    service, store, explainer = MagicMock(), MagicMock(), MagicMock()
    service.scan_url.return_value = {"prediction": "PHISHING", "xai": {"status": "OK"}, jobs.SCREENSHOT_KEY: b"jpg"}
    explainer.available.return_value = True
    explainer.sources.side_effect = RuntimeError("rag down")
    manager = jobs.ScanManager(service, archive=store, explainer=explainer)
    built = {"headline": "h", "reasons": [], "facts": [], "advice": []}
    manager._build_explanation = lambda result, job_id: (dict(built), None)
    job = manager.submit("https://a.example/", explain=True)
    deadline = time.time() + 5
    while not store.submit.call_count and time.time() < deadline:
        time.sleep(.01)
    args = store.submit.call_args.args
    assert args[0] == job["scan_id"] and args[3] == b"jpg" and args[4]["sources_status"] == "unavailable"     # the settled explanation
    assert args[1] == "https://a.example/" and args[2]["prediction"] == "PHISHING"
    assert store.submit.call_count == 1
    manager.close()


def test_archive_endpoint(tmp_path, monkeypatch):
    from app.main import create_app
    base = dict(models_dir=tmp_path / "missing", api_key="k", enable_browser=False, enable_requests=False, drive_archive_index="")
    scan_id, key = "0123456789abcdef0123456789abcdef", {"X-API-Key": "k"}
    with TestClient(create_app(Settings(**base))) as c:
        assert c.get(f"/api/v1/scans/{scan_id}/archive", headers=key).status_code == 503        # no Drive archive configured
    stored = {"scan_id": scan_id, "url": "https://a.example/", "scanned_at": "2026-12-19T04:05:06Z",
              "result": {"prediction": "BENIGN"}, "explanation": None, "screenshot": None}
    replies = iter([stored, None, ArchiveError("Google Drive did not answer (Timeout)")])

    def read(self, job_id):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(DriveArchive, "read", read)
    with TestClient(create_app(Settings(**base, drive_archive_url="https://script.google.com/macros/s/abc/exec"))) as c:
        assert c.get(f"/api/v1/scans/{scan_id}/archive").status_code in (401, 403)
        assert c.get("/api/v1/scans/not-an-id/archive", headers=key).status_code == 404
        assert c.get(f"/api/v1/scans/{scan_id}/archive", headers=key).json() == stored
        assert c.get(f"/api/v1/scans/{scan_id}/archive", headers=key).status_code == 404
        answer_ = c.get(f"/api/v1/scans/{scan_id}/archive", headers=key)
        assert answer_.status_code == 502 and "did not answer" in answer_.json()["detail"]
