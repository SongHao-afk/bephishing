import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.concepts import BY_CODE
from app.explanation import (RagExplainer, apply_sign_check, build_explanation, clean_sign_check, clean_sources,
                             merge_sources, sign_check_request, source_request)
from app.main import create_app


def sign(code, effect, used=False, pieces=(), counted=False, side="risk", without=0.4):
    return {"code": code, "side": side, "title": code, "effect": effect, "logit_without": 0.0,
            "probability_without": without, "used": used, "counted": counted, "pieces": list(pieces)}


def piece(kind, text):
    return {"kind": kind, "text": text, "ig": 1.0}


def xai(*signs, title="Trang thử", **kw):
    data = {"status": "OK", "decision": {"visual_cap_logit": 0.0},
            "nodes": [{"node": "HOST", "shapley": 1.43, "probability_without_node": 0.37},
                      {"node": "PATH", "shapley": 0.4, "probability_without_node": 0.51},
                      {"node": "HTML", "shapley": 0.5, "probability_without_node": 0.42},
                      {"node": "IMAGE", "shapley": 5.0, "probability_without_node": 0.77}],
            "signs": {"status": "OK", "title": title, "signs": list(signs), "logit": 1.0,
                      "probability_without_signs": 0.05}}
    data.update(kw)
    return data


def scan_result(*signs, label="BENIGN", p=0.00000573, **kw):
    data = {"url": "https://sv.dut.udn.vn/PageDangNhap.aspx?token=secret", "prediction": label,
            "phishing_probability": p, "threshold": 0.11, "mode": "full",
            "features_used": {"url": True, "html": True, "screenshot": True},
            "final_url": "https://sv.dut.udn.vn/PageDangNhap.aspx?token=secret", "xai": xai(*signs)}
    data.update(kw)
    return data


CRYPTO = (sign("odd_tld", 1.63, True, [piece("host", "best")]),
          sign("investment", 1.2, True, [piece("body", "Returns shown are from virtual\u202e money.")]),
          sign("messaging", -1.1, False, [piece("link", "https://t.me/trade_bot?start=abc"), piece("body", "Open Telegram")]))


def codes(entries):
    return [e["code"] for e in entries]


def test_phishing_reasons_are_the_measured_signs_and_the_rest_is_description():
    e = build_explanation(scan_result(*CRYPTO, label="PHISHING", p=0.48))
    assert e["level"] == "medium" and e["headline"] == "Trang này đáng nghi" and "trung bình" in e["summary"]
    assert e["page"] == {"address": "sv.dut.udn.vn/PageDangNhap.aspx", "title": "Trang thử"}  # no query string
    assert codes(e["reasons"]) == ["odd_tld", "investment"] and codes(e["facts"]) == ["messaging"]
    tld, invest = e["reasons"]
    assert tld["seen"] == "Đuôi tên miền: .best" and tld["influence"] == "medium"
    assert "10.000 tên miền .best" in tld["source"]["text"] and "707" in tld["source"]["text"]
    assert invest["seen"] == "Trang viết: “Returns shown are from virtual money.”"  # direction override removed
    (chat,) = e["facts"]
    assert chat["seen"] == "Đường dẫn tới: t.me/trade_bot" and chat["influence"] is None
    assert any("Không nạp tiền" in a for a in e["advice"]) and e["if_harmed"]
    labels = [t["label"] for t in e["technical"]]
    assert labels[0] == "Điểm nghi ngờ của mô hình" and "Thử bỏ tất cả dấu hiệu trên" in labels
    everything = str({k: v for k, v in e.items() if k != "technical"})
    for jargon in ("Shapley", "logit", "IG", "entropy", "HTML", "HTTPS"):
        assert jargon not in everything


def test_a_borrowed_brand_is_always_shown_but_not_as_a_reason():
    brand = sign("brand_mismatch", 0.04, False, [piece("title", "Vietcombank - Xác minh"), piece("host", "vietcombank")])
    host = sign("free_hosting", 0.1, False, [piece("host", "vercel.app")])
    e = build_explanation(scan_result(*CRYPTO, host, brand, label="PHISHING", p=0.9))
    assert codes(e["facts"]) == ["brand_mismatch", "messaging"] and "brand_mismatch" not in codes(e["reasons"])
    assert e["facts"][0]["seen"] == "Trang viết: “Vietcombank - Xác minh”" and e["facts"][0]["influence"] is None
    assert "brand_mismatch" not in codes(build_explanation(scan_result(brand))["facts"])


def test_phishing_without_a_readable_sign_says_so():
    e = build_explanation(scan_result(label="PHISHING", p=0.95))
    assert e["level"] == "high" and e["reasons"] == e["facts"] == []
    assert "địa chỉ trang" in e["summary"] and "báo nhầm" in e["summary"]  # IMAGE is larger but does not count
    assert len(e["advice"]) == 2
    only_address = build_explanation(scan_result(CRYPTO[0], label="PHISHING", p=0.95))
    assert "Lý do nằm ở địa chỉ trang" in only_address["summary"]
    blind = scan_result(CRYPTO[0], label="PHISHING", p=0.95, features_used={"url": True, "html": False})
    assert "không đọc được nội dung trang" in build_explanation(blind)["summary"]
    assert "chưa thấy trang đòi" not in build_explanation(blind)["summary"]


def test_benign_page_with_a_login_box():
    signs = (sign("vn_domain", -1.2, True, [piece("host", "vn")], side="trust"),
             sign("credentials", -0.05, False, [piece("input", "password pw")], counted=True),
             sign("investment", -2.0, True, [piece("body", "Chính sách đầu tư")]))
    e = build_explanation(scan_result(*signs))
    assert e["level"] == "low" and e["headline"] == "Chưa thấy dấu hiệu lừa đảo" and e["if_harmed"] is None
    assert codes(e["reasons"]) == ["vn_domain"]  # an ordinary mention of "đầu tư" is neither a reason nor a warning
    (login,) = e["facts"]
    assert login["title"] == "Có ô đăng nhập" and login["seen"] is None
    assert e["advice"][0] == "Chỉ nhập mật khẩu khi thanh địa chỉ ghi đúng sv.dut.udn.vn."
    assert e["summary"] == "Hiện tại hệ thống chưa phát hiện bất kỳ dấu hiệu đáng ngờ nào trên trang sv.dut.udn.vn."
    near = build_explanation(scan_result(p=0.09))
    assert near["headline"].endswith("nên cẩn thận") and near["reasons"] == []


URL_ONLY = {"url": True, "html": False, "screenshot": False}


@pytest.mark.parametrize("status, why", [
    ("BOT_CHALLENGE", "chống robot"), ("HTTP_403_BLOCKED", "chống robot"),
    ("REQUEST_TIMEOUT", "quá lâu"), ("HTTP_404", "báo lỗi"),
    ("NOT_REQUESTED", "chỉ gửi địa chỉ"), (None, "không tải được trang")])
def test_benign_from_the_address_alone_says_it_is_not_enough(status, why):
    # e.g. exazmks.com behind a Cloudflare warning page: no HTML, no screenshot, scored by its address.
    trust = sign("public_org", -1.0, True, [piece("host", "org")], side="trust")
    e = build_explanation(scan_result(trust, url="https://exazmks.com/", final_url=None, mode="url",
                                      features_used=URL_ONLY, html_status=status, p=0.01))
    assert e["level"] == "medium" and e["headline"] == "Chưa đủ thông tin để kết luận"
    assert "exazmks.com" in e["summary"] and why in e["summary"] and "chưa đáng tin" in e["summary"]
    assert "giống các trang bình thường" not in e["summary"] and "sát mức cảnh báo" not in e["summary"]
    assert any("OTP" in a for a in e["advice"]) and any("cảnh báo" in a for a in e["advice"])
    assert codes(e["reasons"]) == ["public_org"] and e["if_harmed"] is None
    near = build_explanation(scan_result(mode="url", features_used=URL_ONLY, html_status="BOT_CHALLENGE", p=0.09))
    assert near["headline"] == "Chưa đủ thông tin để kết luận" and "sát mức cảnh báo" in near["summary"]
    assert source_request(e)["items"] == []  # a benign page asks the RAG service nothing


def test_missing_content_names_what_was_still_used():
    shot = build_explanation(scan_result(mode="url_image", html_status="EMPTY_HTML",
                                         features_used={"url": True, "html": False, "screenshot": True}))
    assert shot["level"] == "low" and shot["headline"] == "Chưa thấy dấu hiệu lừa đảo"
    assert shot["summary"].endswith("nên chỉ đánh giá qua địa chỉ và ảnh chụp.")
    blocked = build_explanation(scan_result(CRYPTO[0], label="PHISHING", p=0.95, features_used=URL_ONLY,
                                            html_status="BOT_CHALLENGE"))
    assert blocked["level"] == "high" and "chống robot" in blocked["summary"]
    assert blocked["summary"].endswith("nên chỉ đánh giá qua địa chỉ.")


def test_wording_never_claims_a_password_box_that_is_not_there():
    e = build_explanation(scan_result(sign("credentials", 2.0, True, [piece("body", "Sign in")]), label="PHISHING", p=0.9))
    assert e["reasons"][0]["title"] == "Nhắc tới đăng nhập, mật khẩu hoặc mã OTP"
    e = build_explanation(scan_result(sign("credentials", 2.0, True, [], counted=True), label="PHISHING", p=0.9))
    assert e["reasons"][0]["title"] == "Yêu cầu mật khẩu hoặc mã OTP" and e["reasons"][0]["seen"] is None


def test_no_explanation_without_usable_xai():
    assert build_explanation(scan_result(xai={"status": "FAILED"})) is None
    assert build_explanation(scan_result(xai=None)) is None
    broken = build_explanation(scan_result(xai=xai(signs={"status": "FAILED", "signs": []})))
    assert broken["reasons"] == [] and broken["notes"] == ["Không đo được các dấu hiệu cụ thể cho lần quét này."]


def test_rag_request_has_fixed_questions_only():
    result = scan_result(*CRYPTO, label="PHISHING", p=0.48)
    e = build_explanation(result)
    req = source_request(e, "a" * 32)
    assert req["schema_version"] == "upig-rag-request-v2" and req["case_id"] == "a" * 32
    assert [i["id"] for i in req["items"]] == ["S2", "S3"]  # the TLD already has its statistics; no advice question
    assert [i.get("code") for i in req["items"]] == ["investment", "messaging"]
    assert "dut" not in str(req) and "virtual money" not in str(req) and "t.me" not in str(req) and "scan" not in req
    # with the scan: the words of the signs and the numbers, never the address, links or a form target
    full = source_request(e, "a" * 32, result)
    assert full["items"] == req["items"] and full["scan"]["prediction"] == "PHISHING"
    assert full["scan"]["xai"]["nodes"][0]["node"] == "HOST"
    signs = {s["code"]: s for s in full["scan"]["xai"]["signs"]["signs"]}
    assert signs["messaging"]["pieces"] == [{"kind": "body", "text": "Open Telegram"}]
    assert signs["investment"]["pieces"][0]["text"] == "Returns shown are from virtual money."
    for token in ("dut", "t.me", "secret", "\u202e", "trade_bot"):
        assert token not in str(full)
    benign = source_request(build_explanation(scan_result()))
    assert benign["items"] == []


def rag_body(**kw):
    body = {"schema_version": "upig-rag-explanation-v2", "status": "OK", "items": [
        {"id": "S2", "quote": "Only scammers guarantee profits.", "vi": "Chỉ kẻ lừa đảo mới cam kết lợi nhuận.",
         "title": "Investment Scams", "url": "https://consumer.ftc.gov/articles/investment-scams"},
        {"id": "S3", "quote": "Bad link.", "vi": "x", "title": "T", "url": "javascript:alert(1)"},
        {"id": "A1", "quote": "Contact your bank.", "vi": None, "title": "What To Do", "url": "https://consumer.ftc.gov/x"}],
        "checks": [{"debug": True}], "generator": "qwen2.5:3b-instruct"}
    body.update(kw)
    return body


def test_sources_are_cleaned_and_merged():
    body = rag_body()
    body["items"][0]["observed"] = "Trên trang này: nhắc tới tiền số; có 1 liên kết ra ngoài."
    sources = clean_sources(body)
    assert set(sources["items"]) == {"S2", "A1"}  # no http(s) link: dropped
    assert sources["items"]["S2"]["observed"].startswith("Trên trang này") and sources["items"]["A1"]["observed"] is None
    e = build_explanation(scan_result(*CRYPTO, label="PHISHING", p=0.48))
    out = merge_sources(e, sources)
    assert out["sources_status"] == "completed" and e["sources_status"] == "pending"
    tld, invest = out["reasons"]
    assert "Interisle" in tld["source"]["title"] and invest["source"]["text"].startswith("Chỉ kẻ lừa đảo")
    assert out["facts"][0]["source"] is None and out["advice_source"] is None  # an A1 answer is never shown
    assert out["notes"] and "qwen2.5:3b-instruct" in out["notes"][0]
    with pytest.raises(ValueError):
        clean_sources(rag_body(schema_version="upig-rag-explanation-v1"))


class FakeResponse:
    def __init__(self, body):
        self.body, self.content = body, b"{}"

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


class FakeSession:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json, timeout, headers))
        return FakeResponse(rag_body())


def test_rag_client_sends_the_key_and_disables_bad_urls():
    session = FakeSession()
    client = RagExplainer(Settings(rag_explain_url="http://127.0.0.1:8001/", rag_explain_timeout_seconds=99),
                          session=session)
    assert client.available() and "S2" in client.sources({"items": []})["items"]
    assert session.calls[0][0] == "http://127.0.0.1:8001/api/explain" and session.calls[0][2] == (5, 99)
    assert session.calls[0][3] == {}  # same machine: no key
    remote = RagExplainer(Settings(rag_explain_url="http://10.128.181.20:8001", rag_explain_api_key="s3cret"),
                          session=session)
    remote.sources({"items": []})
    assert session.calls[1][3] == {"X-API-Key": "s3cret"}
    assert "s3cret" not in repr(Settings(rag_explain_api_key="s3cret"))
    assert not RagExplainer(Settings(rag_explain_url="")).available()
    assert not RagExplainer(Settings(rag_explain_url="file:///etc/passwd")).available()


# ----------------------------------------------------------------------------- sign check
MENU = "Current Issue Archives Indexing Fees / APC Reviewers Special Issues Computer Vision Conference (CVC)"


def test_cvc_is_a_card_code_only_in_an_input_box():
    card = BY_CODE["payment_info"]
    assert not card.match("body", MENU)                               # thesai.org: a conference, not a card code
    assert card.match("input", "text cvc CVC") and card.match("body", "Enter your card number and CVV")
    assert card.match("body", "Nhập mã CVC của thẻ") and not card.match("link", "https://x.test/cvv")


def test_a_payment_word_without_a_box_is_only_mentioned():
    e = build_explanation(scan_result(sign("payment_info", 0.22, False, [piece("body", "Pay by credit card")]),
                                      sign("odd_tld", 1.0, True, [piece("host", "xyz")]), label="PHISHING", p=0.84))
    assert codes(e["facts"]) == []                                    # mentioned and not used: no line at all
    e = build_explanation(scan_result(sign("payment_info", 1.2, True, [piece("body", "Pay by credit card")]),
                                      label="PHISHING", p=0.84))
    assert e["reasons"][0]["title"] == "Nhắc tới thẻ ngân hàng hoặc giấy tờ tuỳ thân"
    e = build_explanation(scan_result(sign("payment_info", 1.2, True, [piece("input", "tel cardnumber Card number")]),
                                      label="PHISHING", p=0.84))
    assert e["reasons"][0]["title"] == "Hỏi số thẻ ngân hàng hoặc giấy tờ tuỳ thân"


SAI = scan_result(sign("investment", 0.6, True, [piece("body", "The journal charges an Article Processing Charge; "
                                                               "deposit the fee after acceptance")]),
                  sign("urgency", 0.3, False, [piece("body", "Submission ends today")]),
                  sign("odd_tld", 1.0, True, [piece("host", "xyz")]),
                  sign("messaging", 0.2, False, [piece("link", "https://t.me/sai"), piece("body", "Telegram channel")]),
                  label="PHISHING", p=0.84)


def test_sign_check_request_sends_only_the_matched_words():
    req = sign_check_request(SAI)
    assert req["schema_version"] == "upig-sign-check-v1"
    assert [s["code"] for s in req["signs"]] == ["investment", "urgency", "messaging"]   # never the address
    assert req["signs"][0]["pieces"][0] == {"kind": "body", "matched": "deposit",
                                            "text": "The journal charges an Article Processing Charge; deposit the "
                                                    "fee after acceptance"}
    assert req["signs"][2]["pieces"] == [{"kind": "body", "matched": "Telegram", "text": "Telegram channel"}]
    long = scan_result(sign("urgency", 0.3, False, [piece("body", "x " * 400 + "act now" + " y" * 400)]),
                       label="PHISHING", p=0.9)
    text = sign_check_request(long)["signs"][0]["pieces"][0]["text"]
    assert len(text) == 400 and "act now" in text
    assert sign_check_request(scan_result(sign("odd_tld", 1.0, True, [piece("host", "xyz")]))) is None
    assert sign_check_request({**SAI, "prediction": "BENIGN"}) is None


def test_the_llm_can_only_take_signs_away():
    with pytest.raises(ValueError):
        clean_sign_check({"signs": {}})
    check = clean_sign_check({"schema_version": "upig-sign-check-v1", "model": "qwen2.5:3b-instruct",
                              "signs": {"investment": {"verdict": "mentions"}, "urgency": {"verdict": "no"},
                                        "odd_tld": {"verdict": "no"}, "messaging": {"verdict": "maybe"},
                                        "wallet": {"verdict": "asks"}}})
    assert check["verdicts"] == {"investment": "mentions", "urgency": "no", "wallet": "asks"}
    checked = apply_sign_check(SAI, {**check, "verdicts": {**check["verdicts"], "odd_tld": "no"}})
    left = checked["xai"]["signs"]["signs"]
    assert [s["code"] for s in left] == ["investment", "messaging"] and "check" not in SAI["xai"]["signs"]
    e = build_explanation(checked)
    assert codes(e["reasons"]) == ["investment"] and e["reasons"][0]["influence"] == "weak"
    assert e["reasons"][0]["title"] == "Nhắc tới đầu tư, lợi nhuận hoặc nạp tiền"
    assert codes(e["facts"]) == ["messaging"]
    line = next(t for t in e["technical"] if t["label"].startswith("Kiểm tra lại"))
    assert "qwen2.5:3b-instruct" in line["label"] and "Hối thúc" in line["value"] and "Mời đầu tư" in line["value"]
    assert not any(t["label"] == "Thử bỏ tất cả dấu hiệu trên" for t in e["technical"])


# ----------------------------------------------------------------------------- API
class FakeExplainer:
    def __init__(self, fail=False, check=None):
        self.fail = fail
        self.requests = []
        self.check = check                  # verdicts by code; None = the check is off
        self.check_enabled = check is not None
        self.checks = []

    def check_signs(self, request):
        self.checks.append(request)
        if self.check == "fail":
            raise TimeoutError("LLM took too long")
        return clean_sign_check({"schema_version": "upig-sign-check-v1", "model": "qwen",
                                 "signs": {k: {"verdict": v} for k, v in self.check.items()}})

    def available(self):
        return True

    def sources(self, request):
        self.requests.append(request)
        if self.fail:
            raise TimeoutError("RAG took too long")
        return clean_sources(rag_body())


def config(tmp_path, **kwargs):
    params = dict(models_dir=tmp_path / "missing", enable_browser=False, enable_requests=False)
    params.update(kwargs)
    return Settings(**params)


def wait_for(c, path, done):
    for _ in range(200):
        body = c.get(path).json()
        if done(body):
            return body
        time.sleep(0.01)
    raise AssertionError(body)


def start_scan(c, monkeypatch, explain=True, result=None):
    monkeypatch.setattr("app.main.validate_public_url", lambda x: x)
    c.app.state.service.model = object()  # scan_url is replaced below; the model only has to look loaded
    monkeypatch.setattr(c.app.state.service, "scan_url",
                        lambda url, explain=False: dict(result or scan_result(), url=url))
    job_id = c.post("/api/v1/scans", json={"url": "https://sv.dut.udn.vn", "explain": explain}).json()["scan_id"]
    return job_id, wait_for(c, f"/api/v1/scans/{job_id}", lambda b: b["status"] == "completed")


PHISHING = scan_result(*CRYPTO, label="PHISHING", p=0.48)


def test_scan_with_explain_gets_an_explanation(tmp_path, monkeypatch):
    with TestClient(create_app(config(tmp_path))) as c:
        fake = FakeExplainer()
        c.app.state.scans.explainer = fake
        job_id, job = start_scan(c, monkeypatch, result=PHISHING)
        assert job["result"]["explanation_url"] == f"/api/v1/scans/{job_id}/explanation"
        first = c.get(job["result"]["explanation_url"]).json()
        assert first["explanation"]["headline"] == "Trang này đáng nghi"  # readable before the sources arrive
        body = wait_for(c, job["result"]["explanation_url"], lambda b: b["status"] == "completed")
        assert body["explanation"]["sources_status"] == "completed" and body["error"] is None
        assert body["explanation"]["reasons"][1]["source"]["title"] == "Investment Scams"
        assert fake.requests[0]["case_id"] == job_id and fake.requests[0]["scan"]["prediction"] == "PHISHING"
        assert c.get(f"/api/v1/scans/{'f' * 32}/explanation").status_code == 404
        assert c.get("/api/v1/scans/not-an-id/explanation").status_code == 404


def test_a_benign_scan_does_not_call_the_rag_service(tmp_path, monkeypatch):
    with TestClient(create_app(config(tmp_path))) as c:
        fake = FakeExplainer()
        c.app.state.scans.explainer = fake
        job_id, job = start_scan(c, monkeypatch)
        body = wait_for(c, job["result"]["explanation_url"], lambda b: b["status"] == "completed")
        assert fake.requests == [] and body["error"] is None
        assert body["explanation"]["sources_status"] == "completed" and body["explanation"]["advice_source"] is None


def test_the_explanation_survives_a_rag_failure(tmp_path, monkeypatch):
    with TestClient(create_app(config(tmp_path))) as c:
        c.app.state.scans.explainer = FakeExplainer(fail=True)
        job_id, job = start_scan(c, monkeypatch, result=PHISHING)
        body = wait_for(c, f"/api/v1/scans/{job_id}/explanation", lambda b: b["status"] == "completed")
        assert "TimeoutError" in body["error"] and body["explanation"]["sources_status"] == "unavailable"
        assert len(body["explanation"]["reasons"]) == 2 and job["result"]["prediction"] == "PHISHING"

        job_id, job = start_scan(c, monkeypatch, explain=False)
        body = c.get(f"/api/v1/scans/{job_id}/explanation").json()
        assert body["status"] == "unavailable" and "explain" in body["reason"]
        assert "explanation_url" not in job["result"]

        job_id, job = start_scan(c, monkeypatch, result=scan_result(xai={"status": "FAILED"}))
        body = c.get(f"/api/v1/scans/{job_id}/explanation").json()
        assert body["status"] == "unavailable" and "FAILED" in body["reason"]


def test_explanation_without_a_rag_service(tmp_path, monkeypatch):
    with TestClient(create_app(config(tmp_path))) as c:
        assert c.get("/health").json()["explanation_enabled"] is False
        job_id, job = start_scan(c, monkeypatch, result=PHISHING)
        body = c.get(job["result"]["explanation_url"]).json()
        assert body["status"] == "completed" and body["explanation"]["sources_status"] == "unavailable"
        assert "RAG_EXPLAIN_URL" in body["error"]


def test_the_llm_check_runs_before_the_explanation_is_shown(tmp_path, monkeypatch):
    with TestClient(create_app(config(tmp_path))) as c:
        fake = FakeExplainer(check={"investment": "no"})
        c.app.state.scans.explainer = fake
        job_id, job = start_scan(c, monkeypatch, result=PHISHING)
        first = c.get(job["result"]["explanation_url"]).json()
        assert "investment" not in codes(first["explanation"]["reasons"])       # never shown, not even while queued
        assert fake.checks[0]["signs"][0]["code"] == "investment"
        assert "https://" not in str(fake.checks[0])
        body = wait_for(c, job["result"]["explanation_url"], lambda b: b["status"] == "completed")
        assert [i.get("code") for i in fake.requests[0]["items"]] == ["messaging"]  # odd_tld has no query
        assert len(job["result"]["xai"]["signs"]["signs"]) == 3                  # the stored scan keeps all signs

        c.app.state.scans.explainer = FakeExplainer(check="fail")
        job_id, job = start_scan(c, monkeypatch, result=PHISHING)
        body = wait_for(c, job["result"]["explanation_url"], lambda b: b["status"] == "completed")
        assert "investment" in codes(body["explanation"]["reasons"])           # LLM down: the checker's signs stay
