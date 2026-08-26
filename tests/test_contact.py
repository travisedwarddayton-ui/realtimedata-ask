"""The contact form is the only structured way a stranger becomes a lead, so the
tests are about what must never be lost: a valid enquiry is stored, a store that
fails says so instead of returning a cheerful 200, and a bot writes nothing."""

import pytest
from fastapi.testclient import TestClient

from app import main as api
from app import ratelimit


@pytest.fixture
def client(monkeypatch):
    # No startup event fires without a `with` block, so nothing touches the
    # lakehouse or the model. Both side effects are stubbed anyway.
    saved = []
    monkeypatch.setattr(api, "send_contact",
                        lambda *a, **k: (False, "disabled"))
    monkeypatch.setattr(api.store, "save_contact",
                        lambda *a, **k: saved.append(a) or "k" * 32)
    ratelimit.contacts._hits.clear()
    c = TestClient(api.app)
    c.saved = saved
    return c


VALID = {"email": "buyer@example.com", "message": "We run four clinics and want the front desk agent.",
         "name": "A Visitor", "organisation": "Example Clinics", "source": "homepage"}


def test_valid_enquiry_is_stored_and_gets_a_reference(client):
    r = client.post("/contact", json=VALID)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert len(body["reference"]) == 8
    assert len(client.saved) == 1


def test_reference_is_stable_for_the_same_enquiry(client):
    a = client.post("/contact", json=VALID).json()["reference"]
    b = client.post("/contact", json=VALID).json()["reference"]
    assert a == b                      # a double click converges on one row


def test_bad_email_is_refused(client):
    r = client.post("/contact", json={**VALID, "email": "not-an-address"})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_email"
    assert client.saved == []


def test_empty_message_is_refused(client):
    r = client.post("/contact", json={**VALID, "message": "   "})
    assert r.status_code == 400
    assert client.saved == []


def test_honeypot_stores_nothing_and_still_looks_normal(client):
    r = client.post("/contact", json={**VALID, "website": "http://spam.example"})
    assert r.status_code == 200
    assert client.saved == []


def test_rate_limit_holds_after_the_window_budget(client):
    from app.config import settings
    for i in range(settings.rate_contacts_per_window):
        assert client.post("/contact", json={**VALID, "message": f"enquiry {i}"}).status_code == 200
    r = client.post("/contact", json={**VALID, "message": "one too many"})
    assert r.status_code == 429
    assert "Retry-After" in r.headers


def test_a_failing_store_does_not_report_success(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("lakehouse unavailable")
    monkeypatch.setattr(api.store, "save_contact", boom)
    r = client.post("/contact", json=VALID)
    assert r.status_code == 503
    assert r.json()["error"] == "not_stored"


def test_email_status_is_reported_when_the_mail_path_works(client, monkeypatch):
    monkeypatch.setattr(api, "send_contact", lambda *a, **k: (True, "sent"))
    r = client.post("/contact", json=VALID)
    assert r.json()["email_status"] == "sent"


def test_contact_key_is_content_addressed():
    from app.store import contact_key
    k1 = contact_key("A@Example.com ", "Example", "hello")
    k2 = contact_key("a@example.com", "example", "hello")
    assert k1 == k2 and len(k1) == 32
    assert contact_key("a@example.com", "example", "different") != k1
