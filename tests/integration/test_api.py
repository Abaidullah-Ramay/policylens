"""HTTP contract tests through FastAPI's TestClient (in-process, no network)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from policylens.api.app import create_app
from policylens.config import Settings
from policylens.services.container import build_services
from policylens.services.seed import seed_corpus
from tests.conftest import MD_DOC, make_settings

pytestmark = pytest.mark.integration


def _client(settings: Settings, *, seed: bool) -> Iterator[TestClient]:
    services = build_services(settings)
    if seed:
        seed_corpus(settings, services.index)
    with TestClient(create_app(settings, services)) as client:
        yield client
    services.close()


@pytest.fixture(scope="module")
def api(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    settings = make_settings(tmp_path_factory.mktemp("api") / "rt", max_upload_bytes=4096)
    yield from _client(settings, seed=True)


@pytest.fixture
def empty_api(tmp_path: Path) -> Iterator[TestClient]:
    yield from _client(make_settings(tmp_path / "rt"), seed=False)


def _assert_error(resp, status: int, code: str) -> None:  # type: ignore[no-untyped-def]
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert set(body) == {"error"} and body["error"]["code"] == code
    assert body["error"]["message"]


def test_probes(api: TestClient, empty_api: TestClient) -> None:
    assert api.get("/healthz").json() == {"status": "ok"}
    ready = api.get("/readyz")
    assert ready.status_code == 200 and ready.json()["chunks"] == ready.json()["vectors"] > 0
    assert ready.json()["mode"] == "fixture"
    not_ready = empty_api.get("/readyz")
    assert not_ready.status_code == 503 and not_ready.json()["problems"]
    assert empty_api.get("/healthz").status_code == 200  # liveness != readiness


def test_query_and_run_lookup(api: TestClient) -> None:
    run = api.post("/query", json={"question": "What is the minimum password length?"}).json()
    assert run["status"] == "answered" and "14" in run["answer"]
    assert run["citations"][0]["doc_version_id"] == "IS-400@v2"
    assert api.get(f"/runs/{run['run_id']}").json()["answer"] == run["answer"]
    assert any(r["run_id"] == run["run_id"] for r in api.get("/runs").json())


def test_compare_returns_both_pipelines(api: TestClient) -> None:
    body = api.post("/compare", json={"question": "What is the hotel limit per night?"}).json()
    assert body["baseline"]["pipeline"] == "baseline" and body["advanced"]["pipeline"] == "advanced"
    assert all(c["is_current"] for c in body["advanced"]["citations"])


def test_role_and_as_of_are_validated(api: TestClient) -> None:
    _assert_error(
        api.post("/query", json={"question": "hi", "role": "admin"}), 422, "invalid_input"
    )
    _assert_error(
        api.post("/query", json={"question": "valid question", "as_of": "not-a-date"}),
        422,
        "invalid_input",
    )
    _assert_error(
        api.post("/query", json={"question": "valid question", "extra": 1}), 422, "invalid_input"
    )
    _assert_error(api.post("/query", json={"question": "x" * 600}), 422, "invalid_input")


def test_not_found_and_bad_ids(api: TestClient) -> None:
    _assert_error(api.get("/runs/not-a-uuid"), 422, "invalid_input")
    _assert_error(api.get("/runs/00000000-0000-0000-0000-000000000000"), 404, "not_found")
    _assert_error(api.get("/documents/../../etc"), 404, "not_found")
    _assert_error(api.get("/documents/ZZ-999@v1"), 404, "not_found")
    _assert_error(api.get("/eval-runs/../x"), 404, "not_found")
    _assert_error(api.get("/eval-runs/eval-20990101T000000Z-abcdef"), 404, "not_found")


def test_documents_listing_marks_versions(api: TestClient) -> None:
    docs = {d["doc_version_id"]: d for d in api.get("/documents").json()}
    assert len(docs) == 28
    assert docs["LV-100@v2"]["is_current"] and not docs["LV-100@v1"]["is_current"]
    assert not docs["LV-100@v3"]["is_current"]
    past = {
        d["doc_version_id"]: d for d in api.get("/documents", params={"as_of": "2024-06-01"}).json()
    }
    assert past["LV-100@v1"]["is_current"]
    detail = api.get("/documents/TR-200@v2").json()
    assert detail["chunks"] and detail["chunks"][0]["page"] == 1


def test_upload_is_validated_and_idempotent(api: TestClient) -> None:
    files = {"file": ("../../policy.md", MD_DOC.encode(), "text/markdown")}
    first = api.post("/ingest", files=files).json()
    assert first["status"] == "added" and first["source_name"] == "policy.md"
    assert api.post("/ingest", files=files).json()["status"] == "unchanged"
    _assert_error(
        api.post("/ingest", files={"file": ("big.md", b"x" * 5000, "text/markdown")}),
        413,
        "payload_too_large",
    )
    _assert_error(
        api.post("/ingest", files={"file": ("x.exe", b"MZ", "application/octet-stream")}),
        415,
        "unsupported_media",
    )
    _assert_error(
        api.post("/ingest", files={"file": ("bad.md", b"no front matter", "text/markdown")}),
        422,
        "document_parse_error",
    )
    _assert_error(
        api.post("/ingest", files={"file": ("e.md", b"", "text/markdown")}), 422, "invalid_input"
    )


def test_uploads_can_be_disabled(tmp_path: Path) -> None:
    settings = make_settings(tmp_path / "rt", allow_uploads=False)
    for client in _client(settings, seed=False):
        resp = client.post("/ingest", files={"file": ("p.md", MD_DOC.encode(), "text/markdown")})
        _assert_error(resp, 422, "invalid_input")
        assert client.get("/meta").json()["allow_uploads"] is False


def test_query_on_empty_index_is_503(empty_api: TestClient) -> None:
    _assert_error(
        empty_api.post("/query", json={"question": "How many vacation days?"}),
        503,
        "index_not_ready",
    )
