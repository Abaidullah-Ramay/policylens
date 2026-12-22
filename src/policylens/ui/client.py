"""Thin typed HTTP client used by the Streamlit UI. The UI never imports pipeline internals."""

from __future__ import annotations

from typing import Any

import httpx


class ApiError(Exception):
    def __init__(self, code: str, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


class PolicyLensClient:
    def __init__(self, base_url: str, timeout_s: float = 120.0) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            resp = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError("timeout", "The API did not respond in time.") from exc
        except httpx.HTTPError as exc:
            raise ApiError(
                "api_unreachable",
                "Cannot reach the PolicyLens API. Start it with `uv run policylens serve-api`.",
            ) from exc
        if resp.status_code >= 400:
            try:
                err = resp.json()["error"]
                raise ApiError(err["code"], err["message"], resp.status_code)
            except (ValueError, KeyError, TypeError):
                raise ApiError("http_error", f"HTTP {resp.status_code}", resp.status_code) from None
        return resp.json()

    def ready(self) -> dict[str, Any]:
        # /readyz returns 503 with a useful body when not ready; surface the body either way.
        try:
            resp = self._http.get("/readyz")
        except httpx.HTTPError as exc:
            raise ApiError(
                "api_unreachable",
                "Cannot reach the PolicyLens API. Start it with `uv run policylens serve-api`.",
            ) from exc
        data: dict[str, Any] = resp.json()
        return data

    def meta(self) -> dict[str, Any]:
        result: dict[str, Any] = self._request("GET", "/meta")
        return result

    def compare(self, question: str, role: str, as_of: str | None) -> dict[str, Any]:
        result: dict[str, Any] = self._request(
            "POST", "/compare", json={"question": question, "role": role, "as_of": as_of}
        )
        return result

    def documents(self, as_of: str | None = None) -> list[dict[str, Any]]:
        params = {"as_of": as_of} if as_of else None
        result: list[dict[str, Any]] = self._request("GET", "/documents", params=params)
        return result

    def document(self, doc_version_id: str, as_of: str | None = None) -> dict[str, Any]:
        params = {"as_of": as_of} if as_of else None
        result: dict[str, Any] = self._request("GET", f"/documents/{doc_version_id}", params=params)
        return result

    def ingest(self, name: str, data: bytes) -> dict[str, Any]:
        result: dict[str, Any] = self._request("POST", "/ingest", files={"file": (name, data)})
        return result

    def eval_runs(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._request("GET", "/eval-runs")
        return result

    def eval_run(self, eval_id: str) -> dict[str, Any]:
        result: dict[str, Any] = self._request("GET", f"/eval-runs/{eval_id}")
        return result
