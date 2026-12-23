"""OpenAI-compatible embedding client."""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx


class EmbeddingError(RuntimeError):
    """The embedding endpoint failed or returned an unusable response."""


class EmbeddingClient:
    """Embed texts in bounded batches, retrying transient endpoint failures.

    A batch fails transiently on transport errors (timeouts, refused
    connections) and HTTP 429/5xx responses; malformed payloads (wrong
    vector count, inconsistent dimensions) are deterministic and raised
    immediately without retrying.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        *,
        batch_size: int = 32,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not base_url:
            raise ValueError("embedding base URL is empty")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self._url = base_url.rstrip("/") + "/embeddings"
        self._model = model
        self._timeout = timeout
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep
        self._client = httpx.Client(transport=transport)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts; returns vectors in input order."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self._batch_size]))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post(
                    self._url,
                    json={"model": self._model, "input": texts},
                    timeout=self._timeout,
                )
                response.raise_for_status()
                data = response.json()["data"]
            except httpx.HTTPStatusError as exc:
                # Only 429 / 5xx are transient; other 4xx are deterministic.
                if exc.response.status_code != 429 and exc.response.status_code < 500:
                    raise EmbeddingError(
                        f"embedding request failed: HTTP {exc.response.status_code}"
                    ) from exc
                last_error = exc
                if attempt < self._max_retries:
                    self._sleep(self._retry_backoff_seconds * 2**attempt)
                continue
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt < self._max_retries:
                    self._sleep(self._retry_backoff_seconds * 2**attempt)
                continue
            except (KeyError, TypeError, ValueError) as exc:
                raise EmbeddingError(f"embedding request failed: {exc}") from exc
            return self._parse_vectors(data, len(texts))
        raise EmbeddingError(
            f"embedding request failed after {self._max_retries + 1} attempts: {last_error}"
        ) from last_error

    @staticmethod
    def _parse_vectors(data: object, expected_count: int) -> list[list[float]]:
        if not isinstance(data, list) or len(data) != expected_count:
            got = len(data) if isinstance(data, list) else type(data).__name__
            raise EmbeddingError(
                f"embedding endpoint returned {got} vectors for {expected_count} inputs"
            )
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        vectors: list[list[float]] = []
        dim: int | None = None
        for item in ordered:
            vec = item.get("embedding")
            if not isinstance(vec, list) or not vec:
                raise EmbeddingError("embedding endpoint returned an empty vector")
            if dim is None:
                dim = len(vec)
            elif len(vec) != dim:
                raise EmbeddingError(
                    "embedding endpoint returned inconsistent dimensions"
                )
            vectors.append([float(x) for x in vec])
        return vectors

    def probe_dim(self) -> int:
        """Embed a probe string and return the dimension (startup validation)."""
        return len(self.embed(["omozo"])[0])
