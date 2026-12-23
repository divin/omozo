"""EmbeddingClient batching and retry behavior."""

import httpx
import pytest

from omozo.embed import EmbeddingClient, EmbeddingError


def _ok_handler(requests: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        import json

        payload = json.loads(request.content)
        data = [
            {"index": i, "embedding": [float(i), 0.0]}
            for i in range(len(payload["input"]))
        ]
        return httpx.Response(200, json={"data": data})

    return handler


def test_embed_splits_into_batches():
    requests: list[httpx.Request] = []
    client = EmbeddingClient(
        "http://x",
        "m",
        batch_size=2,
        transport=httpx.MockTransport(_ok_handler(requests)),
    )
    vectors = client.embed(["a", "b", "c", "d", "e"])
    assert len(requests) == 3  # 2 + 2 + 1
    # Handler indexes per request, so each batch restarts at index 0.
    assert vectors == [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]


def test_embed_retries_transient_500_then_succeeds():
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(500, json={"error": "busy"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    client = EmbeddingClient(
        "http://x",
        "m",
        max_retries=3,
        retry_backoff_seconds=0.25,
        sleep=sleeps.append,
        transport=httpx.MockTransport(handler),
    )
    assert client.embed(["a"]) == [[1.0]]
    assert calls["n"] == 3
    assert sleeps == [0.25, 0.5]  # exponential backoff


def test_embed_retries_network_error():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [2.0]}]})

    client = EmbeddingClient(
        "http://x",
        "m",
        sleep=lambda _seconds: None,
        transport=httpx.MockTransport(handler),
    )
    assert client.embed(["a"]) == [[2.0]]


def test_embed_gives_up_after_max_retries():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    client = EmbeddingClient(
        "http://x",
        "m",
        max_retries=2,
        sleep=lambda _seconds: None,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingError, match="embedding request failed"):
        client.embed(["a"])


def test_embed_does_not_retry_malformed_payload():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"data": []})  # count mismatch, deterministic

    client = EmbeddingClient(
        "http://x",
        "m",
        max_retries=3,
        sleep=lambda _seconds: None,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingError, match="returned 0 vectors"):
        client.embed(["a"])
    assert calls["n"] == 1


def test_embed_rejects_bad_client_config():
    with pytest.raises(ValueError, match="batch_size"):
        EmbeddingClient("http://x", "m", batch_size=0)
    with pytest.raises(ValueError, match="max_retries"):
        EmbeddingClient("http://x", "m", max_retries=-1)


def test_embed_empty_input_makes_no_requests():
    requests: list[httpx.Request] = []
    client = EmbeddingClient(
        "http://x", "m", transport=httpx.MockTransport(_ok_handler(requests))
    )
    assert client.embed([]) == []
    assert requests == []
