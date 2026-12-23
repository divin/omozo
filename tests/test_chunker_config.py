"""Chunker follows the configured embed model instead of hardcoded bge-m3."""

from types import SimpleNamespace

import pytest

from omozo import docling_adapter as adapter


@pytest.mark.parametrize(
    ("embed_model", "expected"),
    [
        ("bge-m3", "BAAI/bge-m3"),
        ("nomic-embed-text-v1.5", "nomic-ai/nomic-embed-text-v1.5"),
        ("nomic-embed-text", "nomic-ai/nomic-embed-text"),
        ("BAAI/bge-m3", "BAAI/bge-m3"),  # already a HF id: pass through
        ("some-org/some-model", "some-org/some-model"),
        ("custom-model", "custom-model"),
    ],
)
def test_tokenizer_id_for(embed_model, expected):
    assert adapter._tokenizer_id_for(embed_model) == expected


def test_chunk_tokens_defaults_and_env(monkeypatch):
    monkeypatch.delenv("OMOZO_CHUNK_TOKENS", raising=False)
    assert adapter._chunk_tokens_from_env() == 512
    monkeypatch.setenv("OMOZO_CHUNK_TOKENS", "256")
    assert adapter._chunk_tokens_from_env() == 256


@pytest.mark.parametrize("bad", ["0", "-1", "abc"])
def test_chunk_tokens_rejects_bad_values(monkeypatch, bad):
    monkeypatch.setenv("OMOZO_CHUNK_TOKENS", bad)
    with pytest.raises(ValueError, match="OMOZO_CHUNK_TOKENS"):
        adapter._chunk_tokens_from_env()


def test_convert_and_chunk_uses_env_model_and_chunk_size(tmp_path, monkeypatch):
    monkeypatch.setenv("OMOZO_EMBED_MODEL", "nomic-embed-text-v1.5")
    monkeypatch.setenv("OMOZO_CHUNK_TOKENS", "256")
    seen = {}

    class FakeChunker:
        def chunk(self, doc):
            return []

        def contextualize(self, chunk):
            return ""

    class FakeConverter:
        def convert(self, path):
            return SimpleNamespace(
                document=SimpleNamespace(
                    name="doc", export_to_text=lambda: "fallback text"
                )
            )

    def fake_make_converter(embed_model, chunk_tokens):
        seen["embed_model"] = embed_model
        seen["chunk_tokens"] = chunk_tokens
        return FakeConverter(), FakeChunker()

    monkeypatch.setattr(adapter, "_make_converter", fake_make_converter)
    adapter._converter = None
    adapter._chunker = None
    adapter._converter_key = None

    doc = tmp_path / "doc.md"
    doc.write_text("# hi", encoding="utf-8")
    chunks = adapter.convert_and_chunk(doc)
    assert seen == {"embed_model": "nomic-embed-text-v1.5", "chunk_tokens": 256}
    assert [chunk.text for chunk in chunks] == ["fallback text"]
