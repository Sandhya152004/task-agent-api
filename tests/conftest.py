"""Shared fixtures: an isolated data directory filled by the course's data generator, and a fake LLM."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import datagen  # noqa: E402

EMAIL = "tester@example.com"


@pytest.fixture()
def data_dir(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("DATA_DIR", str(root))
    datagen.config.update({"root": str(root), "email": EMAIL})
    for generate in (
        datagen.a2_format_markdown, datagen.a3_dates, datagen.a4_contacts, datagen.a5_logs,
        datagen.a6_docs, datagen.a7_email, datagen.a8_credit_card_image, datagen.a9_comments,
        datagen.a10_ticket_sales,
    ):
        generate()
    return root


def tool_call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    ]}


class FakeLLM:
    """Plays back a scripted list of chat replies; embeddings come from word overlap."""

    def __init__(self, script: list[dict[str, Any]] | None = None, completion: str = ""):
        self.script = list(script or [])
        self.completion = completion
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages, tools=None):
        self.calls.append(list(messages))
        return self.script.pop(0) if self.script else {"role": "assistant", "content": "Done."}

    def complete(self, prompt, *, system=None, image_data_url=None):
        return self.completion

    def embed(self, texts):
        vocab = sorted({w for t in texts for w in t.lower().split()})
        index = {w: i for i, w in enumerate(vocab)}
        vectors = []
        for t in texts:
            v = [0.0] * len(vocab)
            for w in t.lower().split():
                v[index[w]] += 1.0
            vectors.append(v)
        return vectors
