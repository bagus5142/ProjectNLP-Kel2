"""Unit tests for B5 SFT dataset construction and split-leakage guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval.run_b4_adaptive import MockGenerator
from src.retrieval.b4_adaptive import B4Config
from src.training.run_b5_lora import (
    build_khi_normative_sft_examples,
    build_train_sft_examples,
    verify_no_split_leakage,
)

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = json.loads((ROOT / "configs" / "prompts.json").read_text(encoding="utf-8"))


class StubTrainRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query: str, top_k: int = 20, doc_type_boost: str | None = None):
        return self.chunks[:top_k]


def test_khi_sft_builder_produces_valid_grounded_json():
    chunks = [
        {
            "chunk_id": "KHI_002_c176",
            "doc_id": "KHI_002",
            "document_type": "normative",
            "heading": "Pasal 176",
            "page_start": 105,
            "text": "Anak perempuan bila hanya seorang ia mendapat separoh bagian, bila dua orang atau lebih mereka bersama-sama mendapat dua pertiga bagian.",
        },
        {
            "chunk_id": "PA_0001_c1",
            "doc_id": "PA_0001",
            "document_type": "court_decision",
            "heading": "PERTIMBANGAN",
            "page_start": 1,
            "text": "Putusan pengadilan agama tidak boleh masuk sebagai KHI normative.",
        },
    ]
    exs = build_khi_normative_sft_examples(chunks, PROMPTS)
    assert len(exs) == 1
    target = json.loads(exs[0]["messages"][2]["content"])
    assert target["verdict"] == "supported"
    assert target["citations"] == ["[KHI_002 | Pasal 176 | hal 105]"]


def test_train_sft_builder_and_no_dev_test_leakage():
    chunks = [
        {
            "chunk_id": "KHI_002_c176",
            "doc_id": "KHI_002",
            "document_type": "normative",
            "heading": "Pasal 176",
            "page_start": 105,
            "text": "Pasal 176 Anak perempuan bila hanya seorang ia mendapat separoh bagian, bila dua orang atau lebih mendapat dua pertiga bagian.",
        },
        {
            "chunk_id": "KHI_002_c180",
            "doc_id": "KHI_002",
            "document_type": "normative",
            "heading": "Pasal 180",
            "page_start": 106,
            "text": "Pasal 180 Janda mendapat seperempat bagian bila pewaris tidak meninggalkan anak, dan seperdelapan bagian bila meninggalkan anak.",
        },
    ]
    train_queries = [json.loads(l) for l in (ROOT / "benchmark" / "train.jsonl").open(encoding="utf-8") if l.strip()]
    exs = build_train_sft_examples(
        train_queries,
        StubTrainRetriever(chunks),
        MockGenerator(),
        PROMPTS,
        chunks,
        B4Config(mode="adaptive", enable_verifier=True, context_budget_tokens=2000),
    )
    assert len(exs) >= 8
    verify_no_split_leakage(exs, [ROOT / "benchmark" / "dev.jsonl", ROOT / "benchmark" / "test_locked.jsonl"])

    # Confirm leakage guard catches a dev query if injected
    dev_first = json.loads((ROOT / "benchmark" / "dev.jsonl").open(encoding="utf-8").readline())["query"]
    leaky = [{"source": "leak", "messages": [{"role": "system", "content": ""}, {"role": "user", "content": dev_first}, {"role": "assistant", "content": "{}"}]}]
    with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
        verify_no_split_leakage(leaky, [ROOT / "benchmark" / "dev.jsonl"])
