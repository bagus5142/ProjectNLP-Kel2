"""B5 (B4 + LoRA/QLoRA Fine-Tuning) & Ablation A4 runner for WarisAI.

Strict compliance rules (docs/HANDOFF_EKSEKUSI_B4_FINAL.md):
- Base model: Qwen/Qwen2.5-1.5B-Instruct (identical to B0-B4).
- Training data ONLY from `benchmark/train.jsonl` (30 queries) + KHI `normative` chunks + synthetic out-of-scope/insufficient-context abstention pairs.
- NEVER uses `benchmark/dev.jsonl` or `benchmark/test_locked.jsonl` during training.
- Evaluates B5 on `benchmark/dev.jsonl` with identical index (`structure_aware`), retrieval, verifier, and prompt budget (2000) as B4 for fair Ablation A4.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.eval.run_b4_adaptive import (
    MockGenerator,
    MockRetriever,
    evaluate_dev_split,
)
from src.retrieval.b4_adaptive import (
    B4Config,
    QwenGenerator,
    StructureAwareRetriever,
    build_abstain_json,
    check_abstain_gate_pre,
    pack_context_within_budget,
    plan_query,
    retrieve_with_sufficiency_loop,
    run_b4_single_query,
    score_evidence_sufficiency,
)

BENCH_DIR = BASE_DIR / "benchmark"
CONFIG_DIR = BASE_DIR / "configs"
IDX_DIR = BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware"
RUNS_DIR = BASE_DIR / "runs"
RUNS_B5_DIR = RUNS_DIR / "B5"
DEFAULT_ADAPTER_DIR = BASE_DIR / "models" / "warisai_b5_lora"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\[[^\]]+\]\s*", "", text).strip()
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if len(s.strip()) > 20]
    return parts or ([clean] if clean else [])


def build_khi_normative_sft_examples(
    chunks: list[dict[str, Any]],
    prompts: dict[str, Any],
    max_examples: int = 44,
) -> list[dict[str, Any]]:
    """Build grounded JSON SFT pairs strictly from KHI Buku II normative chunks (Pasal 171..214)."""
    p_cfg = prompts["B4_adaptive_rag"]
    norm_chunks = []
    for ch in chunks:
        if ch.get("document_type") != "normative":
            continue
        m = re.search(r"\bPasal\s+(\d+)\b", ch.get("heading", ""))
        if not m:
            continue
        pnum = int(m.group(1))
        if 171 <= pnum <= 214:
            norm_chunks.append((pnum, ch))

    norm_chunks.sort(key=lambda x: x[0])
    examples: list[dict[str, Any]] = []
    for pnum, ch in norm_chunks[:max_examples]:
        q = f"Apa ketentuan Pasal {pnum} Kompilasi Hukum Islam (KHI) dalam hukum kewarisan?"
        ctx = f"[{ch['doc_id']} | {ch['document_type']} | {ch['heading']} | hal {ch.get('page_start', 1)}] {ch['text']}"
        sents = _split_sentences(ch["text"])
        ans_body = " ".join(sents[:2])[:420]
        claims = [s[:200] for s in sents[:2]]
        target = {
            "answer": f"Berdasarkan {ch['heading']} KHI ({ch['doc_id']}), {ans_body}",
            "claims": claims,
            "citations": [f"[{ch['doc_id']} | {ch['heading']} | hal {ch.get('page_start', 1)}]"],
            "verdict": "supported",
            "abstain_reason": None,
        }
        user_msg = p_cfg["user_template"].format(
            plan_summary="slice=pasal_definisi, sub_queries=1, priority=normative",
            sufficiency_score=1.0,
            context=ctx,
            query=q,
        )
        examples.append({
            "source": f"khi_pasal_{pnum}",
            "messages": [
                {"role": "system", "content": p_cfg["system"]},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
            ],
        })
    return examples


def build_train_sft_examples(
    train_queries: list[dict[str, Any]],
    retriever: Any,
    generator: Any,
    prompts: dict[str, Any],
    chunks: list[dict[str, Any]],
    cfg: B4Config,
) -> list[dict[str, Any]]:
    """Build verified SFT pairs from `train.jsonl` (30 queries) + KHI normative + mismatched-context abstain pairs."""
    p_cfg = prompts["B4_adaptive_rag"]
    examples: list[dict[str, Any]] = []

    # 1. Grounded KHI Buku II Pasal 171..214 SFT examples
    examples.extend(build_khi_normative_sft_examples(chunks, prompts))

    # 2. Rejection-sampled & abstain examples from train.jsonl ONLY
    for q_row in train_queries:
        qtxt = q_row["query"]
        ans_type = q_row["answerability"]

        if ans_type == "unanswerable":
            # Train direct abstention even when distractor chunks are present in context
            hits = retriever.search(qtxt, top_k=3, doc_type_boost=None)
            ctx, _, _ = pack_context_within_budget(hits, budget_tokens=1200, count_tokens_fn=generator.count_tokens)
            user_msg = p_cfg["user_template"].format(
                plan_summary="slice=unanswerable_check, sub_queries=1, priority=balanced",
                sufficiency_score=0.20,
                context=ctx or "Tidak ada dokumen relevan.",
                query=qtxt,
            )
            target = build_abstain_json(
                f"Pertanyaan berada di luar cakupan KHI atau faktanya tidak mencukupi ({q_row.get('expected_scope', 'out_of_scope')})."
            )
            examples.append({
                "source": q_row["query_id"],
                "messages": [
                    {"role": "system", "content": p_cfg["system"]},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
                ],
            })
            continue

        # Answerable train query: run B4 base pipeline and keep ONLY verified supported outputs
        res = run_b4_single_query(qtxt, retriever, generator, prompts, cfg)
        parsed = res.get("parsed_json")
        if (
            parsed
            and parsed.get("verdict") == "supported"
            and res.get("verifier_passed")
            and len(parsed.get("citations") or []) > 0
        ):
            plan = plan_query(qtxt, mode="adaptive")
            hits, suff, _ = retrieve_with_sufficiency_loop(plan, retriever, cfg)
            ctx, _, _ = pack_context_within_budget(hits, budget_tokens=cfg.context_budget_tokens, count_tokens_fn=generator.count_tokens)
            user_msg = p_cfg["user_template"].format(
                plan_summary=f"slice={plan.slice_type}, sub_queries={len(plan.sub_queries)}, priority={plan.doc_type_priority or 'balanced'}",
                sufficiency_score=suff.score,
                context=ctx,
                query=qtxt,
            )
            examples.append({
                "source": q_row["query_id"],
                "messages": [
                    {"role": "system", "content": p_cfg["system"]},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)},
                ],
            })

        # Also pair answerable train query with an irrelevant chunk -> teaches abstention on insufficient context!
        if chunks:
            distractor = chunks[0]
            if str(q_row.get("query_id", "")).endswith(("0", "5")):
                d_ctx = f"[{distractor['doc_id']} | {distractor['document_type']} | {distractor['heading']} | hal {distractor.get('page_start', 1)}] {distractor['text'][:500]}"
                user_msg_neg = p_cfg["user_template"].format(
                    plan_summary="slice=multi_hop, sub_queries=1, priority=normative",
                    sufficiency_score=0.18,
                    context=d_ctx,
                    query=qtxt,
                )
                neg_target = build_abstain_json("Konteks bukti yang tersedia tidak memuat informasi yang cukup untuk menjawab pertanyaan ini.")
                examples.append({
                    "source": f"{q_row['query_id']}_insufficient_neg",
                    "messages": [
                        {"role": "system", "content": p_cfg["system"]},
                        {"role": "user", "content": user_msg_neg},
                        {"role": "assistant", "content": json.dumps(neg_target, ensure_ascii=False)},
                    ],
                })

    return examples


def verify_no_split_leakage(examples: list[dict[str, Any]], forbidden_paths: list[Path]) -> None:
    """Hard guard ensuring zero dev/test_locked queries appear in B5 SFT dataset."""
    forbidden_queries: set[str] = set()
    for p in forbidden_paths:
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    forbidden_queries.add(json.loads(line)["query"].strip().lower())

    for ex in examples:
        user_text = ex["messages"][1]["content"].lower()
        for fq in forbidden_queries:
            if fq in user_text:
                raise ValueError(f"LEAKAGE DETECTED: forbidden query found in SFT example ({ex['source']}): {fq[:60]}")


def train_b5_lora_adapter(
    examples: list[dict[str, Any]],
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    model_name: str = MODEL_NAME,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_seq_len: int = 1536,
    use_qlora: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune Qwen2.5-1.5B-Instruct with LoRA/QLoRA masking prompt tokens from loss."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(seed)
    random.seed(seed)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    total_vram = torch.cuda.get_device_properties(0).total_memory if use_cuda else 0
    actually_qlora = use_cuda and (use_qlora or total_vram < 20e9)

    if actually_qlora:
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        )
        base_model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="auto")
        base_model = prepare_model_for_kbit_training(base_model)
    elif use_cuda:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16 if use_bf16 else torch.float16,
            device_map="auto",
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)

    base_model.config.use_cache = False
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable_params, all_params = model.get_nb_trainable_parameters()

    # Tokenize with assistant-only loss masking (-100 on prompt tokens)
    encoded_samples = []
    for ex in examples:
        prompt_msgs = ex["messages"][:-1]
        full_msgs = ex["messages"]
        prompt_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
        full_ids = tokenizer.encode(full_txt, add_special_tokens=False)[:max_seq_len]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)) :]
        if len(full_ids) > len(prompt_ids):
            encoded_samples.append((full_ids, labels))

    class SFTDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return self.items[idx]

    def collate_fn(batch):
        max_len = max(len(x[0]) for x in batch)
        pad_id = tokenizer.pad_token_id
        input_ids, attn_masks, labels_t = [], [], []
        for ids, lbs in batch:
            pad_len = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad_len)
            attn_masks.append([1] * len(ids) + [0] * pad_len)
            labels_t.append(lbs + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels_t, dtype=torch.long),
        }

    loader = DataLoader(SFTDataset(encoded_samples), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) * epochs) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    model.train()
    epoch_logs = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        steps_ep = 0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            ep_loss += float(out.loss.detach().cpu())
            steps_ep += 1
            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        avg_loss = round(ep_loss / max(1, steps_ep), 4)
        epoch_logs.append({"epoch": ep, "avg_loss": avg_loss})
        print(f"[B5 Train] Epoch {ep}/{epochs} | avg_loss={avg_loss}")

    train_time_s = round(time.perf_counter() - t0, 2)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_payload = {
        "base_model": model_name,
        "adapter_dir": str(adapter_dir),
        "method": "QLoRA-4bit" if actually_qlora else ("LoRA-BF16" if use_bf16 else "LoRA-FP16"),
        "seed": seed,
        "num_sft_examples": len(encoded_samples),
        "epochs": epochs,
        "learning_rate": lr,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lora_r": 16,
        "lora_alpha": 32,
        "trainable_params": int(trainable_params),
        "total_params": int(all_params),
        "train_time_s": train_time_s,
        "epoch_logs": epoch_logs,
    }
    del model, base_model, optimizer
    if use_cuda:
        torch.cuda.empty_cache()
    return log_payload


class LoRAQwenGenerator:
    """Generator loading Qwen2.5-1.5B-Instruct + trained PEFT LoRA adapter."""

    def __init__(
        self,
        adapter_dir: Path = DEFAULT_ADAPTER_DIR,
        model_name: str = MODEL_NAME,
        seed: int = 42,
        load_in_4bit: bool = False,
    ) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        torch.manual_seed(seed)
        self.use_cuda = torch.cuda.is_available()
        self.tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
        if self.use_cuda and load_in_4bit:
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            base = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="auto")
        elif self.use_cuda:
            use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
            self.dtype_str = "torch.bfloat16" if use_bf16 else "torch.float16"
            base = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.bfloat16 if use_bf16 else torch.float16,
                device_map="auto",
            )
        else:
            self.dtype_str = "torch.float32"
            base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)

        self.model = PeftModel.from_pretrained(base, str(adapter_dir))
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> tuple[str, int, int]:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[0][inputs.input_ids.shape[1] :]
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        in_tok, out_tok = int(inputs.input_ids.shape[1]), int(len(gen_ids))
        del inputs, out
        if self.use_cuda:
            self._torch.cuda.empty_cache()
        return raw, in_tok, out_tok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run B5 (B4 + LoRA/QLoRA) training and Ablation A4 evaluation on dev.jsonl.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--budget", type=int, default=2000, help="Must match B4 summary budget (default: 2000).")
    parser.add_argument("--qlora", action="store_true", help="Force 4-bit QLoRA even on large GPUs.")
    parser.add_argument("--skip-train", action="store_true", help="Skip training and evaluate existing adapter.")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--out-dir", type=Path, default=RUNS_B5_DIR)
    parser.add_argument("--mock-llm", action="store_true", help="Dry-run offline without GPU/downloading weights.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else BASE_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.adapter_dir if args.adapter_dir.is_absolute() else BASE_DIR / args.adapter_dir

    prompts = json.loads((CONFIG_DIR / "prompts.json").read_text(encoding="utf-8"))
    train_queries = [json.loads(l) for l in (BENCH_DIR / "train.jsonl").open(encoding="utf-8") if l.strip()]
    dev_queries = [json.loads(l) for l in (BENCH_DIR / "dev.jsonl").open(encoding="utf-8") if l.strip()]
    chunks = [json.loads(l) for l in (IDX_DIR / "chunks_meta.jsonl").open(encoding="utf-8")]

    b4_cfg = B4Config(
        mode="adaptive",
        enable_verifier=True,
        use_llm_verifier=True,
        context_budget_tokens=args.budget,
        use_reranker=False,
    )

    if args.mock_llm:
        retriever = MockRetriever()
        base_gen = MockGenerator()
        sft_examples = build_train_sft_examples(train_queries, retriever, base_gen, prompts, chunks, b4_cfg)
        verify_no_split_leakage(sft_examples, [BENCH_DIR / "dev.jsonl", BENCH_DIR / "test_locked.jsonl"])
        train_log = {"method": "mock", "num_sft_examples": len(sft_examples), "epochs": args.epochs, "epoch_logs": []}
        (out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2), encoding="utf-8")
        b5_gen = MockGenerator()
    else:
        retriever = StructureAwareRetriever(use_reranker=False, device="auto")
        if not args.skip_train:
            base_gen = QwenGenerator(model_name=MODEL_NAME, seed=42, load_in_4bit=args.qlora)
            sft_examples = build_train_sft_examples(train_queries, retriever, base_gen, prompts, chunks, b4_cfg)
            verify_no_split_leakage(sft_examples, [BENCH_DIR / "dev.jsonl", BENCH_DIR / "test_locked.jsonl"])
            (out_dir / "sft_train_data.jsonl").write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in sft_examples) + "\n", encoding="utf-8"
            )
            del base_gen
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            train_log = train_b5_lora_adapter(
                sft_examples,
                adapter_dir=adapter_dir,
                epochs=args.epochs,
                use_qlora=args.qlora,
            )
            (out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2), encoding="utf-8")
        b5_gen = LoRAQwenGenerator(adapter_dir=adapter_dir, model_name=MODEL_NAME, seed=42, load_in_4bit=args.qlora)

    b5_rows, b5_summary = evaluate_dev_split(dev_queries, retriever, b5_gen, prompts, b4_cfg, "B5")
    (out_dir / "dev_outputs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b5_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(json.dumps(b5_summary, indent=2), encoding="utf-8")

    b4_sum_path = RUNS_DIR / "B4" / "summary.json"
    b4_summary = json.loads(b4_sum_path.read_text(encoding="utf-8")) if b4_sum_path.exists() else None
    a4_report = {
        "ablation": "A4_lora_finetuning",
        "budget_tokens": args.budget,
        "B4_base": b4_summary,
        "B5_lora": b5_summary,
    }
    a4_path = (RUNS_DIR / "ablation_a4_lora.json") if out_dir == RUNS_B5_DIR else (out_dir / "ablation_a4_lora.json")
    a4_path.write_text(json.dumps(a4_report, indent=2), encoding="utf-8")
    print("\n=== B5 SUMMARY ===")
    print(json.dumps(b5_summary, indent=2))


if __name__ == "__main__":
    main()
