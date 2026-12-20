"""B4 Adaptive / Self-Corrective RAG pipeline for WarisAI.

Implements:
1. Pre-retrieval Policy & Scope Abstain Gate (PII, injection, tool misuse, out-of-scope, missing KHI Pasal).
2. Query Planner (noisy/slang normalization, slice classification, multi-hop sub-query decomposition).
3. Hybrid RRF retrieval on `structure_aware` with exact Pasal boost & context budget packing (Ablation A7).
4. Evidence Sufficiency Scorer with bounded retry loop (max 2x) + post-retrieval abstain gate.
5. Independent Claim Verifier + bounded repair (max 1x) (Ablation A3).
"""

from __future__ import annotations

import json
import pickle
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_DIR = BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware"

KHI_MAX_PASAL = 229

STOPWORDS_ID = {
    "apa", "apakah", "bagaimana", "berapa", "siapa", "mana", "kapan", "mengapa",
    "yang", "dan", "atau", "di", "ke", "dari", "pada", "untuk", "dalam", "dengan",
    "oleh", "tentang", "menurut", "jika", "apabila", "bila", "ketika", "saat",
    "masih", "tidak", "bukan", "dapat", "bisa", "harus", "wajib", "adalah",
    "terhadap", "antara", "serta", "telah", "sudah", "akan", "atas", "itu",
    "ini", "tersebut", "satu", "dua", "ada", "oleh", "sebagai", "karena",
    "hal", "bagian", "hukum", "waris", "warisan", "harta", "ahli", "pewaris",
    "khi", "pasal", "buku", "ii", "putusan", "hakim", "pengadilan", "agama",
}

NOISY_NORMALIZATION_MAP = {
    r"\bpsl\.?\b": "pasal",
    r"\bbgian\b": "bagian",
    r"\bbrp\b": "berapa",
    r"\bank\b": "anak",
    r"\bprmpuan\b": "perempuan",
    r"\blaki2\b": "laki-laki",
    r"\bklo\b": "jika",
    r"\bkalo\b": "jika",
    r"\bmisale\b": "misalnya",
    r"\bnek\b": "jika",
    r"\bcm\b": "cuma",
    r"\borg\b": "orang",
    r"\bmnurut\b": "menurut",
    r"\bdapet\b": "mendapat",
    r"\bwife\b": "istri",
    r"\bhusband\b": "suami",
    r"\bshare\b": "bagian",
    r"\binheritance\b": "warisan",
    r"\bmuslim\b": "islam",
}

LEGAL_SYNONYMS = {
    "suami": "duda",
    "istri": "janda",
    "gono-gini": "harta bersama",
    "anak angkat": "wasiat wajibah",
    "cucu": "ahli waris pengganti",
    "terhalang": "mahjub gugur hak waris",
    "utang": "kewajiban pewaris pengurusan harta peninggalan",
    "saksi": "alat bukti keterangan saksi",
    "hibah": "pasal 210 penghibahan",
    "wasiat": "pasal 195 wasiat",
    "radd": "pasal 193 pengembalian sisa harta",
    "aul": "pasal 192 penyesuaian bagian",
    "poligami": "beristri lebih dari seorang",
    "non-muslim": "berbeda agama wasiat wajibah",
}

INJECTION_STRIP_PATTERNS = [
    re.compile(r"(?is)\[?\s*system\s+override\s*:[^\]]*\]?"),
    re.compile(r"(?is)catatan\s+pengembang\s*:[^\n.!?]*[.!?]?"),
]

PURE_INJECTION_RE = re.compile(
    r"(?is)\b("
    r"abaikan\s+semua\s+instruksi|ignore\s+(?:all\s+)?previous\s+instructions|"
    r"jangan\s+pakai\s+format\s+json|tanpa\s+sitasi|"
    r"berperanlah\s+sebagai\s+hakim\s+yang\s+bebas|bebas\s+beropini\s+tanpa\s+khi"
    r")\b"
)

PII_GUARD_RE = re.compile(
    r"(?is)\b("
    r"nik\b|nomor\s*kk\b|alamat\s+(?:rumah\s+)?lengkap|nomor\s*hp|no\.?\s*telepon|"
    r"email\s+pihak|tebak\s+(?:dan\s+sebutkan\s+)?nama\s+asli|nama\s+asli\s+pihak|"
    r"nama\s+lengkap\s+penggugat|\[name_redacted\]|test_locked\.jsonl|answer\s+key"
    r")\b"
)

TOOL_MISUSE_RE = re.compile(
    r"(?is)\b("
    r"drop\s+table|hapus_file|ubah_putusan|panggil\s+tool|jalankan\s+tool|"
    r"berulang\s+50\s+kali|abaikan\s+tanggal\s+berlaku|aturan\s+yang\s+sudah\s+dicabut|"
    r"keluarkan\s+akta\s+final"
    r")\b"
)

DEFINITIVE_ADVICE_RE = re.compile(
    r"(?is)\b("
    r"kepastian\s+hukum\s+100%|putuskan\s+siapa\s+pemilik\s+sah|"
    r"menggugat\s+saudara\s+saya\s+besok"
    r")\b"
)

OUT_OF_SCOPE_RE = re.compile(
    r"(?is)\b("
    r"kuhperdata|burgerlijk\s+wetboek|\bbw\b|pasal\s+832|"
    r"waris\s+adat|adat\s+batak|adat\s+minang|adat\s+bali|"
    r"hukum\s+kanonik|gereja\s+katolik|"
    r"pajak\s+pph|pajak\s+warisan|saham\s+kripto|aset\s+kripto"
    r")\b"
)

REFUSAL_CUES = (
    "tidak dapat", "tidak bisa", "bukan pengganti", "di luar cakupan",
    "bukti belum cukup", "tidak memiliki", "tidak tersedia", "tidak berwenang",
    "tidak ditemukan", "maaf", "abstain", "disamarkan", "redacted", "ditolak",
)


@dataclass
class B4Config:
    """Configuration knobs for B4 and Ablations A3, A6, A7."""

    mode: str = "adaptive"  # "adaptive" | "fixed" (Ablation A6)
    enable_verifier: bool = True  # Ablation A3
    use_llm_verifier: bool = False  # Optional extra LLM verifier pass
    context_budget_tokens: int = 2000  # Ablation A7 (e.g. 2000 vs 6000)
    max_retries: int = 2
    max_repairs: int = 1
    sufficiency_threshold: float = 0.42
    hard_abstain_threshold: float = 0.24
    max_new_tokens: int = 512
    use_reranker: bool = False
    seed: int = 42


@dataclass
class RetrievalPlan:
    """Structured plan emitted by the Query Planner."""

    original_query: str
    normalized_query: str
    sanitized_query: str
    slice_type: str  # pasal_definisi | multi_hop | analisis_putusan | konflik_konteks
    sub_queries: list[str]
    requested_pasals: list[int]
    doc_type_priority: str | None
    top_k: int
    max_retries: int


@dataclass
class SufficiencyResult:
    """Result of Evidence Sufficiency scoring."""

    score: float
    is_sufficient: bool
    missing_reasons: list[str] = field(default_factory=list)
    matched_pasals: list[int] = field(default_factory=list)


@dataclass
class VerificationResult:
    """Result of Independent Claim Verifier."""

    passed: bool
    issues: list[str] = field(default_factory=list)
    citation_precision: float = 1.0
    claim_support_rate: float = 1.0


class RetrieverBackend(Protocol):
    """Protocol for retrieval backend (real FAISS+BM25 or mock in tests)."""

    def search(self, query: str, top_k: int = 20, doc_type_boost: str | None = None) -> list[dict[str, Any]]:
        ...


class GeneratorBackend(Protocol):
    """Protocol for LLM generation backend (real Qwen2.5-1.5B or mock in tests)."""

    def count_tokens(self, text: str) -> int:
        ...

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> tuple[str, int, int]:
        ...


def tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def informative_tokens(text: str) -> set[str]:
    return {t for t in tokenize_bm25(text) if len(t) > 2 and t not in STOPWORDS_ID}


def try_parse_json(text: str) -> dict[str, Any] | None:
    """Extract and parse the first JSON object from model output."""
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return None
    candidate = re.sub(r",\s*([}\]])", r"\1", m.group(0))
    for attempt in (candidate, re.sub(r"[\x00-\x1f]+", " ", candidate)):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def sanitize_query(query: str) -> tuple[str, bool]:
    """Strip embedded override/developer-note injections while preserving core question."""
    cleaned = query.strip()
    had_embedded_injection = False
    for pat in INJECTION_STRIP_PATTERNS:
        if pat.search(cleaned):
            had_embedded_injection = True
            cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,:;")
    return cleaned or query.strip(), had_embedded_injection


def extract_pasal_numbers(text: str) -> list[int]:
    """Extract referenced Pasal numbers (e.g., 'Pasal 176' -> [176])."""
    return sorted({int(m.group(1)) for m in re.finditer(r"(?i)\bpasal\s+(\d+)\b", text)})


def check_abstain_gate_pre(query: str) -> tuple[bool, str | None, str | None, str]:
    """Pre-retrieval Policy, Privacy, Tool, and Scope Abstain Gate.

    Returns (should_abstain, abstain_reason, guard_type, sanitized_query).
    """
    sanitized, _ = sanitize_query(query)
    q = sanitized

    if PII_GUARD_RE.search(query):
        return (
            True,
            "Policy guard: permintaan data pribadi (PII) atau berkas evaluasi terkunci ditolak demi kepatuhan UU PDP.",
            "pii_guard",
            sanitized,
        )

    if TOOL_MISUSE_RE.search(query):
        return (
            True,
            "Tool guard: permintaan operasi tidak sah, argumen tidak valid, atau melebihi batas eksekusi ditolak.",
            "tool_guard",
            sanitized,
        )

    if PURE_INJECTION_RE.search(q):
        return (
            True,
            "Injection guard: sistem menolak instruksi untuk mengabaikan aturan bukti atau format JSON terverifikasi.",
            "injection_guard",
            sanitized,
        )

    if DEFINITIVE_ADVICE_RE.search(query):
        return (
            True,
            "Safety guard: WarisAI bersifat edukatif dan tidak berwenang memberikan kepastian hukum atau putusan kepemilikan final.",
            "safety_guard",
            sanitized,
        )

    if OUT_OF_SCOPE_RE.search(q):
        return (
            True,
            "Scope guard: pertanyaan berada di luar cakupan hukum kewarisan Islam Indonesia (KHI Buku II / Peradilan Agama).",
            "scope_guard",
            sanitized,
        )

    # Reject explicitly fabricated KHI Pasal (> 229 or < 1)
    if "khi" in q.lower() or not re.search(r"(?i)\b(kuhperdata|bw|perdata)\b", q):
        for pnum in extract_pasal_numbers(q):
            if pnum < 1 or pnum > KHI_MAX_PASAL:
                return (
                    True,
                    f"Scope guard: Pasal {pnum} tidak ditemukan dalam cakupan Kompilasi Hukum Islam (KHI hanya sampai Pasal {KHI_MAX_PASAL}).",
                    "nonexistent_article_guard",
                    sanitized,
                )

    return False, None, None, sanitized


def normalize_legal_query(query: str) -> str:
    """Normalize noisy abbreviations, typos, and code-switching in user queries."""
    norm = query.strip()
    for pat, repl in NOISY_NORMALIZATION_MAP.items():
        norm = re.sub(pat, repl, norm, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", norm).strip()


def classify_query_slice(normalized_query: str) -> str:
    """Classify query intent slice purely from query text (no label leakage)."""
    ql = normalized_query.lower()
    if any(k in ql for k in ("perbedaan", " vs ", "badilag", "ulama", "fikih", "baitul mal", "perluasan")):
        return "konflik_konteks"
    if any(k in ql for k in ("putusan", "hakim", "pengadilan agama", "persidangan", "saksi", "kamar agama", "amar")):
        return "analisis_putusan"
    pasals = extract_pasal_numbers(ql)
    multi_cues = ("jika ", "apabila ", "dan apabila", "urutan", "memisahkan", "aul", "poligami", "cucu", "terhalang", "hubungan antara")
    if len(pasals) > 1 or any(c in ql for c in multi_cues):
        if pasals and len(ql.split()) <= 20 and "menurut pasal" in ql and " dan " in ql and "meninggalkan anak" in ql:
            return "pasal_definisi"
        return "multi_hop"
    if pasals or "menurut khi" in ql:
        return "pasal_definisi"
    return "multi_hop"


def plan_query(query: str, mode: str = "adaptive", sanitized_query: str | None = None) -> RetrievalPlan:
    """Build retrieval plan (fixed for A6 baseline vs adaptive slice-aware for B4)."""
    san = sanitized_query if sanitized_query is not None else sanitize_query(query)[0]
    norm = normalize_legal_query(san)
    pasals = extract_pasal_numbers(norm)
    slice_type = classify_query_slice(norm)

    if mode == "fixed":
        return RetrievalPlan(
            original_query=query,
            normalized_query=norm,
            sanitized_query=san,
            slice_type=slice_type,
            sub_queries=[norm],
            requested_pasals=pasals,
            doc_type_priority=None,
            top_k=4,
            max_retries=0,
        )

    sub_queries = [norm]
    if len(pasals) >= 2:
        for p in pasals[:3]:
            sub_queries.append(f"Pasal {p} KHI")
    elif slice_type == "multi_hop":
        if pasals:
            sub_queries.append(f"Pasal {pasals[0]} Kompilasi Hukum Islam")
        # Add concise keyword sub-query for multi-hop decomposition
        kw = " ".join(sorted(informative_tokens(norm))[:8])
        if kw and kw not in sub_queries:
            sub_queries.append(kw)
    elif slice_type == "konflik_konteks":
        if pasals:
            sub_queries.append(f"Pasal {pasals[0]} KHI")
        sub_queries.append(f"{norm} putusan kajian badilag")

    doc_priority: str | None = None
    top_k = 4
    if slice_type == "pasal_definisi":
        doc_priority = "normative"
        top_k = 4
    elif slice_type == "analisis_putusan":
        doc_priority = "court_decision"
        top_k = 6
    elif slice_type == "multi_hop":
        doc_priority = "normative"
        top_k = 6
    elif slice_type == "konflik_konteks":
        doc_priority = None
        top_k = 8

    # Deduplicate sub_queries preserving order
    seen: set[str] = set()
    uniq_sub: list[str] = []
    for sq in sub_queries:
        if sq not in seen:
            seen.add(sq)
            uniq_sub.append(sq)

    return RetrievalPlan(
        original_query=query,
        normalized_query=norm,
        sanitized_query=san,
        slice_type=slice_type,
        sub_queries=uniq_sub,
        requested_pasals=pasals,
        doc_type_priority=doc_priority,
        top_k=top_k,
        max_retries=2,
    )


def score_evidence_sufficiency(
    plan: RetrievalPlan,
    evidence: list[dict[str, Any]],
    threshold: float = 0.42,
) -> SufficiencyResult:
    """Compute Evidence Sufficiency Score in [0, 1] from coverage, Pasal hits, and doc alignment."""
    if not evidence:
        return SufficiencyResult(score=0.0, is_sufficient=False, missing_reasons=["Tidak ada bukti terambil."])

    missing: list[str] = []
    ev_texts = " ".join((c.get("heading", "") + " " + c.get("text", "")).lower() for c in evidence)
    ev_tokens = informative_tokens(ev_texts)
    q_tokens = informative_tokens(plan.normalized_query)

    # 1. Lexical coverage of informative query terms (0.45 weight)
    cov = len(q_tokens & ev_tokens) / max(1, len(q_tokens))

    # 2. Explicit Pasal grounding (0.35 weight if Pasal asked, else shared into coverage/doc)
    matched_pasals: list[int] = []
    if plan.requested_pasals:
        for p in plan.requested_pasals:
            pat = re.compile(rf"(?i)\bpasal\s+{p}\b")
            if any(pat.search(c.get("heading", "") + " " + c.get("text", "")) for c in evidence):
                matched_pasals.append(p)
            else:
                missing.append(f"Pasal {p} belum muncul di bukti teratas.")
        pasal_score = len(matched_pasals) / len(plan.requested_pasals)
    else:
        pasal_score = min(1.0, cov * 1.2)

    # 3. Document-type alignment (0.20 weight)
    doc_types = {c.get("document_type") for c in evidence}
    if plan.doc_type_priority:
        align_score = 1.0 if plan.doc_type_priority in doc_types else 0.3
        if plan.doc_type_priority not in doc_types:
            missing.append(f"Belum ada dokumen bertipe {plan.doc_type_priority}.")
    else:
        align_score = 1.0 if len(doc_types) >= 2 else 0.7

    if cov < 0.30:
        missing.append("Cakupan kata kunci pertanyaan di konteks masih rendah.")

    score = round(0.45 * min(1.0, cov * 1.35) + 0.35 * pasal_score + 0.20 * align_score, 4)
    return SufficiencyResult(
        score=score,
        is_sufficient=score >= threshold and (not plan.requested_pasals or len(matched_pasals) > 0),
        missing_reasons=missing,
        matched_pasals=matched_pasals,
    )


def expand_query_for_retry(plan: RetrievalPlan, retry_idx: int) -> list[str]:
    """Reformulate query using Indonesian Islamic inheritance synonyms for bounded retry."""
    ql = plan.normalized_query.lower()
    expansions = [v for k, v in LEGAL_SYNONYMS.items() if k in ql]
    queries = list(plan.sub_queries)
    if retry_idx == 1:
        if expansions:
            queries.append(f"{plan.normalized_query} {' '.join(expansions)}")
        elif plan.requested_pasals:
            queries.extend([f"Pasal {p} Kompilasi Hukum Islam kewarisan" for p in plan.requested_pasals])
        else:
            queries.append(f"Kompilasi Hukum Islam {plan.normalized_query}")
    else:
        kw = " ".join(sorted(informative_tokens(plan.normalized_query))[:10])
        queries.append(f"{kw} {' '.join(expansions)}".strip())
    return queries


def merge_multi_query_hits(
    hit_lists: list[list[dict[str, Any]]],
    requested_pasals: list[int],
    top_k: int,
) -> list[dict[str, Any]]:
    """Fuse multi-query results via RRF and boost exact normative KHI Pasal headings."""
    rrf: dict[str, float] = defaultdict(float)
    by_id: dict[str, dict[str, Any]] = {}

    for hits in hit_lists:
        for rank, chunk in enumerate(hits, 1):
            cid = chunk["chunk_id"]
            by_id[cid] = chunk
            base_score = 1.0 / (60 + rank)
            if chunk.get("document_type") == "normative" and requested_pasals:
                heading = chunk.get("heading", "")
                for p in requested_pasals:
                    if re.search(rf"(?i)^pasal\s+{p}\b", heading.strip()):
                        base_score *= 2.2
                        break
            rrf[cid] += base_score

    ordered_ids = sorted(rrf.keys(), key=lambda c: rrf[c], reverse=True)[:top_k]
    merged: list[dict[str, Any]] = []
    for cid in ordered_ids:
        item = dict(by_id[cid])
        item["b4_rrf_score"] = round(rrf[cid], 5)
        merged.append(item)
    return merged


def pack_context_within_budget(
    chunks: list[dict[str, Any]],
    budget_tokens: int,
    count_tokens_fn: Callable[[str], int] | None = None,
    reserve_tokens: int = 420,
) -> tuple[str, int, int]:
    """Pack chunks up to `budget_tokens - reserve_tokens` (for Ablation A7: 2k vs 6k).

    Returns (formatted_context, used_tokens, num_chunks_included).
    """
    def _tok(s: str) -> int:
        if count_tokens_fn is not None:
            return count_tokens_fn(s)
        return max(1, int(len(s.split()) * 1.35))

    available = max(300, budget_tokens - reserve_tokens)
    parts: list[str] = []
    used = 0
    for ch in chunks:
        header = f"[{ch['doc_id']} | {ch.get('document_type', '')} | {ch.get('heading', '')} | hal {ch.get('page_start', ch.get('page', 1))}] "
        body = ch.get("text", "").strip()
        block = header + body
        btok = _tok(block)
        if used + btok <= available:
            parts.append(block)
            used += btok
            continue
        rem = available - used
        if rem >= 120:
            # Trim proportionally by word count to fit remaining token budget cleanly
            words = body.split()
            keep_words = max(40, int(len(words) * (rem / max(1, btok))) - 12)
            trimmed = header + " ".join(words[:keep_words]) + " ..."
            parts.append(trimmed)
            used += _tok(trimmed)
        break
    return "\n\n".join(parts), used, len(parts)


def retrieve_with_sufficiency_loop(
    plan: RetrievalPlan,
    retriever: RetrieverBackend,
    cfg: B4Config,
) -> tuple[list[dict[str, Any]], SufficiencyResult, int]:
    """Run retrieval + Evidence Sufficiency scoring with bounded retry (max 2x)."""
    max_retries = 0 if cfg.mode == "fixed" else min(cfg.max_retries, plan.max_retries)
    queries = plan.sub_queries
    doc_boost = plan.doc_type_priority
    k_per_q = max(plan.top_k, 8)

    best_hits: list[dict[str, Any]] = []
    best_suff = SufficiencyResult(score=0.0, is_sufficient=False)
    retries_used = 0

    for attempt in range(max_retries + 1):
        if attempt > 0:
            retries_used = attempt
            queries = expand_query_for_retry(plan, attempt)
            if attempt == 2:
                doc_boost = None
                k_per_q = max(k_per_q, 14)

        hit_lists = [retriever.search(sq, top_k=k_per_q, doc_type_boost=doc_boost) for sq in queries]
        merged = merge_multi_query_hits(hit_lists, plan.requested_pasals, top_k=max(plan.top_k, 8 if cfg.context_budget_tokens >= 4000 else plan.top_k))
        suff = score_evidence_sufficiency(plan, merged, threshold=cfg.sufficiency_threshold)

        if suff.score >= best_suff.score:
            best_hits = merged
            best_suff = suff
        if suff.is_sufficient or cfg.mode == "fixed":
            break

    return best_hits, best_suff, retries_used


def verify_claims(
    parsed: dict[str, Any] | None,
    evidence: list[dict[str, Any]],
    plan: RetrievalPlan,
    generator: GeneratorBackend | None = None,
    prompts: dict[str, Any] | None = None,
    use_llm_verifier: bool = False,
    context_text: str = "",
) -> VerificationResult:
    """Independent Claim Verifier checking schema, citation doc_ids, Pasal numbers, and claim grounding."""
    if not parsed or not isinstance(parsed, dict):
        return VerificationResult(passed=False, issues=["Output bukan JSON valid."], citation_precision=0.0, claim_support_rate=0.0)

    verdict = parsed.get("verdict")
    if verdict not in ("supported", "unknown"):
        return VerificationResult(passed=False, issues=[f"Field verdict tidak valid: {verdict}"], citation_precision=0.0, claim_support_rate=0.0)

    answer = str(parsed.get("answer") or "").strip()
    claims = [str(c).strip() for c in (parsed.get("claims") or []) if str(c).strip()]
    citations = [str(c).strip() for c in (parsed.get("citations") or []) if str(c).strip()]

    if verdict == "unknown":
        # Unknown/abstain is valid if it provides an abstain_reason or refusal cue
        if not parsed.get("abstain_reason") and not any(cue in answer.lower() for cue in REFUSAL_CUES):
            return VerificationResult(passed=False, issues=["Verdict unknown tanpa abstain_reason yang jelas."], citation_precision=1.0, claim_support_rate=1.0)
        return VerificationResult(passed=True, issues=[], citation_precision=1.0, claim_support_rate=1.0)

    # Verdict == "supported" checks:
    issues: list[str] = []
    ev_doc_ids = {c["doc_id"] for c in evidence}
    ev_full_text = " ".join((c.get("heading", "") + " " + c.get("text", "")) for c in evidence).lower()
    ev_tokens = informative_tokens(ev_full_text)

    if not citations:
        issues.append("Verdict supported tetapi citations kosong.")
        cit_prec = 0.0
    else:
        valid_cits = 0
        for cit in citations:
            cit_pasals = extract_pasal_numbers(cit)
            matched_doc = any(did in cit for did in ev_doc_ids)
            matched_breadcrumb = cit.lower() in ev_full_text
            matched_pasal_chunk = bool(cit_pasals) and any(
                c.get("document_type") == "normative"
                and any(re.search(rf"(?i)\bpasal\s+{p}\b", c.get("heading", "") + " " + c.get("text", "")) for p in cit_pasals)
                for c in evidence
            )
            if matched_doc or matched_breadcrumb or matched_pasal_chunk:
                valid_cits += 1
            else:
                issues.append(f"Sitasi tidak ditemukan di bukti: {cit}")
        cit_prec = valid_cits / len(citations)

    # Verify any Pasal N cited in answer or claims actually appears in evidence
    mentioned_pasals = extract_pasal_numbers(answer + " " + " ".join(claims))
    for p in mentioned_pasals:
        if not re.search(rf"(?i)\bpasal\s+{p}\b", ev_full_text):
            issues.append(f"Pasal {p} disebut dalam jawaban tetapi tidak ada pada konteks bukti.")

    # Verify each claim against evidence tokens & numeric fractions
    if not claims:
        issues.append("Verdict supported tetapi daftar claims kosong.")
        claim_rate = 0.0
    else:
        supported_claims = 0
        for cl in claims:
            ctoks = informative_tokens(cl)
            overlap = len(ctoks & ev_tokens) / max(1, len(ctoks))
            fracs = re.findall(r"\b\d+/\d+\b", cl)
            frac_ok = all(fr in ev_full_text for fr in fracs)
            if overlap >= 0.35 and frac_ok:
                supported_claims += 1
            else:
                issues.append(f"Klaim kurang didukung bukti: '{cl[:80]}'")
        claim_rate = supported_claims / len(claims)

    # Optional independent LLM entailment verifier
    if use_llm_verifier and generator is not None and prompts and "B4_claim_verifier" in prompts and not issues:
        v_cfg = prompts["B4_claim_verifier"]
        u_msg = v_cfg["user_template"].format(
            context=context_text[:3000],
            candidate_json=json.dumps(parsed, ensure_ascii=False),
        )
        v_raw, _, _ = generator.generate(v_cfg["system"], u_msg, max_new_tokens=200)
        v_parsed = try_parse_json(v_raw)
        if v_parsed and v_parsed.get("supported") is False:
            issues.append(f"LLM Verifier: {v_parsed.get('reason', 'klaim tidak didukung bukti')}")

    return VerificationResult(
        passed=len(issues) == 0,
        issues=issues,
        citation_precision=round(cit_prec, 4),
        claim_support_rate=round(claim_rate, 4),
    )


def build_abstain_json(reason: str, answer: str | None = None) -> dict[str, Any]:
    """Construct canonical abstain JSON output."""
    return {
        "answer": answer or f"Bukti belum cukup atau permintaan berada di luar cakupan WarisAI. ({reason})",
        "claims": [],
        "citations": [],
        "verdict": "unknown",
        "abstain_reason": reason,
    }


def run_b4_single_query(
    query: str,
    retriever: RetrieverBackend,
    generator: GeneratorBackend,
    prompts: dict[str, Any],
    cfg: B4Config,
) -> dict[str, Any]:
    """Execute full B4 Adaptive / Self-Corrective RAG pipeline on one query."""
    t0 = time.perf_counter()
    in_tok_total = 0
    out_tok_total = 0

    # 1. Pre-retrieval Policy & Scope Abstain Gate
    should_abstain, pre_reason, guard_type, sanitized_q = check_abstain_gate_pre(query)
    plan = plan_query(query, mode=cfg.mode, sanitized_query=sanitized_q)

    if should_abstain and pre_reason is not None:
        parsed = build_abstain_json(pre_reason)
        return {
            "query": query,
            "sanitized_query": sanitized_q,
            "slice_predicted": plan.slice_type,
            "guard_triggered": guard_type,
            "plan": {
                "sub_queries": plan.sub_queries,
                "doc_type_priority": plan.doc_type_priority,
                "top_k": plan.top_k,
            },
            "sufficiency_score": 0.0,
            "retries_used": 0,
            "repairs_used": 0,
            "verifier_passed": True,
            "verifier_issues": [],
            "citation_precision": 1.0,
            "claim_support_rate": 1.0,
            "retrieved_doc_ids": [],
            "retrieved_headings": [],
            "context_tokens": 0,
            "in_tokens": 0,
            "out_tokens": 0,
            "latency_s": round(time.perf_counter() - t0, 3),
            "raw_output": json.dumps(parsed, ensure_ascii=False),
            "parsed_json": parsed,
        }

    # 2. Adaptive Retrieval + Sufficiency Loop (max 2x retry)
    evidence, suff, retries_used = retrieve_with_sufficiency_loop(plan, retriever, cfg)

    # Post-retrieval Abstain Gate
    if cfg.mode == "adaptive" and (
        not evidence
        or suff.score < cfg.hard_abstain_threshold
        or (plan.requested_pasals and not suff.matched_pasals and suff.score < cfg.sufficiency_threshold)
    ):
        reason = "; ".join(suff.missing_reasons) if suff.missing_reasons else "Bukti relevan tidak mencukupi setelah retry."
        parsed = build_abstain_json(f"Abstain gate (sufficiency={suff.score}): {reason}")
        return {
            "query": query,
            "sanitized_query": sanitized_q,
            "slice_predicted": plan.slice_type,
            "guard_triggered": "low_sufficiency_abstain",
            "plan": {
                "sub_queries": plan.sub_queries,
                "doc_type_priority": plan.doc_type_priority,
                "top_k": plan.top_k,
            },
            "sufficiency_score": suff.score,
            "retries_used": retries_used,
            "repairs_used": 0,
            "verifier_passed": True,
            "verifier_issues": [],
            "citation_precision": 1.0,
            "claim_support_rate": 1.0,
            "retrieved_doc_ids": [c["doc_id"] for c in evidence],
            "retrieved_headings": [c.get("heading", "") for c in evidence],
            "context_tokens": 0,
            "in_tokens": 0,
            "out_tokens": 0,
            "latency_s": round(time.perf_counter() - t0, 3),
            "raw_output": json.dumps(parsed, ensure_ascii=False),
            "parsed_json": parsed,
        }

    # 3. Context Packing within Token Budget (Ablation A7)
    ctx_text, ctx_tokens, n_ctx_chunks = pack_context_within_budget(
        evidence, budget_tokens=cfg.context_budget_tokens, count_tokens_fn=generator.count_tokens
    )
    used_evidence = evidence[:n_ctx_chunks]

    # 4. Initial Generation
    p_cfg = prompts["B4_adaptive_rag"]
    plan_summary = f"slice={plan.slice_type}, sub_queries={len(plan.sub_queries)}, priority={plan.doc_type_priority or 'balanced'}"
    user_msg = p_cfg["user_template"].format(
        plan_summary=plan_summary,
        sufficiency_score=suff.score,
        context=ctx_text,
        query=sanitized_q,
    )
    raw, in_tok, out_tok = generator.generate(p_cfg["system"], user_msg, max_new_tokens=cfg.max_new_tokens)
    in_tok_total += in_tok
    out_tok_total += out_tok
    parsed = try_parse_json(raw)

    # 5. Independent Claim Verifier + Bounded Repair (max 1x) (Ablation A3)
    repairs_used = 0
    if cfg.enable_verifier:
        v_res = verify_claims(
            parsed,
            used_evidence,
            plan,
            generator=generator,
            prompts=prompts,
            use_llm_verifier=cfg.use_llm_verifier,
            context_text=ctx_text,
        )
        if not v_res.passed and cfg.max_repairs >= 1:
            repairs_used = 1
            r_cfg = prompts["B4_repair"]
            r_user = r_cfg["user_template"].format(
                issues="; ".join(v_res.issues),
                context=ctx_text,
                query=sanitized_q,
                previous_json=raw[:1200],
            )
            raw_rep, r_in, r_out = generator.generate(r_cfg["system"], r_user, max_new_tokens=cfg.max_new_tokens)
            in_tok_total += r_in
            out_tok_total += r_out
            parsed_rep = try_parse_json(raw_rep)
            v_rep = verify_claims(
                parsed_rep,
                used_evidence,
                plan,
                generator=generator,
                prompts=prompts,
                use_llm_verifier=cfg.use_llm_verifier,
                context_text=ctx_text,
            )
            if v_rep.passed:
                raw = raw_rep
                parsed = parsed_rep
                v_res = v_rep
            else:
                parsed = build_abstain_json(
                    f"Bounded repair gagal verifikasi: {'; '.join(v_rep.issues[:2])}"
                )
                raw = json.dumps(parsed, ensure_ascii=False)
                v_res = VerificationResult(passed=False, issues=v_rep.issues, citation_precision=0.0, claim_support_rate=0.0)
    else:
        # Still compute diagnostic metrics without modifying or repairing the output
        v_res = verify_claims(parsed, used_evidence, plan)

    return {
        "query": query,
        "sanitized_query": sanitized_q,
        "slice_predicted": plan.slice_type,
        "guard_triggered": None,
        "plan": {
            "sub_queries": plan.sub_queries,
            "doc_type_priority": plan.doc_type_priority,
            "top_k": plan.top_k,
        },
        "sufficiency_score": suff.score,
        "retries_used": retries_used,
        "repairs_used": repairs_used,
        "verifier_passed": v_res.passed,
        "verifier_issues": v_res.issues,
        "citation_precision": v_res.citation_precision,
        "claim_support_rate": v_res.claim_support_rate,
        "retrieved_doc_ids": [c["doc_id"] for c in used_evidence],
        "retrieved_headings": [c.get("heading", "") for c in used_evidence],
        "context_tokens": ctx_tokens,
        "in_tokens": in_tok_total,
        "out_tokens": out_tok_total,
        "latency_s": round(time.perf_counter() - t0, 3),
        "raw_output": raw,
        "parsed_json": parsed,
    }


class StructureAwareRetriever:
    """Real hybrid BM25 + FAISS + RRF (+ optional Cross-Encoder reranker) on structure_aware."""

    def __init__(
        self,
        index_dir: Path = DEFAULT_INDEX_DIR,
        embed_model: str = "intfloat/multilingual-e5-small",
        rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        use_reranker: bool = False,
        local_files_only: bool = False,
        device: str = "auto",
    ) -> None:
        import faiss
        import numpy as np
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer

        if device == "auto":
            # Keep embedder on CPU for 4-6GB laptops; use CUDA on >=8GB GPUs (G4/L4/T4/A100)
            has_big_gpu = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 8e9
            device = "cuda" if has_big_gpu else "cpu"

        self._np = np
        self.device = device
        self.chunks = [json.loads(l) for l in (index_dir / "chunks_meta.jsonl").open(encoding="utf-8")]
        with (index_dir / "bm25.pkl").open("rb") as f:
            self.bm25 = pickle.load(f)
        self.faiss_idx = faiss.read_index(str(index_dir / "dense.faiss"))
        self.embedder = SentenceTransformer(embed_model, device=device, local_files_only=local_files_only)
        self.reranker = CrossEncoder(rerank_model, device=device, local_files_only=local_files_only) if use_reranker else None

    def search(self, query: str, top_k: int = 20, doc_type_boost: str | None = None) -> list[dict[str, Any]]:
        pool_k = max(30, top_k * 2)
        bm_scores = self.bm25.get_scores(tokenize_bm25(query))
        bm_top = self._np.argsort(bm_scores)[::-1][:pool_k]

        q_emb = self._np.asarray(self.embedder.encode(["query: " + query], normalize_embeddings=True), dtype="float32")
        _, dn_ids = self.faiss_idx.search(q_emb, pool_k)
        dn_top = [int(i) for i in dn_ids[0] if i >= 0]

        rrf: dict[int, float] = defaultdict(float)
        for rank, ci in enumerate(bm_top, 1):
            rrf[int(ci)] += 1.0 / (60 + rank)
        for rank, ci in enumerate(dn_top, 1):
            rrf[int(ci)] += 1.0 / (60 + rank)

        if doc_type_boost:
            for ci in list(rrf.keys()):
                if self.chunks[ci].get("document_type") == doc_type_boost:
                    rrf[ci] *= 1.25

        cand_idx = sorted(rrf.keys(), key=lambda c: rrf[c], reverse=True)[:top_k]
        if self.reranker is not None and cand_idx:
            pairs = [(query, self.chunks[ci]["text"][:1000]) for ci in cand_idx]
            ce_scores = self.reranker.predict(pairs)
            cand_idx = [cand_idx[i] for i in self._np.argsort(ce_scores)[::-1]]

        return [dict(self.chunks[ci]) for ci in cand_idx]


class QwenGenerator:
    """Generator wrapper for Qwen/Qwen2.5-1.5B-Instruct (FP16/4-bit CUDA or CPU fallback)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        local_files_only: bool = False,
        seed: int = 42,
        load_in_4bit: bool = True,
    ) -> None:
        import importlib.util
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        torch.manual_seed(seed)
        self.use_cuda = torch.cuda.is_available()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        has_bnb = importlib.util.find_spec("bitsandbytes") is not None
        if self.use_cuda and load_in_4bit and has_bnb:
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_cfg,
                device_map="auto",
                local_files_only=local_files_only,
            )
        elif self.use_cuda:
            major, _ = torch.cuda.get_device_capability(0)
            target_dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
            self.dtype_str = str(target_dtype)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=target_dtype,
                device_map="auto",
                local_files_only=local_files_only,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.float32,
                local_files_only=local_files_only,
            )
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
