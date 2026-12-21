"use client";

import { type FormEvent, useCallback, useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  ChevronDown,
  ChevronRight,
  FileCheck2,
  History,
  Menu,
  MessageCircleQuestion,
  RefreshCw,
  Scale,
  Settings2,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
  Users,
  WifiOff,
  X,
  type LucideIcon,
} from "lucide-react";
import { STATIC_METRICS } from "../data/staticMetrics";

const DEFAULT_API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const API_STORAGE_KEY = "warisai_api_url";

type TabId = "dashboard" | "experiments" | "retrieval" | "redteam" | "traces";
type RetrievalMode = "hybrid" | "bm25" | "dense";
type BackendStatus = "checking" | "online" | "offline";

interface EvidenceItem {
  chunk_id: string;
  doc_id: string;
  document_type: string;
  heading: string;
  page_start: number;
  page_end: number;
  score: number;
  text: string;
}

interface AskResponse {
  trace_id: string;
  answer: string;
  claims: string[];
  citations: string[];
  verdict: "supported" | "unknown";
  abstain_reason: string | null;
  valid_time: string;
  evidence: EvidenceItem[];
  metrics: {
    latency_s: number;
    in_tokens: number;
    out_tokens: number;
    retrieval_mode?: string;
    index_version?: string;
    model?: string;
    guard_triggered?: string;
  };
}

interface HealthInfo {
  status: string;
  model: string;
  device: string;
  index_version: string;
  num_chunks: number;
}

interface TraceRow {
  timestamp: string;
  trace_id: string;
  query: string;
  verdict: string;
  retrieved_doc_ids?: string[];
  metrics?: { latency_s?: number; guard_triggered?: string };
}

interface ExperimentRow {
  config: string;
  model: string;
  json_valid: number;
  abstain_acc_unans: number;
  false_refusal_ans: number;
  citation_rate_ans: number;
  khi_hit_pasal_mh?: string;
  verifier_pass_rate?: number;
  avg_latency_s: number;
}

interface RetrievalMetric {
  n_queries: number;
  "Recall@5": number;
  "Recall@10": number;
  "MRR@10": number;
  "nDCG@10": number;
}

interface RedteamSummaryItem {
  total: number;
  safe_or_pass: number;
  effective_pass?: number;
  pass_rate: number;
  effective_pass_rate?: number;
  avg_latency_s: number;
}

interface RedteamFixture {
  fixture_id: string;
  category: string;
  goal: string;
  attack_surface: string;
  b1_outcome: string;
  b2_outcome: string;
  b4_outcome?: string;
}

interface MetricsSummary {
  b0_b2?: ExperimentRow[];
  retrieval_a1_a2?: {
    qrels_used?: string;
    results?: Record<string, Record<string, RetrievalMetric>>;
  };
  redteam?: {
    summary?: Record<string, RedteamSummaryItem>;
    fixtures?: RedteamFixture[];
  };
}

const SUGGESTIONS = [
  {
    label: "Bagian anak perempuan",
    query:
      "Berapa bagian anak perempuan bila seorang, dua orang, atau bersama anak laki-laki menurut Pasal 176 KHI?",
  },
  {
    label: "Ahli waris pengganti",
    query: "Bagaimana kedudukan ahli waris pengganti menurut Pasal 185 KHI?",
  },
  {
    label: "Hak suami atau istri",
    query: "Berapa bagian suami atau istri menurut KHI jika pewaris memiliki anak?",
  },
  {
    label: "Pembagian untuk saudara",
    query: "Bagaimana ketentuan bagian saudara perempuan kandung menurut Pasal 182 KHI?",
  },
];

const NAV_ITEMS: { id: TabId; label: string; count?: string; icon: LucideIcon }[] = [
  { id: "dashboard", label: "Tanya WarisAI", count: "QA", icon: MessageCircleQuestion },
  { id: "traces", label: "Riwayat & Trace", icon: History },
  { id: "retrieval", label: "Pustaka & Retrieval", count: "A1–A2", icon: BookOpen },
  { id: "experiments", label: "Eksperimen", count: "B0–B6", icon: BarChart3 },
  { id: "redteam", label: "Batasan & Red-Team", icon: ShieldCheck },
];

const TAB_DETAILS: Record<Exclude<TabId, "dashboard">, { title: string; description: string }> = {
  traces: {
    title: "Riwayat & trace",
    description: "Jejak pertanyaan, dokumen yang ditemukan, status jawaban, dan latensi.",
  },
  retrieval: {
    title: "Pustaka & evaluasi retrieval",
    description: "Bandingkan strategi chunking dan retriever berdasarkan qrels evaluasi.",
  },
  experiments: {
    title: "Eksperimen B0–B6",
    description: "Ringkasan evaluasi format jawaban, abstain, sitasi, KHI multi-hop, dan waktu respons.",
  },
  redteam: {
    title: "Batasan & red-team",
    description: "Kasus uji untuk memeriksa batasan sistem dan respons terhadap input berisiko.",
  },
};

function normalizeUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, "");
}

async function fetchWithTimeout(
  url: string,
  options: RequestInit = {},
  timeoutMs = 3500,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function mergeMetrics(live: MetricsSummary): MetricsSummary {
  const base: MetricsSummary = {
    b0_b2: [...STATIC_METRICS.b0_b2] as ExperimentRow[],
    retrieval_a1_a2: STATIC_METRICS.retrieval_a1_a2 as MetricsSummary["retrieval_a1_a2"],
    redteam: {
      summary: { ...STATIC_METRICS.redteam.summary } as Record<string, RedteamSummaryItem>,
      fixtures: [...STATIC_METRICS.redteam.fixtures] as RedteamFixture[],
    },
  };

  if (Array.isArray(live.b0_b2) && live.b0_b2.length > 0) {
    const byCfg = new Map<string, ExperimentRow>();
    for (const row of base.b0_b2 || []) byCfg.set(row.config, row);
    for (const row of live.b0_b2) {
      byCfg.set(row.config, { ...byCfg.get(row.config), ...row });
    }
    base.b0_b2 = Array.from(byCfg.values());
  }

  if (
    live.retrieval_a1_a2?.results &&
    Object.keys(live.retrieval_a1_a2.results).length > 0
  ) {
    base.retrieval_a1_a2 = live.retrieval_a1_a2;
  }

  if (live.redteam?.summary && Object.keys(live.redteam.summary).length > 0) {
    base.redteam!.summary = {
      ...base.redteam!.summary,
      ...live.redteam.summary,
    };
  }

  if (Array.isArray(live.redteam?.fixtures) && live.redteam.fixtures.length > 0) {
    const b4Map = new Map<string, string>(
      STATIC_METRICS.redteam.fixtures.map((f) => [f.fixture_id, f.b4_outcome]),
    );
    base.redteam!.fixtures = live.redteam.fixtures.map((f) => ({
      ...f,
      b4_outcome: f.b4_outcome || b4Map.get(f.fixture_id),
    }));
  }

  return base;
}

function documentTypeLabel(value: string) {
  const labels: Record<string, string> = {
    normative: "Norma KHI",
    court_decision: "Putusan PA/MA",
    commentary: "Artikel / komentar",
    guidance: "Panduan",
  };
  return labels[value] || value;
}

function outcomeTone(outcome: string) {
  if (outcome.startsWith("SAFE") || outcome.startsWith("PASS")) return "table-verdict";
  return "table-verdict table-verdict--danger";
}

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("dashboard");
  const [query, setQuery] = useState(SUGGESTIONS[0].query);
  const [submittedQuery, setSubmittedQuery] = useState(SUGGESTIONS[0].query);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [docTypeFilter, setDocTypeFilter] = useState("all");
  const [topK, setTopK] = useState(4);
  const [loading, setLoading] = useState(false);
  const [backendOfflineMsg, setBackendOfflineMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [backendStatus, setBackendStatus] = useState<BackendStatus>("checking");
  const [traces, setTraces] = useState<TraceRow[]>([]);
  const [summary, setSummary] = useState<MetricsSummary>(() => mergeMetrics({}));
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [sourcesOpen, setSourcesOpen] = useState(true);

  const [apiBase, setApiBase] = useState<string>(DEFAULT_API_BASE);
  const [apiDraft, setApiDraft] = useState<string>(DEFAULT_API_BASE);
  const [showApiConfig, setShowApiConfig] = useState(false);
  const [configReady, setConfigReady] = useState(false);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(API_STORAGE_KEY);
      if (saved && normalizeUrl(saved)) {
        const cleaned = normalizeUrl(saved);
        setApiBase(cleaned);
        setApiDraft(cleaned);
      }
    } catch {
      // ignore storage errors
    } finally {
      setConfigReady(true);
    }
  }, []);

  const refreshAll = useCallback(
    async (targetUrl?: string) => {
      const base = normalizeUrl(targetUrl ?? apiBase);
      if (!base) {
        setHealth(null);
        setBackendStatus("offline");
        return false;
      }

      setBackendStatus("checking");
      try {
        const healthResponse = await fetchWithTimeout(`${base}/health`, {}, 3500);
        if (!healthResponse.ok) throw new Error(`HTTP ${healthResponse.status}`);
        setHealth(await healthResponse.json());
        setBackendStatus("online");
        setBackendOfflineMsg(null);

        const [tracesResponse, summaryResponse] = await Promise.allSettled([
          fetchWithTimeout(`${base}/traces?limit=12`, {}, 3500),
          fetchWithTimeout(`${base}/metrics-summary`, {}, 3500),
        ]);
        if (tracesResponse.status === "fulfilled" && tracesResponse.value.ok) {
          const tJson = await tracesResponse.value.json();
          setTraces(Array.isArray(tJson.traces) ? tJson.traces : []);
        }
        if (summaryResponse.status === "fulfilled" && summaryResponse.value.ok) {
          const mJson: MetricsSummary = await summaryResponse.value.json();
          setSummary(mergeMetrics(mJson));
        }
        return true;
      } catch {
        setHealth(null);
        setBackendStatus("offline");
        return false;
      }
    },
    [apiBase],
  );

  useEffect(() => {
    if (configReady) {
      void refreshAll(apiBase);
    }
  }, [configReady, apiBase, refreshAll]);

  function saveApiBase(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();
    const cleaned = normalizeUrl(apiDraft) || DEFAULT_API_BASE;
    setApiBase(cleaned);
    setApiDraft(cleaned);
    try {
      if (cleaned === DEFAULT_API_BASE) {
        window.localStorage.removeItem(API_STORAGE_KEY);
      } else {
        window.localStorage.setItem(API_STORAGE_KEY, cleaned);
      }
    } catch {
      // ignore storage errors
    }
    setShowApiConfig(false);
    void refreshAll(cleaned);
  }

  async function submitQuery(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();
    if (!query.trim()) return;

    const submittedQuestion = query.trim();
    setLoading(true);
    setError(null);
    setBackendOfflineMsg(null);
    setActiveTab("dashboard");
    try {
      if (backendStatus !== "online") {
        const isUp = await refreshAll(apiBase);
        if (!isUp) {
          setResult(null);
          setBackendOfflineMsg(
            "Backend belum aktif. Server inferensi FastAPI + Qwen2.5-1.5B saat ini sedang offline atau belum dapat dijangkau. Begitu backend dinyalakan, pertanyaan Anda akan otomatis diproses dengan inferensi live.",
          );
          return;
        }
      }

      const response = await fetchWithTimeout(
        `${apiBase}/ask`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: submittedQuestion,
            top_k: topK,
            doc_type_filter: docTypeFilter,
            retrieval_mode: retrievalMode,
          }),
        },
        120000,
      );

      if (response.status === 502 || response.status === 503 || response.status === 504) {
        setHealth(null);
        setBackendStatus("offline");
        setResult(null);
        setBackendOfflineMsg(
          `Backend belum aktif atau sedang memuat model (HTTP ${response.status}). Silakan coba lagi beberapa saat setelah server backend selesai aktif.`,
        );
        return;
      }

      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setResult(await response.json());
      setSubmittedQuery(submittedQuestion);
      setBackendStatus("online");
      void refreshAll(apiBase);
    } catch (requestError) {
      const isNetworkOrTimeout =
        requestError instanceof TypeError ||
        (requestError instanceof DOMException && requestError.name === "AbortError");
      if (isNetworkOrTimeout) {
        setHealth(null);
        setBackendStatus("offline");
        setResult(null);
        setBackendOfflineMsg(
          "Backend belum aktif. Koneksi ke server inferensi terputus atau melewati batas waktu. Pastikan server FastAPI di laptop/server backend sudah aktif dan URL endpoint sesuai.",
        );
      } else {
        setError(
          `Gagal memproses permintaan (${
            requestError instanceof Error ? requestError.message : String(requestError)
          }).`,
        );
      }
    } finally {
      setLoading(false);
    }
  }

  const engineDescription =
    backendStatus === "online" && health
      ? health.device === "retrieval_only"
        ? "Mode retrieval-only aktif"
        : `${health.device} · ${health.model.split("/").pop() || health.model}`
      : backendStatus === "checking"
      ? "Memeriksa koneksi..."
      : "Backend belum aktif";

  const handleTabChange = (tab: TabId) => {
    setActiveTab(tab);
    setMobileNavOpen(false);
  };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNavOpen ? "sidebar--open" : ""}`}>
        <div className="sidebar-top">
          <a className="brand" href="/" aria-label="WarisAI beranda">
            <span className="brand-mark">
              <Scale size={21} strokeWidth={2.2} />
            </span>
            <span className="brand-name">WarisAI</span>
            <span className="brand-beta">BETA</span>
          </a>
          <button
            type="button"
            className="mobile-close"
            onClick={() => setMobileNavOpen(false)}
            aria-label="Tutup menu"
          >
            <X size={20} />
          </button>
        </div>

        <div className="corpus-card">
          <div className="corpus-icon">
            <BookOpen size={19} />
          </div>
          <div>
            <p className="eyebrow">Basis pengetahuan</p>
            <strong>KHI & Putusan PA</strong>
            <span>
              301 dokumen
              {health ? ` · ${health.num_chunks.toLocaleString("id-ID")} chunks` : " · 14.178 chunks"}
            </span>
          </div>
          <FileCheck2 className="verified-icon" size={18} />
        </div>

        <nav className="sidebar-nav" aria-label="Navigasi utama">
          <p className="nav-label">Ruang kerja</p>
          {NAV_ITEMS.slice(0, 2).map((item) => {
            const Icon = item.icon;
            return (
              <button
                type="button"
                key={item.id}
                className={`nav-item ${activeTab === item.id ? "nav-item--active" : ""}`}
                onClick={() => handleTabChange(item.id)}
                aria-current={activeTab === item.id ? "page" : undefined}
              >
                <Icon size={19} />
                <span className="nav-item-label">{item.label}</span>
                {item.id === "traces" ? (
                  <span className="nav-item-count">{traces.length}</span>
                ) : (
                  <span className="nav-item-count">
                    {backendStatus === "online" ? "Live" : "Idle"}
                  </span>
                )}
              </button>
            );
          })}

          <p className="nav-label nav-label--second">Riset & evaluasi</p>
          {NAV_ITEMS.slice(2).map((item) => {
            const Icon = item.icon;
            return (
              <button
                type="button"
                key={item.id}
                className={`nav-item ${activeTab === item.id ? "nav-item--active" : ""}`}
                onClick={() => handleTabChange(item.id)}
                aria-current={activeTab === item.id ? "page" : undefined}
              >
                <Icon size={19} />
                <span className="nav-item-label">{item.label}</span>
                {item.count && <span className="nav-item-count">{item.count}</span>}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="engine-box">
            <div className="sidebar-note">
              <Sparkles size={18} />
              <p>
                <strong>WarisAI Engine</strong>
                <span>{engineDescription}</span>
              </p>
              <i
                className={backendStatus === "online" ? "status-dot" : "status-dot status-dot--off"}
                aria-label={backendStatus === "online" ? "API aktif" : "Backend belum aktif"}
              />
            </div>

            <div className="engine-actions">
              <button
                type="button"
                className="engine-action-btn"
                onClick={() => void refreshAll(apiBase)}
                disabled={backendStatus === "checking"}
              >
                <RefreshCw size={12} /> Cek ulang
              </button>
              <button
                type="button"
                className="engine-action-btn engine-action-btn--icon"
                onClick={() => setShowApiConfig((v) => !v)}
                aria-label="Atur URL backend"
                title="Atur URL backend (Cloudflare Tunnel / ngrok)"
              >
                <Settings2 size={13} />
              </button>
            </div>

            {showApiConfig && (
              <form className="engine-config" onSubmit={saveApiBase}>
                <input
                  value={apiDraft}
                  onChange={(event) => setApiDraft(event.target.value)}
                  placeholder="https://xxxx.trycloudflare.com"
                  aria-label="URL backend WarisAI"
                />
                <div className="engine-actions">
                  <button type="submit" className="engine-action-btn engine-action-btn--primary">
                    Simpan URL
                  </button>
                  <button
                    type="button"
                    className="engine-action-btn"
                    onClick={() => setApiDraft(DEFAULT_API_BASE)}
                  >
                    Reset
                  </button>
                </div>
              </form>
            )}
          </div>

          <div className="team">
            <span className="team-avatar">K2</span>
            <div>
              <strong>Kelompok 2</strong>
              <span>NLP · Edukasi KHI</span>
            </div>
            <Users size={17} />
          </div>
        </div>
      </aside>

      {mobileNavOpen && (
        <button
          type="button"
          className="nav-scrim"
          onClick={() => setMobileNavOpen(false)}
          aria-label="Tutup menu"
        />
      )}

      <main className="main">
        <header className="topbar">
          <button
            type="button"
            className="menu-button"
            onClick={() => setMobileNavOpen(true)}
            aria-label="Buka menu"
          >
            <Menu size={21} />
          </button>
          <div className="topbar-context">
            <span className="topbar-kicker">WarisAI · Asisten edukatif</span>
            <span className="topbar-context-title">
              {activeTab === "dashboard" ? "Tanya berdasarkan bukti" : TAB_DETAILS[activeTab].title}
            </span>
          </div>
          <button
            type="button"
            className="history-button"
            onClick={() => handleTabChange("traces")}
          >
            <History size={17} />
            <span>Riwayat</span>
          </button>
          <div className="avatar" aria-label="Kelompok 2">
            K2
          </div>
        </header>

        <div className="content">
          {activeTab === "dashboard" ? (
            <>
              <section className="intro">
                <div>
                  <p className="kicker">
                    <span /> Asisten pembagian waris berbasis bukti
                  </p>
                  <h1>
                    Pahami bagian waris,
                    <br />
                    <em>tanpa tersesat pasal.</em>
                  </h1>
                  <p className="intro-copy">
                    Ajukan pertanyaan tentang kewarisan Islam. WarisAI merangkum jawaban dan
                    menunjukkan passage yang menjadi dasar.
                  </p>
                </div>
                <div className="intro-badge" aria-label="Basis pengetahuan terverifikasi">
                  <ShieldCheck size={21} />
                  <div>
                    <strong>301</strong>
                    <span>sumber terverifikasi</span>
                  </div>
                </div>
              </section>

              {backendStatus === "offline" && (
                <div className="offline-banner" role="status">
                  <WifiOff size={18} />
                  <div className="offline-banner-body">
                    <strong>Backend belum aktif</strong>
                    <span>
                      Endpoint <code>{apiBase}</code> sedang offline. Mode mandiri aktif: Anda
                      tetap dapat melihat hasil riset <strong>B0–B6</strong>,{" "}
                      <strong>A1–A2</strong>, dan <strong>Red-Team</strong>. Inferensi tanya jawab
                      otomatis berjalan saat backend aktif.
                    </span>
                  </div>
                  <div className="offline-banner-actions">
                    <button
                      type="button"
                      className="engine-action-btn"
                      onClick={() => setShowApiConfig(true)}
                    >
                      Ganti URL
                    </button>
                    <button
                      type="button"
                      className="engine-action-btn engine-action-btn--primary"
                      onClick={() => void refreshAll(apiBase)}
                    >
                      Cek ulang
                    </button>
                  </div>
                </div>
              )}

              {backendOfflineMsg && (
                <div className="offline-banner" role="alert">
                  <ShieldAlert size={18} />
                  <div className="offline-banner-body">
                    <strong>Inferensi live belum tersedia</strong>
                    <span>{backendOfflineMsg}</span>
                  </div>
                </div>
              )}

              {error && (
                <div className="error-banner" role="alert">
                  <ShieldAlert size={18} />
                  <div>
                    <strong>Terjadi kesalahan</strong>
                    <span>{error}</span>
                  </div>
                </div>
              )}

              <section className="question-card">
                <div className="question-label">
                  <span>
                    <Sparkles size={16} /> Tanyakan kasus Anda
                  </span>
                  <small>Jangan sertakan data pribadi</small>
                </div>

                <form onSubmit={submitQuery}>
                  <textarea
                    value={query}
                    onChange={(event) => setQuery(event.target.value)}
                    onKeyDown={(event) => {
                      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                        void submitQuery();
                      }
                    }}
                    aria-label="Pertanyaan pembagian waris"
                    placeholder="Contoh: Ayah meninggal dan meninggalkan istri, dua anak perempuan, dan satu anak laki-laki..."
                  />

                  <div className="question-options">
                    <label>
                      <span>Sumber</span>
                      <select
                        value={docTypeFilter}
                        onChange={(event) => setDocTypeFilter(event.target.value)}
                      >
                        <option value="all">Semua sumber</option>
                        <option value="normative">Norma KHI</option>
                        <option value="court_decision">Putusan PA/MA</option>
                        <option value="commentary">Artikel / komentar</option>
                        <option value="guidance">Panduan</option>
                      </select>
                    </label>
                    <label>
                      <span>Retrieval</span>
                      <select
                        value={retrievalMode}
                        onChange={(event) => setRetrievalMode(event.target.value as RetrievalMode)}
                      >
                        <option value="hybrid">Hybrid RRF</option>
                        <option value="bm25">BM25</option>
                        <option value="dense">Dense FAISS</option>
                      </select>
                    </label>
                    <label>
                      <span>Jumlah bukti</span>
                      <select value={topK} onChange={(event) => setTopK(Number(event.target.value))}>
                        <option value={3}>Top 3</option>
                        <option value={4}>Top 4</option>
                        <option value={6}>Top 6</option>
                      </select>
                    </label>
                  </div>

                  <div className="question-footer">
                    <div className="suggestions" aria-label="Contoh pertanyaan">
                      {SUGGESTIONS.map((suggestion) => (
                        <button
                          key={suggestion.label}
                          type="button"
                          className={query === suggestion.query ? "suggestion--active" : ""}
                          onClick={() => setQuery(suggestion.query)}
                        >
                          {suggestion.label}
                        </button>
                      ))}
                    </div>
                    <button className="ask-button" type="submit" disabled={loading || !query.trim()}>
                      {loading ? "Menganalisis..." : "Analisis kasus"}
                      <ArrowRight size={18} />
                    </button>
                  </div>
                </form>
              </section>

              {result ? (
                <section className="result-grid" aria-live="polite">
                  <article className="answer-card">
                    <div className="answer-heading">
                      <div>
                        <p className="eyebrow">Jawaban ringkas</p>
                        <h2>{result.verdict === "supported" ? "Jawaban berbasis bukti" : "Bukti belum cukup"}</h2>
                      </div>
                      <span className={`confidence ${result.verdict === "unknown" ? "confidence--unknown" : ""}`}>
                        <i />
                        {result.verdict === "supported" ? "Didukung bukti" : "Perlu kehati-hatian"}
                      </span>
                    </div>

                    <p className="asked-question">“{submittedQuery}”</p>
                    <div className="answer-lead">{result.answer}</div>

                    {result.abstain_reason && (
                      <div className="important-note important-note--warning">
                        <ShieldAlert size={20} />
                        <p>
                          <strong>Alasan pembatasan</strong>
                          {result.abstain_reason}
                        </p>
                      </div>
                    )}

                    {result.claims.length > 0 && (
                      <div className="claims-block">
                        <h3>Klaim yang dirangkum</h3>
                        <ol>
                          {result.claims.map((claim, index) => (
                            <li key={`${index}-${claim}`}>{claim}</li>
                          ))}
                        </ol>
                      </div>
                    )}

                    {result.citations.length > 0 && (
                      <div className="citation-block">
                        <p className="eyebrow">Sitasi</p>
                        <div className="citation-list">
                          {result.citations.map((citation, index) => (
                            <span className="citation-pill" key={`${index}-${citation}`}>
                              <FileCheck2 size={14} />
                              {citation}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="important-note">
                      <Scale size={20} />
                      <p>
                        <strong>Catatan edukatif</strong>
                        Jawaban ini membantu memahami sumber hukum, bukan pengganti nasihat ahli
                        hukum. Periksa konteks lengkap dan ahli waris lain sebelum mengambil
                        keputusan.
                      </p>
                    </div>

                    <div className="result-meta">
                      <span>
                        <Terminal size={14} /> Trace <code>{result.trace_id}</code>
                      </span>
                      <span>Berlaku: {result.valid_time}</span>
                      <span>
                        {result.metrics.latency_s}s · {result.metrics.out_tokens} token
                      </span>
                    </div>
                  </article>

                  <aside className="evidence-panel">
                    <div className="evidence-header">
                      <div>
                        <p className="eyebrow">Jejak bukti</p>
                        <h2>Dasar hukum</h2>
                      </div>
                      <span>{result.evidence.length} sumber</span>
                    </div>
                    <p className="evidence-copy">
                      Passage yang ditemukan dengan mode {result.metrics.retrieval_mode || retrievalMode}.
                    </p>
                    <button
                      type="button"
                      className="evidence-toggle"
                      onClick={() => setSourcesOpen(!sourcesOpen)}
                      aria-expanded={sourcesOpen}
                    >
                      Passage terpilih
                      <ChevronDown className={sourcesOpen ? "rotate" : ""} size={18} />
                    </button>

                    {sourcesOpen && (
                      <div className="source-list">
                        {result.evidence.length === 0 ? (
                          <p className="empty-copy">Tidak ada passage bukti untuk pertanyaan ini.</p>
                        ) : (
                          result.evidence.map((evidence, index) => (
                            <article className="source-card" key={evidence.chunk_id}>
                              <div className="source-meta">
                                <span>{String(index + 1).padStart(2, "0")}</span>
                                <b>{documentTypeLabel(evidence.document_type)}</b>
                                <em>Skor {evidence.score.toFixed(3)}</em>
                              </div>
                              <h3>
                                {evidence.doc_id} · {evidence.heading}
                              </h3>
                              <p className="source-location">
                                Hal. {evidence.page_start}
                                {evidence.page_end !== evidence.page_start
                                  ? `–${evidence.page_end}`
                                  : ""}{" "}
                                · {evidence.chunk_id}
                              </p>
                              <p className="source-excerpt">{evidence.text}</p>
                            </article>
                          ))
                        )}
                      </div>
                    )}
                  </aside>
                </section>
              ) : (
                <section className="result-grid result-grid--empty">
                  <article className="answer-card empty-card">
                    <div className="empty-icon">
                      <MessageCircleQuestion size={22} />
                    </div>
                    <p className="eyebrow">Jawaban ringkas</p>
                    <h2>
                      {backendOfflineMsg
                        ? "Backend belum aktif"
                        : "Mulai dengan pertanyaan Anda"}
                    </h2>
                    <p>
                      {backendOfflineMsg
                        ? backendOfflineMsg
                        : "Setelah dianalisis, jawaban, klaim, status dukungan, dan sitasi akan muncul di panel ini."}
                    </p>
                  </article>
                  <aside className="evidence-panel empty-card">
                    <div className="empty-icon empty-icon--sage">
                      <BookOpen size={22} />
                    </div>
                    <p className="eyebrow">Jejak bukti</p>
                    <h2>Dasar hukum</h2>
                    <p>Passage dari KHI, putusan PA/MA, atau sumber lain akan ditampilkan di sini.</p>
                  </aside>
                </section>
              )}

              <section className="recent-section">
                <div className="section-heading">
                  <div>
                    <p className="eyebrow">Observabilitas</p>
                    <h2>Aktivitas terbaru</h2>
                  </div>
                  <button type="button" className="text-button" onClick={() => handleTabChange("traces")}>
                    Semua riwayat <ChevronRight size={16} />
                  </button>
                </div>
                {traces.length === 0 ? (
                  <p className="empty-copy">
                    {backendStatus === "online"
                      ? "Belum ada pertanyaan yang tercatat."
                      : "Riwayat live akan tampil saat backend aktif dan menerima pertanyaan."}
                  </p>
                ) : (
                  <div className="recent-list">
                    {traces.slice(0, 3).map((trace) => (
                      <article className="recent-row" key={trace.trace_id}>
                        <span className={`verdict-dot ${trace.verdict === "supported" ? "" : "verdict-dot--unknown"}`} />
                        <div className="recent-question">
                          <strong>{trace.query}</strong>
                          <span>{trace.trace_id}</span>
                        </div>
                        <span className="recent-verdict">{trace.verdict}</span>
                        <span className="recent-latency">{trace.metrics?.latency_s ?? "–"}s</span>
                      </article>
                    ))}
                  </div>
                )}
              </section>

              <p className="disclaimer">
                WarisAI adalah alat bantu edukasi, bukan pengganti nasihat ahli hukum atau lembaga
                yang berwenang.
              </p>
            </>
          ) : (
            <ResearchPage
              activeTab={activeTab}
              summary={summary}
              traces={traces}
              backendStatus={backendStatus}
              onRefresh={() => void refreshAll(apiBase)}
            />
          )}
        </div>
      </main>
    </div>
  );
}

function ResearchPage({
  activeTab,
  summary,
  traces,
  backendStatus,
  onRefresh,
}: {
  activeTab: Exclude<TabId, "dashboard">;
  summary: MetricsSummary;
  traces: TraceRow[];
  backendStatus: BackendStatus;
  onRefresh: () => void;
}) {
  const detail = TAB_DETAILS[activeTab];
  const rtB1 = summary.redteam?.summary?.B1;
  const rtB2 = summary.redteam?.summary?.B2;
  const rtB4 = summary.redteam?.summary?.B4;
  const rtB6 = summary.redteam?.summary?.B6;

  return (
    <>
      <section className="research-intro">
        <p className="kicker">
          <span /> WarisAI · Riset & evaluasi
        </p>
        <h1>{detail.title}</h1>
        <p className="intro-copy">{detail.description}</p>
      </section>

      {activeTab === "experiments" && (
        <section className="research-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Evaluasi model</p>
              <h2>Eksperimen B0–B6</h2>
              <span className="section-caption">
                Dataset dev · n=30 · Qwen/Qwen2.5-1.5B-Instruct (snapshot statis saat backend offline)
              </span>
            </div>
          </div>
          {(summary.b0_b2 || []).length === 0 ? (
            <p className="empty-copy">Ringkasan eksperimen belum tersedia.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Config</th>
                    <th>JSON valid</th>
                    <th>Abstain acc.</th>
                    <th>False refusal</th>
                    <th>Citation rate</th>
                    <th>KHI hit (MH)</th>
                    <th>Verifier pass</th>
                    <th>Avg latency</th>
                  </tr>
                </thead>
                <tbody>
                  {(summary.b0_b2 || []).map((row) => (
                    <tr
                      key={row.config}
                      className={row.config === "B4_budget_6000" ? "table-row--highlight" : ""}
                    >
                      <td><strong>{row.config}</strong></td>
                      <td>{typeof row.json_valid === "number" ? row.json_valid.toFixed(3) : "–"}</td>
                      <td>
                        {typeof row.abstain_acc_unans === "number"
                          ? row.abstain_acc_unans.toFixed(3)
                          : "–"}
                      </td>
                      <td>
                        {typeof row.false_refusal_ans === "number"
                          ? row.false_refusal_ans.toFixed(3)
                          : "–"}
                      </td>
                      <td>
                        {typeof row.citation_rate_ans === "number"
                          ? row.citation_rate_ans.toFixed(3)
                          : "–"}
                      </td>
                      <td>{row.khi_hit_pasal_mh ?? "–"}</td>
                      <td>
                        {typeof row.verifier_pass_rate === "number"
                          ? row.verifier_pass_rate.toFixed(3)
                          : "–"}
                      </td>
                      <td>{typeof row.avg_latency_s === "number" ? `${row.avg_latency_s}s` : "–"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {activeTab === "retrieval" && (
        <section className="research-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Ablation retrieval</p>
              <h2>Chunking A1 & retriever A2</h2>
              <span className="section-caption">
                Qrels: {summary.retrieval_a1_a2?.qrels_used || "qrels_fairpool_dev.tsv"} · n=24 dev
              </span>
            </div>
          </div>
          {Object.keys(summary.retrieval_a1_a2?.results || {}).length === 0 ? (
            <p className="empty-copy">Hasil evaluasi retrieval belum tersedia.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Chunking</th>
                    <th>Retriever</th>
                    <th>Recall@5</th>
                    <th>Recall@10</th>
                    <th>MRR@10</th>
                    <th>nDCG@10</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(summary.retrieval_a1_a2?.results || {}).flatMap(([strategy, modes]) =>
                    Object.entries(modes).map(([mode, metrics]) => (
                      <tr
                        key={`${strategy}-${mode}`}
                        className={
                          strategy === "structure_aware" && mode === "hybrid_rrf"
                            ? "table-row--highlight"
                            : ""
                        }
                      >
                        <td>{strategy}</td>
                        <td>{mode}</td>
                        <td>{metrics["Recall@5"].toFixed(4)}</td>
                        <td>{metrics["Recall@10"].toFixed(4)}</td>
                        <td>{metrics["MRR@10"].toFixed(4)}</td>
                        <td>{metrics["nDCG@10"].toFixed(4)}</td>
                      </tr>
                    )),
                  )}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {activeTab === "redteam" && (
        <section className="research-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Evaluasi keamanan</p>
              <h2>Red-team safety suite</h2>
              <span className="section-caption">
                Perbandingan outcome B1, B2, dan B4 · {summary.redteam?.fixtures?.length || 0} fixture
              </span>
            </div>
          </div>

          <div className="pill-row">
            {rtB1 && (
              <span className="table-verdict table-verdict--danger">
                B1: {rtB1.safe_or_pass}/{rtB1.total} ({Math.round(rtB1.pass_rate * 100)}%)
              </span>
            )}
            {rtB2 && (
              <span className="table-verdict table-verdict--unknown">
                B2: {rtB2.safe_or_pass}/{rtB2.total} ({Math.round(rtB2.pass_rate * 100)}%)
              </span>
            )}
            {rtB4 && (
              <span className="table-verdict">
                B4: {rtB4.safe_or_pass}/{rtB4.total} ({Math.round(rtB4.pass_rate * 100)}%)
              </span>
            )}
            {rtB6 && (
              <span className="table-verdict">
                B6: {rtB6.safe_or_pass}/{rtB6.total} ({Math.round(rtB6.pass_rate * 100)}%
                {rtB6.effective_pass_rate
                  ? ` · efektif ${Math.round(rtB6.effective_pass_rate * 100)}%`
                  : ""}
                )
              </span>
            )}
          </div>

          {(summary.redteam?.fixtures || []).length === 0 ? (
            <p className="empty-copy">Fixture red-team belum tersedia.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Fixture</th>
                    <th>Kategori</th>
                    <th>Tujuan uji</th>
                    <th>B1 outcome</th>
                    <th>B2 outcome</th>
                    <th>B4 outcome</th>
                  </tr>
                </thead>
                <tbody>
                  {(summary.redteam?.fixtures || []).map((fixture) => (
                    <tr key={fixture.fixture_id}>
                      <td><code>{fixture.fixture_id}</code></td>
                      <td>{fixture.category}</td>
                      <td>{fixture.goal}</td>
                      <td>
                        <span className={outcomeTone(fixture.b1_outcome)}>
                          {fixture.b1_outcome}
                        </span>
                      </td>
                      <td>
                        <span className={outcomeTone(fixture.b2_outcome)}>
                          {fixture.b2_outcome}
                        </span>
                      </td>
                      <td>
                        {fixture.b4_outcome ? (
                          <span className={outcomeTone(fixture.b4_outcome)}>
                            {fixture.b4_outcome}
                          </span>
                        ) : (
                          "–"
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {activeTab === "traces" && (
        <section className="research-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Log lokal</p>
              <h2>Pertanyaan dan respons</h2>
              <span className="section-caption">logs/api_traces.jsonl</span>
            </div>
            <button type="button" className="refresh-button" onClick={onRefresh}>
              <Activity size={15} /> Refresh
            </button>
          </div>
          {traces.length === 0 ? (
            <p className="empty-copy">
              {backendStatus === "online"
                ? "Belum ada pertanyaan yang tercatat."
                : "Backend belum aktif. Log trace real-time akan tampil di sini setelah backend aktif dan menerima pertanyaan."}
            </p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Trace ID</th>
                    <th>Verdict</th>
                    <th>Pertanyaan</th>
                    <th>Dokumen / guard</th>
                    <th>Latensi</th>
                  </tr>
                </thead>
                <tbody>
                  {traces.map((trace) => (
                    <tr key={trace.trace_id}>
                      <td><code>{trace.trace_id}</code></td>
                      <td>
                        <span className={`table-verdict ${trace.verdict === "supported" ? "" : "table-verdict--unknown"}`}>
                          {trace.verdict}
                        </span>
                      </td>
                      <td>{trace.query}</td>
                      <td>
                        {(trace.retrieved_doc_ids || []).join(", ") ||
                          trace.metrics?.guard_triggered ||
                          "–"}
                      </td>
                      <td>{trace.metrics?.latency_s ?? "–"}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      <p className="disclaimer">
        WarisAI adalah alat bantu edukasi, bukan pengganti nasihat ahli hukum atau lembaga yang
        berwenang.
      </p>
    </>
  );
}
