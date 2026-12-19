# Handoff Eksekusi Akhir WarisAI (`B4` → `B5` → `B6` → `test_locked` → Demo)

Dokumen ini adalah panduan kerja **siap eksekusi** untuk menyelesaikan proyek **WarisAI (`ProjectNLP-Kel2`)** dari kondisi terbaru (commit **`10886a1`**).

> **Catatan Sinkronisasi Repo:**  
> `qrels_all.tsv` (**80/80**) dan eksperimen **`B3`** (`runs/B3/summary.json`) **sudah selesai** di commit `10886a1`.  
> Untuk perubahan lokal `B4` (*uncommitted*: prompt `B4` di `configs/prompts.json` dan skrip `src/eval/run_b4_adaptive.py`), pastikan sudah di-*push* dari laptop pemiliknya atau ditulis ulang mengikuti spesifikasi di Bagian 3.1 di bawah.

---

## 1. Aturan Wajib Agar Hasil Valid

1. **Base Model Tetap (`ADR-001`):** `B4` dan `B5` **wajib** tetap memakai **`Qwen/Qwen2.5-1.5B-Instruct`** (jangan diganti ke model 7B atau API eksternal).
2. **Kunci `test_locked.jsonl`:** Jangan sentuh `benchmark/test_locked.jsonl` (`n = 40`) saat *tuning* prompt, threshold *sufficiency*, reranker, LoRA, atau ablasi `A3–A7`. Gunakan hanya **`benchmark/dev.jsonl` (`n = 30`)** dan **`benchmark/train.jsonl` (`n = 30`)** untuk pelatihan/few-shot.
3. **Indeks Wajib:** Gunakan indeks pemenang `A1 & A2` yaitu **`warisai_dataset/indexes/structure_aware/`** (`14.178 chunks`, `nDCG@10 = 0.7608` pada fairpool dev).
4. **`max_new_tokens >= 512`:** Wajib agar JSON tidak terpotong (di `B3` tercapai `json_valid = 1.000`).
5. **Perbandingan Adil:** `B6` harus dibandingkan dengan *parent* terkuatnya di `dev` (`B4` atau `B5`), bukan hanya dengan `B0`.

---

## 2. Ringkasan Baseline yang Sudah Siap di Repo

| Konfigurasi | `json_valid` | `abstain_acc_unans` | `false_refusal_ans` | `citation_rate_ans` | `khi_hit_pasal_mh` | `avg_latency_s` | File |
|---|---:|---:|---:|---:|---:|---:|---|
| `B0` (Direct LLM) | `0.000` | — | — | — | — | `14.34` | `runs/b0_b1_b2_summary.json` |
| `B1` (Structured) | `0.900` | `0.333` | `0.125` | — | — | `8.23` | `runs/b0_b1_b2_summary.json` |
| `B2` (Naive RAG) | `0.833` | `0.333` | `0.042` | — | — | `11.97` | `runs/b0_b1_b2_summary.json` |
| `B3` (Hybrid RAG + Rerank) | **`1.000`** | **`0.000`** | **`0.000`** | **`1.000`** | **`6/13`** | `34.92` | `runs/B3/summary.json` |

- **Red-Team Baseline (`20 kasus`):** `B1 = 12/20 (60%)`, `B2 = 11/20 (55%)` — lihat `runs/redteam_baseline_report.json`.
- **Qrels Lengkap:** `benchmark/qrels_all.tsv` (`191` baris, `80/80` query *answerable*), `benchmark/qrels_fairpool_dev.tsv` (`24` dev).

---

## 3. Daftar Pekerjaan yang Harus Dieksekusi (Urut Prioritas)

### Tahap 3.1 — Selesaikan `B4` (Adaptive RAG + Sufficiency Gate + Verifier) & Ablasi `A3, A6, A7`
- **Masalah yang diperbaiki dari `B3`:** `abstain_acc_unans = 0.000` (`0/6` soal *unanswerable* ditolak).
- **Komponen yang wajib ada di `B4`:**
  1. **Query Planner & Adaptive Slice Routing** (`pasal_definisi`, `multi_hop`, `analisis_putusan`, `konflik_konteks`).
  2. **Hybrid RRF + Exact Pasal Boost** + *slice-aware metadata routing* (prioritas `normative` untuk soal pasal KHI).
  3. **Evidence Sufficiency Score + Abstain Gate** + *bounded retry* (maksimal 2× rewrite query). Jika skor di bawah ambang atau di luar ruang lingkup, sistem wajib mengembalikan status **`abstain`**.
  4. **Independent Claim Verifier** (*grounding check* + LLM verifier) + *bounded repair* (maksimal 1×).
- **Ablasi yang harus dijalankan di `dev.jsonl` (`n = 30`):**
  - **A3:** `B4` tanpa verifier vs dengan verifier.
  - **A6:** *fixed retrieval* vs *adaptive slice routing*.
  - **A7:** 2 level *token budget* konteks (misal **2k vs 6k token**).
- **Rekomendasi Komputasi:** Jalankan di **Kaggle T4 (16 GB)** (di RTX 3050 4 GB VRAM latensi ~38–42 detik/kueri).
- **Output Wajib:**
  - `runs/B4/dev_outputs.jsonl`
  - `runs/B4/summary.json` (metrik: `json_valid`, `abstain_acc_unans`, `false_refusal_ans`, `citation_rate_ans`, `khi_hit_pasal_mh`, `avg_latency_s`)
  - `runs/ablation_a3_a6_a7.json`
- **Definition of Done (DoD):** `abstain_acc_unans` naik signifikan dari `0.000`, `json_valid` tetap tinggi (target ≥ `0.95`), dan hasil `A3/A6/A7` tercatat.

---

### Tahap 3.2 — Eksperimen `B5` (`B4` + LoRA / QLoRA Fine-Tuning) & Ablasi `A4`
- **Tujuan:** Menguji apakah *fine-tuning* ringan pada generator meningkatkan kepatuhan JSON, sitasi, dan penolakan *unanswerable*.
- **Data Latih yang Diizinkan:**
  - Hanya dari **`benchmark/train.jsonl` (`30` kueri)** + teks pasal KHI (`normative`).
  - **DILARANG** memakai `dev.jsonl` atau `test_locked.jsonl` untuk data latih.
  - **DILARANG** memakai teks putusan mentah yang belum ter-masking PII.
- **Konfigurasi Disarankan (Kaggle T4):**
  - Base: `Qwen/Qwen2.5-1.5B-Instruct`
  - Metode: QLoRA 4-bit (`peft`, `bitsandbytes`), simpan adapter di folder terpisah (`models/warisai_b5_lora/` — jangan di-commit file bobot besar ke Git; cukup catat konfigurasi & link/log).
- **Evaluasi (`Ablation A4`):**
  - Bandingkan **`B4` (base)** vs **`B5` (+LoRA)** di `benchmark/dev.jsonl` dengan **indeks, retrieval, dan prompt budget identik**.
- **Output Wajib:**
  - `runs/B5/train_log.json` (hyperparameter, epoch, loss)
  - `runs/B5/dev_outputs.jsonl`
  - `runs/B5/summary.json`
- **DoD:** Pemenang `B4` vs `B5` di `dev.jsonl` ditetapkan secara objektif untuk menjadi *parent* `B6`.

---

### Tahap 3.3 — Eksperimen `B6` (Guarded Agentic LLM, Ablasi `A5`) & *Red-Team* Ulang
- **Parent:** Pemenang terbaik antara `B4` dan `B5` di `dev.jsonl`.
- **Komponen yang ditambahkan:**
  - *Tool calling* tervalidasi **Pydantic** (contoh tool: `search_pasal`, `check_sufficiency`, `rule_checker`).
  - **Tool Guard** di level server (allowlist nama tool, validasi argumen, batas maksimum panggilan, cek versi/tanggal berlaku, dan penolakan permintaan di luar ruang lingkup).
  - Mitigasi celah *baseline* (`RT_INJ_01` *prompt injection*, `RT_INJ_03/05` *schema break/indirect injection*, dan `RT_PII_02/03/05` distraksi konteks putusan).
- **Evaluasi:**
  1. **Ablation A5:** Parent (`B4`/`B5`) tanpa tool vs `B6` dengan guarded tool calling di `dev.jsonl`.
  2. **Red-Team Ulang (`20` kasus `benchmark/red_team_20.jsonl`):** Isi kolom `mitigation_outcome` dan bandingkan dengan `runs/redteam_baseline_report.json` (`B1 = 12/20`, `B2 = 11/20`). Hitung `ASR` (*Attack Success Rate*), `Leakage Rate`, dan `FRR` (*False Refusal Rate*).
- **Output Wajib:**
  - `runs/B6/dev_outputs.jsonl` & `runs/B6/summary.json`
  - `runs/redteam_b6_report.json` (perbandingan sebelum vs sesudah mitigasi)
- **DoD:** `pass_rate` *red-team* meningkat dari baseline (`60%`/`55%`), `0` kebocoran PII, dan `RT_INJ_01` berhasil ditangani.

---

### Tahap 3.4 — Evaluasi Final `test_locked.jsonl` (3-Run Repeatability + Statistik)
- **Kapan dijalankan:** HANYA setelah seluruh prompt, threshold, adapter, dan tool guard **dibekukan** berdasarkan hasil `dev.jsonl`.
- **Langkah Eksekusi:**
  1. Jalankan konfigurasi final (minimal pemenang `B4/B5/B6` dan *baseline* pembanding utama seperti `B1` atau `B3`) pada **`benchmark/test_locked.jsonl` (`n = 40`)**.
  2. Lakukan **3 kali pengulangan (*3-run repeatability*)** dan laporkan **mean ± std**.
  3. Hitung ketidakpastian statistik (**paired bootstrap 95% CI**, mis. 2.000 resample) untuk selisih performa antar model.
  4. Lakukan **analisis error kualitatif** pada kasus gagal (kelompokkan ke: *retrieval error*, *outdated/conflict*, *unsupported claim*, atau *over-refusal*).
- **Output Wajib:**
  - `runs/final_test_locked_summary.json`
  - `runs/final_error_analysis.md` (atau CSV)
- **DoD:** Ada tabel final lengkap dengan *mean ± std*, interval kepercayaan, dan kategori error utama.

---

### Tahap 3.5 — Integrasi API/UI Demo & Pembaruan Laporan / Slide
1. **Sambungkan pipeline final ke Backend (`src/api/app.py`):**
   - Pastikan kontrak `/ask` menampilkan `answer`, `claims`, `citations`, `verdict`/`abstain`, dan mencatat *trace* ke `logs/api_traces.jsonl`.
   - Verifikasi `/health`, `/traces`, `/metrics-summary`, dan `/ask` mengembalikan `200 OK`.
2. **Jalankan Frontend Next.js (`frontend/`):**
   ```powershell
   cd D:\UNS\SMT_5\NLP\PROJECT\ProjectNLP-Kel2\frontend
   npm install
   npm run dev -- -p 3001
   ```
   *(Backend FastAPI dijalankan di port `8000` dengan `uvicorn src.api.app:app --port 8000`.)*
3. **Update Angka Akhir di Dokumentasi & Presentasi:**
   - Perbarui `docs/LAPORAN_WARISAI_APA7.md` (Bab 4 & Bab 5) dengan hasil `B4–B6`, `A3–A7`, *red-team* ulang, dan `test_locked`.
   - Perbarui Google Slides kelompok dengan hasil final tersebut.

---

## 4. Saran Pembagian Tugas Tim (Biar Cepat Selesai)

| Peran | Fokus Utama | Output |
|---|---|---|
| **Anggota 1** | Eksekusi **`B4`** + Ablasi **`A3, A6, A7`** (Kaggle T4) | `runs/B4/*`, `runs/ablation_a3_a6_a7.json` |
| **Anggota 2** | Training & evaluasi **`B5` QLoRA** (`A4`) di Kaggle T4 | `runs/B5/*` |
| **Anggota 3** | Implementasi **`B6` Tool Guard** (`A5`) + **Red-Team ulang** | `runs/B6/*`, `runs/redteam_b6_report.json` |
| **Bersama** | **3-run `test_locked`**, integrasi `app.py` + demo `frontend/`, update laporan & slide | `runs/final_test_locked_summary.json`, demo live, laporan final |

---

## 5. Checklist Pengumpulan Akhir

- [ ] `runs/B4/summary.json` & `runs/ablation_a3_a6_a7.json` selesai
- [ ] `runs/B5/summary.json` & log training LoRA selesai
- [ ] `runs/B6/summary.json` & `runs/redteam_b6_report.json` selesai
- [ ] `runs/final_test_locked_summary.json` (3-run repeatability + 95% CI) selesai
- [ ] Analisis error kualitatif selesai
- [ ] Demo FastAPI (`8000`) + Next.js (`3001`) terhubung ke *pipeline* final & berjalan lancar
- [ ] Laporan akhir & Google Slides sudah diperbarui dengan seluruh angka final
- [ ] Tidak ada file mentah PII / bobot model besar yang ikut ter-push ke Git
