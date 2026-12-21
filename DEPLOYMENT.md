# Panduan Deployment WarisAI (Frontend Mandiri + Backend Laptop/Server)

Arsitektur ini memisahkan **frontend** (bisa di-deploy gratis & online 24/7 di Vercel tanpa butuh backend menyala) dan **backend** (FastAPI + Qwen2.5-1.5B + Hybrid RAG di laptop teman/server, diekspos sementara lewat Cloudflare Tunnel atau ngrok saat demo).

- Saat **backend offline**, web frontend tetap berjalan penuh: seluruh tabel riset (`B0–B6`, `Retrieval A1–A2`, `Red-Team 20 kasus`) tampil dari snapshot statis (`frontend/src/data/staticMetrics.ts`), dan saat pengguna mengirim pertanyaan chat akan muncul pemberitahuan **"Backend belum aktif."**.
- Begitu **backend aktif**, status di sidebar otomatis berubah menjadi **ON** dan tombol **Tanya WarisAI** langsung menjalankan inferensi `B6 Guarded Agent` melalui endpoint `/ask`.

---

## 1. Fork Repo Utama & Push Branch `deploy`

Karena perubahan deployment sudah disiapkan di branch lokal `deploy` (terpisah dari `main`):

1. Buka repo utama di browser: `https://github.com/kayistar/ProjectNLP-Kel2`
2. Klik tombol **Fork** di kanan atas → buat fork di akun GitHub kamu.
3. Di terminal lokal (di folder `ProjectNLP-Kel2`), tambahkan remote fork lalu push branch `deploy`:

```bash
git remote add fork https://github.com/<USERNAME_GITHUB_KAMU>/ProjectNLP-Kel2.git
git push -u fork deploy
```

> Catatan: jangan lupa ganti `<USERNAME_GITHUB_KAMU>` dengan username GitHub kamu.

---

## 2. Deploy Frontend ke Vercel (Standalone, Tanpa Backend Wajib Aktif)

1. Buka [Vercel](https://vercel.com) → **Add New → Project**.
2. Import repo **fork** kamu (`<USERNAME_GITHUB_KAMU>/ProjectNLP-Kel2`).
3. Atur konfigurasi project:
   - **Branch**: `deploy` (di *Settings → Git → Production Branch*, atau merge `deploy` ke `main` di repo fork kamu).
   - **Root Directory**: `frontend`
   - **Framework Preset**: `Next.js` (otomatis terdeteksi)
   - **Environment Variables** *(opsional)*:
     - `NEXT_PUBLIC_API_URL` = URL backend publik (misal `https://xxxx.trycloudflare.com`).
     - Bisa dikosongkan dulu saat deploy awal—nanti URL backend bisa diisi langsung dari tombol ikon ⚙️ di kartu **WarisAI Engine** pada sidebar web tanpa perlu redeploy Vercel.
4. Klik **Deploy**.

---

## 3. Menjalankan Backend di Laptop Teman (Saat Demo)

1. Clone repo fork branch `deploy`:
   ```bash
   git clone -b deploy https://github.com/<USERNAME_GITHUB_KAMU>/ProjectNLP-Kel2.git
   cd ProjectNLP-Kel2
   ```
2. Pastikan folder indeks `warisai_dataset/indexes/structure_aware/` tersedia (berisi `chunks_meta.jsonl`, `bm25.pkl`, dan `dense.faiss`).
3. Install dependency Python (disarankan Python 3.11+ di virtualenv):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
   *(Jika laptop teman tidak punya GPU NVIDIA, `bitsandbytes` bisa diabaikan/dihapus dan API otomatis berjalan di CPU—atau set `WARISAI_RETRIEVAL_ONLY=1` jika hanya ingin mode pencarian passage cepat.)*
4. Jalankan server FastAPI:
   ```bash
   uvicorn src.api.app:app --host 0.0.0.0 --port 8000
   ```
   - `WARISAI_LOCAL_ONLY=0` (default) agar model `Qwen/Qwen2.5-1.5B-Instruct` dan `intfloat/multilingual-e5-small` otomatis diunduh saat run pertama. Set `WARISAI_LOCAL_ONLY=1` jika model sudah ter-cache lokal dan ingin offline total.
   - `CORS_ORIGINS` default mengizinkan `localhost:3000/3001`, dan `CORS_ORIGIN_REGEX` default mengizinkan semua domain `https://*.vercel.app`.
5. Ekspos port `8000` ke HTTPS publik menggunakan Cloudflare Tunnel (gratis, tanpa daftar akun):
   ```bash
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
   Salin URL HTTPS yang muncul (contoh: `https://abc-xyz.trycloudflare.com`).
6. Buka web Vercel kamu → klik ikon **⚙️** di kartu **WarisAI Engine** → tempel URL tersebut → klik **Simpan URL**. Status akan berubah menjadi **ON** dan chat langsung berjalan!

---

## 4. Opsional: Deploy Backend dengan Docker

Jika ingin menjalankan backend di VPS / server GPU / Hugging Face Spaces (Docker):

```bash
docker build -t warisai-api .
docker run -p 8000:8000 \
  -e PORT=8000 \
  -e WARISAI_LOCAL_ONLY=0 \
  -e WARISAI_RETRIEVAL_ONLY=0 \
  warisai-api
```
> `.dockerignore` sudah mengecualikan `Dataset/`, `warisai_dataset/raw/`, dan data PII mentah sehingga aman dari kebocoran data sensitif.
