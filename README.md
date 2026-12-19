<div align="center">

<h1>OmniChunk</h1>

<p><strong>Multimodal Vision RAG Video Search Engine</strong><br/>
Search local videos using natural language — objects, on-screen text, public figures, and temporal events (<em>before / after / during</em>) — and jump straight to the exact second.</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Flask-3.1.3-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
  <img src="https://img.shields.io/badge/ChromaDB-1.5.9-FF6B4A?style=for-the-badge" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA" />
  <img src="https://img.shields.io/badge/EmbeddingGemma%202-Local%20CUDA-FFD60A?style=for-the-badge" alt="EmbeddingGemma 2" />
  <img src="https://img.shields.io/badge/Gemini-Flash--Lite%20%2B%20Decision%202-8ECAE6?style=for-the-badge&logo=googlegemini&logoColor=black" alt="Gemini API" />
</p>

<p>
  <a href="#demo">Demo</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#api-reference">API</a> •
  <a href="#trade-offs">Trade-offs</a>
</p>

</div>

---

## Demo

### Visual Semantic Search — `"earth"`
Found **5 matching videos in 1.6s** — Earth from space (`0:39`), an aurora horizon (`0:13`), and orbital diagrams (`0:22`) — each preview seeked directly to the best matching second.

<p align="center">
  <img src="DEMO/01.png" alt="OmniChunk search results for 'earth' showing 5 matches in 1.6s" width="100%" />
</p>

### Temporal Reasoning & Public Figure Search — `"shot before virat kohli 100"`
Found **1 exact match in 1.1s**: `indvspak.mp4` at **`0:35`** (`35s–40s`, score `0.73`), capturing Virat Kohli batting on **99** — right before his century.

<p align="center">
  <img src="DEMO/02.png" alt="OmniChunk temporal search result for 'shot before virat kohli 100' matching indvspak.mp4 at 0:35 in 1.1s" width="100%" />
</p>

---

## Architecture

### Ingestion (`ingestion_Pipeline.py`)

```mermaid
flowchart LR
    A["Video Upload"] --> B["1 FPS Sampling into 5s Chunks"]
    B --> C["EmbeddingGemma 2 (CUDA, bfloat16)"]
    C --> D[("ChromaDB: frames")]
    C --> E[("ChromaDB: video_chunks (frames)")]
    C --> F["pick_key_frames (Top 3 Diverse)"]
    F --> G["gemini-3.5-flash-lite Captioning"]
    G --> H[("ChromaDB: video_chunks (caption)")]
```

### Retrieval (`retrival_Pipeline.py`)

```mermaid
flowchart LR
    Q["Query"] --> QE["SearchQuery Embedding"]
    QE --> CF["Frame Chunks (top 20)"]
    QE --> CC["Caption Chunks (top 20)"]
    CF --> RRF["Margin Filter + RRF (k=60)"]
    CC --> RRF
    RRF --> DEC["gemini-decision-2 Rerank (prev / target / next)"]
    DEC --> LOC["Exact-Second Dot-Product Lookup"]
```

---

## How It Works

### 1. Shared Multimodal Index (`config.py`, `ingestion_Pipeline.py`)
- Videos are sampled at **1 FPS** via OpenCV (`CAP_PROP_POS_MSEC`) and grouped into **5-second chunks** (plus any trailing partial chunk). Each video gets a deterministic ID from the MD5 hash of its path (`[:16]`), and re-indexing clears stale records first.
- `google/embeddinggemma-2` loads lazily on `cuda` (`bfloat16`) and L2-normalizes **frames**, **captions** (`prompt_name="Document"`), and **queries** (`prompt_name="SearchQuery"`) into one shared cosine space stored in two ChromaDB collections:
  - `frames`: 1 vector per second (`{vid_id}_f{sec}`) for exact-second playback.
  - `video_chunks`: mean-pooled visual vector (`type="frames"`) and caption vector (`type="caption"`) per 5-second window.

### 2. Diverse Keyframes & Grounded Captioning (`pick_key_frames`, `SYSTEM_PROMPT`)
- Instead of uniform frame sampling, `pick_key_frames(k=3)` checks all $\binom{n}{3}$ frame triples in a chunk and picks the minimum `(round(pair_sim, 2), -min_gap, -span)` — favoring **visually distinct**, **well-spaced**, and **wide-span** frames.
- Selected frames are resized (`max_w=640`, WebP `quality=80`) and captioned asynchronously via a 5-worker `ThreadPoolExecutor` using **`gemini-3.5-flash-lite`** (`temperature=0.1`, `max_output_tokens=360`, 10 retries at 1s delay).
- `SYSTEM_PROMPT` enforces a **3-pass scan** (foreground, background/UI text, temporal change), a **2-Cue Rule** before naming implied events, crisp-only OCR, recognizable public-figure naming, and **no negative filler** (so absent objects don't pollute search). Output is one 75–120 word paragraph + 10–15 `Keywords:`.

### 3. Hybrid Filtering & Reciprocal Rank Fusion (`get_video_chunks`, `rrf`)
Both `frames` and `caption` channels fetch `n_results=20`, then drop noise with dynamic margin-based cosine distance cutoffs:

```math
\begin{aligned}
\text{CHUNK\_THRESHOLD} &= \min(d_{\text{frames}}[0] + 0.08,\; 0.60) \\
\text{CAP\_THRESHOLD} &= \min(d_{\text{caption}}[0] + 0.10,\; 0.50)
\end{aligned}
```

Surviving windows are fused with **RRF** ($k = 60$):

```math
\text{RRF}(w) = \sum_{s \in \{\text{frames},\, \text{caption}\}} \frac{1}{60 + \text{rank}_s(w)}
```

Caption-only windows are kept (`windows.setdefault`) so text, OCR, and entity hits survive even if mean-pooled frames miss them.

### 4. Temporal Reranking & Exact-Second Localization (`rerank_and_filter_chunks`, `get_video_frames`)
- For each fused candidate, OmniChunk batch-fetches its **previous, target, and next chunk captions** and asks **`gemini-decision-2`** (`v1beta` `decisions.create`, type `"noul"`) whether **only the target chunk** satisfies all entities, actions, and temporal constraints (*before / after / during*).
- Candidates are sorted by `(decision_score, rrf_score)` descending; results below `DECISION_MIN_PROB = 0.50` or outside `top_prob - 0.25` are filtered out.
- The top chunk per unique video is matched against its 1 FPS embeddings in `frames` via dot product (`embd @ query_embd`), and the HTML5 dashboard seeks straight to the highest-scoring second over byte-range streaming.

---

## Quick Start

**Prerequisites:** Python 3.x, an NVIDIA GPU with CUDA 12.8 (`torch==2.11.0+cu128` in `requirements.txt`), and a `GOOGLE_API_KEY` with access to `gemini-3.5-flash-lite` and `gemini-decision-2`.

```bash
git clone https://github.com/darshilvyas/OmniChunk.git
cd OmniChunk

python -m venv .venv
.venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

Start the dashboard and open **`http://127.0.0.1:5000`**:

```bash
python app.py
```

Upload one or more videos (`.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`, `.m4v`) and search. The dashboard supports multi-file upload, live search/indexing timers, one-click **Jump & Play**, and synchronized delete from disk + ChromaDB.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Web dashboard (`templates/index.html`) |
| `GET` | `/api/videos` | List videos in `video/`, newest first |
| `POST` | `/upload` | Save and index one or more videos (`video` / `videos` field) |
| `GET` | `/api/search?q=<query>` | Run hybrid retrieval, reranking, and exact-second lookup |
| `DELETE` | `/api/videos/<filename>?vid_id=<id>` | Delete video from ChromaDB and disk |
| `GET` | `/videos/<filename>` | Range-request video streaming (`conditional=True`) |

<details>
<summary>Example <code>/api/search</code> response schema</summary>

```json
{
  "query": "shot before virat kohli 100",
  "results": [
    {
      "vid_id": "a201a10251b50b2f",
      "filename": "indvspak.mp4",
      "video_url": "/videos/indvspak.mp4",
      "available": true,
      "sec": 35,
      "chunk_start": 35,
      "chunk_end": 40,
      "rrf_score": 0.0328,
      "frame_score": 0.7312
    }
  ]
}
```
</details>

---

## Key Configuration

| File | Setting | Default |
| :--- | :--- | :--- |
| `config.py` | Embedding model | `google/embeddinggemma-2` (`cuda`, `bfloat16`) |
| `ingestion_Pipeline.py` | Sampling / chunk / keyframes | `1 FPS`, `5s` chunks, `k=3` keyframes (`640px` WebP) |
| `ingestion_Pipeline.py` | Captioning model / concurrency | `gemini-3.5-flash-lite`, `max_workers=5`, `attempts=10` |
| `retrival_Pipeline.py` | Retrieval pool / RRF | `n_results=20` per modality, `k=60` |
| `retrival_Pipeline.py` | Distance gates | Frames: `+0.08` (cap `0.60`), Captions: `+0.10` (cap `0.50`) |
| `retrival_Pipeline.py` | Decision reranker | `gemini-decision-2`, `min_prob=0.50`, `margin=0.25` |

---

## Project Structure

```text
OmniChunk/
├── app.py                   # Flask server, API routes & video streaming
├── config.py                # Paths, SYSTEM_PROMPT & lazy EmbeddingGemma 2 loader
├── ingestion_Pipeline.py    # Chunking, keyframe picking & async Gemini captioning
├── retrival_Pipeline.py     # Margin filter, RRF, decision reranking & localization
├── templates/index.html     # Neo-brutalist dashboard UI
├── DEMO/                    # Demo screenshots (01.png, 02.png)
└── requirements.txt         # Pinned dependencies (CUDA 12.8 PyTorch)
```

---

## Trade-offs

- **Gemini Decision API latency (free tier):** The internal pipeline (query encoding, ChromaDB search, RRF fusion, and frame localization) completes within **~100 ms**. Most of the end-to-end search time (e.g., 1.1s–1.6s in the demo screenshots) comes from the external **`gemini-decision-2` API call** running on the free tier — trading raw speed for accurate temporal (*before / after / during*) and multi-constraint verification.
- **CUDA requirement:** `config.py` uses `device="cuda"` and `torch.bfloat16` for fast local embeddings; running on CPU requires changing `_load_model()`.
- **One moment per video:** `get_video_frames()` returns only the top-ranked matching window per unique video.
- **Serialized requests & UI sorting:** `app.py` guards upload, search, and delete with a single `pipeline_lock` (`threading.Lock`) and runs Flask with `debug=True` for local use. The backend ranks by `(decision_score, rrf_score)`, while the UI currently sorts cards by `frame_score` descending.
- **Path-based IDs:** `get_vid_id()` hashes the full file path string, so moving a video path creates a new ID when re-indexed.

---

## Future Challenges

- **Audio understanding:** Adding audio indexing and retrieval (spoken dialogue and sounds) alongside video frames and captions.
