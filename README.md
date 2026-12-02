# PocketBrain — Vector Database & RAG Pipeline from Scratch in Java

**PocketBrain** is a working **Vector Database** built from scratch in **pure Java** (zero external dependencies) with an interactive web UI.  
Implements **HNSW**, **KD-Tree**, and **Brute Force** search algorithms side by side, plus an optional **RAG pipeline** powered by a local LLM via Ollama.

> Built as an educational project to demonstrate how production vector databases like Pinecone, Weaviate, and Chroma work under the hood.

---

## Features

| Feature | Description |
|---|---|
| **3 Search Algorithms** | HNSW (approximate multilayer graph), KD-Tree, Brute Force — run all three and compare speed |
| **3 Distance Metrics** | Cosine similarity, Euclidean distance, Manhattan distance |
| **16D Demo Vectors** | 20 pre-loaded semantic vectors across 4 categories (CS, Math, Food, Sports) |
| **2D PCA Scatter Plot** | Live visualization of semantic space in the browser |
| **Zero External Dependencies** | Built using only the Java standard library (`HttpServer`, `HttpClient`, virtual threads, custom JSON parser) |
| **Real Document Embedding** | Paste any text → Ollama embeds chunks with `nomic-embed-text` (768D) *(optional)* |
| **RAG Pipeline** | Ask questions about your documents → HNSW retrieves context → local LLM answers *(optional)* |
| **Full REST API** | CRUD & search endpoints: insert, delete, search, benchmark, HNSW graph stats |

---

## How It Works

```text
Your Text
    │
    ▼
Ollama (nomic-embed-text)          ← converts text to a 768-dimensional vector
    │
    ▼
HNSW Index (Java)                  ← indexes the vector in a multilayer graph
    │
    ▼
Semantic Search                    ← finds nearest neighbors in vector space
    │
    ▼
Ollama (llama3.2)                  ← reads retrieved chunks, generates an answer
    │
    ▼
Answer
```

**HNSW (Hierarchical Navigable Small World)** builds a multilayer proximity graph where upper layers have fewer nodes with long-range edges and Layer 0 contains all nodes. Queries descend greedily from the top layer down to Layer 0, achieving fast sub-linear search.

---

## Prerequisites

1. **Java JDK 21 or newer** (uses `record`, `HttpClient`, `HttpServer`, and virtual threads)
2. **Git** *(optional, for cloning)*
3. **Ollama** *(optional — only needed for the **Documents** and **Ask AI** tabs; the 16D vector search, PCA scatter plot, and benchmarks work without Ollama)*

Verify Java is installed:

```powershell
java -version
javac -version
```

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/srbhv07/PocketBrain.git
cd PocketBrain
```

### 2. Compile & Run the Java Server

**Windows (PowerShell):**

```powershell
javac -d out src\*.java
java -cp out Main
```

**macOS / Linux:**

```bash
javac -d out src/*.java
java -cp out Main
```

You should see:

```text
=== PocketBrain Engine (Java) ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: OFFLINE (install from ollama.com)
```

> To run on a different port (e.g. `8081`), pass it as an argument:
> ```powershell
> java -cp out Main 8081
> ```

### 3. Open the Web UI

Open your browser and go to:

```text
http://localhost:8080
```

---

## Optional: Enable Document Embeddings & RAG (Ollama)

If you want to use the **Documents** and **Ask AI** tabs:

1. Download and install Ollama from **https://ollama.com**
2. Pull the embedding and chat models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

3. Make sure Ollama is running (`ollama serve` if not already running in the system tray) and refresh `http://localhost:8080`.
4. *(Optional)* If Ollama runs on a non-default host or port, set `OLLAMA_HOST` and `OLLAMA_PORT` environment variables before starting `Main`.

---

## Using the Application

- **Dashboard** *(Works Offline)* — View live vector stats, run quick semantic searches, explore the interactive **2D PCA Scatter Plot** (pan, zoom, category filter pills, click-to-inspect/delete), interact with the **AI Neural Core** orb, and monitor real-time category distribution and API activity.
- **Vector Explorer** *(Works Offline)* — Browse, filter, insert, and delete 16D demo vectors across categories (`CS`, `Math`, `Food`, `Sports`).
- **Search Playground** *(Works Offline)* — Compare **HNSW**, **KD-Tree**, and **Brute Force** with **Cosine**, **Euclidean**, or **Manhattan** distance, adjust Top-K, and view the live 16D query embedding bar chart.
- **HNSW Graph** *(Works Offline)* — Inspect the live multilayer HNSW graph (`GET /hnsw-info`), filter layers, click nodes to inspect neighbors/layers, and animate **Visualize Search** layer descent.
- **Documents** *(Requires Ollama)* — Enter a title and text; long text is split into overlapping 250-word chunks (30-word overlap) and embedded via `nomic-embed-text` into `DocumentDB`.
- **Ask AI** *(Requires Ollama)* — Ask questions about your inserted documents; retrieves top-K chunks via HNSW and generates answers using `llama3.2` with expandable source chips.
- **Benchmark Lab** *(Works Offline)* — Measure side-by-side microsecond query latency across Brute Force, KD-Tree, and HNSW.

---

## REST API Reference

Base URL: `http://localhost:8080`

### Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | Insert a 16D demo vector (`{"metadata":"...","category":"...","embedding":[...]}`) |
| `DELETE` | `/delete/:id` | Delete a demo vector by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare Brute Force, KD-Tree, and HNSW latency |
| `GET` | `/hnsw-info` | HNSW graph structure and per-layer stats |
| `GET` | `/stats` | Database statistics |

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Chunk, embed via Ollama, and store document |
| `GET` | `/doc/list` | — | List stored document chunks |
| `DELETE` | `/doc/delete/:id` | — | Delete document chunk by ID |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieve top-k matching chunks |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | Full RAG pipeline (embed → retrieve → generate) |
| `GET` | `/status` | — | Ollama connectivity and model info |

---

## Project Structure

```text
PocketBrain/
├── src/
│   ├── Main.java            # HTTP server, REST endpoints, and 20 demo vectors
│   ├── VectorDB.java        # Thread-safe 16D index wrapper (HNSW + KD-Tree + Brute Force)
│   ├── DocumentDB.java      # Thread-safe HNSW document store and text chunker
│   ├── HNSW.java            # Hierarchical Navigable Small World graph index
│   ├── KDTree.java          # Axis-aligned KD-Tree spatial index
│   ├── BruteForce.java      # Exact linear-scan k-NN baseline
│   ├── DistanceMetric.java  # Cosine, Euclidean, and Manhattan distance functions
│   ├── OllamaClient.java    # Java HttpClient wrapper for Ollama REST API
│   ├── JsonUtil.java        # Zero-dependency JSON parser and serializer
│   ├── VectorItem.java      # Demo vector record
│   ├── DocItem.java         # Document chunk record
│   └── DistId.java          # Distance-ID pair for priority queues
├── index.html               # Web UI (Dashboard, PCA 2D, HNSW Graph, RAG chat, Benchmark Lab)
├── .gitignore
└── README.md
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `javac` / `java` not found | Install JDK 21+ and ensure `bin` is in your system `PATH` |
| Port `8080` already in use | Run on another port: `java -cp out Main 8081` and open `http://localhost:8081` |
| `Ollama: OFFLINE` | Start Ollama (`ollama serve`) — only needed for Documents & Ask AI tabs |
| LLM answer is slow | Use a smaller model like `llama3.2:1b` (`ollama pull llama3.2:1b`) and update `genModel` in `src/OllamaClient.java`, then recompile |

---

\
