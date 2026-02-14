# 📚 RAG Implementation: PDF Question & Answer System

> **Day 6 — AI Learning Journey**
> A production-quality Retrieval-Augmented Generation system that answers questions from PDF documents, built for deep understanding of every component.

---

## 🎯 What This Project Does

This is a complete **RAG (Retrieval-Augmented Generation)** system that:
1. **Loads** a PDF document and extracts its text
2. **Chunks** the text into overlapping segments for optimal retrieval
3. **Embeds** each chunk into a 384-dimensional vector using sentence-transformers
4. **Indexes** the vectors in a FAISS database for fast similarity search
5. **Answers** questions by retrieving relevant chunks and generating grounded responses via an LLM

You ask a question → the system finds the most relevant parts of your PDF → an LLM generates an answer **using only that context** → you get an accurate, cited answer.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                    RAG Pipeline Architecture                        │
│                                                                     │
│  INDEXING PHASE (done once):                                        │
│  ┌─────┐    ┌─────────┐    ┌──────────┐    ┌───────────┐          │
│  │ PDF │ →  │ Chunker │ →  │ Embedder │ →  │ FAISS     │          │
│  │     │    │         │    │          │    │ Index     │          │
│  └─────┘    └─────────┘    └──────────┘    └───────────┘          │
│  pdfplumber  800 chars     MiniLM-L6-v2    IndexFlatL2            │
│              100 overlap   384 dimensions   Exact search           │
│                                                                     │
│  QUERY PHASE (per question):                                        │
│  ┌──────────┐    ┌──────────┐    ┌───────────┐    ┌─────────────┐ │
│  │ Question │ →  │ Embed    │ →  │ FAISS     │ →  │ Top-K       │ │
│  │          │    │ Query    │    │ Search    │    │ Chunks      │ │
│  └──────────┘    └──────────┘    └───────────┘    └──────┬──────┘ │
│                                                          │        │
│  ┌──────────────────────────────────────────────────────┐│        │
│  │ Prompt = System Instructions + Retrieved Chunks      ││        │
│  │        + User Question                               │←        │
│  └──────────────────────┬───────────────────────────────┘         │
│                         ↓                                         │
│                    ┌─────────┐                                     │
│                    │  LLM    │  (Llama 3.1 8B via OpenRouter)     │
│                    │  Answer │                                     │
│                    └─────────┘                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Component Breakdown

| Component | File | Purpose |
|-----------|------|---------|
| **Chunker** | `src/chunker.py` | Splits documents into overlapping text chunks |
| **Embedder** | `src/embedder.py` | Converts text → 384-dim vectors via sentence-transformers |
| **Retriever** | `src/retriever.py` | FAISS index for fast vector similarity search |
| **RAG Pipeline** | `src/rag_pipeline.py` | Orchestrates the full workflow end-to-end |
| **Main** | `main.py` | Interactive Q&A entry point |

---

## 🧠 How RAG Works (Educational)

### The Problem: Hallucination
LLMs generate fluent text, but they can **make things up**. Ask about your company's vacation policy, and the LLM will confidently give you an answer — but it might be completely wrong because it was never trained on your documents.

### The Solution: Grounded Generation
RAG solves this by **retrieving relevant information first**, then asking the LLM to answer **only based on that information**. It's like giving someone an open-book exam instead of asking them to recall everything from memory.

### The Flow (Step by Step)

1. **You ask**: "What are the benefits of RAG?"
2. **Embed**: Your question becomes a vector: `[0.12, -0.34, 0.56, ...]` (384 numbers)
3. **Search**: FAISS finds the 3 chunks whose vectors are closest to your question's vector
4. **Retrieve**: Those chunks contain text about RAG benefits from the PDF
5. **Prompt**: We build a prompt: "Here's context from the document: [chunks]. Answer this: [question]"
6. **Generate**: The LLM reads the context and generates a grounded answer
7. **Answer**: You get an accurate response with source citations

### Why This Works
- The LLM **can't hallucinate** about your document because we constrain it to the retrieved context
- **Semantic search** finds relevant chunks even if the exact words differ (e.g., "advantages" matches "benefits")
- **Overlap** in chunks ensures no information is lost at boundaries

---

## 🚀 Installation

### Prerequisites
- **Python 3.10+** installed
- **pip** package manager
- **Internet connection** (for first-time model download and API calls)

### Step-by-Step Setup

```bash
# 1. Navigate to the project directory
cd rag-implementation-pdf-qa

# 2. Create a virtual environment (recommended)
python -m venv venv

# 3. Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Set up environment variables
# The .env file is already configured with the API key.
# For a fresh setup, copy the template:
# cp .env.example .env
# Then edit .env with your OpenRouter API key.

# 6. Create the sample PDF document
python create_sample_pdf.py

# 7. Run the RAG system
python main.py
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | (required) | Your OpenRouter API key |
| `OPENROUTER_MODEL` | `meta-llama/llama-3.1-8b-instruct:free` | LLM model to use |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K_RETRIEVAL` | `3` | Number of chunks to retrieve |

---

## 📖 Usage

### Basic Usage

```bash
# First run: builds index from PDF (~10-30 seconds)
python main.py

# Subsequent runs: loads existing index (~1 second)
python main.py
```

### Interactive Mode

Once running, you'll enter an interactive Q&A loop:

```
  ❓ Your question: What is RAG and how does it work?

  ═══════════ RETRIEVED SOURCES ═══════════

  🟢 Source 1 | Similarity: 85.3% | Chunk #0
  ──────────────────────────────────────────
  Retrieval-Augmented Generation (RAG) is an AI framework that enhances...

  🟢 Source 2 | Similarity: 78.1% | Chunk #3
  ──────────────────────────────────────────
  A RAG system operates in two main phases: the Indexing Phase and...

  🟡 Source 3 | Similarity: 62.4% | Chunk #7
  ──────────────────────────────────────────
  The key insight is that the retrieval step acts as a filter...

  ═══════════════ ANSWER ═══════════════

  RAG (Retrieval-Augmented Generation) is an AI framework that enhances
  LLM responses by grounding them in external knowledge. It works in two
  phases: first, documents are chunked, embedded, and indexed; then, when
  a question is asked, relevant chunks are retrieved and provided as
  context to the LLM for generating an accurate answer. (Sources 1, 2)

  ⏱️ Response time: 2.34s
```

### Sample Questions

These questions work well with the included sample PDF:

- "What is RAG and how does it work?"
- "What are the main benefits of using RAG over fine-tuning?"
- "What are common use cases for RAG systems?"
- "How does the retrieval step work in a RAG pipeline?"
- "What is the difference between RAG and fine-tuning?"

---

## 🔬 Technical Deep Dive

### Chunking Strategy

We use **character-based chunking with sentence-boundary snapping**:

- **Chunk size**: 800 characters (~150-200 words) — large enough for complete thoughts, small enough for precise retrieval
- **Overlap**: 100 characters (~12.5%) — prevents information loss at boundaries
- **Sentence snapping**: Tries to break at sentence boundaries in the last 20% of each chunk

**Why not token-based?** Character-based is simpler and model-agnostic. Token-based would be more precise for LLM context limits but adds complexity.

### Embedding Model Choice

**all-MiniLM-L6-v2** (384 dimensions):
- **Speed**: ~500 texts/sec on CPU — fast enough for real-time queries
- **Size**: ~80MB — runs on any machine
- **Quality**: Top-tier for its size class on MTEB benchmarks
- **Max tokens**: 256 — another reason chunking matters

### Retrieval Approach

- **Index type**: FAISS `IndexFlatL2` — exact brute-force search
- **Distance metric**: L2 (Euclidean) on normalized vectors ≈ cosine similarity
- **Top-K**: 3 chunks by default — balances precision and context coverage
- **Similarity threshold**: Warns when best match < 30% similarity

### Prompt Engineering Strategy

Our prompt template follows these principles:
1. **Role setting**: "You are a helpful assistant that answers based ONLY on provided context"
2. **Context injection**: Retrieved chunks with relevance scores
3. **Grounding constraint**: "Only use information from the context"
4. **Fallback instruction**: "Say 'I don't know' if context is insufficient"
5. **Citation request**: "Reference which sources your answer comes from"

---

## 📝 Key Learning Points

### What Makes RAG Effective

1. **Retrieval quality is king** — The best LLM can't fix bad retrieval
2. **Chunking is the unsung hero** — Bad chunks = bad retrieval = bad answers
3. **Grounding prevents hallucination** — Constrain the LLM to your context
4. **Embeddings capture meaning** — "happy" and "joyful" are close in vector space

### The 50-30-20 Rule

| Factor | Impact | What to Optimize |
|--------|--------|-----------------|
| **Retrieval** | 50% | Embedding model, index type, top-k, similarity threshold |
| **Chunking** | 30% | Chunk size, overlap, boundary detection, strategy |
| **Prompting** | 20% | System prompt, context formatting, instructions |

If your answers are bad, fix retrieval first, then chunking, then prompting.

### Common Pitfalls and Solutions

| Pitfall | Solution |
|---------|----------|
| Chunks too large → diluted relevance | Reduce chunk_size to 500-600 |
| Chunks too small → lost context | Increase chunk_size to 1000+ |
| No overlap → missed boundary answers | Add 10-20% overlap |
| Wrong embedding model → poor retrieval | Try all-mpnet-base-v2 (768-dim) |
| Too few chunks retrieved → incomplete answers | Increase top_k to 5 |
| LLM hallucinating → wrong answers | Strengthen grounding in system prompt |

---

## 🚀 Extension Ideas

### Hybrid Search (Semantic + Keyword)
Combine FAISS vector search with BM25 keyword search. This catches cases where exact terms matter (e.g., product names, error codes).

### Metadata Filtering
Tag chunks with page numbers, sections, or dates. Filter results by metadata before or after similarity search.

### Re-ranking with Cross-Encoders
After initial retrieval, use a cross-encoder model to re-score chunks. More accurate but slower — good for the top-k refinement stage.

### Multi-Document Support
Index multiple PDFs with document-level metadata. Track which chunks came from which document for proper citation.

### Conversational Memory
Add chat history to the prompt so follow-up questions work naturally. "What about its disadvantages?" should reference the previous topic.

### Streaming Responses
Stream the LLM's response token-by-token for better UX. OpenRouter supports streaming via the OpenAI client.

---

## 📂 Project Structure

```
rag-implementation-pdf-qa/
│
├── data/
│   ├── document.pdf          # Sample PDF about RAG (created by script)
│   ├── index.faiss           # FAISS index (generated on first run)
│   └── chunks.npy            # Saved text chunks (generated on first run)
│
├── src/
│   ├── __init__.py           # Package init with architecture docs
│   ├── chunker.py            # Text chunking with overlap
│   ├── embedder.py           # Sentence-transformer embeddings
│   ├── retriever.py          # FAISS index management
│   └── rag_pipeline.py       # Full RAG orchestration
│
├── .env                      # API keys (not committed to git)
├── .env.example              # Template for environment variables
├── .gitignore                # Git ignore rules
├── requirements.txt          # Python dependencies with versions
├── create_sample_pdf.py      # Generates the sample PDF
├── main.py                   # Interactive Q&A entry point
└── README.md                 # This file
```

---

## 📚 Resources

### Papers
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — The original RAG paper (Lewis et al., 2020)
- [REALM: Retrieval-Augmented Language Model Pre-Training](https://arxiv.org/abs/2002.08909) — Related approach by Google

### Embedding Models
- [Sentence-Transformers Documentation](https://www.sbert.net/) — The library we use for embeddings
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) — Benchmark for embedding models

### Vector Databases
- [FAISS Documentation](https://faiss.ai/) — Facebook AI Similarity Search
- [Vector Database Comparison](https://superlinked.com/vector-db-comparison/) — FAISS vs Pinecone vs Weaviate vs others

### OpenRouter
- [OpenRouter Documentation](https://openrouter.ai/docs) — API docs and model list
- [Free Models on OpenRouter](https://openrouter.ai/models?q=free) — Available free-tier models

### RAG Guides
- [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/) — Popular RAG framework
- [LlamaIndex Documentation](https://docs.llamaindex.ai/) — Another popular RAG framework

---

## 📄 License

This project is for educational purposes. Built as part of an AI learning journey.

---

*Built with ❤️ for learning. Every line of code is documented. Every decision is explained.*
