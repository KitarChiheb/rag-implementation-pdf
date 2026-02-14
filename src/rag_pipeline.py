"""
RAG Pipeline Orchestration Module
====================================

WHAT THIS MODULE DOES:
    Orchestrates the complete RAG (Retrieval-Augmented Generation) workflow:
    PDF loading → chunking → embedding → indexing → querying → answering.
    This is the "brain" that connects all other modules into a working system.

WHY THIS MODULE EXISTS:
    Individual components (chunker, embedder, retriever) are useful on their own,
    but the magic of RAG comes from combining them in the right sequence.
    This module handles that orchestration and adds the LLM generation step.

HOW IT FITS IN THE RAG PIPELINE:
    This IS the pipeline. It coordinates everything:

    ┌─────────────────────────────────────────────────────────────────────┐
    │                    RAG Pipeline Flow                                │
    │                                                                     │
    │  INDEXING PHASE (done once):                                        │
    │  ┌─────┐    ┌─────────┐    ┌──────────┐    ┌───────────┐          │
    │  │ PDF │ →  │ Chunker │ →  │ Embedder │ →  │ FAISS     │          │
    │  │     │    │         │    │          │    │ Index     │          │
    │  └─────┘    └─────────┘    └──────────┘    └───────────┘          │
    │                                                                     │
    │  QUERY PHASE (per question):                                        │
    │  ┌──────────┐    ┌──────────┐    ┌───────────┐    ┌─────────────┐ │
    │  │ Question │ →  │ Embedder │ →  │ FAISS     │ →  │ Top-K       │ │
    │  │          │    │          │    │ Search    │    │ Chunks      │ │
    │  └──────────┘    └──────────┘    └───────────┘    └──────┬──────┘ │
    │                                                          │        │
    │  ┌──────────────────────────────────────────────────────┐│        │
    │  │ Prompt = System Instructions + Retrieved Chunks      ││        │
    │  │        + User Question                               │←        │
    │  └──────────────────────┬───────────────────────────────┘         │
    │                         │                                         │
    │                    ┌────▼────┐                                     │
    │                    │  LLM   │ (via OpenRouter API)                │
    │                    │ Answer │                                     │
    │                    └────────┘                                     │
    └─────────────────────────────────────────────────────────────────────┘

THE 50-30-20 RULE OF RAG:
    - 50% of answer quality comes from RETRIEVAL (finding the right chunks)
    - 30% comes from CHUNKING (how you split the document)
    - 20% comes from PROMPTING (how you instruct the LLM)

    This means: if your answers are bad, fix retrieval first, then chunking,
    then prompting. Most people jump straight to prompt engineering, but
    the biggest gains come from better retrieval.

OPENROUTER INTEGRATION:
    We use OpenRouter instead of OpenAI directly because:
    1. FREE models available (Llama 3.1 8B, Gemma 2 9B, etc.)
    2. Access to 100+ models through ONE API
    3. OpenAI-compatible API — just change the base_url
    4. No credit card required for free-tier models
    5. Great for learning and prototyping
"""

import logging
import os
import time
from typing import Optional

import numpy as np
import pdfplumber
from dotenv import load_dotenv
from openai import OpenAI
from openai import NotFoundError

from src.chunker import chunk_text, get_chunk_stats
from src.embedder import Embedder
from src.retriever import Retriever

# Load environment variables from .env file
# This must happen before we try to read any env vars
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class RAGConfig:
    """
    Centralized configuration for the RAG system.

    WHY A CONFIG CLASS?
        - Single source of truth for all parameters
        - Easy to tune without hunting through code
        - Environment variables override defaults (12-factor app principle)
        - Documents what each parameter does and its sensible default

    All values can be overridden via environment variables in .env file.

    Attributes:
        CHUNK_SIZE: Target chunk size in characters.
        CHUNK_OVERLAP: Overlap between consecutive chunks.
        TOP_K: Number of chunks to retrieve per query.
        EMBEDDING_MODEL: sentence-transformers model name.
        OPENROUTER_MODEL: LLM model identifier on OpenRouter.
        OPENROUTER_API_KEY: API key for OpenRouter.
        OPENROUTER_BASE_URL: Base URL for the OpenRouter API.
    """
    # Chunking parameters
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Retrieval parameters
    TOP_K: int = int(os.getenv("TOP_K_RETRIEVAL", "3"))

    # Embedding model
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # OpenRouter / LLM configuration
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    # Optional fallback models
    # Why this exists:
    # OpenRouter model routing can change over time, and free-tier endpoints may
    # temporarily have no providers available. When that happens, the API may
    # return a 404 "No endpoints found" error for an otherwise valid model ID.
    #
    # This list lets the system automatically retry with alternate models.
    # Format in .env:
    #   OPENROUTER_FALLBACK_MODELS=google/gemma-2-9b-it:free,nousresearch/hermes-3-llama-3.1-8b:free
    OPENROUTER_FALLBACK_MODELS: str = os.getenv("OPENROUTER_FALLBACK_MODELS", "")

    # File paths
    INDEX_PATH: str = os.getenv("INDEX_PATH", "data/index.faiss")
    CHUNKS_PATH: str = os.getenv("CHUNKS_PATH", "data/chunks.npy")


class RAGPipeline:
    """
    Complete RAG (Retrieval-Augmented Generation) pipeline.

    This class orchestrates the entire RAG workflow:
    1. LOAD: Extract text from PDF documents
    2. CHUNK: Split text into overlapping chunks
    3. EMBED: Convert chunks into vector representations
    4. INDEX: Build a FAISS index for fast similarity search
    5. QUERY: Given a question, retrieve relevant chunks and generate an answer

    The pipeline has two phases:
    - INDEXING (build_index): Done once per document. Slow (~10-30s).
    - QUERYING (query): Done per question. Fast (~1-3s).

    Attributes:
        config: RAGConfig instance with all parameters.
        embedder: Embedder instance for text → vector conversion.
        retriever: Retriever instance for vector similarity search.
        chunks: List of text chunks from the document.
        llm_client: OpenAI client configured for OpenRouter.

    Example:
        >>> pipeline = RAGPipeline()
        >>> pipeline.build_index("data/document.pdf")
        >>> answer, sources = pipeline.query("What is RAG?")
        >>> print(answer)
        "RAG stands for Retrieval-Augmented Generation..."
    """

    def __init__(self, config: Optional[RAGConfig] = None) -> None:
        """
        Initialize the RAG pipeline with all components.

        This sets up:
        1. Configuration (from .env or defaults)
        2. Embedding model (loaded into memory)
        3. Retriever (empty, will be populated by build_index or load_index)
        4. LLM client (configured for OpenRouter)

        Args:
            config: Optional RAGConfig instance. If None, uses defaults.

        Raises:
            ValueError: If OPENROUTER_API_KEY is not set.
        """
        self.config: RAGConfig = config or RAGConfig()
        self.chunks: list[str] = []

        # ── Validate API Key ──────────────────────────────────────────
        if not self.config.OPENROUTER_API_KEY:
            raise ValueError(
                "❌ OPENROUTER_API_KEY not found!\n"
                "💡 Set it in your .env file:\n"
                "   OPENROUTER_API_KEY=sk-or-v1-your-key-here\n"
                "📝 Get a free key at: https://openrouter.ai/keys"
            )

        # ── Initialize Components ─────────────────────────────────────
        logger.info("=" * 60)
        logger.info("🚀 Initializing RAG Pipeline")
        logger.info("=" * 60)

        # 1. Embedding model (loads the transformer model into memory)
        self.embedder: Embedder = Embedder(model_name=self.config.EMBEDDING_MODEL)

        # 2. Retriever (FAISS index — empty until we build or load)
        self.retriever: Retriever = Retriever(
            embedding_dim=self.embedder.embedding_dim
        )

        # 3. LLM client (OpenRouter via OpenAI-compatible client)
        # KEY INSIGHT: We use the standard OpenAI Python client but point it
        # to OpenRouter's servers. This works because OpenRouter implements
        # the same API specification as OpenAI. It's like using a universal
        # remote — same buttons, different TV.
        self.llm_client: OpenAI = OpenAI(
            base_url=self.config.OPENROUTER_BASE_URL,
            api_key=self.config.OPENROUTER_API_KEY,
        )

        logger.info(f"  LLM Model: {self.config.OPENROUTER_MODEL}")
        logger.info(f"  Chunk Size: {self.config.CHUNK_SIZE} chars")
        logger.info(f"  Chunk Overlap: {self.config.CHUNK_OVERLAP} chars")
        logger.info(f"  Top-K Retrieval: {self.config.TOP_K}")
        logger.info("=" * 60)

    # ══════════════════════════════════════════════════════════════════
    # INDEXING PHASE
    # ══════════════════════════════════════════════════════════════════

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract all text content from a PDF file.

        Uses pdfplumber which handles:
        - Multi-column layouts
        - Tables (extracts as text)
        - Headers and footers
        - Various PDF encodings

        WHY PDFPLUMBER?
            - Better than PyPDF2 for complex layouts
            - Handles tables well (important for technical docs)
            - Pure Python (no system dependencies like poppler)
            - Active development and good documentation

        COMMON PITFALLS:
            - Scanned PDFs: pdfplumber can't read images — you'd need OCR (Tesseract)
            - Encrypted PDFs: Will fail — decrypt first
            - Very large PDFs: Memory-intensive — consider page-by-page processing

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Extracted text as a single string with pages separated by newlines.

        Raises:
            FileNotFoundError: If PDF file doesn't exist.
            Exception: If PDF cannot be parsed.

        Example:
            >>> text = pipeline.extract_text_from_pdf("data/document.pdf")
            >>> print(f"Extracted {len(text)} characters from PDF")
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"❌ PDF not found: {pdf_path}\n"
                f"💡 Make sure the file exists and the path is correct."
            )

        logger.info(f"📄 Extracting text from: {pdf_path}")
        start_time: float = time.time()

        full_text: str = ""
        page_count: int = 0

        # pdfplumber opens the PDF and gives us access to each page
        # We extract text page by page and concatenate
        with pdfplumber.open(pdf_path) as pdf:
            page_count = len(pdf.pages)
            logger.info(f"  Found {page_count} pages")

            for i, page in enumerate(pdf.pages):
                # extract_text() returns the text content of the page
                # It handles layout analysis, text ordering, etc.
                page_text: Optional[str] = page.extract_text()

                if page_text:
                    full_text += page_text + "\n\n"  # Double newline between pages
                else:
                    logger.warning(f"  ⚠ Page {i + 1} has no extractable text "
                                   f"(might be an image or scanned page)")

        elapsed: float = time.time() - start_time
        logger.info(f"✓ Extracted {len(full_text)} characters from {page_count} pages "
                    f"({elapsed:.2f}s)")

        if not full_text.strip():
            logger.error("❌ No text extracted from PDF. The PDF might be:")
            logger.error("   - Scanned (image-based) — needs OCR")
            logger.error("   - Encrypted — needs decryption")
            logger.error("   - Empty — check the file")

        return full_text

    def build_index(self, pdf_path: str, save: bool = True) -> None:
        """
        Build the complete RAG index from a PDF document.

        This is the INDEXING PHASE — done once per document:
        1. Extract text from PDF
        2. Split into overlapping chunks
        3. Generate embeddings for each chunk
        4. Build FAISS index
        5. Optionally save index and chunks to disk

        PERFORMANCE:
            - PDF extraction: ~1 second
            - Chunking: < 0.1 seconds
            - Embedding: ~5-20 seconds (depends on document size and hardware)
            - Index building: < 0.1 seconds
            - Total: ~10-30 seconds for a typical document

        Args:
            pdf_path: Path to the PDF document to index.
            save: Whether to save the index and chunks to disk. Default True.
                Saving allows fast loading on subsequent runs.

        Example:
            >>> pipeline = RAGPipeline()
            >>> pipeline.build_index("data/document.pdf")
            ✓ Index built: 42 chunks from 15 pages
        """
        logger.info("=" * 60)
        logger.info("📚 INDEXING PHASE: Building RAG index from PDF")
        logger.info("=" * 60)
        total_start: float = time.time()

        # ── Step 1: Extract Text ──────────────────────────────────────
        logger.info("\n📖 Step 1/4: Extracting text from PDF...")
        raw_text: str = self.extract_text_from_pdf(pdf_path)

        if not raw_text.strip():
            raise ValueError("No text could be extracted from the PDF.")

        # ── Step 2: Chunk Text ────────────────────────────────────────
        logger.info("\n✂️ Step 2/4: Chunking text...")
        self.chunks = chunk_text(
            text=raw_text,
            chunk_size=self.config.CHUNK_SIZE,
            overlap=self.config.CHUNK_OVERLAP,
        )

        # Print chunk statistics for quality assessment
        stats = get_chunk_stats(self.chunks)
        logger.info(f"  Chunk stats: {stats['count']} chunks, "
                    f"avg {stats['avg_length']} chars, "
                    f"range [{stats['min_length']}, {stats['max_length']}]")

        # ── Step 3: Generate Embeddings ───────────────────────────────
        logger.info("\n🧮 Step 3/4: Generating embeddings...")
        embeddings: np.ndarray = self.embedder.embed_texts(self.chunks)

        # ── Step 4: Build FAISS Index ─────────────────────────────────
        logger.info("\n🔨 Step 4/4: Building FAISS index...")
        self.retriever.build_index(embeddings)

        # ── Save to Disk ──────────────────────────────────────────────
        if save:
            logger.info("\n💾 Saving index and chunks to disk...")
            self.retriever.save_index(self.config.INDEX_PATH)

            # Save chunks as a numpy array of strings
            # We need these to look up the actual text when retrieving
            np.save(self.config.CHUNKS_PATH, np.array(self.chunks, dtype=object))
            logger.info(f"  Chunks saved to {self.config.CHUNKS_PATH}")

        total_elapsed: float = time.time() - total_start
        logger.info("\n" + "=" * 60)
        logger.info(f"✅ INDEXING COMPLETE in {total_elapsed:.2f}s")
        logger.info(f"   {stats['count']} chunks indexed from {pdf_path}")
        logger.info("=" * 60)

    def load_index(self) -> None:
        """
        Load a previously built index and chunks from disk.

        This is MUCH faster than rebuilding (~0.1s vs ~10-30s).
        Use this when the document hasn't changed.

        Raises:
            FileNotFoundError: If index or chunks file doesn't exist.

        Example:
            >>> pipeline = RAGPipeline()
            >>> pipeline.load_index()
            ✓ Loaded 42 chunks and FAISS index
        """
        logger.info("🔄 Loading existing index and chunks...")

        # Load FAISS index
        self.retriever.load_index(self.config.INDEX_PATH)

        # Load chunks
        if not os.path.exists(self.config.CHUNKS_PATH):
            raise FileNotFoundError(
                f"❌ Chunks file not found: {self.config.CHUNKS_PATH}\n"
                f"💡 Rebuild the index with build_index()."
            )

        self.chunks = np.load(self.config.CHUNKS_PATH, allow_pickle=True).tolist()
        logger.info(f"✓ Loaded {len(self.chunks)} chunks and FAISS index")

    # ══════════════════════════════════════════════════════════════════
    # QUERY PHASE
    # ══════════════════════════════════════════════════════════════════

    def retrieve_relevant_chunks(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        Retrieve the most relevant chunks for a given query.

        This is the RETRIEVAL step — the "R" in RAG:
        1. Embed the query into a vector
        2. Search FAISS index for nearest neighbors
        3. Return the corresponding text chunks with scores

        Args:
            query: The user's question or search query.
            top_k: Number of chunks to retrieve. Defaults to config.TOP_K.

        Returns:
            List of dicts, each containing:
            - 'text': The chunk text
            - 'index': The chunk's position in the document
            - 'distance': L2 distance (lower = more similar)
            - 'similarity': Cosine similarity score (higher = more similar)

        Example:
            >>> results = pipeline.retrieve_relevant_chunks("What is RAG?")
            >>> for r in results:
            ...     print(f"[{r['similarity']:.3f}] {r['text'][:80]}...")
        """
        if top_k is None:
            top_k = self.config.TOP_K

        # Step 1: Embed the query
        query_embedding: np.ndarray = self.embedder.embed_query(query)

        # Step 2: Search the FAISS index
        distances, indices = self.retriever.search(query_embedding, top_k=top_k)

        # Step 3: Convert to cosine similarity for more intuitive scores
        similarities: np.ndarray = self.retriever.l2_to_cosine_similarity(distances)

        # Step 4: Build results with text, scores, and metadata
        results: list[dict] = []
        for i in range(len(indices[0])):
            chunk_idx: int = int(indices[0][i])

            # FAISS can return -1 for indices if there aren't enough results
            if chunk_idx < 0 or chunk_idx >= len(self.chunks):
                continue

            results.append({
                "text": self.chunks[chunk_idx],
                "index": chunk_idx,
                "distance": float(distances[0][i]),
                "similarity": float(similarities[0][i]),
            })

        return results

    def generate_answer(
        self,
        query: str,
        context_chunks: list[dict],
    ) -> str:
        """
        Generate an answer using the LLM with retrieved context.

        This is the GENERATION step — the "G" in RAG:
        1. Build a prompt with the retrieved chunks as context
        2. Send to the LLM via OpenRouter
        3. Return the generated answer

        PROMPT ENGINEERING STRATEGY:
            We use a carefully crafted prompt that:
            1. Tells the LLM its role (helpful assistant)
            2. Provides the retrieved context
            3. Instructs it to ONLY use the provided context
            4. Asks it to cite which parts it used
            5. Tells it to say "I don't know" if context is insufficient

            This "grounding" is what prevents hallucination — the LLM can
            only use information we've verified exists in the document.

        WHY OPENROUTER?
            - We use the OpenAI Python client but point it to OpenRouter
            - base_url="https://openrouter.ai/api/v1" is the only change
            - This gives us access to free models like Llama 3.1 8B
            - Same API, different backend — very convenient!

        Args:
            query: The user's original question.
            context_chunks: Retrieved chunks from retrieve_relevant_chunks().

        Returns:
            The LLM's generated answer as a string.

        Raises:
            Exception: If the OpenRouter API call fails.
        """
        # ── Build Context String ──────────────────────────────────────
        # Format the retrieved chunks into a numbered list
        # This helps the LLM reference specific chunks in its answer
        context_parts: list[str] = []
        for i, chunk in enumerate(context_chunks, 1):
            similarity_pct: float = chunk["similarity"] * 100
            context_parts.append(
                f"[Source {i}] (Relevance: {similarity_pct:.1f}%)\n{chunk['text']}"
            )

        context_string: str = "\n\n---\n\n".join(context_parts)

        # ── Craft the Prompt ──────────────────────────────────────────
        # SYSTEM PROMPT: Sets the LLM's behavior and constraints
        # This is where we "ground" the LLM to our retrieved context
        system_prompt: str = (
            "You are a helpful and precise assistant that answers questions based ONLY "
            "on the provided context. Follow these rules strictly:\n\n"
            "1. ONLY use information from the provided context to answer.\n"
            "2. If the context doesn't contain enough information to answer, "
            "say: 'Based on the provided document, I don't have enough information "
            "to answer this question.'\n"
            "3. When possible, reference which source(s) your answer comes from.\n"
            "4. Be concise but thorough. Don't add information not in the context.\n"
            "5. If the question is ambiguous, interpret it in the most helpful way "
            "based on the available context.\n"
        )

        # USER PROMPT: Contains the context and the question
        user_prompt: str = (
            f"Context from the document:\n"
            f"{'=' * 40}\n"
            f"{context_string}\n"
            f"{'=' * 40}\n\n"
            f"Question: {query}\n\n"
            f"Please answer the question based ONLY on the context above."
        )

        # ── Call the LLM ──────────────────────────────────────────────
        # ── Model Fallback Strategy ───────────────────────────────────
        # OpenRouter may occasionally report "No endpoints found" for a model.
        # This does NOT necessarily mean the model ID is invalid; it can also mean
        # there are temporarily no providers routing that model for your account.
        #
        # To make this learning project robust (and less frustrating), we try:
        #   1. The configured model
        #   2. If it ends with ":free", retry without the suffix
        #   3. Any models specified via OPENROUTER_FALLBACK_MODELS
        #   4. A small baked-in set of commonly available free models
        configured_model: str = self.config.OPENROUTER_MODEL
        models_to_try: list[str] = [configured_model]

        if configured_model.endswith(":free"):
            models_to_try.append(configured_model.removesuffix(":free"))

        if self.config.OPENROUTER_FALLBACK_MODELS.strip():
            extra_models: list[str] = [
                m.strip() for m in self.config.OPENROUTER_FALLBACK_MODELS.split(",") if m.strip()
            ]
            models_to_try.extend(extra_models)

        # Conservative defaults: these may change on OpenRouter over time.
        # Keeping them as fallbacks prevents a single model outage from breaking the demo.
        models_to_try.extend(
            [
                "google/gemma-2-9b-it:free",
                "meta-llama/llama-3.1-8b-instruct",
            ]
        )

        # Remove duplicates while preserving order
        seen: set[str] = set()
        models_to_try = [m for m in models_to_try if not (m in seen or seen.add(m))]

        last_error: Optional[Exception] = None
        for model in models_to_try:
            logger.info(f"🤖 Generating answer with {model}...")
            start_time: float = time.time()
            try:
                response = self.llm_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.3,
                    max_tokens=1024,
                )

                answer: str = response.choices[0].message.content.strip()

                elapsed: float = time.time() - start_time
                logger.info(
                    f"✓ Answer generated in {elapsed:.2f}s ({len(answer)} chars) using {model}"
                )
                return answer

            except NotFoundError as e:
                # Detect the specific OpenRouter routing failure and try fallbacks.
                # We keep this check intentionally loose because error formats can vary.
                msg: str = str(e)
                if "No endpoints found" in msg or "404" in msg:
                    logger.warning(
                        f"⚠ Model unavailable via OpenRouter routing: {model}. Trying fallback..."
                    )
                    last_error = e
                    continue
                last_error = e
                break

            except Exception as e:
                last_error = e
                break

        # If we get here, generation failed for all models.
        logger.error(f"❌ LLM generation failed after trying {len(models_to_try)} model(s): {last_error}")
        logger.error("💡 Common causes:")
        logger.error("   - Invalid API key (check .env)")
        logger.error("   - Model temporarily unavailable on OpenRouter")
        logger.error("   - Rate limit exceeded (wait and retry)")
        logger.error("   - Network issues (check internet connection)")

        # Graceful degradation: return an 'I don't know' style response
        # instead of crashing the whole app. This keeps the retrieval demo usable.
        return (
            "Based on the provided document, I don't have enough information to answer this question. "
            "(The language model endpoint was unavailable.)"
        )

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        show_sources: bool = True,
    ) -> tuple[str, list[dict]]:
        """
        Complete RAG query: retrieve relevant chunks and generate an answer.

        This is the main entry point for asking questions. It combines
        retrieval and generation into a single call.

        THE COMPLETE RAG FLOW:
            Question → Embed → Search → Retrieve Chunks → Build Prompt → LLM → Answer

        Args:
            question: The user's question about the document.
            top_k: Number of chunks to retrieve. Defaults to config.TOP_K.
            show_sources: Whether to log the retrieved sources. Default True.

        Returns:
            Tuple of (answer, sources):
            - answer: The LLM's generated answer string.
            - sources: List of retrieved chunk dicts with text and scores.

        Example:
            >>> answer, sources = pipeline.query("What is RAG?")
            >>> print(answer)
            >>> for s in sources:
            ...     print(f"  [{s['similarity']:.2f}] {s['text'][:60]}...")
        """
        if not self.chunks:
            raise RuntimeError(
                "❌ No chunks loaded. Either:\n"
                "   1. Build an index: pipeline.build_index('data/document.pdf')\n"
                "   2. Load existing: pipeline.load_index()"
            )

        logger.info(f"\n{'─' * 60}")
        logger.info(f"❓ Question: {question}")
        logger.info(f"{'─' * 60}")

        # ── Step 1: Retrieve ──────────────────────────────────────────
        sources: list[dict] = self.retrieve_relevant_chunks(question, top_k=top_k)

        if show_sources:
            logger.info(f"\n📋 Retrieved {len(sources)} relevant chunks:")
            for i, source in enumerate(sources, 1):
                preview: str = source["text"][:100].replace("\n", " ")
                logger.info(f"  [{i}] Similarity: {source['similarity']:.3f} | "
                            f"\"{preview}...\"")

        # ── Step 2: Check Relevance ───────────────────────────────────
        # If the best match has very low similarity, the document probably
        # doesn't contain the answer. We still try, but warn the user.
        if sources and sources[0]["similarity"] < 0.3:
            logger.warning(
                "⚠ Low relevance scores detected. The document may not "
                "contain information about this topic."
            )

        # ── Step 3: Generate ──────────────────────────────────────────
        answer: str = self.generate_answer(question, sources)

        return answer, sources
