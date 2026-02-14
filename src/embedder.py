"""
Embedding Generation Module for RAG Pipeline
==============================================

WHAT THIS MODULE DOES:
    Converts text (strings) into numerical vectors (arrays of floats) using
    a pre-trained transformer model. These vectors capture the MEANING of
    the text, not just the words — "happy" and "joyful" will have similar
    vectors even though they share no characters.

WHY THIS MODULE EXISTS:
    Computers can't understand text directly. To find "similar" documents,
    we need a mathematical representation of meaning. Embeddings give us
    exactly that: a point in high-dimensional space where proximity = similarity.

HOW IT FITS IN THE RAG PIPELINE:
    Chunks → **[EMBEDDER]** → Vectors → [FAISS Index]
    Query  → **[EMBEDDER]** → Query Vector → [FAISS Search] → Top-K Chunks

    The embedder is used TWICE in RAG:
    1. During INDEXING: Convert all document chunks into vectors (done once)
    2. During QUERYING: Convert the user's question into a vector (done per query)

WHAT ARE EMBEDDINGS? (Educational Deep Dive)
    Imagine a 3D room where every word has a position:
    - "king" is at (2.1, 3.4, 1.7)
    - "queen" is at (2.3, 3.5, 1.8)  ← very close to "king"!
    - "banana" is at (8.1, 0.2, 5.3) ← far from both

    Now scale this to 384 dimensions (for our model). Each dimension captures
    some aspect of meaning. The model learned these representations from
    millions of text pairs during training.

    The distance between two vectors tells us how semantically similar
    the texts are. This is the foundation of semantic search!

MODEL CHOICE: all-MiniLM-L6-v2
    ┌──────────────────────────────────────────────────────────────┐
    │  Model Comparison:                                           │
    │                                                              │
    │  Model                  Dims   Speed   Quality   Size        │
    │  ─────────────────────  ────   ─────   ───────   ────        │
    │  all-MiniLM-L6-v2      384    Fast    Good      80MB  ← US  │
    │  all-mpnet-base-v2     768    Medium  Better    420MB        │
    │  text-embedding-3-small 1536  API     Best      API          │
    │                                                              │
    │  We chose MiniLM because:                                    │
    │  - Fast enough for real-time queries                         │
    │  - Small enough to run on any machine                        │
    │  - Good enough for most retrieval tasks                      │
    │  - No API costs (runs locally!)                              │
    └──────────────────────────────────────────────────────────────┘
"""

import logging
import time
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class Embedder:
    """
    Text-to-vector embedding generator using sentence-transformers.

    This class wraps a pre-trained transformer model to convert text strings
    into dense numerical vectors. These vectors capture semantic meaning,
    enabling similarity-based retrieval.

    LIFECYCLE:
        1. __init__: Load the model (downloads on first use, ~80MB)
        2. embed_texts: Convert a list of strings → numpy array of vectors
        3. embed_query: Convert a single query string → numpy array (1 vector)

    WHY A CLASS (not just functions)?
        Loading the model takes 1-3 seconds. By keeping it in a class instance,
        we load once and reuse for all embeddings. This is crucial for the
        query path where latency matters.

    Attributes:
        model: The loaded SentenceTransformer model instance.
        model_name: Name of the model being used.
        embedding_dim: Dimensionality of output vectors (384 for MiniLM).

    Example:
        >>> embedder = Embedder(model_name="all-MiniLM-L6-v2")
        >>> vectors = embedder.embed_texts(["Hello world", "Goodbye world"])
        >>> print(vectors.shape)
        (2, 384)
        >>> query_vec = embedder.embed_query("Hi there")
        >>> print(query_vec.shape)
        (1, 384)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """
        Initialize the Embedder by loading the transformer model.

        On first run, this downloads the model from HuggingFace Hub (~80MB).
        Subsequent runs load from cache (~1-2 seconds).

        Args:
            model_name: Name of the sentence-transformers model to use.
                Default "all-MiniLM-L6-v2" is a good balance of speed/quality.
                The model produces 384-dimensional vectors.

        Raises:
            OSError: If model cannot be downloaded or loaded.
        """
        self.model_name: str = model_name

        logger.info(f"🔄 Loading embedding model: {model_name}...")
        start_time: float = time.time()

        # SentenceTransformer handles:
        # 1. Downloading the model (first time only)
        # 2. Loading weights into memory
        # 3. Setting up tokenizer + transformer + pooling layers
        # The model architecture: Tokenizer → Transformer → Mean Pooling → Normalize
        self.model: SentenceTransformer = SentenceTransformer(model_name)

        load_time: float = time.time() - start_time
        logger.info(f"✓ Model loaded in {load_time:.2f}s")

        # Store the embedding dimension for validation later
        # all-MiniLM-L6-v2 → 384 dimensions
        # all-mpnet-base-v2 → 768 dimensions
        self.embedding_dim: int = self.model.get_sentence_embedding_dimension()
        logger.info(f"  Model: {model_name}")
        logger.info(f"  Embedding dimensions: {self.embedding_dim}")
        logger.info(f"  Max sequence length: {self.model.max_seq_length} tokens")

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Convert a list of text strings into embedding vectors.

        This is used during INDEXING to embed all document chunks at once.
        Batch processing is more efficient than embedding one at a time
        because the GPU/CPU can process multiple texts in parallel.

        HOW IT WORKS INTERNALLY:
            1. Tokenize: "Hello world" → [101, 7592, 2088, 102]
            2. Transform: tokens → contextual representations (via attention)
            3. Pool: Average all token representations → single vector
            4. Normalize: Scale vector to unit length (for cosine similarity)

        HANDLING LONG TEXTS:
            The model has a max sequence length (256 tokens for MiniLM).
            Texts longer than this are TRUNCATED — the end is cut off!
            This is why chunking matters: we ensure each chunk fits within
            the model's context window.

        Args:
            texts: List of text strings to embed. Can be any length, but
                texts longer than model's max_seq_length will be truncated.
            batch_size: Number of texts to process at once. Default 32.
                - Higher = faster but more memory
                - Lower = slower but less memory
                - 32 is a good default for CPU
            show_progress: Whether to show a progress bar. Default True.

        Returns:
            numpy.ndarray of shape (len(texts), embedding_dim).
            Each row is the embedding vector for the corresponding text.
            Vectors are L2-normalized (unit length) for cosine similarity.

        Raises:
            ValueError: If texts list is empty.

        Example:
            >>> embedder = Embedder()
            >>> chunks = ["RAG is great", "Embeddings capture meaning"]
            >>> vectors = embedder.embed_texts(chunks)
            >>> print(vectors.shape)
            (2, 384)
            >>> # Vectors are normalized (unit length)
            >>> print(np.linalg.norm(vectors[0]))
            1.0
        """
        if not texts:
            raise ValueError(
                "Cannot embed empty list of texts. "
                "Make sure your document was chunked correctly."
            )

        logger.info(f"🔄 Embedding {len(texts)} texts (batch_size={batch_size})...")
        start_time: float = time.time()

        # encode() handles batching internally for efficiency
        # normalize_embeddings=True ensures vectors have unit length,
        # which makes L2 distance equivalent to cosine distance.
        # This is important because FAISS IndexFlatL2 uses L2 distance,
        # but we want cosine similarity behavior.
        embeddings: np.ndarray = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,       # Return numpy array (FAISS needs this)
            normalize_embeddings=True,    # Unit vectors → L2 ≈ cosine similarity
        )

        elapsed: float = time.time() - start_time
        texts_per_second: float = len(texts) / elapsed if elapsed > 0 else 0

        logger.info(f"✓ Embedded {len(texts)} texts in {elapsed:.2f}s "
                    f"({texts_per_second:.1f} texts/sec)")
        logger.info(f"  Output shape: {embeddings.shape}")

        return embeddings.astype(np.float32)  # FAISS requires float32

    def embed_query(self, query: str) -> np.ndarray:
        """
        Convert a single query string into an embedding vector.

        This is used during QUERYING to embed the user's question.
        It's a convenience wrapper around embed_texts() for single queries.

        WHY SEPARATE FROM embed_texts?
            1. Clarity: Makes the code's intent obvious
            2. Shape: Returns (1, dim) which FAISS expects for search
            3. Future: Could add query-specific preprocessing
               (e.g., prepend "query: " for asymmetric models)

        Args:
            query: The user's question or search query.

        Returns:
            numpy.ndarray of shape (1, embedding_dim).
            A single embedding vector for the query.

        Raises:
            ValueError: If query is empty or whitespace-only.

        Example:
            >>> embedder = Embedder()
            >>> query_vec = embedder.embed_query("What is RAG?")
            >>> print(query_vec.shape)
            (1, 384)
        """
        if not query or not query.strip():
            raise ValueError(
                "Query cannot be empty. Please provide a question or search term."
            )

        logger.info(f"🔍 Embedding query: \"{query[:80]}{'...' if len(query) > 80 else ''}\"")

        # Embed as a single-item list, result shape: (1, embedding_dim)
        query_embedding: np.ndarray = self.embed_texts(
            [query],
            batch_size=1,
            show_progress=False,  # No progress bar for single query
        )

        return query_embedding
