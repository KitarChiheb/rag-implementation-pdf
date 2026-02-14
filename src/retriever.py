"""
Vector Retrieval Module for RAG Pipeline
==========================================

WHAT THIS MODULE DOES:
    Manages a FAISS (Facebook AI Similarity Search) vector index for storing
    document embeddings and performing fast similarity search. Given a query
    vector, it finds the most similar document chunks in milliseconds.

WHY THIS MODULE EXISTS:
    After embedding all document chunks into vectors, we need a way to quickly
    find the most relevant ones for a given query. A naive approach (compare
    query to every vector) works for small datasets but doesn't scale.
    FAISS provides optimized data structures for this exact problem.

HOW IT FITS IN THE RAG PIPELINE:
    [Embedder] → Vectors → **[RETRIEVER / FAISS]** → Top-K Chunk Indices
                                                          ↓
    Query Vector → **[RETRIEVER / FAISS]** → Most Similar Chunks → [LLM]

    The retriever is the "R" in RAG — it's what makes the system "retrieval-
    augmented" rather than just "generation." Without good retrieval, the
    LLM has no relevant context and will hallucinate.

WHAT IS FAISS? (Educational Deep Dive)
    FAISS = Facebook AI Similarity Search
    
    Think of it as a specialized database for vectors. Instead of SQL queries
    like "WHERE name = 'John'", you query with a vector and ask "find me the
    5 closest vectors to this one."

    ┌──────────────────────────────────────────────────────────────────┐
    │  FAISS Index Types:                                              │
    │                                                                  │
    │  IndexFlatL2 (what we use):                                      │
    │  - Exact search: compares query to EVERY vector                  │
    │  - 100% accurate but O(n) — slower for millions of vectors       │
    │  - Perfect for < 100K vectors (our use case)                     │
    │                                                                  │
    │  IndexIVFFlat (for scale):                                       │
    │  - Approximate search: clusters vectors, only searches nearby    │
    │  - ~95% accurate but much faster for large datasets              │
    │  - Good for 100K - 10M vectors                                   │
    │                                                                  │
    │  IndexHNSW (for production):                                     │
    │  - Graph-based approximate search                                │
    │  - Very fast, high recall, but uses more memory                  │
    │  - Good for 1M+ vectors                                         │
    │                                                                  │
    │  We use IndexFlatL2 because:                                     │
    │  1. Our dataset is small (< 1000 vectors typically)              │
    │  2. Exact results (no approximation errors)                      │
    │  3. No training required (IVF needs training)                    │
    │  4. Simple to understand and debug                               │
    └──────────────────────────────────────────────────────────────────┘

DISTANCE METRICS EXPLAINED:
    L2 (Euclidean) Distance:
        d = sqrt(sum((a_i - b_i)^2))
        Lower = more similar. 0 = identical.
        
    Cosine Similarity:
        sim = dot(a, b) / (|a| * |b|)
        Higher = more similar. 1 = identical.
        
    KEY INSIGHT: When vectors are L2-normalized (unit length),
    L2 distance and cosine similarity are mathematically related:
        L2_distance^2 = 2 * (1 - cosine_similarity)
    
    So using IndexFlatL2 with normalized vectors gives us cosine
    similarity behavior! That's why we normalize in the embedder.
"""

import logging
import os
import time
from typing import Optional

import faiss
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class Retriever:
    """
    FAISS-based vector retriever for semantic similarity search.

    This class manages the lifecycle of a FAISS index:
    - Build: Create an index from document embeddings
    - Save/Load: Persist the index to disk for reuse
    - Search: Find the top-k most similar vectors to a query

    The index stores vectors but NOT the original text. We keep a separate
    list of chunks and use the indices returned by FAISS to look up the
    corresponding text. This is a common pattern in vector search systems.

    Attributes:
        index: The FAISS index object (None until built or loaded).
        embedding_dim: Dimensionality of vectors in the index.
        num_vectors: Number of vectors currently in the index.

    Example:
        >>> retriever = Retriever(embedding_dim=384)
        >>> retriever.build_index(embeddings_array)
        >>> distances, indices = retriever.search(query_vector, top_k=3)
        >>> retriever.save_index("my_index.faiss")
    """

    def __init__(self, embedding_dim: int = 384) -> None:
        """
        Initialize the Retriever.

        Args:
            embedding_dim: Dimensionality of the embedding vectors.
                Must match the embedder's output dimension.
                - 384 for all-MiniLM-L6-v2
                - 768 for all-mpnet-base-v2
                - 1536 for OpenAI text-embedding-3-small
        """
        self.embedding_dim: int = embedding_dim
        self.index: Optional[faiss.Index] = None
        self.num_vectors: int = 0

        logger.info(f"📦 Retriever initialized (embedding_dim={embedding_dim})")

    def build_index(self, embeddings: np.ndarray) -> None:
        """
        Build a FAISS index from document embeddings.

        This creates an IndexFlatL2 index — the simplest FAISS index type.
        It stores all vectors and performs exact (brute-force) search.
        For our use case (< 100K vectors), this is fast enough and gives
        perfect results.

        WHAT HAPPENS INTERNALLY:
            1. Create an empty index with the right dimensionality
            2. Add all vectors to the index
            3. FAISS organizes them for efficient search

        PERFORMANCE NOTE:
            - Building: O(n) — just stores the vectors
            - Searching: O(n * d) per query — compares to every vector
            - For 1000 vectors of dim 384: search takes ~0.1ms
            - For 1M vectors: consider IndexIVFFlat (~10x faster search)

        Args:
            embeddings: numpy array of shape (num_documents, embedding_dim).
                Each row is the embedding vector for one document chunk.
                Must be float32 (FAISS requirement).

        Raises:
            ValueError: If embeddings shape doesn't match embedding_dim.
            ValueError: If embeddings array is empty.

        Example:
            >>> retriever = Retriever(embedding_dim=384)
            >>> embeddings = np.random.rand(100, 384).astype(np.float32)
            >>> retriever.build_index(embeddings)
            >>> print(retriever.num_vectors)
            100
        """
        # ── Validation ────────────────────────────────────────────────
        if embeddings.size == 0:
            raise ValueError(
                "Cannot build index from empty embeddings array. "
                "Make sure your document was processed correctly."
            )

        if embeddings.ndim != 2:
            raise ValueError(
                f"Embeddings must be 2D array (num_docs, dim), got shape {embeddings.shape}. "
                f"Each row should be one document's embedding vector."
            )

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {embeddings.shape[1]}. Make sure embedder and retriever "
                f"use the same model."
            )

        # Ensure float32 — FAISS is strict about this
        embeddings = embeddings.astype(np.float32)

        logger.info(f"🔨 Building FAISS index from {embeddings.shape[0]} vectors "
                    f"(dim={self.embedding_dim})...")
        start_time: float = time.time()

        # ── Create the Index ──────────────────────────────────────────
        # IndexFlatL2: "Flat" = no compression, "L2" = Euclidean distance
        # This is the simplest and most accurate index type.
        # It stores vectors as-is and compares the query to every single one.
        #
        # Why not IndexFlatIP (Inner Product)?
        #   With normalized vectors, L2 and IP give equivalent rankings.
        #   L2 is more intuitive: distance 0 = identical, larger = less similar.
        self.index = faiss.IndexFlatL2(self.embedding_dim)

        # Add all vectors to the index in one batch
        # FAISS assigns sequential IDs: 0, 1, 2, ..., n-1
        # These IDs correspond to the row indices in our chunks list
        self.index.add(embeddings)
        self.num_vectors = self.index.ntotal

        elapsed: float = time.time() - start_time
        logger.info(f"✓ FAISS index built: {self.num_vectors} vectors in {elapsed:.3f}s")

        # Memory estimate: each float32 = 4 bytes
        # 1000 vectors × 384 dims × 4 bytes = ~1.5 MB
        memory_mb: float = (self.num_vectors * self.embedding_dim * 4) / (1024 * 1024)
        logger.info(f"  Estimated index memory: {memory_mb:.2f} MB")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Search the FAISS index for the most similar vectors to the query.

        HOW SEARCH WORKS:
            1. Take the query vector
            2. Compute L2 distance to every vector in the index
            3. Return the top_k vectors with the smallest distances
            4. Return both distances (similarity scores) and indices

        INTERPRETING DISTANCES:
            Since our vectors are normalized (unit length):
            - Distance 0.0 = identical (perfect match)
            - Distance ~0.5 = very similar
            - Distance ~1.0 = somewhat similar
            - Distance ~1.5 = not very similar
            - Distance 2.0 = completely opposite

            Converting to cosine similarity:
                cosine_sim = 1 - (l2_distance^2 / 2)

        Args:
            query_embedding: numpy array of shape (1, embedding_dim).
                The embedded query vector. Must be float32.
            top_k: Number of most similar results to return. Default 3.
                - 1: Only the best match (fast but might miss relevant info)
                - 3: Good default (balances precision and recall)
                - 5-10: When you want comprehensive coverage
                If top_k > num_vectors, returns all vectors.

        Returns:
            Tuple of (distances, indices):
            - distances: numpy array of shape (1, top_k) with L2 distances.
                Lower = more similar. 0 = identical.
            - indices: numpy array of shape (1, top_k) with vector indices.
                These correspond to positions in your chunks list.

        Raises:
            RuntimeError: If index hasn't been built or loaded yet.
            ValueError: If query_embedding has wrong dimensions.

        Example:
            >>> distances, indices = retriever.search(query_vec, top_k=3)
            >>> for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            ...     print(f"  #{i+1}: chunk[{idx}] (distance={dist:.4f})")
            #1: chunk[42] (distance=0.3214)
            #2: chunk[17] (distance=0.4891)
            #3: chunk[8]  (distance=0.5123)
        """
        # ── Validation ────────────────────────────────────────────────
        if self.index is None:
            raise RuntimeError(
                "❌ Index not built or loaded. Call build_index() first, "
                "or load an existing index with load_index()."
            )

        if query_embedding.ndim == 1:
            # Reshape (dim,) → (1, dim) — FAISS expects 2D input
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {query_embedding.shape[1]}."
            )

        # Ensure float32
        query_embedding = query_embedding.astype(np.float32)

        # Cap top_k at the number of vectors in the index
        # This prevents FAISS from returning garbage results
        actual_top_k: int = min(top_k, self.num_vectors)
        if actual_top_k < top_k:
            logger.warning(
                f"⚠ Requested top_k={top_k} but index only has {self.num_vectors} vectors. "
                f"Returning {actual_top_k} results."
            )

        # ── Perform Search ────────────────────────────────────────────
        start_time: float = time.time()

        # FAISS search returns:
        # - distances: L2 distances to the top_k nearest neighbors
        # - indices: Positions of those neighbors in the index
        distances, indices = self.index.search(query_embedding, actual_top_k)

        elapsed_ms: float = (time.time() - start_time) * 1000
        logger.info(f"🔍 Search completed in {elapsed_ms:.2f}ms "
                    f"(top_{actual_top_k} from {self.num_vectors} vectors)")

        return distances, indices

    def save_index(self, filepath: str) -> None:
        """
        Save the FAISS index to disk for later reuse.

        WHY SAVE THE INDEX?
            Building the index requires:
            1. Loading the PDF
            2. Chunking the text
            3. Generating embeddings (the slow part!)
            
            By saving the index, we skip all of this on subsequent runs.
            Just load the index and start querying immediately.

        Args:
            filepath: Path to save the index file (e.g., "data/index.faiss").
                Parent directories must exist.

        Raises:
            RuntimeError: If no index has been built.

        Example:
            >>> retriever.save_index("data/my_index.faiss")
            ✓ Index saved to data/my_index.faiss (1.5 MB)
        """
        if self.index is None:
            raise RuntimeError("❌ No index to save. Build an index first.")

        # Create parent directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

        faiss.write_index(self.index, filepath)

        # Report file size for awareness
        file_size_mb: float = os.path.getsize(filepath) / (1024 * 1024)
        logger.info(f"💾 Index saved to {filepath} ({file_size_mb:.2f} MB, "
                    f"{self.num_vectors} vectors)")

    def load_index(self, filepath: str) -> None:
        """
        Load a previously saved FAISS index from disk.

        This is much faster than rebuilding from scratch:
        - Building: Load PDF + chunk + embed + index (~10-30 seconds)
        - Loading: Read file from disk (~0.1 seconds)

        Args:
            filepath: Path to the saved index file.

        Raises:
            FileNotFoundError: If the index file doesn't exist.
            RuntimeError: If the loaded index has wrong dimensions.

        Example:
            >>> retriever = Retriever(embedding_dim=384)
            >>> retriever.load_index("data/my_index.faiss")
            ✓ Index loaded: 142 vectors from data/my_index.faiss
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"❌ Index file not found: {filepath}\n"
                f"💡 Tip: Run the indexing pipeline first to build the index.\n"
                f"   This creates a vector database from your PDF document."
            )

        logger.info(f"🔄 Loading FAISS index from {filepath}...")
        start_time: float = time.time()

        self.index = faiss.read_index(filepath)
        self.num_vectors = self.index.ntotal

        # Validate dimensions match
        index_dim: int = self.index.d
        if index_dim != self.embedding_dim:
            raise RuntimeError(
                f"❌ Index dimension mismatch: index has {index_dim} dims, "
                f"but retriever expects {self.embedding_dim}. "
                f"This usually means the index was built with a different "
                f"embedding model. Rebuild the index with the current model."
            )

        elapsed: float = time.time() - start_time
        logger.info(f"✓ Index loaded: {self.num_vectors} vectors from {filepath} "
                    f"({elapsed:.3f}s)")

    def l2_to_cosine_similarity(self, l2_distances: np.ndarray) -> np.ndarray:
        """
        Convert L2 distances to cosine similarity scores.

        Since our vectors are normalized (unit length), we can convert:
            cosine_similarity = 1 - (l2_distance^2 / 2)

        This gives more intuitive scores:
        - 1.0 = identical
        - 0.5 = somewhat similar
        - 0.0 = orthogonal (unrelated)
        - Negative = opposite meaning

        Args:
            l2_distances: L2 distances from FAISS search.

        Returns:
            Cosine similarity scores (higher = more similar).

        Example:
            >>> distances, indices = retriever.search(query_vec, top_k=3)
            >>> similarities = retriever.l2_to_cosine_similarity(distances)
            >>> print(f"Best match similarity: {similarities[0][0]:.4f}")
            Best match similarity: 0.8392
        """
        # Mathematical derivation:
        # For unit vectors a, b:
        #   ||a - b||^2 = ||a||^2 + ||b||^2 - 2*dot(a,b)
        #               = 1 + 1 - 2*cos(θ)
        #               = 2*(1 - cos(θ))
        # Therefore: cos(θ) = 1 - ||a - b||^2 / 2
        return 1 - (l2_distances ** 2) / 2
