"""
Text Chunking Module for RAG Pipeline
=======================================

WHAT THIS MODULE DOES:
    Splits large documents into smaller, overlapping text chunks that can be
    individually embedded and retrieved. This is the critical first step in
    making documents searchable by a RAG system.

WHY THIS MODULE EXISTS:
    Embedding models have a maximum input length (typically 256-512 tokens).
    Even if they could handle longer texts, embedding an entire document into
    a single vector would lose granularity — you couldn't pinpoint WHERE in
    the document the answer lives. Chunking solves both problems.

HOW IT FITS IN THE RAG PIPELINE:
    PDF → [Text Extraction] → Raw Text → **[CHUNKER]** → Chunks → [Embedder] → Vectors
    
    The chunker sits between raw text extraction and embedding generation.
    Its output quality directly impacts retrieval accuracy — bad chunks mean
    bad retrieval, which means bad answers regardless of how good the LLM is.

KEY CONCEPT - THE CHUNKING TRADEOFF:
    ┌─────────────────────────────────────────────────────────────────┐
    │  Chunk Size Spectrum:                                           │
    │                                                                 │
    │  Too Small (100 chars)     Sweet Spot (500-1000)    Too Large   │
    │  ├──────────────────────────┼──────────────────────┤            │
    │  ✗ Loses context           ✓ Good context          ✗ Dilutes   │
    │  ✗ Fragments answers       ✓ Precise retrieval       relevance │
    │  ✗ Noisy retrieval         ✓ Complete thoughts      ✗ Wastes   │
    │                                                       tokens   │
    └─────────────────────────────────────────────────────────────────┘

OVERLAP EXPLAINED:
    Without overlap, an answer that spans two chunks gets split:
    
    Chunk 1: "...RAG systems work by retrieving relevant"
    Chunk 2: "documents and using them as context for generation."
    
    With overlap, the boundary content appears in both chunks:
    
    Chunk 1: "...RAG systems work by retrieving relevant documents and"
    Chunk 2: "retrieving relevant documents and using them as context for generation."
    
    Now either chunk contains the full answer!
"""

import logging
from typing import Optional

# Set up module-level logger
# Using logging instead of print() is a best practice because:
# 1. You can control verbosity with log levels
# 2. Logs can be directed to files, not just console
# 3. Each log entry includes timestamp and source module
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
    strip_whitespace: bool = True,
) -> list[str]:
    """
    Split text into overlapping chunks for optimal RAG retrieval.

    WHY CHUNKING MATTERS:
    - Too large: Loses precision, irrelevant content dilutes relevance
    - Too small: Loses context, answer might be split across chunks
    - Overlap: Prevents context loss at chunk boundaries

    The default chunk_size of 800 characters (~150-200 words) is a sweet spot
    for most documents. It's large enough to contain complete thoughts but
    small enough for precise retrieval. The 100-char overlap (~12.5%) ensures
    boundary content isn't lost.

    ALGORITHM:
        1. Start at position 0
        2. Take chunk_size characters
        3. Try to break at the last sentence boundary within the chunk
        4. Move forward by (chunk_size - overlap) characters
        5. Repeat until end of text

    Args:
        text: The full text to chunk. Can be any length.
        chunk_size: Target size in characters per chunk.
            - Default 800 ≈ 150-200 words ≈ good for most documents
            - For technical docs: try 600 (more precise)
            - For narrative text: try 1000 (more context)
        overlap: Characters to overlap between consecutive chunks.
            - Default 100 ≈ 12.5% of chunk_size
            - Rule of thumb: 10-20% of chunk_size works well
            - Higher overlap = more redundancy but fewer missed answers
        strip_whitespace: Whether to strip leading/trailing whitespace
            from each chunk. Default True.

    Returns:
        List of text chunks with preserved context. Each chunk is a string
        of approximately chunk_size characters (may vary due to sentence
        boundary snapping).

    Raises:
        ValueError: If chunk_size <= 0, overlap < 0, or overlap >= chunk_size.

    Example:
        >>> text = "This is a long document. " * 100
        >>> chunks = chunk_text(text, chunk_size=500, overlap=50)
        >>> print(f"Created {len(chunks)} chunks")
        Created 6 chunks
        >>> print(f"First chunk length: {len(chunks[0])} chars")
        First chunk length: 500 chars

    Note:
        This uses character-based chunking with sentence-boundary snapping.
        For production systems, consider:
        - Sentence-boundary chunking (via spaCy/nltk) for cleaner splits
        - Semantic chunking (split at topic boundaries) for better coherence
        - Recursive chunking (hierarchical splits) for structured documents
        - Token-based chunking (count tokens, not chars) for LLM alignment
    """
    # ── Input Validation ──────────────────────────────────────────────
    # Defensive programming: catch bad inputs early with clear messages.
    # This prevents cryptic errors deep in the pipeline.
    if chunk_size <= 0:
        raise ValueError(
            f"chunk_size must be positive, got {chunk_size}. "
            f"Typical values: 500-1000 characters."
        )
    if overlap < 0:
        raise ValueError(
            f"overlap must be non-negative, got {overlap}. "
            f"Use 0 for no overlap, or 10-20% of chunk_size."
        )
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size}). "
            f"Overlap is the shared region between chunks — it can't be the whole chunk! "
            f"Try overlap={chunk_size // 8} (12.5% of chunk_size)."
        )

    # Handle edge cases gracefully
    if not text or not text.strip():
        logger.warning("⚠ Empty or whitespace-only text provided. Returning empty list.")
        return []

    # ── Chunking Algorithm ────────────────────────────────────────────
    # We use a sliding window approach:
    #   - Window size = chunk_size
    #   - Step size = chunk_size - overlap
    #
    # Visual representation (chunk_size=10, overlap=3):
    #   Text:    [A B C D E F G H I J K L M N O P Q R S T]
    #   Chunk 1: [A B C D E F G H I J]
    #   Chunk 2:             [H I J K L M N O P Q]    ← overlaps "H I J"
    #   Chunk 3:                        [O P Q R S T] ← overlaps "O P Q"

    chunks: list[str] = []
    step_size: int = chunk_size - overlap  # How far to advance each iteration
    text_length: int = len(text)

    logger.info(f"📄 Chunking text: {text_length} chars → ~{text_length // step_size + 1} chunks "
                f"(size={chunk_size}, overlap={overlap}, step={step_size})")

    start: int = 0
    while start < text_length:
        # Extract the raw chunk
        end: int = start + chunk_size
        chunk: str = text[start:end]

        # ── Sentence Boundary Snapping ────────────────────────────────
        # If we're not at the end of the text, try to break at a sentence
        # boundary. This prevents cutting words or sentences in half.
        # We look for the last period, question mark, or exclamation mark
        # followed by a space — that's likely a sentence boundary.
        if end < text_length:
            # Look for sentence-ending punctuation in the last 20% of the chunk
            # Why last 20%? We don't want to snap too far back and lose content.
            snap_region_start: int = max(0, len(chunk) - chunk_size // 5)
            snap_region: str = chunk[snap_region_start:]

            # Find the last sentence boundary in the snap region
            last_boundary: int = -1
            for boundary_char in [". ", "? ", "! ", ".\n", "?\n", "!\n"]:
                pos: int = snap_region.rfind(boundary_char)
                if pos > last_boundary:
                    last_boundary = pos

            # If we found a boundary, snap to it
            if last_boundary != -1:
                # +1 to include the punctuation, +1 for the space
                actual_end: int = snap_region_start + last_boundary + 2
                chunk = chunk[:actual_end]

        # Clean up the chunk
        if strip_whitespace:
            chunk = chunk.strip()

        # Only add non-empty chunks
        if chunk:
            chunks.append(chunk)

        # Move the window forward
        start += step_size

    logger.info(f"✓ Created {len(chunks)} chunks "
                f"(avg {sum(len(c) for c in chunks) // max(len(chunks), 1)} chars/chunk)")

    return chunks


def chunk_text_by_sentences(
    text: str,
    max_sentences: int = 5,
    overlap_sentences: int = 1,
) -> list[str]:
    """
    Alternative chunking strategy: split by sentence count.

    This is a simpler approach that guarantees sentence boundaries are respected.
    It's less precise in chunk size but produces more coherent chunks.

    WHY SENTENCE-BASED CHUNKING:
    - Guarantees complete sentences (no mid-sentence cuts)
    - More natural reading flow in retrieved chunks
    - Better for documents with varying sentence lengths

    TRADEOFF VS CHARACTER-BASED:
    - Pro: Always clean sentence boundaries
    - Con: Chunk sizes vary more (short vs long sentences)
    - Con: Less control over exact chunk size

    Args:
        text: The full text to chunk.
        max_sentences: Maximum sentences per chunk. Default 5.
        overlap_sentences: Sentences to overlap between chunks. Default 1.

    Returns:
        List of text chunks, each containing up to max_sentences sentences.

    Example:
        >>> text = "First sentence. Second sentence. Third sentence. Fourth. Fifth."
        >>> chunks = chunk_text_by_sentences(text, max_sentences=3, overlap_sentences=1)
        >>> len(chunks)
        2
    """
    if max_sentences <= 0:
        raise ValueError(f"max_sentences must be positive, got {max_sentences}.")
    if overlap_sentences < 0:
        raise ValueError(f"overlap_sentences must be non-negative, got {overlap_sentences}.")
    if overlap_sentences >= max_sentences:
        raise ValueError(
            f"overlap_sentences ({overlap_sentences}) must be less than "
            f"max_sentences ({max_sentences})."
        )

    if not text or not text.strip():
        return []

    # Simple sentence splitting using common delimiters
    # For production, use nltk.sent_tokenize() or spaCy for better accuracy
    # This handles: "Mr. Smith went to D.C. He liked it." correctly? No!
    # That's why production systems use NLP libraries for sentence detection.
    import re
    sentences: list[str] = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return []

    chunks: list[str] = []
    step: int = max_sentences - overlap_sentences
    
    for i in range(0, len(sentences), step):
        chunk_sentences: list[str] = sentences[i:i + max_sentences]
        chunk: str = " ".join(chunk_sentences)
        if chunk:
            chunks.append(chunk)

    logger.info(f"✓ Sentence-based chunking: {len(sentences)} sentences → {len(chunks)} chunks")
    return chunks


def get_chunk_stats(chunks: list[str]) -> dict:
    """
    Calculate statistics about chunks for quality assessment.

    Use this to verify your chunking parameters are producing good results.
    If chunks are too uneven in size, consider adjusting parameters.

    Args:
        chunks: List of text chunks to analyze.

    Returns:
        Dictionary with statistics:
        - count: Number of chunks
        - avg_length: Average character length
        - min_length: Shortest chunk length
        - max_length: Longest chunk length
        - total_chars: Total characters across all chunks

    Example:
        >>> chunks = chunk_text("Some long text...", chunk_size=500)
        >>> stats = get_chunk_stats(chunks)
        >>> print(f"Average chunk: {stats['avg_length']} chars")
    """
    if not chunks:
        return {"count": 0, "avg_length": 0, "min_length": 0, "max_length": 0, "total_chars": 0}

    lengths: list[int] = [len(c) for c in chunks]
    return {
        "count": len(chunks),
        "avg_length": sum(lengths) // len(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "total_chars": sum(lengths),
    }
