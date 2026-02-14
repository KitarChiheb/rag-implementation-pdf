"""
RAG Implementation - Source Package
====================================

This package contains the core components of our RAG (Retrieval-Augmented Generation)
system. Each module handles a specific stage of the RAG pipeline:

Pipeline Flow:
    PDF → [chunker] → Text Chunks → [embedder] → Vectors → [retriever] → Top-K Results
                                                                              ↓
    User Question → [embedder] → Query Vector → [retriever] → Relevant Chunks
                                                                    ↓
                                                            [rag_pipeline] → LLM → Answer

Modules:
    - chunker:      Splits documents into optimal overlapping chunks
    - embedder:     Converts text into numerical vector representations
    - retriever:    Manages FAISS index for fast similarity search
    - rag_pipeline: Orchestrates the full RAG workflow end-to-end

Architecture Principle:
    Each module is independent and testable. The rag_pipeline module
    composes them together. This separation of concerns makes it easy
    to swap components (e.g., replace FAISS with Pinecone, or change
    the embedding model) without touching other parts of the system.
"""

__version__ = "1.0.0"
__author__ = "RAG Learning Project"
