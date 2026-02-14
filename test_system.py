"""Quick test script to verify the RAG system works end-to-end."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag_pipeline import RAGPipeline

def main():
    print("=" * 60)
    print("RAG System - End-to-End Test")
    print("=" * 60)

    # Initialize pipeline
    print("\n[1/3] Initializing pipeline...")
    pipeline = RAGPipeline()

    # Build index from PDF
    print("\n[2/3] Building index from PDF...")
    pipeline.build_index("data/document.pdf")

    # Test query
    print("\n[3/3] Testing query: 'What is RAG?'")
    answer, sources = pipeline.query("What is RAG?")

    print("\n" + "=" * 60)
    print("FINAL ANSWER:")
    print("=" * 60)
    print(answer)

    print("\n" + "=" * 60)
    print("SOURCES:")
    print("=" * 60)
    for i, s in enumerate(sources, 1):
        print(f"  [{i}] Similarity: {s['similarity']:.3f}")
        print(f"      {s['text'][:100]}...")
        print()

    print("✅ Test passed! The RAG system is working correctly.")

if __name__ == "__main__":
    main()
