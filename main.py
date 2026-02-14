"""
RAG System - Main Entry Point
================================

This is the entry point for the RAG (Retrieval-Augmented Generation) system.
Run this file to:
1. Build an index from a PDF document (first run)
2. Ask questions about the document interactively
3. See the complete RAG pipeline in action with intermediate steps

USAGE:
    # First run (builds index from PDF):
    python main.py

    # Subsequent runs (loads existing index):
    python main.py

    The system automatically detects whether an index exists and either
    builds a new one or loads the existing one.

WHAT YOU'LL SEE:
    The system prints intermediate steps so you can understand the RAG flow:
    1. Which chunks were retrieved (with similarity scores)
    2. How the context was assembled
    3. The final generated answer
    4. Sources used for the answer

    This transparency is intentional — it helps you understand HOW RAG works,
    not just WHAT it produces.
"""

import logging
import os
import sys
import time

# Add project root to path so we can import from src/
# This is needed when running from the project directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag_pipeline import RAGPipeline, RAGConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════

# Path to the PDF document to index and query
PDF_PATH: str = os.path.join(os.path.dirname(__file__), "data", "document.pdf")

# Path to the saved FAISS index (auto-detected)
INDEX_PATH: str = os.path.join(os.path.dirname(__file__), "data", "index.faiss")

# Example questions that work well with the sample document
# These demonstrate different types of queries the RAG system can handle
EXAMPLE_QUESTIONS: list[str] = [
    "What is RAG and how does it work?",
    "What are the main benefits of using RAG over fine-tuning?",
    "What are common use cases for RAG systems?",
    "How does the retrieval step work in a RAG pipeline?",
    "What is the difference between RAG and fine-tuning?",
]


def print_banner() -> None:
    """Print a welcome banner with system information."""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   📚  RAG System - PDF Question & Answer                     ║
║                                                              ║
║   Retrieval-Augmented Generation Implementation              ║
║   Day 6 - AI Learning Journey                               ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_separator(title: str = "", char: str = "─", width: int = 60) -> None:
    """Print a visual separator for terminal output clarity."""
    if title:
        padding = (width - len(title) - 2) // 2
        print(f"\n{char * padding} {title} {char * padding}")
    else:
        print(f"\n{char * width}")


def display_results(
    question: str,
    answer: str,
    sources: list[dict],
) -> None:
    """
    Display query results in a clear, educational format.

    Shows:
    1. The question asked
    2. Retrieved sources with similarity scores
    3. The generated answer
    4. Performance metrics

    This verbose output is intentional for learning — in production,
    you'd typically only show the answer.
    """
    print_separator("RETRIEVED SOURCES", "═")

    for i, source in enumerate(sources, 1):
        similarity_pct: float = source["similarity"] * 100
        # Color-code similarity: green (>70%), yellow (50-70%), red (<50%)
        if similarity_pct >= 70:
            indicator = "🟢"
        elif similarity_pct >= 50:
            indicator = "🟡"
        else:
            indicator = "🔴"

        print(f"\n  {indicator} Source {i} | Similarity: {similarity_pct:.1f}% | "
              f"Chunk #{source['index']}")
        print(f"  {'─' * 50}")
        # Show first 200 chars of the chunk for preview
        preview: str = source["text"][:200].replace("\n", " ")
        print(f"  {preview}...")

    print_separator("ANSWER", "═")
    print(f"\n  {answer}")
    print_separator("", "═")


def run_example_questions(pipeline: RAGPipeline) -> None:
    """
    Run a set of example questions to demonstrate the system.

    This is useful for:
    1. Verifying the system works correctly
    2. Seeing different types of queries
    3. Understanding how retrieval quality varies
    """
    print_separator("EXAMPLE QUESTIONS DEMO")
    print(f"\n  Running {len(EXAMPLE_QUESTIONS)} example questions...\n")

    for i, question in enumerate(EXAMPLE_QUESTIONS, 1):
        print(f"\n{'=' * 60}")
        print(f"  Example {i}/{len(EXAMPLE_QUESTIONS)}: {question}")
        print(f"{'=' * 60}")

        try:
            start_time: float = time.time()
            answer, sources = pipeline.query(question, show_sources=False)
            elapsed: float = time.time() - start_time

            display_results(question, answer, sources)
            print(f"\n  ⏱️ Response time: {elapsed:.2f}s")

        except Exception as e:
            print(f"\n  ❌ Error: {e}")
            logger.error(f"Failed on question '{question}': {e}")

        print()


def run_interactive_mode(pipeline: RAGPipeline) -> None:
    """
    Run an interactive Q&A loop where the user can ask questions.

    Features:
    - Type a question and get an answer
    - Type 'examples' to run example questions
    - Type 'quit' or 'exit' to stop
    - Type 'help' for usage tips
    - Handles errors gracefully
    """
    print_separator("INTERACTIVE MODE")
    print("""
  📝 Ask questions about your PDF document!
  
  Commands:
    • Type your question and press Enter
    • 'examples' - Run example questions
    • 'help'     - Show tips for better questions
    • 'quit'     - Exit the program
    """)

    while True:
        try:
            # Get user input
            print()
            question: str = input("  ❓ Your question: ").strip()

            # Handle special commands
            if not question:
                continue

            if question.lower() in ("quit", "exit", "q"):
                print("\n  👋 Goodbye! Happy learning!")
                break

            if question.lower() == "examples":
                run_example_questions(pipeline)
                continue

            if question.lower() == "help":
                print("""
  💡 Tips for better questions:
  
  ✓ Be specific: "What are the benefits of RAG?" 
    instead of "Tell me about RAG"
  
  ✓ Ask about content in the document:
    The system can only answer from what's in the PDF
  
  ✓ Try different phrasings:
    If one question doesn't work well, rephrase it
  
  ✓ Check similarity scores:
    Low scores (< 50%) mean the document may not cover that topic
                """)
                continue

            # ── Process the question ──────────────────────────────────
            start_time: float = time.time()
            answer, sources = pipeline.query(question, show_sources=False)
            elapsed: float = time.time() - start_time

            display_results(question, answer, sources)
            print(f"\n  ⏱️ Response time: {elapsed:.2f}s")

        except KeyboardInterrupt:
            print("\n\n  👋 Interrupted. Goodbye!")
            break

        except Exception as e:
            print(f"\n  ❌ Error: {e}")
            logger.error(f"Error processing question: {e}", exc_info=True)
            print("  💡 Try rephrasing your question or check the logs above.")


def main() -> None:
    """
    Main entry point for the RAG system.

    Flow:
    1. Print welcome banner
    2. Initialize the RAG pipeline
    3. Build index (if needed) or load existing index
    4. Enter interactive Q&A mode
    """
    print_banner()

    # ── Initialize Pipeline ───────────────────────────────────────────
    print_separator("INITIALIZATION")
    try:
        pipeline = RAGPipeline()
    except ValueError as e:
        print(f"\n  ❌ Configuration error: {e}")
        print("  💡 Make sure your .env file is set up correctly.")
        sys.exit(1)

    # ── Build or Load Index ───────────────────────────────────────────
    print_separator("INDEX SETUP")

    if os.path.exists(INDEX_PATH):
        print(f"\n  📦 Found existing index at {INDEX_PATH}")
        print("  🔄 Loading index (much faster than rebuilding)...")
        try:
            pipeline.load_index()
            print(f"  ✓ Loaded {len(pipeline.chunks)} chunks from existing index")
        except Exception as e:
            print(f"  ⚠ Failed to load index: {e}")
            print("  🔨 Rebuilding index from PDF...")
            pipeline.build_index(PDF_PATH)
    else:
        print(f"\n  📄 No existing index found. Building from PDF...")
        if not os.path.exists(PDF_PATH):
            print(f"\n  ❌ PDF not found: {PDF_PATH}")
            print("  💡 Place your PDF document at: data/document.pdf")
            print("  💡 Or run: python create_sample_pdf.py")
            sys.exit(1)

        pipeline.build_index(PDF_PATH)
        print(f"\n  ✓ Index built and saved! Next run will load instantly.")

    # ── Start Interactive Mode ────────────────────────────────────────
    run_interactive_mode(pipeline)


if __name__ == "__main__":
    main()
