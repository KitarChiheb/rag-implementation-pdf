"""
Sample PDF Generator
=====================

Creates a sample PDF document about RAG (Retrieval-Augmented Generation)
for use with the RAG system demo. This makes the demo self-documenting —
you can ask the RAG system questions about RAG itself!

USAGE:
    python create_sample_pdf.py

This creates data/document.pdf with educational content about RAG.
"""

import os

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def create_sample_pdf(output_path: str = "data/document.pdf") -> None:
    """Create a sample PDF document about RAG for the demo system."""

    # Ensure the data directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ── Page 1: Introduction to RAG ───────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 15, "Retrieval-Augmented Generation (RAG)", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_font("Helvetica", "I", 12)
    pdf.cell(0, 10, "A Comprehensive Guide to RAG Systems", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.ln(10)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "1. What is RAG?", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "Retrieval-Augmented Generation (RAG) is an AI framework that enhances "
        "Large Language Model (LLM) responses by grounding them in external knowledge "
        "retrieved from a document collection. Instead of relying solely on the knowledge "
        "baked into the model during training, RAG dynamically fetches relevant information "
        "at query time and provides it as context to the LLM.\n\n"
        "The term RAG was introduced by Patrick Lewis et al. in their 2020 paper "
        "'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.' The core "
        "insight is simple but powerful: rather than expecting the LLM to memorize "
        "everything, give it access to a searchable knowledge base and let it look up "
        "information as needed.\n\n"
        "RAG combines two capabilities: (1) Information Retrieval, which finds relevant "
        "documents or passages from a knowledge base, and (2) Text Generation, which "
        "uses the retrieved information to produce accurate, grounded responses. This "
        "combination addresses one of the biggest challenges with LLMs: hallucination, "
        "where the model generates plausible-sounding but factually incorrect information."
    )

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "2. How RAG Works: The Pipeline", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "A RAG system operates in two main phases: the Indexing Phase and the Query Phase.\n\n"
        "Indexing Phase (done once per document collection):\n"
        "Step 1 - Document Loading: Raw documents (PDFs, web pages, databases) are loaded "
        "and their text content is extracted. This step handles different formats and "
        "encodings to produce clean text.\n\n"
        "Step 2 - Text Chunking: The extracted text is split into smaller, overlapping "
        "segments called chunks. Typical chunk sizes range from 500 to 1000 characters. "
        "Overlap between chunks (usually 10-20%) prevents information loss at boundaries. "
        "The quality of chunking directly impacts retrieval accuracy.\n\n"
        "Step 3 - Embedding Generation: Each chunk is converted into a dense numerical "
        "vector (embedding) using a pre-trained embedding model like sentence-transformers. "
        "These vectors capture the semantic meaning of the text, placing similar concepts "
        "close together in vector space.\n\n"
        "Step 4 - Vector Indexing: The embedding vectors are stored in a vector database "
        "(like FAISS, Pinecone, or Weaviate) that enables fast similarity search. This "
        "index is the searchable knowledge base that the RAG system queries."
    )

    # ── Page 2: Query Phase and Benefits ──────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "Query Phase (done for each user question):\n"
        "Step 1 - Query Embedding: The user's question is converted into a vector using "
        "the same embedding model used during indexing. This ensures the query and "
        "documents live in the same vector space.\n\n"
        "Step 2 - Similarity Search: The query vector is compared against all document "
        "vectors in the index. The top-K most similar chunks are retrieved. Common "
        "similarity metrics include cosine similarity and Euclidean (L2) distance.\n\n"
        "Step 3 - Context Assembly: The retrieved chunks are formatted into a context "
        "string that will be provided to the LLM. This context typically includes the "
        "chunk text and metadata like source information.\n\n"
        "Step 4 - Augmented Generation: The LLM receives a prompt containing the "
        "retrieved context and the user's question. It generates an answer grounded "
        "in the provided context, reducing hallucination and improving accuracy.\n\n"
        "The key insight is that the retrieval step acts as a filter, providing only "
        "the most relevant information to the LLM. This is much more efficient than "
        "trying to fit entire documents into the LLM's context window."
    )

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "3. Benefits of RAG", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "RAG offers several significant advantages over using LLMs alone:\n\n"
        "Reduced Hallucination: By grounding responses in retrieved documents, RAG "
        "significantly reduces the tendency of LLMs to generate false information. "
        "The model is constrained to information that actually exists in the knowledge base.\n\n"
        "Up-to-Date Information: Unlike fine-tuned models that are frozen at training time, "
        "RAG systems can access the latest information simply by updating the document "
        "collection. No retraining is needed.\n\n"
        "Source Attribution: RAG systems can cite their sources, providing transparency "
        "and allowing users to verify the information. This is crucial for trust and "
        "accountability in AI systems.\n\n"
        "Cost Efficiency: RAG is much cheaper than fine-tuning a model on domain-specific "
        "data. You only need to index your documents, not retrain a multi-billion parameter "
        "model. This makes it accessible to organizations of all sizes.\n\n"
        "Domain Specificity: RAG allows any LLM to become an expert on your specific "
        "documents without any model modification. You can use the same base model for "
        "different domains by simply changing the document collection.\n\n"
        "Data Privacy: Since documents are stored locally (or in your own infrastructure), "
        "sensitive information doesn't need to be sent to third-party training pipelines. "
        "Only the relevant chunks are sent to the LLM at query time."
    )

    # ── Page 3: Use Cases ─────────────────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "4. Common Use Cases for RAG", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "RAG systems are widely used across industries and applications:\n\n"
        "Enterprise Knowledge Management: Companies use RAG to build internal Q&A systems "
        "that can answer employee questions based on company documentation, policies, "
        "and procedures. This reduces the burden on HR and support teams.\n\n"
        "Customer Support: RAG powers intelligent chatbots that can answer customer "
        "questions based on product documentation, FAQs, and support articles. Unlike "
        "traditional chatbots with scripted responses, RAG-based systems can handle "
        "novel questions by finding relevant information in the knowledge base.\n\n"
        "Legal Research: Law firms use RAG to search through case law, contracts, and "
        "legal documents to find relevant precedents and clauses. The semantic search "
        "capability means lawyers can find relevant cases even when the exact terminology "
        "differs.\n\n"
        "Medical Information: Healthcare organizations use RAG to help clinicians access "
        "relevant medical literature, drug information, and clinical guidelines. The "
        "grounding in verified sources is especially important in medical contexts.\n\n"
        "Education: RAG systems can create personalized tutoring experiences by answering "
        "student questions based on course materials, textbooks, and lecture notes. "
        "Students get accurate answers grounded in their specific curriculum.\n\n"
        "Code Documentation: Development teams use RAG to make their codebase searchable. "
        "Developers can ask questions about the code in natural language and get answers "
        "based on documentation, comments, and code examples."
    )

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "5. RAG vs Fine-Tuning: A Comparison", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "RAG and fine-tuning are two approaches to customizing LLM behavior, but they "
        "serve different purposes and have different tradeoffs.\n\n"
        "Fine-tuning modifies the model's weights by training on domain-specific data. "
        "This permanently changes the model's behavior and knowledge. It's best for "
        "teaching the model a new style, format, or specialized reasoning pattern. "
        "However, fine-tuning is expensive (requires GPU compute), time-consuming "
        "(hours to days), and the knowledge becomes static once training is complete.\n\n"
        "RAG keeps the model unchanged and instead provides relevant context at query time. "
        "It's best for knowledge-intensive tasks where the information changes frequently "
        "or where source attribution is important. RAG is cheaper to implement, easier to "
        "update (just add new documents), and provides transparency through citations.\n\n"
        "When to use RAG: You need up-to-date information, source citations, domain-specific "
        "knowledge, or you want to avoid the cost of fine-tuning. RAG is ideal when the "
        "knowledge base changes frequently.\n\n"
        "When to use Fine-tuning: You need to change the model's behavior or style, teach "
        "it specialized reasoning, or optimize for a very specific task format. Fine-tuning "
        "is better when the knowledge is stable and the task requires deep specialization.\n\n"
        "In practice, many production systems combine both approaches: fine-tune the model "
        "for the desired behavior and style, then use RAG to provide current, factual "
        "information. This hybrid approach leverages the strengths of both methods."
    )

    # ── Page 4: Technical Deep Dive ───────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "6. Technical Components of RAG", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "Understanding the technical components helps in building effective RAG systems.\n\n"
        "Embedding Models: These are neural networks trained to convert text into dense "
        "vectors that capture semantic meaning. Popular choices include sentence-transformers "
        "(like all-MiniLM-L6-v2 which produces 384-dimensional vectors), OpenAI's "
        "text-embedding models, and Cohere's embed models. The choice of embedding model "
        "significantly impacts retrieval quality.\n\n"
        "Vector Databases: These specialized databases store and index embedding vectors "
        "for fast similarity search. FAISS (Facebook AI Similarity Search) is a popular "
        "open-source option that runs locally. Cloud options include Pinecone, Weaviate, "
        "Qdrant, and Milvus. The choice depends on scale, latency requirements, and "
        "whether you need cloud or local deployment.\n\n"
        "Chunking Strategies: How you split documents matters enormously. Character-based "
        "chunking is simple but may cut mid-sentence. Sentence-based chunking respects "
        "natural boundaries. Semantic chunking uses topic detection to find natural break "
        "points. Recursive chunking tries multiple strategies hierarchically. The optimal "
        "strategy depends on your document type and query patterns.\n\n"
        "Similarity Metrics: Cosine similarity measures the angle between two vectors "
        "(1 = identical direction, 0 = perpendicular, -1 = opposite). Euclidean (L2) "
        "distance measures the straight-line distance between points. For normalized "
        "vectors, these metrics are mathematically equivalent and produce the same "
        "ranking of results.\n\n"
        "Prompt Engineering for RAG: The prompt template used to combine retrieved context "
        "with the user's question is crucial. Good prompts instruct the LLM to only use "
        "the provided context, cite sources, and admit when it doesn't have enough "
        "information. This grounding prevents hallucination and improves answer quality."
    )

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "7. Advanced RAG Techniques", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "Beyond basic RAG, several advanced techniques can improve system performance:\n\n"
        "Hybrid Search: Combines semantic search (vector similarity) with keyword search "
        "(BM25/TF-IDF). This catches cases where exact keyword matches are important "
        "but semantic similarity alone might miss them. Many production systems use a "
        "weighted combination of both approaches.\n\n"
        "Re-ranking: After initial retrieval, a more powerful (but slower) model re-scores "
        "the retrieved chunks. Cross-encoder models are commonly used for re-ranking. "
        "This two-stage approach balances speed (fast initial retrieval) with accuracy "
        "(precise re-ranking of a small candidate set).\n\n"
        "Query Expansion: The original query is expanded with related terms or rephrased "
        "to improve retrieval coverage. Techniques include using the LLM to generate "
        "multiple query variations, or using a thesaurus to add synonyms.\n\n"
        "Metadata Filtering: Chunks are tagged with metadata (date, source, category) "
        "that can be used to filter results before or after similarity search. This is "
        "useful when you want to restrict answers to specific time periods or document "
        "types.\n\n"
        "Multi-document RAG: Handling multiple documents requires careful management of "
        "document boundaries, source tracking, and potentially different chunking "
        "strategies for different document types. The system must track which chunks "
        "came from which documents for proper citation."
    )

    # ── Page 5: Best Practices and Conclusion ─────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "8. Best Practices for RAG Systems", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "Building effective RAG systems requires attention to several best practices:\n\n"
        "Chunk Size Optimization: Start with 500-1000 characters and experiment. Too small "
        "loses context, too large dilutes relevance. The optimal size depends on your "
        "document type and typical query length. Technical documents often benefit from "
        "smaller chunks, while narrative text works better with larger ones.\n\n"
        "Overlap is Essential: Always use overlapping chunks (10-20% of chunk size). "
        "Without overlap, answers that span chunk boundaries will be missed. This is "
        "one of the most common mistakes in RAG implementations.\n\n"
        "Evaluate Retrieval Quality: Before optimizing the LLM prompt, make sure your "
        "retrieval is finding the right chunks. The 50-30-20 rule suggests that 50% of "
        "answer quality comes from retrieval, 30% from chunking, and 20% from prompting. "
        "Focus your optimization efforts accordingly.\n\n"
        "Handle Edge Cases: What happens when no relevant chunks are found? The system "
        "should gracefully admit it doesn't know rather than hallucinating. Set a minimum "
        "similarity threshold and have a fallback response.\n\n"
        "Monitor and Iterate: Track which questions get good answers and which don't. "
        "Use this feedback to improve chunking, add documents, or adjust retrieval "
        "parameters. RAG systems improve over time with proper monitoring.\n\n"
        "Consider Latency: The retrieval step adds latency compared to direct LLM calls. "
        "Optimize by pre-computing embeddings, using efficient index types (FAISS IVF "
        "for large collections), and caching frequent queries."
    )

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "9. Conclusion", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "RAG represents a paradigm shift in how we use Large Language Models. By combining "
        "the generative power of LLMs with the precision of information retrieval, RAG "
        "systems deliver more accurate, transparent, and trustworthy AI responses.\n\n"
        "The key takeaways are: RAG reduces hallucination by grounding responses in real "
        "documents. It's more cost-effective than fine-tuning for knowledge-intensive tasks. "
        "The quality of the system depends primarily on retrieval and chunking quality, "
        "not just the LLM. And RAG systems can be continuously improved by updating the "
        "document collection without retraining the model.\n\n"
        "As AI continues to evolve, RAG will remain a fundamental pattern for building "
        "reliable, knowledge-grounded AI applications. Whether you're building a customer "
        "support bot, a research assistant, or an internal knowledge base, RAG provides "
        "the framework for combining the best of retrieval and generation."
    )

    # ── Save the PDF ──────────────────────────────────────────────────
    pdf.output(output_path)
    file_size_kb: float = os.path.getsize(output_path) / 1024
    print(f"✓ Sample PDF created: {output_path} ({file_size_kb:.1f} KB, {pdf.page} pages)")
    print(f"  Content: Comprehensive guide to RAG systems")
    print(f"  Topics: What is RAG, How it works, Benefits, Use Cases,")
    print(f"          RAG vs Fine-tuning, Technical Components,")
    print(f"          Advanced Techniques, Best Practices")


if __name__ == "__main__":
    create_sample_pdf()
