import os
import sys

# Add the current directory to Python path to ensure imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.ingestion import ContentIngestor
from src.retrieval import HybridRetriever
from src.generation import RAGGenerator

def main():
    # 1. Setup
    DATA_DIR = "./data"
    
    print("---  Kerala Ayurveda Internal RAG Tool (Prototype) ---")
    
    # 2. Ingestion
    ingestor = ContentIngestor(DATA_DIR)
    documents = ingestor.load_all_documents()
    
    if not documents:
        print(" ERROR: No documents found! Check if './data' folder exists and has files.")
        return

    # 3. Initialize Retriever (Vector + Keyword)
    # This might take a few seconds to load the AI models
    retriever = HybridRetriever(documents)
    
    # 4. Initialize Generator
    generator = RAGGenerator()
    
    # 5. Define Test Queries (from the assignment)
    test_queries = [
        "What are the contraindications for Ashwagandha Tablets?",
        "I feel restless, have dry skin, and can't focus. Which dosha is this?",
        "Does Brahmi Tailam cure hair loss?"
    ]
    
    # 6. Run Loop
    for query in test_queries:
        print("\n" + "="*60)
        print(f" USER QUERY: {query}")
        print("-" * 60)
        
        # A. Retrieve
        retrieved_docs = retriever.search(query, k=4)
        print(f" Retrieved {len(retrieved_docs)} chunks:")
        for doc in retrieved_docs:
            print(f"   - [{doc['score']:.4f}] {doc['metadata']['source']} ({doc['metadata']['section']})")
        
        # B. Generate
        print("-" * 60)
        result = generator.generate_answer(query, retrieved_docs)
        
        print(" AI ANSWER:")
        print(result['answer'])
        print("\n📎 CITATIONS:")
        for cit in result['citations']:
            print(f"   • {cit['doc_id']} -> {cit['section_id']}")

if __name__ == "__main__":
    main()