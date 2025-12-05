import numpy as np
from rank_bm25 import BM25Okapi
from typing import List, Dict
import warnings

# Filter out messy warnings from libraries
warnings.filterwarnings("ignore")

class HybridRetriever:
    def __init__(self, documents: List[Dict]):
        self.documents = documents
        self.texts = [doc['text'] for doc in documents]
        self.encoder = None
        self.doc_embeddings = None
        
        # 1. Initialize Keyword Search (BM25) - Always Safe
        print(" Indexing for BM25 (Keyword Search)...")
        tokenized_corpus = [doc.lower().split() for doc in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # 2. Try Initialize Semantic Search (Embeddings)
        print("  Attempting to load Embedding Model...")
        try:
            # Import inside try block to catch DLL/OSErrors
            from sentence_transformers import SentenceTransformer
            from sentence_transformers import util
            
            # Load model
            self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
            self.doc_embeddings = self.encoder.encode(self.texts, convert_to_tensor=True)
            self.util = util # Store util reference
            print(" Embedding Model Loaded Successfully.")
            
        except (ImportError, OSError, Exception) as e:
            print(f"  WARNING: Could not load Embedding Model.")
            print(f"   Reason: {e}")
            print("  Running in KEYWORD-ONLY (BM25) mode.")
            self.encoder = None

    def search(self, query: str, k: int = 5, alpha: float = 0.5) -> List[Dict]:
        """
        Performs Hybrid Search.
        If embeddings failed to load, falls back gracefully to pure Keyword search.
        """
        # --- PATH A: Keyword Only (Fallback) ---
        if self.encoder is None:
            tokenized_query = query.lower().split()
            scores = self.bm25.get_scores(tokenized_query)
            
            # Get top K indices
            top_indices = np.argsort(scores)[::-1][:k]
            
            results = []
            for idx in top_indices:
                doc = self.documents[idx].copy()
                doc['score'] = float(scores[idx])
                results.append(doc)
            return results

        # --- PATH B: Hybrid Search (Full Power) ---
        try:
            # 1. Semantic Score
            query_embedding = self.encoder.encode(query, convert_to_tensor=True)
            semantic_scores = self.util.cos_sim(query_embedding, self.doc_embeddings)[0].cpu().numpy()

            # 2. Keyword Score
            tokenized_query = query.lower().split()
            bm25_scores = self.bm25.get_scores(tokenized_query)

            # 3. Normalization
            def normalize(scores):
                if np.max(scores) == np.min(scores): return scores 
                return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))

            norm_semantic = normalize(semantic_scores)
            norm_bm25 = normalize(bm25_scores)
            
            # 4. Fusion
            final_scores = (alpha * norm_semantic) + ((1 - alpha) * norm_bm25)

            # 5. Top K
            top_indices = np.argsort(final_scores)[::-1][:k]
            
            results = []
            for idx in top_indices:
                doc = self.documents[idx].copy()
                doc['score'] = float(final_scores[idx])
                results.append(doc)
                
            return results
            
        except Exception as e:
            print(f" Error during vector search: {e}. Falling back to keyword.")
            # Fallback within search if runtime error occurs
            tokenized_query = query.lower().split()
            scores = self.bm25.get_scores(tokenized_query)
            top_indices = np.argsort(scores)[::-1][:k]
            results = []
            for idx in top_indices:
                doc = self.documents[idx].copy()
                doc['score'] = float(scores[idx])
                results.append(doc)
            return results