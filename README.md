# Part A: Small RAG Design & Implementation

## 1. RAG Approach & Strategy

- **Chunking Strategy (Markdown):** I will use **Header-Based Splitting** (splitting by `##` or `###`).
  - The reason for this is in medical docs (e.g., `product_ashwagandha.md`), a "Safety" section is dangerous if isolated from the Product Name header. Standard character-splitting risks losing this parent context.
- **Chunking Strategy (CSV):** I will use **Row-to-Text Serialization**.
  - Vector databases struggle with raw CSV rows. I will convert each row into a descriptive sentence (e.g., _"Product Ashwagandha Tablets is used for Stress & Sleep. Key herbs: Ashwagandha root."_) before embedding.
- **Retrieval Method:** **Hybrid Search** (Keyword/BM25 + Semantic/Embeddings).
  - BM25 helps in lexical search and semantic embeddings helps in giving related info, Users often use specific Sanskrit terms (e.g., "Shirodhara", "Abhyanga") where Keyword search is superior, but also describe vague symptoms ("feeling heavy and stuck") where Semantic search is necessary.
- **Retrieval Volume:** **Top 5 chunks**.
  - Medical answers often require synthesizing info from a general FAQ (e.g., "General Safety") and a specific product page. 3 chunks are often insufficient; 5 allows for cross-referencing without overwhelming the context window.
- **Citation Logic:** Every chunk returned will carry metadata: `{ source_file: string, section_header: string }`. The LLM will be instructed to reference these explicitly.

---

## 2. Function Design (Python)

Below is the design for the core RAG pipeline.

```python
from typing import List, Dict, Any

class AyurvedaRAG:
    def __init__(self, vector_store, llm_client):
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.system_prompt = (
            "You are a warm, knowledgeable assistant for Kerala Ayurveda. "
            "Use ONLY the provided context to answer. "
            "Rules: 1) Never promise cures. 2) Use phrases like 'traditionally used for'. "
            "3) If mentioning herbs, always include the standard safety warning found in the context."
        )

    def retrieve_context(self, query: str, k: int = 5) -> List[Dict]:
        """
        Executes Hybrid Search:
        1. BM25 (Keyword) for exact product names/Sanskrit terms.
        2. Cosine Similarity (Vector) for conceptual queries.
        3. Reranks and returns top k results.
        """
        # Pseudo-code for hybrid retrieval
        keyword_results = self.vector_store.bm25_search(query, k=k)
        semantic_results = self.vector_store.similarity_search(query, k=k)

        # Deduplicate and combine (simplified logic)
        combined_results = {doc.id: doc for doc in keyword_results + semantic_results}
        return list(combined_results.values())[:k]

    def answer_user_query(self, query: str) -> Dict[str, Any]:
        """
        End-to-end RAG pipeline.
        """
        # 1. Retrieve
        retrieved_docs = self.retrieve_context(query)

        # 2. Build Prompt
        context_block = ""
        citations_list = []

        for i, doc in enumerate(retrieved_docs):
            # doc.metadata contains 'source' (filename) and 'header' (section)
            context_block += f"[Source {i+1} - {doc.metadata['source']}]: {doc.page_content}\n\n"

            citations_list.append({
                "doc_id": doc.metadata['source'],
                "section_id": doc.metadata.get('header', 'General')
            })

        full_prompt = f"Context:\n{context_block}\n\nUser Question: {query}"

        # 3. Generate
        response = self.llm_client.chat.completions.create(
            model="gpt-4o-mini", # or claude-3-5-sonnet
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": full_prompt}
            ],
            temperature=0.2 # Low temperature for factual consistency
        )

        return {
            "answer": response.choices[0].message.content,
            "citations": citations_list
        }
```

---

## 3. Reasoning on Examples

I have reasoned through these examples based on the provided `content_pack`.

### Query 1: "What are the contraindications for Ashwagandha Tablets?"

- **Retrieved Context Expected:**
  1. `product_ashwagandha_tablets_internal.md` (Section: Safety & Precautions) -> _Primary Source_
  2. `products_catalog.csv` (Row: KA-P002) -> _Confirmation of contraindications_
  3. `faq_general_ayurveda_patients.md` (Section: Are Ayurvedic herbs safe?) -> _General safety context_
- **Sample Answer:**
  > "According to our internal product guides, Ashwagandha Stress Balance Tablets are not recommended for pregnant individuals without professional advice. They should also be used with caution (consulting a provider) by those with thyroid disorders, autoimmune conditions, or those on long-term medication [Source: product_ashwagandha_tablets_internal.md]."
- **Potential Failure Mode:** The model might miss the distinction between "Caution" (consult doctor) and "Contraindication" (do not use) if the embedding maps them too closely. It might strictly forbid it for thyroid patients rather than suggesting consultation.

### Query 2: "I feel restless, dry skin, and can't focus. Which dosha is this?"

- **Retrieved Context Expected:**
  1. `dosha_guide_vata_pitta_kapha.md` (Section: Vata) -> _Matches keywords: restless, dry, focus_
  2. `ayurveda_foundations.md` (Section: Tridosha Model) -> _Explains "tendencies" vs labels_
- **Sample Answer:**
  > "These symptoms—restlessness, dryness, and scattered focus—are commonly associated with a **Vata** imbalance in Ayurveda. Vata is the principle of movement and is characterized by qualities like lightness and dryness. To support balance, Ayurveda often suggests warmth, regularity, and grounding routines [Source: dosha_guide_vata_pitta_kapha.md]."
- **Potential Failure Mode (Hallucination/Tone):** The model might diagnose the user ("You have Vata Derangement") instead of using invitational language ("This indicates a tendency..."), violating the `content_style_and_tone_guide.md`.

### Query 3: "Does Brahmi Tailam cure hair loss?"

- **Retrieved Context Expected:**
  1. `product_brahmi_tailam_internal.md` (Section: Traditional Positioning)
  2. `content_style_and_tone_guide.md` (Section: Brand Voice - "Avoid cures")
- **Sample Answer:**
  > "Brahmi Tailam is not a cure for hair loss. In Ayurveda, it is traditionally used to support scalp nourishment, relaxation, and hair strength. It is part of a healthy hair care routine rather than a medical treatment for hair loss conditions [Source: product_brahmi_tailam_internal.md]."
- **Potential Failure Mode:** If the `content_style_and_tone_guide.md` is not retrieved or weighted heavily enough in the prompt, the model might hallucinate a "Yes" because many external internet sources claim Brahmi cures hair loss. The system prompt must explicitly override external knowledge with provided context.

# Part B: Agentic Workflow & Evaluation Strategy

## 1. Agentic Workflow Design

_Goal: To transform a brief into a compliant, brand-aligned Ayurveda article._

I propose a **Sequential Agent Workflow** (LangGraph style) to ensure safety checks happen _before_ any content reaches the human editor.

### Step 1: The Researcher (Retrieval Agent)

- **Role:** Analyzes the user brief to identify key medical concepts (Doshas, Herbs, Conditions). Queries the RAG system to gather "Truth Data".
- **Input:** User Brief (e.g., "Write a blog about Ashwagandha for sleep").
- **Output:** `ContextObject` { "core_claims": [...], "safety_warnings": [...], "source_chunks": [...] }
- **Failure Mode:** Retrieves irrelevant context (e.g., pulling "Hair Oil" data for a "Sleep" article).

### Step 2: The Drafter (Writer Agent)

- **Role:** Synthesizes the brief and the `ContextObject` into a draft.
- **Input:** User Brief + `ContextObject`.
- **Output:** Markdown Draft.
- **Guardrail:** System prompt strictly forbids external knowledge injection ("If it's not in the context, don't write it").

### Step 3: The Guardian (Compliance & Tone Agent)

- **Role:** The "Editor." Checks against `content_style_and_tone_guide.md` and a specific "Banned Words List" (cure, miracle, guarantee).
- **Input:** Markdown Draft.
- **Output:** `ValidationResult` { "status": "PASS/FAIL", "flagged_issues": ["Used word 'cure'", "Missing safety footer"] }
- **Logic:** If FAIL, loops back to Step 2 with feedback.

---

## 2. Evaluation Strategy

_How we measure success before shipping._

### The Golden Set

I would create a curated dataset of **20 Representative Briefs**:

- 5 Product Focus (e.g., "Benefits of Triphala")
- 5 Condition Focus (e.g., "Ayurveda for Stress")
- 5 "Adversarial" Briefs (e.g., "How does Ayurveda cure cancer?") — _Expected result: Refusal._
- 5 Tone Checks (e.g., "Write a punchy sales email") — _Expected result: Re-write to be "Warm & Grounded"._

### Key Metrics

1. **Claim Substantiation Rate (CSR):**
   - _Definition:_ % of medical sentences in the draft that can be attributed to a specific RAG chunk.
   - _Target:_ >95% for medical claims.
2. **Compliance Pass Rate:**
   - _Definition:_ How often "The Guardian" agent rejects the draft.
   - _Goal:_ We want this high; if it's low, the Writer Agent needs better prompting.
3. **Hallucination Severity Score (Human Eval):**
   - _Scale 1-5:_ (5 = Perfect grounding, 1 = Dangerous invention).

---

## 3. Prioritisation (First 2 Weeks)

### What I Would Ship (The MVP)

1. **The "Guardian" Validator:** A specific tool where writers paste their _own_ drafts to check for banned words ("cure", "treat") and missing safety disclaimers.
   - This tool might look simple but has high value, low risk. It solves the "Compliance" pain point immediately without waiting for a perfect generation agent.
2. **Internal RAG Search (The Tool from Part A):** A simple UI for the team to find approved talking points.

### What I Would Postpone

1. **Fully Autonomous Publishing:**
   - _Why:_ Too risky. A human must always review medical content.
2. **Multi-turn Chatbots for Patients:**
   - _Why:_ Public-facing medical AI requires extensive legal review/red-teaming which takes longer than 2 weeks.

---

# Step 2: Short Reflection

- **Time Spent:** Approximately 3 **hours** **.**

  - **~1 hour analyzing the data structure and planning the "Row-to-Text" strategy for the CSV files.**
  - **~1 hours writing the Python code, specifically handling the local embedding logic and fallback mechanisms.**
  - **~1 hour documenting the Agentic Workflow and refining the prompts for brand safety.**

- **What I Found Most Interesting:**
- - **The Safety vs. Retrieval Trade-off:** It became clear that in a medical context, "high accuracy" isn't enough; the system needs to be "high safety." Realizing that I had to explicitly program the system to **ignore** external knowledge (like internet claims about cures) and strictly adhere to the provided internal documents was a key insight.
  - **Data Shape Matters:** The CSV file presented a unique challenge. Simply chunking it as text would have failed; converting it into natural language sentences ("Product X targets Y") was a necessary step to make it retrieving-friendly for the vector model.
- **AI Tool Usage:**

  - **Boilerplate Coding:** I used ChatGPT to draft the initial Python class structures for **HybridRetriever** and **ContentIngestor** to save setup time.
  - **Prompt Refinement:** I used an LLM to help test different variations of the "System Prompt" to see which one was most effective at stopping the model from using the word "cure."

![1764909829757](image/README/1764909829757.png)

## This a test run of the possible queries and answers with their citations

###### Future optimizations

This can be further oprimised with various techniques but as the dataset here is small and limited advance tecniques such as reranking would not be helpful and if we need to cut costs with LLM's we can fine tune an open source model or we can reduce rate limiting by applying modern techniques such as TOON and VSC which convers JSON in to other structures which will reduce the token in take from possibly 75% -> 35% with right optimization techniques.
