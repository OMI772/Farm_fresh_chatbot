# FarmFresh RAG Evaluation Starter Pack

This is a synthetic, self-contained practice corpus for learning RAG evaluation.

## Contents
- `data/knowledge_base/`: 15 small knowledge-base documents with stable IDs.
- `data/farmfresh_policy.md`: fictional assistant grounding, safety, and commerce policy.
- `eval_set.json`: 30 evaluation cases with questions, relevant document IDs, expected answers, answerability, and tags.

## Suggested first run
1. Ingest the knowledge base (`data/knowledge_base/`): `python -m rag.ingestion`.
2. Preserve each `Document ID` as metadata (for example `document_id`).
3. Parse `eval_set.json`.
4. For each case, query your retriever and record the returned document IDs in rank order.
5. Compare returned IDs with `relevant_document_ids` to calculate Precision@K, Recall@K, MRR, and NDCG.
6. Pass retrieved text plus the question to your generator and save the generated answer.
7. Evaluate answer relevance, correctness, and faithfulness separately. Use `expected_answer` as a reference, not as the only acceptable wording.
8. For `answerable: false`, reward an explicit, grounded abstention rather than a fabricated answer.

## Important evaluation notes
- `relevant_document_ids` is a starter relevance judgement. For a rigorous benchmark, review and refine it after observing actual retrieval behavior.
- Retrieval relevance is query-dependent. A document listed as relevant may be useful background rather than strictly necessary; decide whether to use binary or graded relevance consistently.
- `expected_answer` is a reference answer, not a required exact string.
- Do not include the expected answer or relevance labels in the prompt sent to the RAG system.
- The corpus is intentionally small. Scores are useful for learning mechanics, not for claiming production readiness.
- The policy and agricultural content are fictional training material, not authoritative real-world advice.
