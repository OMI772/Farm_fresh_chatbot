
from os import path
import json
from retriever.retrieval_pipeline import get_retriever

def evaluate_retrieval(expected_ids, retrieved_ids, k=3):
    """
    Compare expected document IDs with retrieved document IDs.
    Duplicate chunks from the same document count only once.
    """

    expected = set(expected_ids)

    # Preserve ranking, but remove duplicate document IDs.
    retrieved = list(dict.fromkeys(retrieved_ids))[:k]

    if not expected:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "hit_rate_at_k": None,
            "mrr": None,
        }

    relevant_retrieved = [
        doc_id for doc_id in retrieved if doc_id in expected
    ]

    precision = len(relevant_retrieved) / k
    recall = len(relevant_retrieved) / len(expected)

    hit_rate = 1.0 if relevant_retrieved else 0.0

    reciprocal_rank = 0.0

    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in expected:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "hit_rate_at_k": hit_rate,
        "mrr": reciprocal_rank,
    }


def run_evaluation(eval_file, retriever, k=3):
    with open(eval_file, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    results = []

    for test in test_cases:
        query = test["question"]

        # Call your actual LangChain retriever.
        retrieved_docs = retriever.invoke(query)

        retrieved_ids = [
            doc.metadata.get("document_id")
            for doc in retrieved_docs
            if doc.metadata.get("document_id")
        ]

        metrics = evaluate_retrieval(
            expected_ids=test["relevant_document_ids"],
            retrieved_ids=retrieved_ids,
            k=k,
        )

        results.append({
            "test_id": test["id"],
            "question": query,
            "expected_ids": test["relevant_document_ids"],
            "retrieved_ids": retrieved_ids,
            **metrics,
        })

    return results


def print_results(results):
    for result in results:
        print("\nQuestion:", result["question"])
        print("Expected:", result["expected_ids"])
        print("Retrieved:", result["retrieved_ids"])
        print("Precision@K:", result["precision_at_k"])
        print("Recall@K:", result["recall_at_k"])
        print("Hit Rate@K:", result["hit_rate_at_k"])
        print("MRR:", result["mrr"])

    evaluated = [
        result for result in results
        if result["recall_at_k"] is not None
    ]

    if evaluated:
        print("\n========== OVERALL RESULTS ==========")

        for metric in [
            "precision_at_k",
            "recall_at_k",
            "hit_rate_at_k",
            "mrr",
        ]:
            average = sum(
                result[metric] for result in evaluated
            ) / len(evaluated)

            print(f"{metric}: {average:.3f}")


def main():
    eval_file = path.join(path.dirname(__file__), "eval_set.json")
    retriever = get_retriever()
    results = run_evaluation(eval_file, retriever, k=3)
    print_results(results)

if __name__ == "__main__":
    main()
