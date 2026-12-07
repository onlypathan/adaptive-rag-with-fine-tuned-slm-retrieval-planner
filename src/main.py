from pathlib import Path

from src.config import (
    ANSWERING_MODEL,
    FINAL_CONTEXT_TOP_K,
    SEED,
    SLM_MODEL,
    TRAIN_SUBSET_PATH,
    VAL_SUBSET_PATH,
    TEST_SUBSET_PATH,
)
from src.data.prepare_data import (
    get_data_and_corpus,
    load_subset,
    sample_dataset,
    save_subset,
)
from src.database.ingestion import ingest_corpus
from src.database.weaviate_client import weaviate_session
from src.embedding.embedder import get_embedding_model
from src.evaluation.experiment import (
    create_experiment_config,
    create_result_record,
    save_experiment_results,
)
from src.generation.generator import generate_answer
from src.models.lm import get_slm
from src.planner.prompted import (
    generate_always_once_query,
    generate_always_split_query,
    generate_query,
)
from src.retrieval.reranker import get_reranker
from src.retrieval.retriever import retrieve_decomposed, retrieve_single


PLANNERS = {
    "prompted": generate_query,
    "always_once": generate_always_once_query,
    "always_split": generate_always_split_query,
}

SUBSET_PATHS = {
    "train": TRAIN_SUBSET_PATH,
    "val": VAL_SUBSET_PATH,
    "test": TEST_SUBSET_PATH,
}


def ingest_data() -> None:
    """Build the full corpus and ingest it into Weaviate (occasional setup)."""
    _, _, _, corpus = get_data_and_corpus()
    with weaviate_session() as client:
        embedding_model = get_embedding_model()
        ingest_corpus(client, corpus, embedding_model)


def prepare_subsets(subset_configs: dict[str, dict], seed: int = SEED) -> None:
    """Create only the requested fixed subsets from full source datasets.

    Example: {"train": {"n": 100, "strategy": "balanced"},
              "val": {"n": 20, "strategy": "balanced"}}
    """
    if not subset_configs:
        raise ValueError("subset_configs cannot be empty")
    unknown = set(subset_configs) - set(SUBSET_PATHS)
    if unknown:
        raise ValueError(f"Unknown splits: {sorted(unknown)}")

    ds_train, ds_val, ds_test, _ = get_data_and_corpus()
    datasets = {"train": ds_train, "val": ds_val, "test": ds_test}

    for split, settings in subset_configs.items():
        subset = sample_dataset(
            datasets[split],
            n=settings["n"],
            seed=seed,
            strategy=settings["strategy"],
        )
        save_subset(subset, SUBSET_PATHS[split])
        print(f"Saved {len(subset)} {split} questions to {SUBSET_PATHS[split]}")


def main(
    experiment_id: str,
    dataset_path: str | Path = VAL_SUBSET_PATH,
    planner_strategy: str = "prompted",
    *,
    sampling_strategy: str | None = None,
    sampling_seed: int | None = None,
) -> None:
    """Run one planner baseline on an existing fixed subset and save its results."""
    if planner_strategy not in PLANNERS:
        raise ValueError(f"planner_strategy must be one of {list(PLANNERS)}")

    subset = load_subset(dataset_path)
    if not len(subset):
        raise ValueError("Selected subset is empty")

    experiment_config = create_experiment_config(
        experiment_id=experiment_id,
        dataset_path=dataset_path,
        num_samples=len(subset),
        strategy=planner_strategy,
        sampling_strategy=sampling_strategy,
        sampling_seed=sampling_seed,
    )
    planner_fn = PLANNERS[planner_strategy]
    records = []

    with weaviate_session() as client:
        embedding_model = get_embedding_model()
        reranker = get_reranker()
        query_model, query_tokenizer = get_slm(SLM_MODEL)
        if ANSWERING_MODEL == SLM_MODEL:
            answering_model, answering_tokenizer = query_model, query_tokenizer
        else:
            answering_model, answering_tokenizer = get_slm(ANSWERING_MODEL)

        for i, question_row in enumerate(subset, start=1):
            print(f"\n[{i}/{len(subset)}] {question_row['question']}")
            query_plan = planner_fn(query_model, query_tokenizer, question_row["question"])

            retrieve_fn = (
                retrieve_single if query_plan["strategy"] == "once" else retrieve_decomposed
            )
            retrieved_docs, cost_stats = retrieve_fn(
                client, embedding_model, reranker,
                query_model, query_tokenizer, query_plan,
            )
            generated_answer = generate_answer(
                answering_model, answering_tokenizer,
                question_row["question"], retrieved_docs,
            )
            record = create_result_record(
                question_row=question_row,
                query_plan=query_plan,
                retrieved_docs=retrieved_docs,
                cost_stats=cost_stats,
                generated_answer=generated_answer,
            )
            records.append(record)
            summary = save_experiment_results(records, experiment_config)
            k = FINAL_CONTEXT_TOP_K
            print(
                f"Strategy: {query_plan['strategy']} | "
                f"Recall@{k}: {record[f'recall_at_{k}']:.3f} | "
                f"NDCG@{k}: {record[f'ndcg_at_{k}']:.3f} | "
                f"Answer F1: {record['answer_f1']:.3f}"
            )

    print(f"\nCompleted experiment: {experiment_id}")
    print(f"Summary: {summary}")


if __name__ == "__main__":
    # Run ingest_data() only when building/rebuilding the vector database.
    # ingest_data()

    # Run prepare_subsets({...}) only when creating/replacing fixed subsets.
    # prepare_subsets({
    #     "train": {"n": 200, "strategy": "balanced"},
    #     "val": {"n": 50, "strategy": "balanced"},
    #     "test": {"n": 50, "strategy": "balanced"},
    # })

    # Rerun this for different experiments
    for strategy in ["prompted"]:#PLANNERS:
        try:
            main(
                experiment_id=f"{strategy}_val_001",
                dataset_path=VAL_SUBSET_PATH,
                planner_strategy=strategy,
                sampling_strategy="balanced",
                sampling_seed=SEED,
            )
        except Exception as exc:
            print(f"Experiment {strategy} failed: {exc}")

    # Diagnostic: test prompted planner on the first 10 validation questions.
    # subset = load_subset(VAL_SUBSET_PATH)
    # query_model, query_tokenizer = get_slm(SLM_MODEL)
    #
    # for i, question_row in enumerate(subset.select(range(len(subset))), start=1):
    #     question = question_row["question"]
    #     query_plan = generate_query(query_model, query_tokenizer, question)
    #
    #     print(f"\n[{i}/10] {question}")
    #     print(f"Strategy: {query_plan['strategy']}")
    #
    #     for j, query in enumerate(query_plan["queries"], start=1):
    #         print(f"  Query {j}:")
    #         print(f"    Lexical:  {query['lexical_query']}")
    #         print(f"    Semantic: {query['semantic_query']}")
