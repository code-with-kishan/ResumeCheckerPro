from __future__ import annotations

from collections import defaultdict


SKILL_ONTOLOGY: dict[str, set[str]] = {
    "python": {"python", "fastapi", "flask"},
    "retrieval": {"retrieval", "semantic search", "information retrieval", "ranking", "reranking", "recommendation"},
    "embeddings": {"embedding", "embeddings", "sentence-transformers", "openai embeddings", "bge", "e5"},
    "vector_db": {"vector database", "vector db", "faiss", "milvus", "qdrant", "pinecone", "weaviate", "elasticsearch", "opensearch"},
    "llm": {"llm", "llms", "large language models", "generative ai", "rag", "prompting", "langchain", "lora", "qlora", "peft", "fine-tuning llms"},
    "mlops": {"mlops", "airflow", "bentoml", "weights & biases", "wandb", "kubeflow"},
    "evaluation": {"ndcg", "mrr", "map", "ab testing", "a/b testing", "offline evaluation", "ranking evaluation"},
    "data": {"spark", "pyspark", "sql", "airflow", "dbt", "databricks", "warehouse", "pipelines", "kafka", "beam", "flink"},
    "backend": {"backend", "api", "microservices", "distributed systems", "fastapi", "flask", "django"},
}


TITLE_FAMILIES: dict[str, set[str]] = {
    "ai_engineer": {
        "ai engineer",
        "ml engineer",
        "machine learning engineer",
        "senior machine learning engineer",
        "data scientist",
        "applied scientist",
        "nlp engineer",
        "search engineer",
        "relevance engineer",
    },
    "data_engineer": {
        "data engineer",
        "analytics engineer",
        "backend engineer",
        "software engineer",
        "platform engineer",
    },
    "adjacent_non_fit": {
        "marketing manager",
        "operations manager",
        "hr manager",
        "accountant",
        "graphic designer",
        "content writer",
        "sales executive",
        "customer support",
        "civil engineer",
        "mechanical engineer",
        "project manager",
    },
}


def expand_terms(terms: set[str]) -> set[str]:
    expanded = {term.lower() for term in terms}
    for canonical, variants in SKILL_ONTOLOGY.items():
        if canonical in expanded or expanded & {item.lower() for item in variants}:
            expanded.add(canonical)
            expanded.update(item.lower() for item in variants)
    return expanded


def title_family(title: str) -> str:
    lowered = title.lower()
    for family, values in TITLE_FAMILIES.items():
        if any(value in lowered for value in values):
            return family
    if "engineer" in lowered or "scientist" in lowered:
        return "technical_generalist"
    return "other"


def ontology_lookup(tokens: set[str]) -> dict[str, set[str]]:
    mapped: dict[str, set[str]] = defaultdict(set)
    for canonical, variants in SKILL_ONTOLOGY.items():
        variant_set = {canonical, *variants}
        if tokens & {value.lower() for value in variant_set}:
            mapped[canonical].update(variant_set)
    return mapped
