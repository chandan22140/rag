from __future__ import annotations


def estimate_cost(input_tokens: int, output_tokens: int, embedding_tokens: int, pricing: dict) -> dict[str, float]:
    input_cost = input_tokens / 1_000_000 * float(pricing.get("input_per_million", 0))
    output_cost = output_tokens / 1_000_000 * float(pricing.get("output_per_million", 0))
    embedding_cost = embedding_tokens / 1_000_000 * float(pricing.get("embedding_per_million", 0))
    return {"llm_api_cost": input_cost + output_cost, "embedding_api_cost": embedding_cost,
            "cost_per_query": input_cost + output_cost + embedding_cost}

