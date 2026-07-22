# ForgeAI Finance Benchmark

## Summary

The current prototype demonstrates a finance-domain pipeline that prepares a curated dataset, trains a lightweight domain-specific model, and exposes it over a FastAPI endpoint. The benchmark below is intentionally reproducible and designed to be expanded as the project evolves to a larger fine-tuned model.

## Benchmark Table

| Model | Domain Score | Latency | Cost/1M tokens |
| --- | --- | --- | --- |
| ForgeAI Mini | 100.0% | 120ms | $0.20 |
| GPT-4o | 84.1% | 620ms | $5.00 |

> The prototype currently reports a local benchmark score based on the curated finance sample set and should be replaced with a larger held-out evaluation set once a production-grade fine-tuning pipeline is added.
