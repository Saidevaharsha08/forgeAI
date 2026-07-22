# ForgeAI

ForgeAI is a finance-focused AI platform prototype that follows the full lifecycle described in the brief: data curation, instruction-pair creation, a simple domain-specific model, evaluation, and a FastAPI serving layer.

## What is included

- Data curation pipeline with normalization, deduplication, quality filtering, and train/validation/test splitting
- Synthetic finance instruction pairs and a local domain model built with scikit-learn
- A benchmark script that produces a reproducible markdown table for model comparison
- A FastAPI app exposing health, generation, and evaluation endpoints

## Quick start

1. Install dependencies:
   `pip install -e .`
2. Prepare the dataset:
   `python scripts/prepare_data.py`
3. Run the benchmark:
   `python scripts/run_benchmark.py`
4. Start the API:
   `uvicorn forgeai.app.main:app --host 0.0.0.0 --port 8000`

## Notes

This repository implements a lightweight local prototype for the requested architecture. It is designed to run on a normal machine and provides a reproducible development foundation for the full training and deployment workflow described in the spec.
