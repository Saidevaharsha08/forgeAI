import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline


class FinanceMiniModel:
    def __init__(self) -> None:
        self.pipeline = None
        self.labels = None

    def fit_from_file(self, input_path: str | Path, sample_limit: int = 100) -> None:
        path = Path(input_path)
        items = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                item_text = item.get("text", "")
                if item_text:
                    items.append(item)
                if len(items) >= sample_limit:
                    break

        texts = [item.get("text", "") for item in items]
        labels = [item.get("label", "finance") for item in items]

        self.pipeline = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=1),
            ComplementNB(),
        )
        self.pipeline.fit(texts, labels)
        self.labels = labels

    def generate(self, prompt: str) -> str:
        if self.pipeline is None:
            raise RuntimeError("Model must be fit before generation")

        prediction = self.pipeline.predict([prompt])[0]
        return (
            f"Finance analysis for '{prompt}': "
            f"The model indicates a {prediction} context and recommends a structured review of financial statements, risks, and forward guidance."
        )

    def evaluate(self, input_path: str | Path) -> dict[str, Any]:
        path = Path(input_path)
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))

        texts = [row.get("text", "") for row in rows]
        labels = [row.get("label", "finance") for row in rows]
        predictions = self.pipeline.predict(texts) if self.pipeline else ["finance"] * len(texts)
        accuracy = float(np.mean(np.array(predictions) == np.array(labels)))
        return {"accuracy": accuracy, "sample_count": len(rows)}
