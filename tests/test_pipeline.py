import json
from pathlib import Path

from forgeai.data.prepare_data import prepare_dataset
from forgeai.model import FinanceMiniModel


def test_prepare_dataset_creates_splits(tmp_path):
    manifest = prepare_dataset(input_path="data/finance_samples.jsonl", output_dir=tmp_path)

    assert manifest["train_count"] > 0
    assert manifest["validation_count"] > 0
    assert manifest["test_count"] > 0
    assert manifest["duplicate_rate"] <= 0.05
    assert manifest["quality_filter_removed"] >= 0

    train_path = tmp_path / "train.jsonl"
    assert train_path.exists()


def test_finance_model_generates_answer():
    model = FinanceMiniModel()
    model.fit_from_file("data/finance_samples.jsonl", sample_limit=20)

    response = model.generate("What is the risk of this company?")
    assert isinstance(response, str)
    assert len(response) > 10
