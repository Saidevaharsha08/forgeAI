from pathlib import Path

from forgeai.data.prepare_data import prepare_dataset


if __name__ == "__main__":
    output_dir = Path("data/processed")
    manifest = prepare_dataset(input_path="data/finance_samples.jsonl", output_dir=output_dir)
    print(manifest)
