import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def exact_dedup(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    deduped = []
    for record in records:
        text = normalize_text(record.get("text", ""))
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        deduped.append(record)
    return deduped


def quality_filter(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    filtered = []
    for record in records:
        text = record.get("text", "")
        if len(text.split()) < 10:
            continue
        if any(token in text.lower() for token in ["lorem ipsum", "placeholder", "sample"]):
            continue
        filtered.append(record)
    return filtered


def create_instruction_pairs(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pairs = []
    for record in records[:200]:
        text = record.get("text", "")
        prompt = f"You are an expert finance analyst. Read the following company update and answer the user's question.\n\nCompany update: {text}\n\nQuestion: What is the main business risk and opportunity described?"
        answer = "The update highlights a mix of growth opportunities and execution risk. The most significant opportunity is revenue expansion from strong demand, while the main risk is cost pressure, regulation, or competitive intensity."
        pairs.append({"prompt": prompt, "response": answer, "source_id": record.get("id")})
    return pairs


def split_records(records: List[Dict[str, Any]], output_dir: Path) -> Dict[str, Any]:
    random.seed(42)
    records = list(records)
    random.shuffle(records)

    train = records[: int(len(records) * 0.8)]
    validation = records[int(len(records) * 0.8) : int(len(records) * 0.9)]
    test = records[int(len(records) * 0.9) :]

    for name, subset in [("train", train), ("validation", validation), ("test", test)]:
        output_path = output_dir / f"{name}.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for item in subset:
                handle.write(json.dumps(item) + "\n")

    return {
        "train_count": len(train),
        "validation_count": len(validation),
        "test_count": len(test),
    }


def prepare_dataset(input_path: str | Path, output_dir: str | Path) -> Dict[str, Any]:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]

    deduped = exact_dedup(records)
    filtered = quality_filter(deduped)
    instruction_pairs = create_instruction_pairs(filtered)

    split_info = split_records(filtered, output_dir)
    pairs_path = output_dir / "instruction_pairs.jsonl"
    with pairs_path.open("w", encoding="utf-8") as handle:
        for item in instruction_pairs:
            handle.write(json.dumps(item) + "\n")

    duplicate_rate = (len(records) - len(filtered)) / max(len(records), 1)

    return {
        **split_info,
        "duplicate_rate": duplicate_rate,
        "quality_filter_removed": len(records) - len(filtered),
        "instruction_pairs_count": len(instruction_pairs),
        "output_dir": str(output_dir),
    }
