"""Prepare the SI252 MMLU-Pro pilot from the authors' pinned MIT-licensed release.

From project/: HF_ENDPOINT=https://hf-mirror.com uv run --no-sync python src/prepare_data.py
The default endpoint is huggingface.co. Both endpoints must return the same verified bytes.
"""

import argparse
import hashlib
import io
import json
import os
import string
import subprocess
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


DATASET = "TIGER-Lab/MMLU-Pro"
REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
SHA256 = {
    "test": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    "validation": "139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078",
}
SEED = "si252-mmlu-pilot-v1"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def normalized_question(question):
    return " ".join(question.casefold().split())


def load_split(split, endpoint, cache=None):
    filename = f"{split}-00000-of-00001.parquet"
    url = f"{endpoint.rstrip('/')}/datasets/{DATASET}/resolve/{REVISION}/data/{filename}"
    cached = cache / filename if cache else None
    if cached and cached.is_file():
        raw = cached.read_bytes()
    else:
        raw = subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "90", url])
    if hashlib.sha256(raw).hexdigest() != SHA256[split]:
        raise ValueError(f"Source checksum mismatch for {filename}")
    if cached and not cached.is_file():
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(raw)
    columns = ["question_id", "question", "options", "answer", "answer_index", "category", "src"]
    rows = pq.read_table(io.BytesIO(raw), columns=columns).to_pylist()
    result = []
    for row in rows:
        # MMLU-Pro pads shorter option lists with N/A. Preserve the gold text's
        # original position when converting its label to the filtered option list.
        retained = [i for i, opt in enumerate(row["options"]) if opt != "N/A"]
        index = row["answer_index"]
        if row["answer"] != string.ascii_uppercase[index] or index not in retained:
            raise ValueError(f"Inconsistent answer in {split}/{row['question_id']}")
        result.append({
            "qid": f"mmlu_pro_{split}_{row['question_id']}",
            "question": row["question"],
            "options": [row["options"][i] for i in retained],
            "gold": string.ascii_uppercase[retained.index(index)],
            "category": row["category"],
            "dataset": DATASET,
            "source_split": split,
            "source_id": row["question_id"],
            "source_task": row["src"],
            "source_revision": REVISION,
        })
    return result


def rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).digest()


def balanced_items(rows, count, seen_questions):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda row: rank(row["qid"])):
        groups[row["category"]].append(row)
    # Round-robin across deterministically shuffled subjects; each split is a
    # consecutive slice, so any two subjects' counts differ by at most one.
    categories = sorted(groups, key=rank)
    groups = {category: iter(groups[category]) for category in categories}
    chosen = []
    while len(chosen) < count:
        before = len(chosen)
        for category in categories:
            for row in groups[category]:
                key = normalized_question(row["question"])
                if key in seen_questions:
                    continue
                seen_questions.add(key)
                chosen.append(row)
                break
            if len(chosen) == count:
                break
        if len(chosen) == before:
            raise ValueError(f"Only found {before} distinct questions, requested {count}")
    return chosen


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=DATA_DIR.parent / ".cache" / "mmlu-pro")
    parser.add_argument("--full", action="store_true", help="Prepare 1,000 questions disjoint from the 50-question prompt pilot")
    args = parser.parse_args()
    seen_questions = set()
    warmup = balanced_items(load_split("validation", args.endpoint, args.cache), 10, seen_questions)
    official = load_split("test", args.endpoint, args.cache)
    pilot = balanced_items(official, 50, seen_questions)
    if args.full:
        rows = balanced_items(official, 1000, seen_questions)
        for row, split in zip(rows, ["train"] * 600 + ["val"] * 200 + ["test"] * 200, strict=True):
            row["split"] = split
        write_jsonl(args.output_dir / "mmlu1000.jsonl", sorted(rows, key=lambda row: rank(row["qid"])))
        for row in warmup:
            row["split"] = "warmup"
        write_jsonl(args.output_dir / "mmlu_warmup.jsonl", warmup)
        print("Prepared 1,000 questions (600/200/200), disjoint from pilot and warm-up.")
        return
    for row in warmup:
        row["split"] = "warmup"
    for row, split in zip(pilot, ["train"] * 30 + ["val"] * 10 + ["test"] * 10, strict=True):
        row["split"] = split
    write_jsonl(args.output_dir / "pilot.jsonl", sorted(pilot, key=lambda row: rank(row["qid"])))
    write_jsonl(args.output_dir / "warmup.jsonl", warmup)
    print("Prepared 50 pilot questions (30 train, 10 val, 10 test) and 10 disjoint warm-ups.")


if __name__ == "__main__":
    main()
