"""Prepare fixed GSM8K timing and formal splits from one pinned release."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import pyarrow.parquet as pq

REVISION = "740312add88f781978c0658806c59bc2815b9866"
SHA256 = {
    "test": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "train": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
}


def load_rows(split, endpoint):
    source = Path(".cache/gsm8k") / f"{split}.parquet"
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest() != SHA256[split]:
        url = f"{endpoint}/datasets/openai/gsm8k/resolve/{REVISION}/main/{split}-00000-of-00001.parquet"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-all-errors", "--max-time", "100",
                        "-o", str(source), url], check=True)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256[split]:
        raise ValueError(f"Unexpected content for {source}")
    return pq.read_table(source).to_pylist()


def prepare(split, count, output, endpoint):
    rows = load_rows(split, endpoint)
    def key(index):
        return hashlib.sha256(f"si252-gsm-timing-v1-{split}-{index}".encode()).digest()
    records = []
    for index in sorted(range(len(rows)), key=key)[:count]:
        row = rows[index]
        records.append(dict(qid=f"gsm8k_{split}_{index}", question=row["question"],
                            gold=row["answer"].rsplit("####", 1)[1].strip(),
                            split="warmup" if split == "train" else "timing",
                            source_split=split, source_id=index, source_revision=REVISION))
    output.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))


def prepare_formal(endpoint):
    data = Path("data")
    # The timing and warm-up questions were visible during development.
    reserved = [json.loads(line) for name in ("gsm20.jsonl", "gsm_warmup.jsonl")
                for line in (data / name).read_text().splitlines()]
    normalize = lambda text: " ".join(text.casefold().split())
    seen = {normalize(row["question"]) for row in reserved}
    rows = load_rows("test", endpoint)

    def rank(index, purpose):
        return hashlib.sha256(f"si252-gsm500-v1-{purpose}-{index}".encode()).digest()

    records = []
    for index in sorted(range(len(rows)), key=lambda i: rank(i, "split")):
        row = rows[index]
        key = normalize(row["question"])
        if key in seen:
            continue
        seen.add(key)
        pos = len(records)
        records.append(dict(qid=f"gsm8k_test_{index}", question=row["question"],
                            gold=row["answer"].rsplit("####", 1)[1].strip(),
                            split="train" if pos < 300 else "val" if pos < 400 else "test",
                            cv_fold=pos % 5, source_split="test", source_id=index,
                            source_revision=REVISION))
        if len(records) == 500:
            break
    if len(records) != 500:
        raise ValueError("Expected 500 distinct formal questions")
    records.sort(key=lambda r: rank(r["source_id"], "collection"))
    (data / "gsm500.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--formal", action="store_true", help="Also write the disjoint 300/100/100 question split")
    args = parser.parse_args()
    prepare("test", 20, Path("data/gsm20.jsonl"), args.endpoint)
    prepare("train", 10, Path("data/gsm_warmup.jsonl"), args.endpoint)
    if args.formal:
        prepare_formal(args.endpoint)
