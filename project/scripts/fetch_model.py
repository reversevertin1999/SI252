"""Fetch a pinned public model. Verify all assets and keep successful ranges for retries."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

from safetensors import safe_open


def curl(url, target, extra=(), timeout=90):
    return subprocess.run(["curl", "--silent", "--show-error", "--fail", "--location",
                           "--connect-timeout", "6", "--max-time", str(timeout),
                           "--speed-limit", "24000", "--speed-time", "10",
                           *extra, "--output", str(target), url],
                          capture_output=True, text=True)


def small_file(url, path):
    for attempt in range(5):
        result = curl(url, path)
        if result.returncode == 0:
            return
        time.sleep(attempt + 1)
    raise RuntimeError(f"Download failed: {url}: {result.stderr}")


def fetch_segment(urls, path, start, end):
    size = end - start + 1
    if path.exists() and path.stat().st_size == size:
        return path
    piece = path.with_suffix(".working")
    offset = start
    # Resume partial successful bytes only within this call and request fresh URLs on failure.
    for attempt in range(15):
        source = urls[attempt % len(urls)]
        remaining = end - offset + 1
        url = f"{source}?range_start={offset}&range_end={end}&attempt={attempt}"
        headers = piece.with_suffix(".headers")
        result = curl(url, piece, ["--range", f"{offset}-{end}", "--max-filesize", str(remaining),
                                   "--dump-header", str(headers),
                                   "--write-out", "%{http_code}"], timeout=35)
        # Some mirrors return HTTP 200 with a valid Content-Range. Verify the bounds.
        matches = re.findall(r"(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/", headers.read_text(errors="replace"))
        correct_range = bool(matches) and matches[-1] == (str(offset), str(end))
        if correct_range and result.returncode == 0 and piece.stat().st_size == remaining:
            if offset == start:
                piece.replace(path)
            else:
                with path.open("ab") as out, piece.open("rb") as stream:
                    shutil.copyfileobj(stream, out)
                piece.unlink()
            return path
        if correct_range and result.returncode in (18, 28) and piece.exists() and 0 < piece.stat().st_size < remaining:
            with path.open("ab" if offset > start else "wb") as out, piece.open("rb") as stream:
                shutil.copyfileobj(stream, out)
            offset = start + path.stat().st_size
        piece.unlink(missing_ok=True)
    raise RuntimeError(f"Could not fetch {path.name}, range {start}-{end}: {result.stderr}")


def fetch(repo, revision, output, workers, use_modelscope, registry="huggingface"):
    output.mkdir(parents=True, exist_ok=True)
    hf = "https://hf-mirror.com"
    cache = output / ".parts" / revision
    cache.mkdir(parents=True, exist_ok=True)
    listing = cache / "listing.json"
    if registry == "modelscope":
        service = "https://www.modelscope.cn"
        small_file(f"{service}/api/v1/models/{repo}/repo/files?Revision={revision}&Recursive=false", listing)
        payload = json.loads(listing.read_bytes())
        if payload["Code"] != 200:
            raise RuntimeError(f"ModelScope listing unavailable for {repo}@{revision}")
        records = [{"path": f["Path"], "size": f["Size"], "lfs": {"oid": f["Sha256"]}}
                   for f in payload["Data"]["Files"] if f["Type"] == "blob"]
        if not records:
            raise ValueError(f"Empty ModelScope file listing for {repo}@{revision}")
        root = f"{service}/models/{repo}/resolve/{revision}"
    else:
        small_file(f"{hf}/api/models/{repo}/tree/{revision}", listing)
        records = json.loads(listing.read_bytes())
        root = f"{hf}/{repo}/resolve/{revision}"
    weight_hashes = {}
    for row in records:
        name, size = row["path"], row.get("size")
        wanted = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer.model",
                  "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                  "vocab.json", "merges.txt", "chat_template.jinja", "model.safetensors.index.json"}
        # Some publishers also supply the full model in a second native format.
        # Transformers expects either model.safetensors or its indexed HF shards.
        is_weight = re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name)
        if name not in wanted and not is_weight:
            continue
        dest = output / name
        lfs = row.get("lfs")
        expected = lfs["oid"] if lfs else row["oid"]
        source = f"{root}/{name}"
        # Older ModelScope commits may list a Git-LFS pointer as a regular
        # 130-byte blob. Its content pins the actual binary's SHA-256 and size.
        # The branch URL resolves that object, whose digest is checked below.
        if registry == "modelscope" and size < 512 and (is_weight or name == "tokenizer.model"):
            pointer = cache / (name + ".pointer")
            small_file(source, pointer)
            raw = pointer.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Invalid pinned LFS pointer for {name}")
            spec = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n?", raw)
            if not spec:
                raise ValueError(f"Expected an LFS pointer for {name}")
            expected, size = spec[1].decode(), int(spec[2])
            source = f"{service}/models/{repo}/resolve/master/{name}"
        if is_weight and lfs:
            weight_hashes[name] = expected
        def matches(path):
            if not path.exists() or path.stat().st_size != size:
                return False
            with path.open("rb") as stream:
                digest = (hashlib.file_digest(stream, "sha256") if lfs else
                          hashlib.sha1(f"blob {size}\0".encode() + stream.read()))
            return digest.hexdigest() == expected
        if matches(dest):
            continue
        staging = cache / (name + ".partial")
        if size < 256 << 10:
            small_file(source, staging)
        else:
            part_dir = cache / name
            part_dir.mkdir(exist_ok=True)
            sources = [source]
            if registry == "huggingface" and use_modelscope:
                sources.insert(0, f"https://www.modelscope.cn/models/{repo}/resolve/master/{name}")
            chunk = (256 << 10) if size < (16 << 20) else (12 << 20)
            ranges = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
            print(f"Downloading {repo}/{name} ({size/1e9:.2f} GB)", flush=True)
            with ThreadPoolExecutor(workers) as pool:
                jobs = [pool.submit(fetch_segment, sources, part_dir / f"{s}.part", s, e) for s, e in ranges]
                for count, job in enumerate(as_completed(jobs), 1):
                    job.result()
                    if count % 50 == 0:
                        print(f"{count}/{len(jobs)} segments", flush=True)
            with staging.open("wb") as out:
                for start, _ in ranges:
                    with (part_dir / f"{start}.part").open("rb") as stream:
                        shutil.copyfileobj(stream, out)
        if not matches(staging):
            raise ValueError(f"Content hash mismatch for {name}")
        staging.replace(dest)
        if size >= 256 << 10:
            shutil.rmtree(part_dir)
    if not weight_hashes:
        raise ValueError(f"No model weights found for {repo}@{revision}")
    index_path = output / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"] if index_path.is_file() else None
    if index is not None and set(index.values()) != set(weight_hashes):
        raise ValueError(f"Weight shard names differ from the checkpoint index in {output}")
    for name in weight_hashes:
        with safe_open(output / name, framework="numpy") as shard:
            keys = set(shard.keys())
            if not keys or (index is not None and keys != {k for k, v in index.items() if v == name}):
                raise ValueError(f"Tensor names differ from the checkpoint index in {name}")
    source_record = {"registry": registry, "repo": repo, "revision": revision, "weight_sha256": weight_hashes}
    temporary_record = cache / "source.json.partial"
    temporary_record.write_text(json.dumps(source_record, indent=2)+"\n")
    temporary_record.replace(output / "source.json")
    print(f"Verified {output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo")
    p.add_argument("revision")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--modelscope", action="store_true")
    p.add_argument("--registry", choices=["huggingface", "modelscope"], default="huggingface",
                   help="Registry providing the pinned commit and file digests")
    args = p.parse_args()
    fetch(args.repo, args.revision, args.output, args.workers, args.modelscope, args.registry)
