"""Record batch-one MCQ or GSM8K traces from one local CUDA model."""

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import resource
import statistics
import string
import subprocess
import threading
import time
from decimal import Decimal
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

TOP_K = 20
WARMUP = 10
CONTEXT = 4096
ASSISTANT_PREFILL = "Answer: ("
MEMORY_FRACTION = 0.80
MATH_TOKENS = 512
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
GSM_SCHEMA = "gsm-numeric-v3-strict-greedy"
HASH_ANSWER = re.compile(r"(?m)^[ \t]*(?:#{4}(?!#)[ \t]*)+")
BOX_ANSWER = re.compile(r"\\boxed\s*\{")
NAMED_ANSWER = re.compile(r"(?im)^[ \t*]*(?:the +)?(?:final +)?answer(?: +is| *:)\s*")
NUMBER_START = re.compile(rf"(?:[ \t*$]|\\[$(]|\\\[)*?(?P<number>{NUMBER})(?![0-9,./eE][0-9]|[0-9])")


def final_number_span(text, truncated=False):
    """Return the explicit final numeric span in decoded-text character coordinates."""
    marks = [(m.end(), name) for pattern, name in
             ((HASH_ANSWER, "hash_marker"), (BOX_ANSWER, "boxed"), (NAMED_ANSWER, "named_answer"))
             for m in pattern.finditer(text)]
    if not marks:
        # Some models conclude in prose. Accept only the final, explicit
        # conclusion sentence with one numeric quantity and no arithmetic.
        end = len(text.rstrip())
        start = text.rfind("\n", 0, end) + 1
        line = text[start:end]
        cue = re.match(r"(?i)^[ \t]*(?:therefore|thus|hence|so)\b[, ]+", line)
        if not cue or truncated:
            return None, "no_final_marker"
        body = line[cue.end():]
        values = list(re.finditer(rf"(?<![\w.]){NUMBER}(?![\w.][0-9]|\w)", body))
        if (len(values) != 1 or re.search(r"[=+/×÷<>]|(?:\d|\s)[*−-]\s*\d", body)
                or re.search(r"(?i)\b(?:if|suppose|step|either|or|cannot|unknown|impossible|assume)\b", body)):
            return None, "ambiguous_conclusion"
        a, b = values[0].span()
        return (start + cue.end() + a, start + cue.end() + b), "terminal_conclusion"

    pos, name = max(marks)
    match = NUMBER_START.match(text, pos)
    if not match:
        return None, "marked_answer_not_numeric"
    left, right = match.span("number")
    tail = text[right:]
    # Reject fractions, ranges, algebraic expressions, alternatives and unclosed
    # numeric fragments. Accept a unit or explanatory sentence after an explicit answer.
    next_text = tail.lstrip(" \t*")
    if re.match(r"(?:[0-9,+/=×÷−–-]|[eE][+-]?[0-9]|(?:or|to|and)\b)", next_text, re.I):
        return None, "ambiguous_marked_number"
    if name == "boxed" and not next_text.startswith("}"):
        return None, "non_numeric_box"
    if name != "boxed" and tail and tail[0].isalnum():
        return None, "ambiguous_marked_number"
    if truncated and not tail:
        return None, "truncated_number_at_boundary"
    return (left, right), name


def canonical_number(number):
    text = str(number).strip()
    if not re.fullmatch(NUMBER, text):
        return None
    value = Decimal(text.replace(",", ""))
    if not value:
        return "0"
    result = format(value, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def math_answer(text):
    span, _ = final_number_span(text)
    return canonical_number(text[slice(*span)]) if span else None


def numeric_token_fields(tokenizer, text, ids, logprobs, truncated):
    span, method = final_number_span(text, truncated)
    result = {
        "pred": None, "parse_valid": False, "answer_parse_method": method, "answer_char_span": span,
        "answer_token_indices": [], "answer_token_count": 0, "answer_logprob_sum": None,
        "answer_mean_logprob": None, "answer_alignment_method": None,
    }
    if span is None:
        return result
    start, end = span
    result.update(pred=canonical_number(text[start:end]), parse_valid=True)
    # Decode prefixes of the actual generated token IDs; re-encoding the same
    # text can select different token boundaries. Binary search needs O(log T)
    # CPU decodes and shares prefix values between start/end boundary searches.
    cache = {0: "", len(ids): text}
    def prefix(n):
        if n not in cache:
            cache[n] = tokenizer.decode(ids[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return cache[n]

    def covering_prefix(target):
        low, high = 1, len(ids)
        while low < high:
            middle = (low + high) // 2
            if prefix(middle).startswith(target):
                high = middle
            else:
                low = middle + 1
        return low

    first = covering_prefix(text[:start + 1]) - 1
    last = covering_prefix(text[:end])
    if not (text[:start].startswith(prefix(first)) and prefix(last).startswith(text[:end])
            and not prefix(last - 1).startswith(text[:end])):
        result["answer_alignment_method"] = "unresolved_decode_boundary"
        return result
    indices = [i for i in range(first, last) if ids[i] not in tokenizer.all_special_ids]
    if not indices:
        result["answer_alignment_method"] = "no_visible_tokens"
        return result
    total = sum(logprobs[i] for i in indices)
    result.update(answer_token_indices=indices, answer_token_count=len(indices), answer_logprob_sum=total,
                  answer_mean_logprob=total / len(indices), answer_alignment_method="decoded_prefix_overlap")
    return result


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_items(path, task="mcq"):
    items = []
    qids = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = str(row["qid"] if "qid" in row else row["question_id"])
        if qid in qids:
            raise ValueError(f"Duplicate qid {qid}")
        qids.add(qid)
        if task == "gsm8k":
            source_gold = row.get("gold", row.get("answer"))
            gold = canonical_number(source_gold) or math_answer(str(source_gold))
            if gold is None:
                raise ValueError(f"Invalid GSM8K gold for {qid}")
            items.append(dict(qid=qid, question=row["question"], gold=gold))
            continue
        options = row["options"]
        if not isinstance(options, list) or not 2 <= len(options) <= 26:
            raise ValueError(f"Invalid options for {qid}")
        labels = string.ascii_uppercase[:len(options)]
        gold = row.get("gold", row.get("answer", row.get("answer_index")))
        if isinstance(gold, int) and 0 <= gold < len(labels):
            gold = labels[gold]
        if gold not in list(labels):
            raise ValueError(f"Invalid gold for {qid}")
        items.append(dict(qid=qid, question=row["question"], options=options, gold=gold))
    if not items:
        raise ValueError(f"Empty dataset: {path}")
    return items


def render(tokenizer, item):
    prefix = ""
    if "options" in item:
        labels = string.ascii_uppercase[:len(item["options"])]
        choices = "\n".join(f"{label}. {option}" for label, option in zip(labels, item["options"]))
        message = (f"{item['question']}\n\n{choices}\n\n"
                   f"Complete the response 'Answer: (X)' with one option letter in place of X. "
                   f"Choose from {', '.join(labels)}.")
        prefix = ASSISTANT_PREFILL
    else:
        message = (f"{item['question']}\n\nSolve the problem step by step. "
                   "Finish with a separate line in the form #### <number>.")
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        ) + prefix
    return message + "\n" + prefix


class GreedyTokenScores:
    """Keep one scalar per generated token, leaving greedy decoding scores intact."""
    def __init__(self):
        self.values = []
        self.argmax_ids = []

    def __call__(self, input_ids, scores):
        row = scores[0].float()
        maximum = row.max(dim=0)
        self.values.append((maximum.values - row.logsumexp(0)).detach())
        self.argmax_ids.append(maximum.indices.detach())
        return scores


def label_token_ids(tokenizer, context_ids):
    """Decode each vocabulary entry after the same assistant suffix as the prompt.

    Decoding a SentencePiece token alone can strip its leading space. Concatenating
    a fixed, nonempty ASCII suffix exposes its actual contribution in context.
    """
    settings = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
    prefix = tokenizer.decode(context_ids, **settings)
    legal = {form: letter for letter in string.ascii_uppercase for form in (letter, " " + letter)}
    groups = {letter: [] for letter in string.ascii_uppercase}
    vocabulary = sorted(set(tokenizer.get_vocab().values()))
    for offset in range(0, len(vocabulary), 1024):
        batch = vocabulary[offset:offset + 1024]
        decoded = tokenizer.batch_decode([context_ids + [idx] for idx in batch], **settings)
        for idx, text in zip(batch, decoded):
            if text.startswith(prefix) and (letter := legal.get(text[len(prefix):])):
                groups[letter].append(idx)
    return groups


def exact_choice_scores(torch, logprobs, labels, groups):
    logs = torch.stack([torch.logsumexp(logprobs[groups[k]], dim=0) for k in labels])
    if not bool(torch.isfinite(logs).all()):
        raise ValueError(f"Non-finite or missing label-token probabilities for {labels}")
    # Double precision for small unrestricted label masses, regardless of model dtype.
    logs = logs.double()
    mass = logs.exp()
    conditional = logs.softmax(dim=0)
    return (dict(zip(labels, logs.tolist())), dict(zip(labels, mass.tolist())),
            dict(zip(labels, conditional.tolist())), float(mass.sum()))


def atomic_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(compact(value) + "\n", encoding="utf-8")
    temp.replace(path)


def resume_rows(path, rows, name, protocol):
    """Discard an interrupted final write. Interior corruption or mixed traces are errors."""
    done = []
    if not path.exists():
        return done
    with path.open("rb+") as stream:
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(pos)
                break
            r = json.loads(line)
            if (len(done) >= len(rows) or r.get("collection_id") != protocol or r.get("schema_version") != GSM_SCHEMA
                    or r.get("model") != name or r.get("qid") != rows[len(done)]["qid"]
                    or r.get("gold") != rows[len(done)]["gold"]
                    or len(r["generated_token_ids"]) != r["output_tokens"]
                    or len(r["generated_token_logprobs"]) != r["output_tokens"]):
                raise ValueError(f"Incompatible partial trace at row {len(done) + 1} in {path}")
            done.append((r["latency_ms"], r["parse_valid"], r["segment_id"]))
    return done


def cgroup_peak():
    for entry in Path("/proc/self/cgroup").read_text().splitlines():
        if entry.startswith("0::"):
            path = Path("/sys/fs/cgroup") / entry[3:].lstrip("/") / "memory.peak"
            if path.is_file():
                return int(path.read_text().strip())
    return None


def observed_peaks(torch, gpu, gpu_count):
    alloc = [torch.cuda.max_memory_allocated(i) for i in range(gpu_count)]
    reserved = [torch.cuda.max_memory_reserved(i) for i in range(gpu_count)]
    return {
        "gpu_process_peak_bytes": gpu.peak, "gpu_process_peak_bytes_by_uuid": dict(gpu.per_gpu.copy()),
        "gpu_allocated_peak_bytes": sum(alloc), "gpu_reserved_peak_bytes": sum(reserved),
        "gpu_allocated_peak_bytes_by_device": alloc, "gpu_reserved_peak_bytes_by_device": reserved,
        "host_process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "cgroup_peak_bytes": cgroup_peak(),
    }


def gpu_device_map(torch, config, count):
    if count == 1:
        return {"": 0}
    # Map every Qwen2 module explicitly; auto-placement could silently offload
    # to CPU or disk. Keep whole decoder blocks contiguous across the two GPUs.
    if config.model_type != "qwen2":
        raise ValueError(f"Two-GPU layer placement requires a Qwen2 checkpoint, got {config.model_type}")
    budgets = []
    for i in range(count):
        free, total = torch.cuda.mem_get_info(i)
        budgets.append(min(free, int(MEMORY_FRACTION * total)) - 512 * 1024**2)
    embedding_bytes = 2 * config.hidden_size * config.vocab_size
    head_device = 0 if config.tie_word_embeddings else 1
    budgets[0] -= embedding_bytes
    if not config.tie_word_embeddings:
        budgets[1] -= embedding_bytes
    if min(budgets) <= 0:
        raise ValueError("Insufficient GPU memory for the vocabulary modules and CUDA runtime")
    n = config.num_hidden_layers
    split = min(n - 1, max(1, round(n * budgets[0] / sum(budgets))))
    placement = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1,
                 "lm_head": head_device}
    placement.update({f"model.layers.{i}": 0 if i < split else 1 for i in range(n)})
    return placement


class GpuPeak:
    """Poll only this process's GPU memory, including the CUDA context."""
    def __init__(self):
        self.peak = None
        self.per_gpu = {}
        self.stop = threading.Event()
        self.pid = os.getpid()
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i)
                            for i in range(pynvml.nvmlDeviceGetCount())]
            self.source = "NVML compute process usedGpuMemory"
        except Exception:
            self.nvml = None
            self.source = "nvidia-smi compute process used_gpu_memory"
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def sample(self):
        if self.nvml is None:
            cmd = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                   "--format=csv,noheader,nounits"]
            output = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=True)
            values = {}
            for row in output.stdout.splitlines():
                uuid, pid, memory = map(str.strip, row.split(","))
                if int(pid) == self.pid and memory.isdigit():
                    values[uuid] = int(memory) * 1024**2
        else:
            values = {}
            for handle in self.handles:
                try:
                    processes = self.nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                except self.nvml.NVMLError:
                    continue
                for proc in processes:
                    if proc.pid == self.pid and proc.usedGpuMemory is not None and proc.usedGpuMemory < 2**63:
                        uuid = self.nvml.nvmlDeviceGetUUID(handle)
                        values[uuid.decode() if isinstance(uuid, bytes) else uuid] = int(proc.usedGpuMemory)
        if values:
            self.peak = max(self.peak or 0, sum(values.values()))
            for uuid, used in values.items():
                self.per_gpu[uuid] = max(self.per_gpu.get(uuid, 0), used)

    def poll(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception:
                # Some shared machines hide per-process NVML accounting.
                pass
            self.stop.wait(0.2 if self.nvml else 0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        try:
            self.sample()
        except Exception:
            pass
        if self.nvml is not None:
            self.nvml.nvmlShutdown()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF ID or local weights path")
    parser.add_argument("--model-name", help="stable model identifier to store in each row")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--warmup-data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--task", choices=["mcq", "gsm8k"], default="mcq")
    parser.add_argument("--quantization", choices=["auto", "awq", "bnb4"], default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--revision", help="Hugging Face revision when loading a remote model")
    return parser.parse_args()


def main():
    args = arguments()
    start = time.perf_counter()
    rows = read_items(args.dataset, args.task)
    warmup = read_items(args.warmup_data, args.task)
    math_task = args.task == "gsm8k"
    generation_limit = MATH_TOKENS if math_task else 1
    if len(warmup) != WARMUP or {r["qid"] for r in rows} & {r["qid"] for r in warmup}:
        raise ValueError("Provide exactly ten distinct warmup questions outside the measured split")
    if args.limit is not None:
        if not 1 <= args.limit <= len(rows):
            raise ValueError("--limit must be within the dataset size")
        rows = rows[:args.limit]
    name = args.model_name or args.model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")

    done = []
    sessions = []
    if math_task:
        source_file = Path(args.model) / "source.json"
        signature = {
            "schema_version": GSM_SCHEMA, "model": name,
            "model_source": json.loads(source_file.read_text()) if source_file.is_file() else [args.model, args.revision],
            "data_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "warmup_sha256": hashlib.sha256(args.warmup_data.read_bytes()).hexdigest(),
            "rows": len(rows), "max_new_tokens": MATH_TOKENS, "context": CONTEXT,
        }
        collection_id = hashlib.sha256(compact(signature).encode()).hexdigest()
        journal = args.stats.with_name(args.stats.name + ".sessions.json")
        stats_partial = args.stats.with_name(args.stats.name + ".partial")
        if args.out.is_file():
            if not args.stats.exists() and stats_partial.exists():
                pending = json.loads(stats_partial.read_text())
                if pending.get("collection_id") == collection_id and pending.get("questions") == len(rows):
                    stats_partial.replace(args.stats)
            if args.stats.exists() and json.loads(args.stats.read_text()).get("collection_id") == collection_id:
                if len(resume_rows(args.out, rows, name, collection_id)) == len(rows):
                    return
            raise ValueError(f"Refusing to combine completed output from a different run: {args.out}")
        if journal.exists():
            previous = json.loads(journal.read_text())
            if previous.get("collection_id") != collection_id:
                raise ValueError(f"Incompatible recovery journal {journal}")
            sessions = previous["segments"]
        done = resume_rows(partial, rows, name, collection_id)
        if done and (not sessions or done[-1][2] >= len(sessions)):
            raise ValueError("Partial file lacks its matching run journal")
        # If killed after flushing a line but before updating the journal, keep the
        # line and recover at least its measured request latency for that segment.
        for position, (lat, _, segment_id) in enumerate(done):
            prev = sessions[segment_id]
            if position >= prev["rows_at_end"]:
                prev["measured_seconds"] += lat / 1000
                prev["total_seconds"] += lat / 1000
                prev["rows_at_end"] = position + 1
        for old in sessions:
            if old["status"] == "running":
                old["status"] = "interrupted"
        segment = {
            "id": len(sessions), "status": "running", "rows_at_start": len(done), "rows_at_end": len(done),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "warmup_completed": 0,
            "measured_seconds": 0.0, "total_seconds": 0.0,
        }
        sessions.append(segment)
        atomic_json(journal, {"collection_id": collection_id, "segments": sessions})

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    gpu_count = torch.cuda.device_count()
    if gpu_count not in (1, 2):
        raise RuntimeError("Expose one or two GPUs via CUDA_VISIBLE_DEVICES")
    for device in range(gpu_count):
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=device)
    def synchronize():
        for device in range(gpu_count):
            torch.cuda.synchronize(device)

    torch.set_num_threads(4)
    valid_masses = []
    valid_greedy = sum(valid for _, valid, _ in done)
    latencies = [lat for lat, _, _ in done]
    with GpuPeak() as gpu:
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        config = AutoConfig.from_pretrained(args.model, revision=args.revision)
        quantization = getattr(config, "quantization_config", {}) or {}
        if hasattr(quantization, "to_dict"):
            quantization = quantization.to_dict()
        method = quantization.get("quant_method")
        if args.quantization == "awq" and method != "awq":
            raise ValueError("--quantization awq requires an AWQ checkpoint")
        if args.quantization == "bnb4" and not (method == "bitsandbytes" and quantization.get("load_in_4bit", quantization.get("_load_in_4bit", False))):
            raise ValueError("--quantization bnb4 requires a prequantized 4-bit bitsandbytes checkpoint")
        placement = gpu_device_map(torch, config, gpu_count)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, torch_dtype=torch.bfloat16,
            device_map=placement, attn_implementation="sdpa",
        ).eval()
        forward_options = {"use_cache": False}
        parameters = inspect.signature(model.forward).parameters
        if "logits_to_keep" in parameters:
            forward_options["logits_to_keep"] = 1
        elif "num_logits_to_keep" in parameters:
            forward_options["num_logits_to_keep"] = 1

        groups = {}
        if math_task:
            eos = model.generation_config.eos_token_id
            if eos is None:
                eos = tokenizer.eos_token_id
            eos_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
            if not eos_ids or None in eos_ids:
                raise ValueError("GSM8K generation requires an EOS token")
            pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
            generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=MATH_TOKENS,
                                          use_cache=True, eos_token_id=eos_ids, pad_token_id=pad,
                                          bos_token_id=tokenizer.bos_token_id)
        else:
            # Check actual suffix tokenization for every question before scoring.
            probe = tokenizer(render(tokenizer, warmup[0]), add_special_tokens=not bool(tokenizer.chat_template))
            suffix_ids = probe["input_ids"][-3:]
            groups = label_token_ids(tokenizer, suffix_ids)
            if any(not groups[k] for k in string.ascii_uppercase[:max(len(i["options"]) for i in rows + warmup)]):
                raise ValueError("Tokenizer has no single-token representation for a legal option")

        def infer(item):
            # Include prompt formatting, tokenization, transfer, synchronized model
            # inference and the local top-20 response in the single-request timer.
            synchronize()
            t0 = time.perf_counter()
            prompt = render(tokenizer, item)
            encoded = tokenizer(prompt, return_tensors="pt",
                                add_special_tokens=not bool(tokenizer.chat_template))
            n_tokens = encoded.input_ids.shape[-1]
            if n_tokens + generation_limit > CONTEXT:
                raise ValueError(f"{item['qid']}: prompt + {generation_limit} new tokens exceed {CONTEXT}")
            if math_task:
                tracker = GreedyTokenScores()
                output = model.generate(**encoded.to("cuda:0"), generation_config=generation,
                                        use_model_defaults=False, do_sample=False, num_beams=1,
                                        logits_processor=[tracker])
                ids = output[0, n_tokens:].tolist()
                argmax_ids = torch.stack(tracker.argmax_ids).tolist()
                if ids != argmax_ids:
                    raise RuntimeError(f"{item['qid']}: output token IDs differ from the scored greedy argmax sequence")
                logprobs = torch.stack(tracker.values).double().cpu().tolist()
                if len(ids) != len(logprobs):
                    raise ValueError("Generated tokens and confidence scores differ in length")
                text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                mean_logprob = sum(logprobs) / len(logprobs)
                truncated = ids[-1] not in eos_ids
                fields = numeric_token_fields(tokenizer, text, ids, logprobs, truncated)
                response = {"response_text": text, "mean_token_logprob": mean_logprob,
                            "answer_mean_logprob": fields["answer_mean_logprob"],
                            "answer_token_count": fields["answer_token_count"], "output_tokens": len(ids),
                            "finish_reason": "max_new_tokens" if truncated else "eos"}
                payload_bytes = len(compact(response).encode())
                synchronize()
                elapsed = (time.perf_counter() - t0) * 1e3
                return {
                    **item, "model": name, "task": "gsm8k", **fields, "is_correct": fields["pred"] == item["gold"],
                    **response, "conf_raw": math.exp(mean_logprob), "truncated": truncated,
                    "greedy_argmax_verified": True,
                    "generated_token_ids": ids, "generated_token_logprobs": logprobs,
                    "finish_reason": "max_new_tokens" if truncated else "eos",
                    "latency_ms": elapsed, "prompt_tokens": n_tokens, "output_tokens": len(ids),
                    "request_bytes": len(prompt.encode()), "response_bytes": payload_bytes,
                    "generated_text_bytes": len(text.encode()),
                }
            if encoded.input_ids[0, -3:].tolist() != suffix_ids:
                raise ValueError("Assistant prefix tokenization differs between questions")
            output = model(**encoded.to("cuda:0"), **forward_options)
            logprobs = output.logits[0, -1].float().log_softmax(dim=-1)
            best = logprobs.topk(TOP_K)
            ids = best.indices.tolist()
            scores = best.values.tolist()
            tokens = tokenizer.batch_decode([[idx] for idx in ids], skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
            top_tokens = [dict(token_id=idx, token=token, logprob=score)
                          for idx, token, score in zip(ids, tokens, scores)]
            labels = string.ascii_uppercase[:len(item["options"])]
            logs, mass, probs, valid_mass = exact_choice_scores(torch, logprobs, labels, groups)
            raw_label = next((letter for letter in labels if ids[0] in groups[letter]), None)
            response = {"generated_token": tokens[0], "top_logprobs": top_tokens, "choice_log_mass": logs}
            payload_bytes = len(compact(response).encode())
            synchronize()
            elapsed = (time.perf_counter() - t0) * 1e3
            pred = max(probs, key=probs.get)
            return {
                **item, "model": name, "task": "mcq", "pred": pred, "is_correct": pred == item["gold"],
                "choice_probs": probs, "choice_mass": mass, "valid_option_mass": valid_mass,
                "raw_greedy_label": raw_label, "raw_format_valid": raw_label is not None,
                "conf_raw": probs[pred], "entropy": -sum(p * math.log(p) for p in probs.values() if p),
                **response, "greedy_token_id": ids[0], "latency_ms": elapsed,
                "prompt_tokens": n_tokens, "output_tokens": 1,
                "request_bytes": len(prompt.encode()), "response_bytes": payload_bytes,
                "generated_text_bytes": len(tokens[0].encode()),
            }

        def checkpoint(measured_start=None):
            if math_task:
                now = time.perf_counter()
                segment.update(total_seconds=now-start, rows_at_end=len(latencies),
                               measured_seconds=now-measured_start if measured_start is not None else 0.0)
                segment.update(observed_peaks(torch, gpu, gpu_count))
                atomic_json(journal, {"collection_id": collection_id, "segments": sessions})

        with torch.inference_mode():
            for row in warmup:
                infer(row)
                if math_task:
                    segment["warmup_completed"] += 1
                    checkpoint()
            measured_start = time.perf_counter()
            with partial.open("a" if math_task else "w", encoding="utf-8") as stream:
                for row in rows[len(done):]:
                    trace = infer(row)
                    if math_task:
                        trace.update(schema_version=GSM_SCHEMA, collection_id=collection_id, segment_id=segment["id"])
                        valid_greedy += trace["parse_valid"]
                    else:
                        valid_masses.append(trace["valid_option_mass"])
                        valid_greedy += trace["raw_format_valid"]
                    latencies.append(trace["latency_ms"])
                    stream.write(compact(trace) + "\n")
                    stream.flush()
                    checkpoint(measured_start)
            measured_seconds = time.perf_counter() - measured_start
            if math_task:
                segment["status"] = "complete"
                checkpoint(measured_start)
        gpu_allocated = [torch.cuda.max_memory_allocated(i) for i in range(gpu_count)]
        gpu_reserved = [torch.cuda.max_memory_reserved(i) for i in range(gpu_count)]

    source_file = Path(args.model) / "source.json"
    local_source = json.loads(source_file.read_text()) if source_file.is_file() else {}
    stats = {
        "model": name, "model_source": args.model, "revision": args.revision,
        "resolved_commit": local_source.get("revision") or getattr(model.config, "_commit_hash", None),
        "backend": "transformers", "dtype": "bfloat16", "attention": "sdpa",
        "quantization_config": quantization, "device_map": placement,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0), "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "batch_size": 1, "max_model_len": CONTEXT, "max_tokens": generation_limit, "logprobs": None if math_task else TOP_K,
        "omp_num_threads": os.environ["OMP_NUM_THREADS"],
        "tokenizers_parallelism": os.environ["TOKENIZERS_PARALLELISM"],
        "gpu_memory_utilization": MEMORY_FRACTION, "gpu_limit_scope": "PyTorch CUDA allocator",
        "warmup_questions": WARMUP, "warmup_qids": [item["qid"] for item in warmup],
        "dataset": str(args.dataset), "questions": len(rows), "task": args.task,
        "request_bytes_scope": "rendered prompt in UTF-8",
        "median_latency_ms": statistics.median(latencies),
        "gpu_process_peak_bytes": gpu.peak, "gpu_process_peak_source": gpu.source if gpu.peak else None,
        "gpu_process_peak_bytes_by_uuid": gpu.per_gpu,
        "gpu_allocated_peak_bytes": sum(gpu_allocated), "gpu_reserved_peak_bytes": sum(gpu_reserved),
        "gpu_allocated_peak_bytes_by_device": gpu_allocated, "gpu_reserved_peak_bytes_by_device": gpu_reserved,
        "host_process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "measured_seconds": measured_seconds, "total_seconds": time.perf_counter() - start,
    }
    if math_task:
        segment.update(observed_peaks(torch, gpu, gpu_count))
        segment["total_seconds"] = time.perf_counter() - start
        atomic_json(journal, {"collection_id": collection_id, "segments": sessions})
        # Per-physical-card peaks use UUIDs so restarts on different GPUs stay distinguishable.
        by_uuid = {}
        for record in sessions:
            for uuid, value in record.get("gpu_process_peak_bytes_by_uuid", {}).items():
                by_uuid[uuid] = max(by_uuid.get(uuid, 0), value)
        for key in ("gpu_process_peak_bytes", "gpu_allocated_peak_bytes", "gpu_reserved_peak_bytes",
                    "host_process_peak_rss_bytes", "cgroup_peak_bytes"):
            stats[key] = max((record[key] for record in sessions if record.get(key) is not None), default=None)
        stats.update(schema_version=GSM_SCHEMA, collection_id=collection_id, collection_signature=signature,
                     segments=sessions, gpu_process_peak_bytes_by_uuid=by_uuid,
                     measured_seconds=sum(r["measured_seconds"] for r in sessions),
                     total_seconds=sum(r["total_seconds"] for r in sessions))
        stats.update(parse_valid_count=valid_greedy, greedy=True, eos_token_ids=eos_ids,
                     decoding={"use_model_defaults": False, "do_sample": False, "num_beams": 1,
                               "verification": "generated IDs equal all processed-score argmax IDs for each request"},
                     answer_rule="last explicit hash, boxed or named answer marker, otherwise a terminal conclusion with one unambiguous numeric quantity",
                     confidence_rule="exp(mean logprob of every generated token, including EOS if generated)",
                     response_bytes_scope="compact UTF-8 JSON of response_text, mean_token_logprob, answer_mean_logprob, answer_token_count, output_tokens and finish_reason")
    else:
        stats.update(assistant_prefill=ASSISTANT_PREFILL, label_token_ids=groups,
                     raw_format_valid_count=valid_greedy, mean_valid_option_mass=statistics.mean(valid_masses),
                     answer_rule="full-vocabulary mass of bare uppercase letter or one ASCII space then letter, normalized over legal choices",
                     response_bytes_scope="compact UTF-8 JSON of generated_token, top_logprobs and choice_log_mass")
    stats_partial = args.stats.with_name(args.stats.name + ".partial")
    stats_partial.write_text(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    partial.replace(args.out)
    stats_partial.replace(args.stats)
    print(compact(stats), flush=True)


if __name__ == "__main__":
    main()
