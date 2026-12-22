import csv
import hashlib
import json
import re
import statistics as stats
import subprocess
from pathlib import Path

from run_benchmark import MODELS

WORK = Path(__file__).resolve().parent
RAW = WORK / "raw"
ROOT = WORK
MODEL_HASHES = {
    "4b-f16": "860a78636750428e98321e859afbef487a5d31f1545ce261d0f74eed412da173",
    "14b-iq4xs": "17de9ed3ef07ba522531bb309528e2585cc1445dc18d6dd3135386f988031d5a",
}
BENCHMARKS = {(512, 0): "prefill", (0, 128): "decode", (512, 128): "combined"}

def number(pattern, text, convert=float):
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"Missing {pattern}")
    return convert(match.group(1))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_log(path):
    return path.read_text(encoding="utf-8", errors="replace")

def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def summarize_model(key):
    stem, = RAW.glob(f"ppl-*-{key}.log")
    log = read_log(stem)
    measured = read_json(stem.with_suffix(".meta.json"))
    assert measured["exit_code"] == 0
    offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    assert offload and offload[1] == offload[2]
    chunks = number(r"calculating perplexity over (\d+) chunks", log, int)
    ppl = number(r"Final estimate: PPL = ([\d.]+)", log)
    progress = re.findall(r"\[(\d+)\]([\d.]+),", read_log(stem.with_suffix(".out")))
    assert len(progress) == chunks and int(progress[-1][0]) == chunks
    assert float(progress[-1][1]) == ppl
    allocated = {
        name: number(fr"CUDA0 +{name} buffer size =\s*([\d.]+) MiB", log)
        for name in ("model", "KV", "compute")
    }
    samples = {name: [] for name in BENCHMARKS.values()}
    bench_memory = []
    for output in sorted(RAW.glob(f"bench-*-{key}.out")):
        run = read_json(output.with_suffix(".meta.json"))
        assert run["exit_code"] == 0
        bench_memory.append(run)
        runlog = read_log(output.with_suffix(".log"))
        offloaded = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", runlog)
        assert offloaded and all(a == b for a, b in offloaded)
        cases = set()
        for trial in read_json(output):
            name = BENCHMARKS[(trial["n_prompt"], trial["n_gen"])]
            assert trial["n_gpu_layers"] == 99 and len(trial["samples_ns"]) == 5
            assert trial["build_commit"] == "6b4e4bd58"
            samples[name].extend(ns / 1_000_000 for ns in trial["samples_ns"])
            cases.add(name)
        assert len(cases) == len(BENCHMARKS)
    assert len(bench_memory) == 2
    timings = {
        name: {"median_ms": stats.median(values),
               "min_ms": min(values), "max_ms": max(values), "samples_ms": values}
        for name, values in samples.items()
    }
    path = ROOT / MODELS[key]
    digest = sha256(path)
    assert digest == MODEL_HASHES[key]
    return {
        "model_file": path.name, "file_bytes": path.stat().st_size, "sha256": digest,
        "ppl": ppl, "ppl_reported_error": number(r"\+/- ([\d.]+)", log),
        "chunks": chunks, "ctx": 512, "scored_tokens": chunks * (512 - 256 - 1),
        "layers_gpu": int(offload[1]), "ppl_device_allocations_mib": allocated,
        "ppl_memory": measured, "latency": timings, "bench_memory": bench_memory,
    }

def tokenize(model, data):
    run = subprocess.run([
        WORK/"bin"/"llama-tokenize.exe", "-m", ROOT/model, "-f", data,
        "--ids", "--no-escape", "--no-parse-special",
    ], check=True, capture_output=True)
    return json.loads(run.stdout)

def main():
    results = {key: summarize_model(key) for key in MODELS}
    a, b = results.values()
    assert a["chunks"] == b["chunks"] and a["ctx"] == b["ctx"]
    data = WORK / "data" / "wikitext-2-raw" / "wiki.test.raw"
    tokens = [tokenize(model, data) for model in MODELS.values()]
    assert tokens[0] == tokens[1] and len(tokens[0]) // a["ctx"] == a["chunks"]
    token_digest = hashlib.sha256(json.dumps(tokens[0], separators=(",", ":")).encode()).hexdigest()
    (WORK / "summary.json").write_text(
        json.dumps({"data_sha256": sha256(data), "token_ids_sha256": token_digest,
                    "corpus_tokens": len(tokens[0]), "models": results}, indent=2) + "\n",
        encoding="utf-8")
    with (WORK / "qwen3_fixed_memory_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "gguf_bytes", "ppl", "ppl_reported_error", "chunks",
                         "scored_tokens", "ppl_gpu_baseline_mib", "ppl_gpu_total_peak_mib",
                         "ppl_gpu_delta_mib", "ppl_cuda_model_mib", "ppl_cuda_kv_mib",
                         "ppl_cuda_compute_mib", "pp512_median_ms", "tg128_median_ms",
                         "pp512_tg128_median_ms", "tg128_tokens_per_s", "latency_samples_per_test"])
        for key, row in results.items():
            allocation = row["ppl_device_allocations_mib"]
            memory = row["ppl_memory"]
            latency = row["latency"]
            writer.writerow([
                key, row["file_bytes"], row["ppl"], row["ppl_reported_error"], row["chunks"],
                row["scored_tokens"], memory["baseline_mib"], memory["active_peak_mib"],
                memory["estimated_delta_mib"], allocation["model"], allocation["KV"],
                allocation["compute"], latency["prefill"]["median_ms"], latency["decode"]["median_ms"],
                latency["combined"]["median_ms"], 128000 / latency["decode"]["median_ms"],
                len(latency["combined"]["samples_ms"]),
            ])

if __name__ == "__main__":
    main()
