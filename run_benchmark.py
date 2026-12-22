import argparse
import csv
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

MODELS = {
    "4b-f16": "Qwen3-4B-Base.f16.gguf",
    "14b-iq4xs": "Qwen3-14B-Base.IQ4_XS.gguf",
}
SMI_FIELDS = "timestamp,memory.used,memory.free,utilization.gpu,temperature.gpu"

def measure(command, prefix):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    started_sampling = time.monotonic()
    sensor = subprocess.Popen(
        ["nvidia-smi", "-i", "0", f"--query-gpu={SMI_FIELDS}",
         "--format=csv,noheader,nounits", "-lms", "100"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )

    def collect():
        for line in sensor.stdout:
            fields = next(csv.reader([line], skipinitialspace=True))
            if len(fields) == 5:
                try:
                    samples.append((time.monotonic(), fields[0], *map(int, fields[1:])))
                except ValueError:
                    continue

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    try:
        time.sleep(3)
        if len(samples) < 5:
            raise RuntimeError("GPU sampling failed before benchmark")
        with prefix.with_suffix(".out").open("wb") as out, prefix.with_suffix(".log").open("wb") as err:
            start = time.monotonic()
            result = subprocess.run(command, stdout=out, stderr=err)
            end = time.monotonic()
        time.sleep(0.4)
    finally:
        sensor.terminate()
        sensor.wait()
        thread.join()
    baseline = [row[2] for row in samples if row[0] < start]
    active = [row[2] for row in samples if start <= row[0] <= end]
    with prefix.with_suffix(".gpu.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s", "phase", "nvidia_timestamp", "used_mib", "free_mib", "util_pct", "temp_c"])
        for stamp, *data in samples:
            phase = "baseline" if stamp < start else "active" if stamp <= end else "cooldown"
            writer.writerow([round(stamp-started_sampling, 4), phase, *data])
    memory = {
        "command": [str(x) for x in command], "exit_code": result.returncode, "wall_s": end-start,
        "baseline_mib": statistics.median(baseline), "baseline_min_mib": min(baseline),
        "baseline_max_mib": max(baseline), "active_peak_mib": max(active),
        "samples_baseline": len(baseline), "samples_active": len(active),
    }
    memory["estimated_delta_mib"] = memory["active_peak_mib"] - memory["baseline_mib"]
    prefix.with_suffix(".meta.json").write_text(json.dumps(memory, indent=2)+"\n", encoding="utf-8")
    print(prefix.name, memory, flush=True)
    result.check_returncode()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--work", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--phase", choices=("smoke", "ppl", "bench"), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    work = args.work.resolve()
    data = work/"data"/"wikitext-2-raw"/"wiki.test.raw"
    benchmark = args.phase == "bench"
    if benchmark:
        sequence = ["4b-f16", "14b-iq4xs", "14b-iq4xs", "4b-f16"]
    else:
        sequence = list(MODELS)
    for index, key in enumerate(sequence, 1):
        common = ["-m", root/MODELS[key], "-dev", "CUDA0", "-ngl", "99",
                  "-b", "512", "-ub", "512", "-t", "8", "-ctk", "f16", "-ctv", "f16"]
        if benchmark:
            binary = "llama-bench.exe"
            settings = ["-fa", "1", "-p", "512", "-n", "128", "-pg", "512,128",
                        "-r", "5", "-o", "json", "--progress", "-v"]
        else:
            binary = "llama-perplexity.exe"
            settings = ["-f", data, "-c", "512", "-fa", "on", "-fit", "off",
                        "-tb", "8", "--ppl-stride", "0", "-lv", "4"]
            if args.phase == "smoke":
                settings += ["--chunks", "3"]
        print(f"Starting {args.phase} {key} (run {index})", flush=True)
        measure([work/"bin"/binary, *common, *settings],
                work/"raw"/f"{args.phase}-{index}-{key}")

if __name__ == "__main__":
    main()
