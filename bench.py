#!/usr/bin/env python3
"""
ollama-pi-bench: Lightweight benchmark for local Ollama models on Raspberry Pi
and low-power Linux boards. Uses only the Python standard library.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_HOST = "http://127.0.0.1:11434"

PROMPTS = [
    (
        "qa",
        "In two short sentences, explain why MQTT uses a publish-subscribe model instead of HTTP polling.",
    ),
    (
        "json",
        'Extract the device and state into valid JSON with keys "device" and "action" only. Text: "Turn off the hallway relay."',
    ),
    (
        "code",
        "Write a 5-line Python function that reads CPU temperature from /sys/class/thermal/thermal_zone0/temp in Celsius.",
    ),
]


def http_json(url, payload=None, timeout=180):
    headers = {"Content-Type": "application/json"}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_installed_models(host):
    data = http_json(f"{host}/api/tags", timeout=15)
    models = []
    for item in data.get("models", []):
        name = item.get("name")
        size_gb = round(item.get("size", 0) / (1024 ** 3), 2)
        if name:
            models.append((name, size_gb))
    return models


def read_cpu_temp():
    thermal_path = "/sys/class/thermal/thermal_zone0/temp"
    try:
        with open(thermal_path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        return f"{int(raw) / 1000.0:.1f}C"
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["vcgencmd", "measure_temp"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        if "=" in out:
            return out.split("=", 1)[1].replace("'", "")
    except Exception:
        pass

    return "n/a"


def read_mem_available_mb():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024)
    except Exception:
        pass
    return None


def detect_board():
    model_file = "/proc/device-tree/model"
    try:
        with open(model_file, "rb") as f:
            return f.read().decode("utf-8", errors="ignore").strip("\x00\n ")
    except Exception:
        return f"{platform.system()} {platform.machine()}"


def run_prompt(host, model, prompt, timeout):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 128,
        },
    }
    t0 = time.perf_counter()
    res = http_json(f"{host}/api/generate", payload=payload, timeout=timeout)
    wall_s = time.perf_counter() - t0

    eval_count = res.get("eval_count", 0)
    eval_duration_ns = res.get("eval_duration", 0)
    prompt_eval_ns = res.get("prompt_eval_duration", 0)
    load_ns = res.get("load_duration", 0)

    gen_tps = (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns > 0 else 0.0
    ttft_ms = (load_ns + prompt_eval_ns) / 1e6

    return {
        "tokens": eval_count,
        "gen_tps": gen_tps,
        "ttft_ms": ttft_ms,
        "wall_s": wall_s,
        "response": res.get("response", "").strip(),
    }


def check_json_valid(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        obj = json.loads(cleaned)
        return isinstance(obj, dict) and "device" in obj and "action" in obj
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark local Ollama models on Raspberry Pi and edge Linux boards."
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", DEFAULT_HOST),
        help="Ollama server URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        help="Specific model tags to test (default: all locally pulled models)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=240,
        help="Per-prompt HTTP timeout in seconds (default: 240)",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run a 1-token warmup call before timing each model",
    )
    parser.add_argument(
        "--save",
        metavar="PATH",
        help="Optional path to save the Markdown report",
    )
    args = parser.parse_args()

    host = args.host.rstrip("/")

    try:
        installed = get_installed_models(host)
    except urllib.error.URLError as exc:
        print(f"Could not reach Ollama at {host}: {exc}", file=sys.stderr)
        print("Make sure `ollama serve` is running.", file=sys.stderr)
        sys.exit(1)

    if not installed:
        print("No local models found. Pull one first, e.g.: ollama pull qwen2.5:1.5b")
        sys.exit(1)

    size_map = dict(installed)
    if args.models:
        targets = [(m, size_map.get(m, 0.0)) for m in args.models]
    else:
        targets = installed

    board = detect_board()
    mem_before = read_mem_available_mb()
    temp_before = read_cpu_temp()

    print(f"Board: {board}")
    print(f"Host:  {host}")
    if mem_before is not None:
        print(f"Free RAM before run: {mem_before} MB | Temp: {temp_before}")
    print(f"Testing {len(targets)} model(s)...\n")

    rows = []
    for model, size_gb in targets:
        print(f"-> {model} ({size_gb:.2f} GB)" if size_gb else f"-> {model}")

        if args.warmup:
            try:
                http_json(
                    f"{host}/api/generate",
                    {"model": model, "prompt": "hi", "stream": False, "options": {"num_predict": 1}},
                    timeout=args.timeout,
                )
            except Exception as exc:
                print(f"   warmup failed: {exc}")
                continue

        tps_list = []
        ttft_list = []
        json_ok = False
        failed = False

        for label, prompt in PROMPTS:
            try:
                out = run_prompt(host, model, prompt, args.timeout)
                tps_list.append(out["gen_tps"])
                ttft_list.append(out["ttft_ms"])
                if label == "json":
                    json_ok = check_json_valid(out["response"])
                print(
                    f"   [{label}] {out['gen_tps']:.2f} tok/s | "
                    f"load+prefill {out['ttft_ms']:.0f} ms | {out['tokens']} tok"
                )
            except Exception as exc:
                print(f"   [{label}] error: {exc}")
                failed = True
                break

        if failed or not tps_list:
            continue

        avg_tps = sum(tps_list) / len(tps_list)
        avg_ttft = sum(ttft_list) / len(ttft_list)
        temp_now = read_cpu_temp()
        mem_now = read_mem_available_mb()

        rows.append(
            {
                "model": model,
                "size": f"{size_gb:.2f} GB" if size_gb else "n/a",
                "tps": f"{avg_tps:.2f}",
                "ttft": f"{avg_ttft:.0f} ms",
                "json": "pass" if json_ok else "fail",
                "temp": temp_now,
                "free_ram": f"{mem_now} MB" if mem_now is not None else "n/a",
            }
        )

    if not rows:
        print("\nNo benchmark runs completed.")
        sys.exit(1)

    lines = [
        f"### Ollama Edge Benchmark — {board}",
        "",
        "| Model | Disk Size | Gen Speed (tok/s) | Load + Prefill | Strict JSON | Temp | Free RAM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model']}` | {r['size']} | **{r['tps']}** | {r['ttft']} | {r['json']} | {r['temp']} | {r['free_ram']} |"
        )

    report = "\n".join(lines)
    print("\n" + report + "\n")

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"Saved report to {args.save}")


if __name__ == "__main__":
    main()
