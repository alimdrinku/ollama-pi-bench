# ollama-pi-bench

A zero-dependency Python benchmark for measuring local [Ollama](https://ollama.com) models on Raspberry Pi and low-power Linux boards.

When running small language models on edge hardware, cloud benchmarks do not tell you much. What actually matters on a Pi is whether a model fits in RAM without swapping to the SD card, how long model loading + prompt prefill takes, and whether the model can still follow a basic JSON schema at `Q4_K_M`.

`bench.py` talks directly to Ollama's local HTTP API using only Python's standard library, reads board thermals and free memory from `/sys` and `/proc`, and prints a Markdown table you can paste straight into notes or issues.

## Quick Start

Make sure Ollama is running and you have at least one model pulled:

```bash
ollama pull qwen2.5:1.5b
python3 bench.py
```

Test specific models only or save the Markdown table directly to a file:

```bash
python3 bench.py --models qwen2.5:1.5b llama3.2:3b --warmup --save results/my-board.md
```

Point at another device on your local network:

```bash
python3 bench.py --host http://192.168.1.50:11434
```
# Benchmark Results

| Device | RAM | Model | Tokens/sec |
|----------|------|----------|------------|
| Raspberry Pi 4 | 4GB | TinyLlama 1.1B | TBD |
| Raspberry Pi 5 | 8GB | Gemma 2B | TBD |
| Jetson Nano | 4GB | TinyLlama 1.1B | TBD |
## What It Measures

Each model is evaluated across three fixed prompts (`temperature=0.1`, `num_predict=128`):

1. **Short QA** — basic reasoning and concise phrasing.
2. **Strict JSON Extraction** — checks whether the model returns clean JSON with expected keys (`device`, `action`) without markdown chatter.
3. **Small Code Snippet** — short Python sysfs readout function.

Reported columns:
* **Gen Speed (`tok/s`)**: Calculated from Ollama's `eval_count / eval_duration`.
* **Load + Prefill**: Combined `load_duration + prompt_eval_duration` (cold starts show up immediately here).
* **Strict JSON**: `pass` only if `json.loads()` succeeds directly or after stripping fenced code blocks.
* **Temp & Free RAM**: Read from `/sys/class/thermal/thermal_zone0/temp` and `/proc/meminfo` right after the model finishes.

## Practical Notes From Edge Testing

* **4 GB boards hit a wall around 3B models:** A `3B` `Q4_K_M` model (~2.0 GB) runs comfortably if the desktop GUI is disabled. Trying to load a `7B` model on 4 GB RAM triggers swap thrashing and drops generation below `1.5 tok/s`.
* **Cold load vs. warm runs:** On microSD storage, initial weight loading can take several seconds. Use `--warmup` if you only want steady-state inference numbers.
* **Active cooling matters:** Sustained generation on a Raspberry Pi 4 or 5 without a heatsink or fan will push SoC temperatures past 75–80 °C and throttle clock speeds mid-run.

## Share Your Board's Numbers

If you run `bench.py` on a Raspberry Pi 4/5, Orange Pi, Jetson, or mini-PC, feel free to open a PR adding your Markdown output under `results/` (see `results/example-rpi4-4gb.md` for the format).

## License

MIT
