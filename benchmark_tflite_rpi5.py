from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_ROOT = SCRIPT_DIR / "tflite_models" / "tflite"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "rpi5_tflite_benchmarks"
DEFAULT_WARMUP_ITERS = 10
DEFAULT_MEASURE_ITERS = 100
DEFAULT_NUM_THREADS = 4


def load_tflite_interpreter(model_path: Path, num_threads: int) -> Any:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        try:
            from tensorflow.lite import Interpreter  # type: ignore
        except ImportError as exc:
            raise SystemExit(
                "Missing TFLite runtime. Install `tflite-runtime` on Raspberry Pi 5, or use TensorFlow's lite Interpreter."
            ) from exc

    return Interpreter(model_path=str(model_path), num_threads=num_threads)


def read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_group_models(models_root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for group_dir in sorted([path for path in models_root.iterdir() if path.is_dir()]):
        for model_dir in sorted([path for path in group_dir.iterdir() if path.is_dir()]):
            metadata = read_json_file(model_dir / "metadata.json")
            tflite_files = sorted(
                file_path
                for file_path in model_dir.glob("*.tflite")
                if file_path.is_file() and file_path.parent == model_dir
            )

            for tflite_file in tflite_files:
                items.append(
                    {
                        "group": group_dir.name,
                        "model_dir": model_dir,
                        "model_name": metadata.get("model", model_dir.name),
                        "source": metadata.get("source", model_dir.name),
                        "tflite_path": tflite_file,
                    }
                )

    return items


def build_input_data(input_details: dict[str, Any]) -> np.ndarray:
    input_shape = tuple(int(dimension) for dimension in input_details["shape"])
    input_dtype = input_details["dtype"]

    if input_dtype in (np.float32, np.float16):
        return np.random.random_sample(input_shape).astype(input_dtype)

    if np.issubdtype(input_dtype, np.integer):
        info = np.iinfo(input_dtype)
        return np.random.randint(info.min, info.max, size=input_shape, dtype=input_dtype)

    return np.random.random_sample(input_shape).astype(np.float32)


def synchronize_if_needed() -> None:
    return


def benchmark_tflite_model(model_path: Path, warmup_iters: int, measure_iters: int, num_threads: int) -> dict[str, Any]:
    interpreter = load_tflite_interpreter(model_path, num_threads=num_threads)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    input_data = build_input_data(input_details)
    input_index = input_details["index"]

    for _ in range(warmup_iters):
        interpreter.set_tensor(input_index, input_data)
        interpreter.invoke()

    iteration_times_ms: list[float] = []
    for _ in range(measure_iters):
        start_time = time.perf_counter()
        interpreter.set_tensor(input_index, input_data)
        interpreter.invoke()
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        iteration_times_ms.append(elapsed_ms)

    batch_size = int(input_details["shape"][0]) if int(input_details["shape"][0]) > 0 else 1
    avg_batch_ms = statistics.mean(iteration_times_ms)
    min_batch_ms = min(iteration_times_ms)
    max_batch_ms = max(iteration_times_ms)
    p50_batch_ms = statistics.median(iteration_times_ms)
    p90_batch_ms = float(np.percentile(iteration_times_ms, 90))
    avg_image_ms = avg_batch_ms / batch_size

    return {
        "model_path": str(model_path),
        "input_shape": list(input_details["shape"]),
        "input_dtype": str(input_details["dtype"]),
        "output_shapes": [list(detail["shape"]) for detail in output_details],
        "batch_size": batch_size,
        "warmup_iters": warmup_iters,
        "measure_iters": measure_iters,
        "avg_batch_ms": avg_batch_ms,
        "avg_image_ms": avg_image_ms,
        "min_batch_ms": min_batch_ms,
        "max_batch_ms": max_batch_ms,
        "p50_batch_ms": p50_batch_ms,
        "p90_batch_ms": p90_batch_ms,
        "iteration_times_ms": iteration_times_ms,
    }


def print_header() -> None:
    print(
        f"{'Group':<14} {'Model':<22} {'File':<16} {'Batch':>5} {'Avg(ms)':>10} {'Image(ms)':>10}"
        f" {'P50(ms)':>10} {'P90(ms)':>10} {'Min(ms)':>10} {'Max(ms)':>10}"
    )
    print("-" * 122)


def print_row(group: str, model_name: str, file_name: str, result: dict[str, Any]) -> None:
    print(
        f"{group:<14} {model_name:<22} {file_name:<16} {result['batch_size']:>5}"
        f" {result['avg_batch_ms']:>10.3f} {result['avg_image_ms']:>10.3f}"
        f" {result['p50_batch_ms']:>10.3f} {result['p90_batch_ms']:>10.3f}"
        f" {result['min_batch_ms']:>10.3f} {result['max_batch_ms']:>10.3f}"
    )


@dataclass
class BenchmarkRecord:
    group: str
    model_name: str
    source: str
    file_name: str
    model_path: str
    input_shape: list[int]
    input_dtype: str
    batch_size: int
    warmup_iters: int
    measure_iters: int
    avg_batch_ms: float
    avg_image_ms: float
    min_batch_ms: float
    max_batch_ms: float
    p50_batch_ms: float
    p90_batch_ms: float


def make_output_dir(output_root: Path, use_timestamp: bool) -> Path:
    if use_timestamp:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return output_root / stamp
    return output_root / "latest"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark exported TFLite models for Raspberry Pi 5.")
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT, help="Root folder containing exported TFLite groups.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Folder where benchmark results are saved.")
    parser.add_argument("--warmup-iters", type=int, default=DEFAULT_WARMUP_ITERS, help="Number of warmup iterations.")
    parser.add_argument("--measure-iters", type=int, default=DEFAULT_MEASURE_ITERS, help="Number of timed iterations.")
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS, help="TFLite thread count.")
    parser.add_argument("--timestamped-output", action="store_true", help="Save results into a timestamped subfolder.")
    args = parser.parse_args()

    if not args.models_root.exists():
        raise SystemExit(f"Models root not found: {args.models_root}")

    output_dir = make_output_dir(args.output_root, args.timestamped_output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_items = read_group_models(args.models_root)
    if not model_items:
        raise SystemExit(f"No TFLite models found under {args.models_root}")

    print_header()
    records: list[BenchmarkRecord] = []

    for item in model_items:
        result = benchmark_tflite_model(
            item["tflite_path"],
            warmup_iters=args.warmup_iters,
            measure_iters=args.measure_iters,
            num_threads=args.num_threads,
        )

        file_name = item["tflite_path"].name
        print_row(item["group"], item["model_name"], file_name, result)

        records.append(
            BenchmarkRecord(
                group=item["group"],
                model_name=item["model_name"],
                source=item["source"],
                file_name=file_name,
                model_path=str(item["tflite_path"]),
                input_shape=result["input_shape"],
                input_dtype=result["input_dtype"],
                batch_size=result["batch_size"],
                warmup_iters=args.warmup_iters,
                measure_iters=args.measure_iters,
                avg_batch_ms=result["avg_batch_ms"],
                avg_image_ms=result["avg_image_ms"],
                min_batch_ms=result["min_batch_ms"],
                max_batch_ms=result["max_batch_ms"],
                p50_batch_ms=result["p50_batch_ms"],
                p90_batch_ms=result["p90_batch_ms"],
            )
        )

    csv_path = output_dir / "rpi5_tflite_benchmark_results.csv"
    json_path = output_dir / "rpi5_tflite_benchmark_results.json"

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))

    json_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "models_root": str(args.models_root),
        "output_dir": str(output_dir),
        "num_threads": args.num_threads,
        "warmup_iters": args.warmup_iters,
        "measure_iters": args.measure_iters,
        "records": [asdict(record) for record in records],
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    print()
    print(f"Saved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()