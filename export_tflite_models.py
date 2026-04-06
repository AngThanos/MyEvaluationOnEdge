from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from profile_timm_models import (
    DEFAULT_MODEL_GROUPS,
    build_local_model,
    normalize_name,
    read_model_groups,
    resolve_timm_name,
)

try:
    import timm
except ImportError as exc:  # pragma: no cover - runtime dependency guard
    raise SystemExit("Missing dependency: timm. Install it with `pip install timm`." ) from exc


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_LIST_PATH = SCRIPT_DIR / "model_list.txt"
OUTPUT_ROOT = SCRIPT_DIR / "tflite_models"
ONNX_ROOT = OUTPUT_ROOT / "onnx"
TFLITE_ROOT = OUTPUT_ROOT / "tflite"


def slugify(value: str) -> str:
    return normalize_name(value)


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def get_model_for_export(display_name: str) -> tuple[torch.nn.Module, str]:
    local_model_info = build_local_model(display_name)
    if local_model_info is not None:
        model, source_name = local_model_info
        return model.eval().cpu(), source_name

    timm_name = resolve_timm_name(display_name)
    if timm_name is None:
        raise ValueError(f"Could not resolve model name: {display_name}")

    model = timm.create_model(timm_name, pretrained=False)
    return model.eval().cpu(), timm_name


def export_to_onnx(model: torch.nn.Module, onnx_path: Path) -> None:
    channels, height, width = 3, 224, 224
    example_input = torch.randn(1, channels, height, width)

    ensure_directory(onnx_path.parent)
    torch.onnx.export(
        model,
        example_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def convert_onnx_to_tflite(onnx_path: Path, output_dir: Path) -> None:
    ensure_directory(output_dir)
    command = [
        sys.executable,
        "-m",
        "onnx2tf",
        "-i",
        str(onnx_path),
        "-o",
        str(output_dir),
        "-tb",
        "flatbuffer_direct",
        "-b",
        "1",
        "-v",
        "error",
    ]
    subprocess.run(command, check=True)


def copy_generated_tflite_files(model_name: str, conversion_dir: Path, destination_dir: Path) -> list[Path]:
    generated_files: list[Path] = []
    base_name = slugify(model_name)

    for source_file in conversion_dir.glob("*.tflite"):
        target_name = source_file.name
        if source_file.name.startswith(base_name):
            target_name = source_file.name
        target_path = destination_dir / target_name
        shutil.copy2(source_file, target_path)
        generated_files.append(target_path)

    return generated_files


def export_group(group_name: str, models: list[str]) -> None:
    print(f"Exporting {group_name}")
    print("-" * (len(group_name) + 10))

    for display_name in models:
        model_slug = slugify(display_name)
        group_slug = slugify(group_name)
        onnx_dir = ONNX_ROOT / group_slug / model_slug
        tflite_dir = TFLITE_ROOT / group_slug / model_slug

        ensure_directory(onnx_dir)
        ensure_directory(tflite_dir)

        try:
            model, source_name = get_model_for_export(display_name)
            onnx_path = onnx_dir / f"{model_slug}.onnx"
            export_to_onnx(model, onnx_path)

            conversion_dir = tflite_dir / "onnx2tf"
            ensure_directory(conversion_dir)
            convert_onnx_to_tflite(onnx_path, conversion_dir)
            generated = copy_generated_tflite_files(display_name, conversion_dir, tflite_dir)

            metadata = {
                "model": display_name,
                "source": source_name,
                "onnx": str(onnx_path.relative_to(OUTPUT_ROOT)),
                "tflite_files": [str(path.relative_to(OUTPUT_ROOT)) for path in generated],
            }
            (tflite_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            print(f"  {display_name}: saved {len(generated)} tflite file(s)")
        except Exception as exc:
            print(f"  {display_name}: FAILED -> {exc}")


def main() -> None:
    ensure_directory(OUTPUT_ROOT)
    ensure_directory(ONNX_ROOT)
    ensure_directory(TFLITE_ROOT)

    grouped_models = read_model_groups(MODEL_LIST_PATH)
    if not grouped_models:
        grouped_models = DEFAULT_MODEL_GROUPS

    for group_name, models in grouped_models:
        export_group(group_name, models)


if __name__ == "__main__":
    main()