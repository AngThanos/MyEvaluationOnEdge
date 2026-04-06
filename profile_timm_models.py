from __future__ import annotations

import re
import sys
import time
import types
from pathlib import Path
from typing import Callable

import torch

try:
    import timm
except ImportError as exc:  # pragma: no cover - runtime dependency guard
    raise SystemExit("Missing dependency: timm. Install it with `pip install timm`.") from exc

try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_LIST_PATH = SCRIPT_DIR / "model_list.txt"
BATCH_SIZE = 32
NUM_WARMUP_ITERS = 10
NUM_MEASURE_ITERS = 100
INPUT_SHAPE = (3, 224, 224)
FUSIONNET_MODEL_NAMES = ["FusionNet-Ti", "FusionNet-B"]
LOCAL_CHECKPOINTS = {
    "mobileformer_96m": SCRIPT_DIR / "MobileFormer-96M_CCMT_fold0",
    "sepvit_lite": SCRIPT_DIR / "SepViT-Lite_CCMT_fold2",
}
DEFAULT_MODEL_GROUPS = [
    (
        "Group small",
        [
            "mobileformer_96m",
            "GhostNet-100",
            "RepGhost-100",
            "MobileViT-XXS",
            "edgenext_x_small",
            "sepvit_lite",
            "FusionNet-Ti",
        ],
    ),
    (
        "Group medium",
        [
            "SwiftFormer-S",
            "edgenext_small",
            "CoaT-Lite-Ti",
            "MobileViT-S",
            "Mixer-B32",
            "ResNeXt50-32x4d",
            "gMLP-S",
            "Swin-Ti",
            "FusionNet-B",
        ],
    ),
]


def read_model_names(path: Path) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()

    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        names.append(name)

    return names


def read_model_groups(path: Path) -> list[tuple[str, list[str]]]:
    groups: list[tuple[str, list[str]]] = []
    current_group_name: str | None = None
    current_models: list[str] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        is_group_header = stripped.endswith(":") and len(stripped.split()) <= 3
        if is_group_header:
            if current_group_name is not None:
                groups.append((current_group_name, current_models))
            current_group_name = stripped[:-1].strip()
            current_models = []
            continue

        current_models.append(stripped)

    if current_group_name is not None:
        groups.append((current_group_name, current_models))

    return groups


def import_fusionnet_builders() -> dict[str, object]:
    # The fusionnet modules use absolute imports with the "src" package prefix.
    # Create a runtime alias so local "models" can satisfy those imports.
    if "src" not in sys.modules:
        import models

        src_module = types.ModuleType("src")
        src_module.models = models
        sys.modules["src"] = src_module
        sys.modules["src.models"] = models

    from models.fusionnet.variants import fusionnet_b, fusionnet_ti

    return {
        "FusionNet-Ti": fusionnet_ti,
        "FusionNet-B": fusionnet_b,
    }


def import_mobileformer_builders() -> dict[str, Callable[..., torch.nn.Module]]:
    from MobileFormer.mobile_former import mobile_former_96m

    return {
        "mobileformer_96m": mobile_former_96m,
    }


def import_sepvit_builders() -> dict[str, Callable[..., torch.nn.Module]]:
    sepvit_classification = SCRIPT_DIR / "SepViT" / "classification"
    sepvit_path = str(sepvit_classification)
    if sepvit_path not in sys.path:
        sys.path.insert(0, sepvit_path)

    from sepvit import SepViT_Lite

    return {
        "sepvit_lite": SepViT_Lite,
    }


def build_local_model(model_name: str) -> tuple[torch.nn.Module, str] | None:
    normalized_name = normalize_name(model_name)

    try:
        fusionnet_builders = import_fusionnet_builders()
    except Exception:
        fusionnet_builders = {}

    try:
        mobileformer_builders = import_mobileformer_builders()
    except Exception:
        mobileformer_builders = {}

    try:
        sepvit_builders = import_sepvit_builders()
    except Exception:
        sepvit_builders = {}

    local_builders: dict[str, Callable[..., torch.nn.Module]] = {
        "fusionnet_ti": fusionnet_builders.get("FusionNet-Ti"),
        "fusionnet_b": fusionnet_builders.get("FusionNet-B"),
        "mobileformer_96m": mobileformer_builders.get("mobileformer_96m"),
        "sepvit_lite": sepvit_builders.get("sepvit_lite"),
    }
    local_builders = {key: value for key, value in local_builders.items() if value is not None}

    if normalized_name not in local_builders:
        return None

    if normalized_name in {"fusionnet_ti", "fusionnet_b"}:
        model = local_builders[normalized_name](3, 2)
    else:
        model = local_builders[normalized_name](pretrained=False, num_classes=2)
    source_name = "local"

    ckpt_path = LOCAL_CHECKPOINTS.get(normalized_name)
    if ckpt_path is not None and ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("model_state_dict")
            if isinstance(state_dict, dict):
                current_state = model.state_dict()
                compatible_state = {
                    key: value
                    for key, value in state_dict.items()
                    if key in current_state and hasattr(value, "shape") and value.shape == current_state[key].shape
                }
                model.load_state_dict(compatible_state, strict=False)
                source_name = f"local+ckpt:{ckpt_path.name}"

    return model, source_name


def normalize_name(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", name.lower())
    return re.sub(r"_+", "_", normalized).strip("_")


def resolve_timm_name(display_name: str) -> str | None:
    available = set(timm.list_models())

    direct_candidates = [
        display_name,
        display_name.lower(),
        normalize_name(display_name),
        display_name.lower().replace("-", "_"),
        display_name.lower().replace(" ", "_"),
    ]

    for candidate in direct_candidates:
        if candidate in available:
            return candidate

    tokens = re.findall(r"[a-z0-9]+", display_name.lower())
    if not tokens:
        return None

    patterns = [
        "*".join(tokens),
        "*" + "*".join(tokens) + "*",
        "*" + tokens[0] + "*" + tokens[-1] + "*",
    ]

    for pattern in patterns:
        matches = timm.list_models(pattern)
        if matches:
            return matches[0]

    return None


def build_input_tensor(model: torch.nn.Module) -> torch.Tensor:
    device = next(model.parameters()).device
    channels, height, width = INPUT_SHAPE
    return torch.randn(BATCH_SIZE, channels, height, width, device=device)


def count_params_m(model: torch.nn.Module) -> float:
    return sum(parameter.numel() for parameter in model.parameters()) / 1e6


def count_macs_g(model: torch.nn.Module, example_input: torch.Tensor) -> float | None:
    if thop_profile is None:
        return None

    model.eval()
    with torch.inference_mode():
        macs, _ = thop_profile(model, inputs=(example_input,), verbose=False)
    return macs / 1e9


def model_memory_footprint_mb(model: torch.nn.Module) -> float:
    param_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    return (param_bytes + buffer_bytes) / (1024**2)


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_latency_ms(model: torch.nn.Module, example_input: torch.Tensor) -> tuple[float, float, float]:
    model.eval()
    device = example_input.device

    with torch.inference_mode():
        for _ in range(NUM_WARMUP_ITERS):
            _ = model(example_input)
            synchronize_if_needed(device)

        total_seconds = 0.0
        for _ in range(NUM_MEASURE_ITERS):
            synchronize_if_needed(device)
            start_time = time.perf_counter()
            _ = model(example_input)
            synchronize_if_needed(device)
            total_seconds += time.perf_counter() - start_time

    batch_latency_ms = (total_seconds / NUM_MEASURE_ITERS) * 1000.0
    image_latency_ms = batch_latency_ms / BATCH_SIZE
    total_latency_ms = total_seconds * 1000.0
    return total_latency_ms, batch_latency_ms, image_latency_ms


def print_result_row(
    display_name: str,
    source_name: str,
    params_m: float,
    macs_g: float | None,
    memory_mb: float,
    total_ms: float,
    batch_ms: float,
    image_ms: float,
) -> None:
    macs_text = f"{macs_g:>10.2f}" if macs_g is not None else f"{'N/A':>10}"
    print(
        f"{display_name:<22} {source_name:<30} {params_m:>10.2f} {macs_text} {memory_mb:>11.2f}"
        f" {total_ms:>11.2f} {batch_ms:>11.2f} {image_ms:>11.4f}"
    )


def print_error_row(display_name: str, source_name: str, exc: Exception) -> None:
    print(
        f"{display_name:<22} {source_name:<30} {'ERROR':>10} {'ERROR':>10} {'ERROR':>11}"
        f" {'ERROR':>11} {'ERROR':>11} {'ERROR':>11}"
    )
    print(f"  {exc}")


def print_group_header(group_name: str) -> None:
    print()
    print(group_name)
    print("~" * len(group_name))


def benchmark_model(display_name: str, device: torch.device) -> None:
    local_model_info = build_local_model(display_name)
    if local_model_info is not None:
        try:
            model, source_name = local_model_info
            model = model.to(device)
            example_input = build_input_tensor(model)
            params_m = count_params_m(model)
            macs_g = count_macs_g(model, example_input)
            memory_mb = model_memory_footprint_mb(model)
            total_ms, batch_ms, image_ms = measure_latency_ms(model, example_input)
            print_result_row(display_name, source_name, params_m, macs_g, memory_mb, total_ms, batch_ms, image_ms)
            return
        except Exception as exc:
            print_error_row(display_name, "local", exc)
            return

    timm_name = resolve_timm_name(display_name)
    if timm_name is None:
        print(
            f"{display_name:<22} {'<unresolved>':<30} {'-':>10} {'-':>10} {'-':>11}"
            f" {'-':>11} {'-':>11} {'-':>11}"
        )
        return

    try:
        model = timm.create_model(timm_name, pretrained=False)
        model = model.to(device)
        example_input = build_input_tensor(model)
        params_m = count_params_m(model)
        macs_g = count_macs_g(model, example_input)
        memory_mb = model_memory_footprint_mb(model)
        total_ms, batch_ms, image_ms = measure_latency_ms(model, example_input)
        print_result_row(display_name, timm_name, params_m, macs_g, memory_mb, total_ms, batch_ms, image_ms)
    except Exception as exc:
        print_error_row(display_name, timm_name, exc)


def main() -> None:
    if not MODEL_LIST_PATH.exists():
        raise SystemExit(f"Model list not found: {MODEL_LIST_PATH}")

    grouped_models = read_model_groups(MODEL_LIST_PATH)
    if not grouped_models:
        grouped_models = DEFAULT_MODEL_GROUPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"{'Model':<22} {'Source':<30} {'Params(M)':>10} {'MACs(G)':>10} {'Mem(MB)':>11}"
        f" {'Total(ms)':>11} {'Batch(ms)':>11} {'Image(ms)':>11}"
    )
    print("-" * 128)

    for group_name, model_names in grouped_models:
        print_group_header(group_name)
        for display_name in model_names:
            benchmark_model(display_name, device)


if __name__ == "__main__":
    main()