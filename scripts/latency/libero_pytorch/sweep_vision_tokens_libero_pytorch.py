import argparse
import csv
import os
import time
from pathlib import Path

import h5py
import jax
import numpy as np
import torch

from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.training import config as _config


def _parse_resolution_spec(spec: str) -> tuple[int, int]:
    spec = spec.strip().lower()
    if "x" in spec:
        h_str, w_str = spec.split("x", 1)
    else:
        h_str, w_str = spec, spec
    height = int(h_str)
    width = int(w_str)
    if height <= 0 or width <= 0:
        raise ValueError(f"Resolution must be positive, got: {spec}")
    return height, width


def _safe_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "mean": float("nan"),
            "p50": float("nan"),
            "p90": float("nan"),
            "p99": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def load_libero_frames(hdf5_path: str, demo_index: int, max_frames: int | None = None) -> list[dict]:
    frames = []
    with h5py.File(hdf5_path, "r") as f:
        demo_key = f"data/demo_{demo_index}"
        if demo_key not in f:
            raise ValueError(f"Demo key not found: {demo_key}")

        prompt = "turn on the stove and put the moka pot on it demo"
        if "language_instruction" in f["data"].attrs:
            prompt = f["data"].attrs["language_instruction"]
        elif "language_annotations" in f[demo_key].attrs:
            prompt = f[demo_key].attrs["language_annotations"][0]
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")

        obs = f[demo_key]["obs"]
        num_frames = obs["agentview_rgb"].shape[0]
        if max_frames is not None:
            num_frames = min(num_frames, max_frames)

        for i in range(num_frames):
            proprio_state = np.concatenate([obs["ee_pos"][i], obs["ee_ori"][i], obs["gripper_states"][i]])
            frames.append(
                {
                    "observation/image": obs["agentview_rgb"][i],
                    "observation/wrist_image": obs["eye_in_hand_rgb"][i],
                    "observation/state": proprio_state,
                    "prompt": prompt,
                }
            )
    return frames


def _to_model_observation(policy, example: dict):
    device = policy._pytorch_device
    inputs = jax.tree.map(lambda x: x, example)
    inputs = policy._input_transform(inputs)
    inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(device)[None, ...], inputs)
    return _model.Observation.from_dict(inputs)


def _prefix_token_count(policy, example: dict) -> int:
    model = policy._model
    with torch.no_grad():
        observation = _to_model_observation(policy, example)
        images, img_masks, lang_tokens, lang_masks, _ = model._preprocess_observation(observation, train=False)
        prefix_embs, _, _ = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    return int(prefix_embs.shape[1])


def _run_end2end_measurements(policy, frames: list[dict], steps: int) -> list[float]:
    device = policy._pytorch_device
    latencies = []
    for i in range(steps):
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = policy.infer(frames[i % len(frames)])
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


def run_latency_sweep(
    *,
    policy,
    frames: list[dict],
    token_caps: list[int | None],
    warmup_steps: int,
    measure_steps: int,
    repeats: int,
    resolution_label: str,
    resolution_height: int,
    resolution_width: int,
) -> list[dict]:
    if not frames:
        raise ValueError("No frames loaded from dataset.")
    model = policy._model
    results: list[dict] = []

    for cap in token_caps:
        if cap is None:
            model.clear_vision_token_limit()
            cap_label = "full"
        else:
            model.set_vision_token_limit(total=cap)
            cap_label = str(cap)

        e2e_all: list[float] = []

        for _rep in range(repeats):
            for i in range(warmup_steps):
                _ = policy.infer(frames[i % len(frames)])
            e2e_all.extend(_run_end2end_measurements(policy, frames, measure_steps))

        prefix_tokens_observed = _prefix_token_count(policy, frames[0])

        e2e_stats = _safe_stats(e2e_all)

        results.append(
            {
                "resolution": resolution_label,
                "resolution_height": resolution_height,
                "resolution_width": resolution_width,
                "vision_token_cap": cap_label,
                "effective_prefix_tokens": int(prefix_tokens_observed),
                "repeats": repeats,
                "e2e_samples": len(e2e_all),
                "latency_ms_mean": e2e_stats["mean"],
                "latency_ms_p50": e2e_stats["p50"],
                "latency_ms_p90": e2e_stats["p90"],
                "latency_ms_p99": e2e_stats["p99"],
                "latency_ms_std": e2e_stats["std"],
                "latency_ms_min": e2e_stats["min"],
                "latency_ms_max": e2e_stats["max"],
            }
        )

    model.clear_vision_token_limit()
    return results


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "resolution",
        "resolution_height",
        "resolution_width",
        "vision_token_cap",
        "effective_prefix_tokens",
        "repeats",
        "e2e_samples",
        "latency_ms_mean",
        "latency_ms_p50",
        "latency_ms_p90",
        "latency_ms_p99",
        "latency_ms_std",
        "latency_ms_min",
        "latency_ms_max",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def maybe_plot(path: Path, rows: list[dict]):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping PNG plot.")
        return

    by_resolution: dict[str, list[dict]] = {}
    for row in rows:
        by_resolution.setdefault(str(row["resolution"]), []).append(row)

    fig, axis = plt.subplots(1, 1, figsize=(10, 6))

    for resolution, group in by_resolution.items():
        x = np.asarray([float(g["effective_prefix_tokens"]) for g in group], dtype=np.float64)
        order = np.argsort(x)
        x = x[order]
        y = np.asarray([float(g["latency_ms_mean"]) for g in group], dtype=np.float64)[order]
        finite_mask = np.isfinite(y)
        if np.any(finite_mask):
            axis.plot(x[finite_mask], y[finite_mask], marker="o", label=resolution)

    axis.set_xlabel("Effective Prefix Tokens (Vision + Language)")
    axis.set_ylabel("E2E Inference Latency (ms)")
    axis.grid(alpha=0.3)
    if axis.has_data():
        axis.legend(title="Resolution")

    fig.suptitle("LIBERO pi0.5 PyTorch: E2E Latency vs Resolution + Token Cap")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Precise latency sweep for LIBERO pi0.5 PyTorch over vision token caps and image resolutions."
    )
    parser.add_argument("--config-name", default="pi05_libero", help="Training config name.")
    parser.add_argument("--checkpoint-dir", required=True, help="Path to pi0.5 PyTorch checkpoint directory.")
    parser.add_argument("--dataset-path", required=True, help="Path to LIBERO .hdf5 demo dataset.")
    parser.add_argument("--demo-index", type=int, default=0, help="Demo index inside HDF5.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max number of frames to load.")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda, cuda:0, cpu.")
    parser.add_argument(
        "--image-resolutions",
        nargs="*",
        default=None,
        help='Resolution list to sweep, e.g. "224x224 192x192 160x160" or "224 192 160".',
    )
    parser.add_argument("--image-height", type=int, default=224, help="Fallback single resolution height.")
    parser.add_argument("--image-width", type=int, default=224, help="Fallback single resolution width.")
    parser.add_argument(
        "--interpolate-pos-encoding",
        choices=["auto", "on", "off"],
        default="auto",
        help="SigLIP positional interpolation mode when image resolution differs from 224.",
    )
    parser.add_argument(
        "--vision-token-caps",
        type=int,
        nargs="+",
        default=[1536, 1024, 768, 512, 384, 256, 192, 128, 64],
        help="Token caps to sweep (total vision tokens before language tokens).",
    )
    parser.add_argument("--include-full-baseline", action="store_true", help="Include uncapped baseline.")
    parser.add_argument("--warmup-steps", type=int, default=10, help="Warmup steps per (resolution, cap, repeat).")
    parser.add_argument(
        "--measure-steps",
        type=int,
        default=40,
        help="E2E measured steps per (resolution, cap, repeat).",
    )
    parser.add_argument("--repeats", type=int, default=2, help="Repeated runs per setting for robust statistics.")
    parser.add_argument(
        "--csv-out",
        default="scripts/latency/libero_pytorch/vision_token_latency_curve.csv",
        help="Where to write CSV results.",
    )
    parser.add_argument(
        "--plot-out",
        default="scripts/latency/libero_pytorch/vision_token_latency_curve.png",
        help="Where to write unified PNG plot.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(f"Dataset not found: {args.dataset_path}")
    if not os.path.exists(args.checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {args.checkpoint_dir}")
    if args.repeats <= 0:
        raise ValueError(f"--repeats must be > 0, got {args.repeats}")
    if args.measure_steps <= 0:
        raise ValueError(f"--measure-steps must be > 0, got {args.measure_steps}")

    print(f"Loading policy config: {args.config_name}")
    config = _config.get_config(args.config_name)
    policy = policy_config.create_trained_policy(config, args.checkpoint_dir, pytorch_device=args.device)
    if not hasattr(policy._model, "set_vision_token_limit"):
        raise RuntimeError("Loaded model does not support vision token limits.")
    if not hasattr(policy._model, "set_image_resolution"):
        raise RuntimeError("Loaded model does not support image resolution overrides.")

    frames = load_libero_frames(args.dataset_path, args.demo_index, max_frames=args.max_frames)
    if len(frames) == 0:
        raise RuntimeError("No frames loaded from dataset.")
    print(f"Loaded {len(frames)} frames from demo_{args.demo_index}.")

    token_caps: list[int | None] = list(args.vision_token_caps)
    if args.include_full_baseline:
        token_caps = [None, *token_caps]

    if args.image_resolutions is not None and len(args.image_resolutions) > 0:
        resolution_sweep = [_parse_resolution_spec(spec) for spec in args.image_resolutions]
    else:
        resolution_sweep = [(args.image_height, args.image_width)]

    rows: list[dict] = []
    for height, width in resolution_sweep:
        if args.interpolate_pos_encoding == "auto":
            interpolate_pos_encoding = None
        else:
            interpolate_pos_encoding = args.interpolate_pos_encoding == "on"

        policy._model.set_image_resolution(height, width, interpolate_pos_encoding=interpolate_pos_encoding)
        resolution_label = f"{height}x{width}"
        print(
            f"Sweeping resolution={resolution_label}, "
            f"interpolate_pos_encoding={policy._model.interpolate_pos_encoding}"
        )

        rows.extend(
            run_latency_sweep(
                policy=policy,
                frames=frames,
                token_caps=token_caps,
                warmup_steps=args.warmup_steps,
                measure_steps=args.measure_steps,
                repeats=args.repeats,
                resolution_label=resolution_label,
                resolution_height=height,
                resolution_width=width,
            )
        )

    csv_path = Path(args.csv_out)
    write_csv(csv_path, rows)
    maybe_plot(Path(args.plot_out), rows)

    print("\nLatency sweep results:")
    for row in rows:
        print(
            f"res={row['resolution']:>7} | cap={row['vision_token_cap']:>4} | "
            f"tokens={row['effective_prefix_tokens']:>4} | "
            f"e2e_mean={row['latency_ms_mean']:.2f} ms | "
            f"e2e_p99={row['latency_ms_p99']:.2f} ms"
        )
    print(f"\nCSV written to: {csv_path}")


if __name__ == "__main__":
    main()
