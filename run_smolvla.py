"""Run the pretrained SmolVLA base model on one recorded robot episode.

For a few moments in the episode, the model gets what the robot saw (two camera
images, six joint positions, the task as text) and predicts the next 50 actions.
Those predictions are compared with the actions the human operator recorded.

Nothing is trained or fine-tuned here. All output goes to results/.
"""

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

MODEL_ID = "lerobot/smolvla_base"
DATASET_ID = "lerobot/svla_so101_pickplace"

# The model expects generic camera names, so the dataset's names are mapped to them.
# The third camera slot stays empty.
CAMERA_MAP = {
    "observation.images.up": "observation.images.camera1",
    "observation.images.side": "observation.images.camera2",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--instruction", type=str, default=None)
    parser.add_argument("--samples", type=int, default=5, help="moments of the episode to predict from")
    parser.add_argument("--seed", type=int, default=0, help="SmolVLA starts each prediction from random noise")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("results"))
    return parser.parse_args()


def load_model(device, dataset_stats):
    # float32 throughout: older GPUs have no native bfloat16 support.
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to(device=device, dtype=torch.float32).eval()

    # Joint values are normalised with this dataset's own mean and standard deviation.
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": CAMERA_MAP},
            "normalizer_processor": {"stats": dataset_stats},
        },
        postprocessor_overrides={"unnormalizer_processor": {"stats": dataset_stats}},
    )
    return policy, preprocess, postprocess


def predict(policy, preprocess, postprocess, frame, device):
    """Return the predicted actions (steps x joints) and the seconds the model took."""
    observation = {k: v for k, v in frame.items() if k.startswith("observation.") and not k.endswith("_is_pad")}
    batch = preprocess({**observation, "task": frame["task"]})
    policy.reset()

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        chunk = policy.predict_action_chunk(batch)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    return postprocess(chunk)[0].float().cpu(), seconds


def plot_chunk(predicted, recorded, state, joint_names, title, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, layout="constrained")
    for joint, ax in enumerate(axes.flat):
        ax.plot(recorded[:, joint], label="recorded by the operator", color="black")
        ax.plot(predicted[:, joint], label="predicted by SmolVLA", color="tab:orange")
        ax.axhline(state[joint], label="position at the start", color="grey", linestyle=":")
        ax.set_title(joint_names[joint])
    for ax in axes[1]:
        ax.set_xlabel("step")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    dataset = LeRobotDataset(DATASET_ID, episodes=[args.episode], video_backend="pyav")
    policy, preprocess, postprocess = load_model(args.device, dataset.meta.stats)

    horizon = policy.config.chunk_size
    joint_names = dataset.meta.features["action"]["names"]
    actions = torch.stack([torch.as_tensor(a) for a in dataset.hf_dataset["action"]])
    if len(actions) <= horizon:
        raise SystemExit(f"Episode {args.episode} has {len(actions)} frames, {horizon + 1} or more are needed.")

    # Evenly spaced start frames that all leave room for a full chunk.
    starts = torch.linspace(0, len(actions) - horizon, args.samples).long().tolist()

    # The first call includes one-off setup cost, so it is run once and not measured.
    predict(policy, preprocess, postprocess, dataset[starts[0]], args.device)
    torch.manual_seed(args.seed)

    samples = []
    for start in starts:
        frame = dataset[start]
        if args.instruction is not None:
            frame["task"] = args.instruction
        predicted, seconds = predict(policy, preprocess, postprocess, frame, args.device)
        recorded = actions[start : start + horizon]
        state = frame["observation.state"]

        # Baseline: a robot that does not move at all from its current position.
        samples.append(
            {
                "frame": start,
                "seconds": round(seconds, 3),
                "model_error": round((predicted - recorded).abs().mean().item(), 2),
                "stand_still_error": round((state - recorded).abs().mean().item(), 2),
                "first_predicted_action": [round(v, 2) for v in predicted[0].tolist()],
                "first_recorded_action": [round(v, 2) for v in recorded[0].tolist()],
            }
        )
        print(json.dumps(samples[-1]))
        plot_chunk(
            predicted,
            recorded,
            state,
            joint_names,
            f'Episode {args.episode}, frame {start}: "{frame["task"]}"',
            args.out / f"frame_{start:04d}.png",
        )

    on_gpu = args.device.startswith("cuda")
    summary = {
        "model": MODEL_ID,
        "dataset": DATASET_ID,
        "episode": args.episode,
        "task": frame["task"],
        "seed": args.seed,
        "parameters_million": round(sum(p.numel() for p in policy.parameters()) / 1e6, 1),
        "predicted_chunk_shape": list(predicted.shape),
        "joint_names": joint_names,
        "mean_seconds_per_chunk": round(sum(s["seconds"] for s in samples) / len(samples), 3),
        "mean_model_error": round(sum(s["model_error"] for s in samples) / len(samples), 2),
        "mean_stand_still_error": round(sum(s["stand_still_error"] for s in samples) / len(samples), 2),
        "device": torch.cuda.get_device_name() if on_gpu else f"cpu ({platform.machine()})",
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if on_gpu else None,
        "versions": {p: version(p) for p in ("lerobot", "torch", "transformers")},
        "samples": samples,
    }
    (args.out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nMean error: model {summary['mean_model_error']}, standing still {summary['mean_stand_still_error']}")
    print(f"Saved to {args.out}/")


if __name__ == "__main__":
    main()
