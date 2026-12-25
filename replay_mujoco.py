"""Show SmolVLA's predicted movements on a simulated SO-101 arm, next to the recording.

This is a replay. The joint positions are drawn one after another; there is no
physics, no brick and no box, and SmolVLA never sees or controls the simulation.

The dataset stores joint positions on a -100 to 100 scale (gripper 0 to 100) and
not the calibration of the real arm. They are mapped linearly onto the joint
limits of the simulated arm, so the poses are approximate.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # draw without opening a window

import av
import mujoco
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image, ImageDraw, ImageFont

from run_smolvla import DATASET_ID, load_model, predict

SCENE = Path(__file__).parent / "so101_model" / "scene.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
WIDTH, HEIGHT = 480, 360


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--instruction", default="Put red apple in the basket", help="compared with the recorded task")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=10, help="the recording has 30, so 10 is three times slower")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("results_replay"))
    return parser.parse_args()


def predict_chunks(model, dataset, starts, instruction, seed, device):
    """Same order of calls as run_smolvla.py, so the same seed gives the same noise."""
    predict(*model, dataset[starts[0]], device)
    torch.manual_seed(seed)
    chunks = []
    for start in starts:
        frame = dataset[start]
        if instruction is not None:
            frame["task"] = instruction
        chunks.append(predict(*model, frame, device)[0])
    return torch.stack(chunks)


def to_radians(values, limits):
    """Map dataset units onto the joint limits of the simulated arm."""
    low, high = limits[:, 0], limits[:, 1]
    fraction = (np.asarray(values, dtype=float) + 100) / 200
    fraction[5] = values[5] / 100
    return low + np.clip(fraction, 0, 1) * (high - low)


def label(image, text):
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    draw.rectangle([0, 0, WIDTH, 26], fill="black")
    draw.text((8, 4), text, fill="white", font=ImageFont.load_default(size=15))
    return np.asarray(picture)


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dataset = LeRobotDataset(DATASET_ID, episodes=[args.episode], video_backend="pyav")
    actions = torch.stack([torch.as_tensor(a) for a in dataset.hf_dataset["action"]])
    model = load_model(args.device, dataset.meta.stats)
    horizon = model[0].config.chunk_size
    starts = torch.linspace(0, len(actions) - horizon, args.samples).long().tolist()
    task = dataset[0]["task"]

    recorded = torch.stack([actions[s : s + horizon] for s in starts])
    original = predict_chunks(model, dataset, starts, None, args.seed, args.device)
    changed = predict_chunks(model, dataset, starts, args.instruction, args.seed, args.device)
    print(f'Mean error "{task}": {(original - recorded).abs().mean():.2f}')
    print(f'Mean error "{args.instruction}": {(changed - recorded).abs().mean():.2f}')
    np.savez(args.out / "chunks.npz", starts=starts, recorded=recorded, original=original, changed=changed)

    arm = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(arm)
    joint_ids = [mujoco.mj_name2id(arm, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS]
    addresses, limits = arm.jnt_qposadr[joint_ids], arm.jnt_range[joint_ids]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.15, 0, 0.12]
    camera.distance, camera.azimuth, camera.elevation = 0.8, 130, -25
    arm.mat_reflectance[:] = 0  # no mirror image in the floor
    renderer = mujoco.Renderer(arm, HEIGHT, WIDTH)

    def draw_arm(values, text):
        data.qpos[addresses] = to_radians(values.numpy(), limits)
        mujoco.mj_forward(arm, data)
        renderer.update_scene(data, camera)
        return label(renderer.render(), text)

    path = args.out / "replay.mp4"
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264", rate=args.fps)
        stream.width, stream.height, stream.pix_fmt = 2 * WIDTH, 2 * HEIGHT, "yuv420p"
        for i, start in enumerate(starts):
            for step in range(horizon):
                photo = (dataset[start + step]["observation.images.side"].permute(1, 2, 0) * 255).byte().numpy()
                photo = np.asarray(Image.fromarray(photo).resize((WIDTH, HEIGHT)))
                top = [
                    label(photo, f"Real side camera, frame {start + step}"),
                    draw_arm(recorded[i, step], "Recorded by the operator"),
                ]
                bottom = [
                    draw_arm(original[i, step], f'SmolVLA: "{task}"'),
                    draw_arm(changed[i, step], f'SmolVLA: "{args.instruction}"'),
                ]
                picture = np.vstack([np.hstack(top), np.hstack(bottom)])
                if step == horizon // 2:
                    Image.fromarray(picture).save(args.out / f"frame_{start:04d}.png")
                video.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        video.mux(stream.encode())
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
