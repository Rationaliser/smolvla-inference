# SmolVLA inference on a recorded robot episode

How well does [SmolVLA](https://huggingface.co/lerobot/smolvla_base), a pretrained 450M-parameter vision-language-action model, predict a real robot arm's movements **before any fine-tuning**? This repo runs it on a laptop GPU through Hugging Face's [LeRobot](https://github.com/huggingface/lerobot) library and compares its predictions with what a human operator did.

**Scope:** inference on recorded data. Nothing was trained or fine-tuned, and no robot or simulator was controlled.

![Replay of one moment: camera, recorded movement and two predictions](results_replay/frame_0189.gif)

*One of the five moments, three times slower than real time. Top: the real side camera and the operator's recorded movement. Bottom: SmolVLA's predictions for two instructions. This is a replay of joint positions with approximate joint angles, not a simulation of the task.*

## Result

One episode, five moments, 50 predicted steps each. The error is the mean absolute difference over all steps and six joints, in the dataset's joint units.

| Run | Instruction | Seed | Model error | Stand-still error |
|---|---|---|---|---|
| [`results`](results/run.json) | "pink lego brick into the transparent box" (recorded task) | 0 | 15.16 | 8.10 |
| [`results_seed1`](results_seed1/run.json) | the same | 1 | 13.24 | 8.10 |
| [`results_instruction`](results_instruction/run.json) | "Put red apple in the basket" | 0 | 16.11 | 8.10 |

- Without fine-tuning, the model was worse than a baseline that never moves. `smolvla_base` is published as a base model to fine-tune.
- Changing the instruction moved the mean error by 0.95. Changing only the random seed moved it by 1.92. In this small test, the instruction had less influence than the noise.
- A prediction took 0.53 seconds and the peak GPU memory was 1.88 GB on a GTX 1650 Ti (4 GB).

The unedited terminal output is in [`results/terminal_output.txt`](results/terminal_output.txt).

## How it works

1. Load one episode of [svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace), in which a person steers a six-joint SO-100/SO-101 arm.
2. At five moments, give SmolVLA two camera images, the six joint positions and the instruction.
3. Get back a chunk of 50 future actions for the six joints.
4. Compare it with the operator's recorded actions, and with a robot that stays at its starting position.

## Run it

```bash
conda create -n smolvla python=3.12 -y
conda activate smolvla
pip install -r requirements.txt
python run_smolvla.py
```

The environment and the downloaded models and data need about 10 GB of disk space. A GPU is used if PyTorch finds one, otherwise the CPU.

To try another instruction or seed:

```bash
python run_smolvla.py --instruction "Put red apple in the basket" --out results_instruction
python run_smolvla.py --seed 1 --out results_seed1
```

To make the replay video:

```bash
python replay_mujoco.py
```

## Limits

- One episode, five moments and one or two seeds do not measure how good SmolVLA is in general.
- The comparison is open loop: nothing executes the predictions. A high error does not prove that a robot would fail, and a low one would not prove that it succeeds.
- The replay maps the dataset's joint values linearly onto the simulated arm's joint limits, because the dataset does not include the real arm's calibration.

## Credits

- Model: [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base) (Apache-2.0), run at revision `5e8d12a`
- Dataset: [lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace) (Apache-2.0). The camera images in the replay come from it.
- Arm model: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0), unmodified files in [`so101_model`](so101_model/SOURCE.txt)
