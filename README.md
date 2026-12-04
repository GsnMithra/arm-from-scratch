<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/hero-dark.svg">
  <img alt="SO-101 from scratch: robotics for the SO-101 arm, checked against MuJoCo." src=".github/readme/hero-light.svg">
</picture>

You write the robotics. MuJoCo's SO-101 model is the answer key: every test
compares your math against it.

## Stages

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/stages-dark.svg">
  <img alt="The six stages: transforms, forward kinematics, the Jacobian, inverse kinematics, hardware and trajectories." src=".github/readme/stages-light.svg">
</picture>

| Stage | File | You build | Test |
|---|---|---|---|
| 1 | `armlab/transforms.py` | quaternions, 4x4 transforms | `pytest tests/test_1_transforms.py` |
| 2 | `armlab/fk.py` | forward kinematics (read the XML yourself) | `pytest tests/test_2_fk.py` |
| 3 | `armlab/jacobian.py` | numeric + geometric Jacobian | `pytest tests/test_3_jacobian.py` |
| 4 | `armlab/ik.py` | inverse kinematics (DLS + restarts) | `pytest tests/test_4_ik.py` |
| 5 | `armlab/hardware.py` | raw servo I/O, your own teleop | real arm, with care |
| 6 | `armlab/trajectory.py` | smooth trajectories (minimum jerk), then `follow_trajectory` / `smooth_move_to` in `hardware.py` | `pytest tests/test_6_trajectory.py` |

Each file's top comment explains the idea and hints. Don't skip to the next
stage until the current tests are green.

## Setup (once per terminal)
    cd ~/.builds/arm-from-scratch
    source ~/.builds/intel-robotics-tools/physical-ai-studio/.venv/bin/activate
    pytest                      # everything
    pytest tests/test_2_fk.py -v   # one stage

`playground.ipynb` (kernel: "LeRobot arm (PyBullet + MuJoCo)") lets you see
the arm and your FK point side by side.

Given, not exercises: `armlab/viz.py` (`render(q)`, `truth(q)`, `random_q()`).

## After stage 5
- Trajectories: move smoothly between IK solutions (cubic / min-jerk).
- Orientation IK: 6-row Jacobian, so the gripper points down to grasp.
- Dynamics: gravity compensation with `mujoco.mj_inverse`.
- Then back to LeRobot: record demos, train ACT - now you know what's underneath.

Reading: *Modern Robotics* (Lynch & Park), ch. 3-6. Free PDF + videos.

## Voice control: `voice_arm.py`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/voice-dark.svg">
  <img alt="voice_arm.py: speech becomes text with Whisper, a local vision model picks pick and place pixels from the cameras, a homography maps them to the table, inverse kinematics solves the pose and the servos move." src=".github/readme/voice-light.svg">
</picture>

Say "put the gloves on the right side" and the follower does it. One file:
mic -> Whisper -> text; text + webcam + wrist camera -> Qwen2.5-VL (local, Ollama)
-> pick/place pixels -> table (x, y) via a homography -> top-down IK on your `fk` -> servos.

    ollama pull qwen2.5vl:7b                 # once
    pip install sounddevice mlx-whisper      # once
    python voice_arm.py calibrate            # when the laptop or robot moves
    python voice_arm.py                      # Enter, speak, Enter (or type a command)

    python voice_arm.py serve                # phone remote: open the link it prints

Run it from macOS Terminal: apps started by Claude can't get camera/mic permission.
The model answers with steps: joint poses (so "wave", "nod", "dance" work), gripper
open/close, pick, place ("left", "right", "front", "middle" or a spot it can see), home.
From outside your Wi-Fi, use the Tailscale link (phone needs the Tailscale app).
`last_view.jpg` shows what the model picked (green = pick, blue = place).
