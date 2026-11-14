# SO-101 from scratch

You write the robotics. MuJoCo's SO-101 model is the answer key: every test
compares your math against it.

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
