"""STAGE 2 - Forward kinematics: joint angles -> gripper pose.

Open the model:  armlab.MODEL_XML  (robotstudio_so101/so101.xml)
Read the <body> tree from "base" down to "gripper". Each body has a
pos="..." and quat="..." (its fixed placement relative to its parent) and a
<joint> that then rotates it about local z.

In our notation, make_T(pos, quat) of a body is T_child_parent: it takes
points in the child body's frame to its parent's frame. Chaining
T_child_base = T_parent_base @ T_child_parent, so walking down the tree you
keep multiplying on the RIGHT. For each of the 5 arm joints i:
    T = T @ make_T(pos_i, quat_i) @ rot_z(q_i)
and finally the tool point: the <site name="gripperframe"> inside "gripper".
fk() returns T_tool_base (tool-frame points -> base-frame points).

TODO 1: fill LINKS and TOOL by reading the XML yourself (copy the numbers).
TODO 2: write fk().

Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll
(the gripper jaw is joint 6; it doesn't move the tool point, so skip it.)

Sanity check: at q = 0 the tool point is about (0.391, -0.001, 0.246) m.
Run the tests:  pytest tests/test_2_fk.py -v
"""
import numpy as np
from .transforms import make_T, rot_z

# [(pos, quat), ...] for bodies: shoulder, upper_arm, lower_arm, wrist, gripper
LINKS = [
    ((0.0388353, 0, 0.0624), (0, 0, -1, 0)),
    ((-0.0303992, -0.0182778, -0.0542), (1, -1, -1, -1)),
    ((-0.11257, -0.028, 0), (1, 0, 0, 1)),
    ((-0.1349, 0.0052, 0), (1, 0, 0, -1)),
    ((5.55112e-17, -0.0611, 0.0181), (0.0172091, -0.0172091, 0.706897, 0.706897))
]

# (pos, quat) of the "gripperframe" site, relative to the gripper body
TOOL = ((0.012, -0.000218, -0.098127), (1, 0, 1, 0))

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# The fixed link and tool transforms never change, so build them once here
# instead of on every fk call.
LINK_T = [make_T (pos, quat) for pos, quat in LINKS]
TOOL_T = make_T (TOOL[0], TOOL[1])


def fk(q):
    """5 joint angles (rad) -> T_tool_base: 4x4 mapping tool-frame points into the base frame."""

    T = np.eye (4)
    for Tlink, qi in zip (LINK_T, q):
        curr = np.dot (Tlink, rot_z (qi))
        T = np.dot (T, curr)

    return np.dot (T, TOOL_T)
    

def fk_frames(q):
    """List of T_jointi_base for each joint frame (after its rotation), then T_tool_base.

    Useful for drawing the arm and for the geometric Jacobian in stage 3.
    """

    T = np.eye (4)
    frames = list ()

    for Tlink, qi in zip (LINK_T, q):
        curr = np.dot (Tlink, rot_z (qi))
        T = np.dot (T, curr)
        frames.append (T.copy ())

    frames.append (np.dot (frames[-1], TOOL_T))
    
    return frames
