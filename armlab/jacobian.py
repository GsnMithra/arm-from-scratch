"""STAGE 3 - The Jacobian: how the gripper moves when each joint moves a little.

J is 3x5 (position only). Column i = d(tool position) / d(q_i).

Part A: numeric_jacobian - finite differences. Nudge each joint by eps,
        see how fk() changes. Easy, slow, always correct-ish.
Part B: geometric_jacobian - exact. For a revolute joint with world axis z_i
        at world position o_i, column i = cross(z_i, p_tool - o_i).
        (z_i is the 3rd column of that joint frame's rotation; use fk_frames.)
        Make B match A - that's how you know B is right.

Then think about: what does it mean when J loses rank? (singularities)
Run the tests:  pytest tests/test_3_jacobian.py -v
"""
import numpy as np
from .fk import fk, fk_frames


def numeric_jacobian(q, eps=1e-6):
    n_joints = len (q)
    J = np.zeros ((3, n_joints))
    q = np.asarray (q, dtype=float)
    fx = fk (q)
    
    for i in range (n_joints):
        q[i] += eps
        pd = (fk (q)[:3, 3] - fx[:3, 3]) / eps
        J[:3, i] = pd
        q[i] -= eps

    return J


def geometric_jacobian(q):
    n_joints = len (q)
    frames = fk_frames (q)
    J = np.zeros ((3, n_joints))

    for i in range (n_joints):
        J[:3, i] = np.linalg.cross (frames[i][:3, 2], frames[-1][:3, 3] - frames[i][:3, 3])

    return J
