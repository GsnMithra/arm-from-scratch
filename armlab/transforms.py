"""STAGE 1 - Rigid transforms.

Everything in kinematics is built from 4x4 homogeneous transforms:

        T = | R  p |     R: 3x3 rotation, p: 3x1 translation
            | 0  1 |

Notation: T_a_b goes FROM frame a TO frame b. It takes a point written in
frame a and gives the same point written in frame b:
                                                    x_b = T_a_b @ x_a
Chaining frames is matrix multiplication, read right to left:
                                                    T_a_c = T_b_c @ T_a_b
(first a -> b, then b -> c). And invert_T(T_a_b) == T_b_a.

Run the tests:  pytest tests/test_1_transforms.py -v
"""
import math
import numpy as np

def quat_to_rot(q):
    """Unit quaternion -> 3x3 rotation matrix.

    q is in MuJoCo order: (w, x, y, z).
    GOTCHA: the SO-101 XML has quats like "1 -1 -1 -1" that are NOT unit
    length. MuJoCo normalizes them silently, so you must too.
    Hint: look up "quaternion to rotation matrix" and derive it once on paper.
    """

    w, x, y, z = q

    norm = math.sqrt (w ** 2 + x ** 2 + y ** 2 + z ** 2)
    if norm != 0:
        w /= norm
        x /= norm
        y /= norm
        z /= norm
    
    # Source: https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    R = [[1 - 2 * (y ** 2 + z ** 2), 2 * (x * y - w * z), 2 * (x * z + w * y)], 
         [2 * (x * y + w * z), 1 - 2 * (x ** 2 + z ** 2), 2 * (y * z - w * x)], 
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x ** 2 + y ** 2)]]

    return np.array (R)


def rot_z(theta):
    """4x4 transform: pure rotation of `theta` radians about the z axis.

    Every SO-101 joint in the MuJoCo model rotates about its own local z,
    so this is what one joint "does".
    """

    T = [[np.cos (theta), -np.sin (theta), 0, 0],
         [np.sin (theta), np.cos (theta), 0, 0],
         [0, 0, 1, 0],
         [0, 0, 0, 1]]

    return np.array (T)


def make_T(pos, quat):
    """4x4 transform from a translation (x, y, z) and quaternion (w, x, y, z)."""

    R = quat_to_rot (quat)
    T = np.eye (4)

    T[:3, :3] = R
    T[:3, 3] = pos

    return T


def invert_T(T):
    """Inverse of a rigid transform WITHOUT np.linalg.inv.

    Hint: the inverse of a rotation is its transpose. Work out what happens
    to p.
    """

    RT = T[:3, :3].T
    pos = T[:3, 3]

    TT = np.eye (4)
    TT[:3, :3] = RT
    TT[:3, 3] = -np.dot (RT, pos)

    return TT
