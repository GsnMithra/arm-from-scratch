"""STAGE 4 - Inverse kinematics: where I want the gripper -> joint angles.

There's no tidy closed form you're required to use; the standard tool is
iterative:
    repeat:
        e  = target - fk(q)[:3, 3]          # position error
        dq = solve something with J and e   # how to move the joints
        q  = q + dq, clipped to joint limits
    until |e| is tiny

Try, in order, and notice how each behaves near singularities / far targets:
  1. Jacobian transpose:      dq = alpha * J.T @ e
  2. Pseudo-inverse:          dq = pinv(J) @ e
  3. Damped least squares:    dq = J.T @ solve(J J.T + lam^2 I, e)   <- keep this one

You'll find that starting from q=0 fails for some targets (local minima /
limits). Fix that with random restarts. That's real-world IK.

Bonus: the SO-101 shoulder_pan can be solved analytically (atan2). Why?
Run the tests:  pytest tests/test_4_ik.py -v
"""
import numpy as np
from .fk import fk
from .jacobian import geometric_jacobian

# joint limits (rad) from the XML <joint range="...">, same order as fk.JOINT_NAMES
LOWER = np.array([-1.91986, -1.7453293, -1.69, -1.658063, -2.7438473])
UPPER = np.array([1.91986, 1.7453293, 1.69, 1.658063, 2.8412063])

def ik_method_1(target, q0=None, tol=1e-4, max_iters=500, alpha=0.3):
    """Target tool position (3,) in metres -> 5 joint angles within limits.

    Returns q (np.ndarray, shape (5,)). Should land within 1 mm when reachable.
    """

    if q0 is None:
        q0 = np.array ([0.0 for _ in range (len (UPPER))])

    qcopy = q0.copy ()

    for _ in range (max_iters):
        error = target - fk (qcopy)[:3, 3]
        Jps = geometric_jacobian (qcopy).T
        dq = alpha * Jps @ error

        qcopy = np.clip(qcopy + dq, LOWER, UPPER)

        if np.linalg.norm (fk (qcopy)[:3, 3] - target) <= tol:
            return qcopy

    return qcopy


def ik_method_2(target, q0=None, tol=1e-4, max_iters=500):
    """Target tool position (3,) in metres -> 5 joint angles within limits.

    Returns q (np.ndarray, shape (5,)). Should land within 1 mm when reachable.
    """

    if q0 is None:
        q0 = np.array ([0.0 for _ in range (len (UPPER))])

    qcopy = q0.copy ()

    for _ in range (max_iters):
        error = target - fk (qcopy)[:3, 3]

        J = geometric_jacobian (qcopy)
        Jdagger = np.linalg.pinv (J)

        dq = Jdagger @ error

        qcopy = np.clip(qcopy + dq, LOWER, UPPER)

        if np.linalg.norm (fk (qcopy)[:3, 3] - target) <= tol:
            return qcopy

    return qcopy

def helper (target, q0, tol=1e-4, max_iters=500, lm=0.001):
    qcopy = np.clip (np.array (q0, dtype=float), LOWER, UPPER)
    err = np.linalg.norm (fk (qcopy)[:3, 3] - target)
    damping = lm

    for _ in range (max_iters):
        if err <= tol:
            break

        error = target - fk (qcopy)[:3, 3]

        J = geometric_jacobian (qcopy)
        Jtra = J.T

        dq = Jtra @ np.linalg.solve (J @ Jtra + damping * np.eye (3), error)

        candidate = np.clip (qcopy + dq, LOWER, UPPER)
        curr = np.linalg.norm (fk (candidate)[:3, 3] - target)

        if curr < err:
            improvement = err - curr
            qcopy = candidate
            err = curr
            damping = max (damping / 10, lm)
            if improvement < 1e-7:
                break   # stalled, so let a restart try another pose
        else:
            damping *= 10                      
            if damping > 1e3:
                break 

    return qcopy, err, err <= tol

def ik_method_3(target, q0=None, tol=1e-4, max_iters=500, lm=0.001, trials=20, seed=0):
    """Target tool position (3,) in metres -> 5 joint angles within limits.

    Returns q (np.ndarray, shape (5,)). Should land within 1 mm when reachable.
    """

    target = np.asarray (target, dtype=float)
    rng = np.random.default_rng (seed)

    if q0 is None:
        q0 = rng.uniform (LOWER, UPPER)

    best_q, min_err, tolerance = helper (target, q0, tol, max_iters, lm)

    for _ in range (trials):
        if tolerance:
            break

        q, err, tolerance = helper (target, rng.uniform (LOWER, UPPER), tol, max_iters, lm)

        if err < min_err:
            best_q = q.copy ()
            min_err = err

    return best_q

def ik(target, q0=None, tol=1e-4, max_iters=500, alpha=0.3):
    """Target tool position (3,) in metres -> 5 joint angles within limits.

    Returns q (np.ndarray, shape (5,)). Should land within 1 mm when reachable.
    """

    # return ik_method_1 (target, q0, tol, max_iters, alpha=0.3)
    # return ik_method_2 (target, q0, tol, max_iters)
    return ik_method_3 (target, q0, tol, max_iters, lm=0.001)
