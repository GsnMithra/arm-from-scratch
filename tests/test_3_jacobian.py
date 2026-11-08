import mujoco
import numpy as np
import pytest
import armlab
from armlab.fk import fk, fk_frames, JOINT_NAMES
from armlab.jacobian import numeric_jacobian, geometric_jacobian
from armlab.viz import random_q

rng = np.random.default_rng(3)


def test_numeric_predicts_small_motion():
    for _ in range(20):
        q = random_q(rng, 0.8)
        dq = rng.normal(size=5) * 1e-4
        J = numeric_jacobian(q)
        assert J.shape == (3, 5)
        actual = fk(q + dq)[:3, 3] - fk(q)[:3, 3]
        assert np.allclose(J @ dq, actual, atol=1e-7)


def test_geometric_matches_numeric():
    for _ in range(50):
        q = random_q(rng)
        assert np.allclose(geometric_jacobian(q), numeric_jacobian(q), atol=1e-5)


def test_wrist_roll_column():
    # think: why should this column be (almost) zero?
    J = geometric_jacobian(random_q(rng))
    assert np.linalg.norm(J[:, 4]) < 0.02


# Run these against both versions of the Jacobian.
both = pytest.mark.parametrize("jacobian", [numeric_jacobian, geometric_jacobian])


@both
def test_shape_and_values_are_finite(jacobian):
    r = np.random.default_rng(30)
    for _ in range(20):
        J = jacobian(random_q(r))
        assert J.shape == (3, 5)
        assert np.all(np.isfinite(J))


@both
def test_accepts_lists_and_arrays(jacobian):
    q = [0.1, -0.2, 0.3, -0.4, 0.5]
    assert np.allclose(jacobian(q), jacobian(np.array(q)), atol=1e-5)


@both
def test_does_not_modify_input(jacobian):
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    before = q.copy()
    jacobian(q)
    assert np.allclose(q, before, rtol=0, atol=1e-14)


@both
def test_matches_mujoco(jacobian):
    m = mujoco.MjModel.from_xml_path(armlab.MODEL_XML)
    d = mujoco.MjData(m)
    site = m.site("gripperframe").id
    dofs = [m.joint(name).dofadr[0] for name in JOINT_NAMES]
    r = np.random.default_rng(31)
    for _ in range(30):
        q = random_q(r)
        for name, value in zip(JOINT_NAMES, q):
            d.joint(name).qpos[0] = value
        mujoco.mj_forward(m, d)
        full = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, full, None, site)
        assert np.allclose(jacobian(q), full[:, dofs], atol=1e-5)


@both
def test_each_column_is_one_joint_alone(jacobian):
    # Moving only joint i should be predicted by column i alone, not row i.
    r = np.random.default_rng(32)
    q = random_q(r, 0.8)
    J = jacobian(q)
    for i in range(5):
        moved = q.copy()
        moved[i] += 1e-5
        actual = (fk(moved)[:3, 3] - fk(q)[:3, 3]) / 1e-5
        assert np.allclose(J[:, i], actual, atol=1e-4), f"column {i}"


@both
def test_prediction_error_shrinks_quadratically(jacobian):
    # Halving a move should cut the linear prediction's error about 4 times.
    r = np.random.default_rng(33)
    q = random_q(r, 0.7)
    direction = r.normal(size=5)
    direction /= np.linalg.norm(direction)
    J = jacobian(q)

    def error(step):
        dq = step * direction
        return np.linalg.norm(fk(q + dq)[:3, 3] - fk(q)[:3, 3] - J @ dq)

    assert 3.0 < error(0.01) / error(0.005) < 5.0


@both
def test_column_is_perpendicular_to_axis_and_lever_arm(jacobian):
    # A point turning around an axis moves at right angles to both.
    r = np.random.default_rng(34)
    for _ in range(20):
        q = random_q(r)
        J = jacobian(q)
        frames = fk_frames(q)
        tool = frames[-1][:3, 3]
        for i in range(5):
            assert abs(J[:, i] @ frames[i][:3, 2]) < 1e-5, f"column {i} vs axis"
            assert abs(J[:, i] @ (tool - frames[i][:3, 3])) < 1e-5, f"column {i} vs lever arm"


@both
def test_column_size_is_lever_arm_size_times_sin_angle(jacobian):
    r = np.random.default_rng(35)
    q = random_q(r)
    J = jacobian(q)
    frames = fk_frames(q)
    tool = frames[-1][:3, 3]
    for i in range(5):
        arm = tool - frames[i][:3, 3]
        z = frames[i][:3, 2]
        perpendicular = arm - (arm @ z) * z
        assert np.isclose(np.linalg.norm(J[:, i]), np.linalg.norm(perpendicular), atol=1e-5)


@both
def test_pan_moves_the_tool_only_horizontally(jacobian):
    r = np.random.default_rng(36)
    for _ in range(20):
        assert abs(jacobian(random_q(r))[2, 0]) < 1e-5


@both
def test_wrist_roll_column_length_is_the_same_in_every_pose(jacobian):
    r = np.random.default_rng(37)
    lengths = [np.linalg.norm(jacobian(random_q(r))[:, 4]) for _ in range(30)]
    assert np.ptp(lengths) < 1e-5


@both
def test_full_rank_in_ordinary_poses(jacobian):
    r = np.random.default_rng(38)
    ordinary = 0
    for _ in range(50):
        ordinary += np.linalg.svd(jacobian(random_q(r, 0.8)), compute_uv=False)[-1] > 1e-4
    assert ordinary >= 45


def test_numeric_barely_depends_on_eps():
    r = np.random.default_rng(39)
    q = random_q(r)
    assert np.allclose(numeric_jacobian(q, eps=1e-5), numeric_jacobian(q, eps=1e-7), atol=1e-4)


# ---------- singularities ----------

# The elbow is straight, so the arm is stretched out.
STRETCHED = np.array([0.0, 0.0, -1.288, 0.033, 0.0])
# The tool is close to the pan axis, so turning the pan barely moves it.
TOOL_NEAR_PAN_AXIS = np.array([0.027, 0.981, 1.297, -0.349, -1.504])


def _singular_values(J):
    return np.linalg.svd(J, compute_uv=False)


def _typical_smallest(jacobian):
    r = np.random.default_rng(60)
    return np.median([_singular_values(jacobian(random_q(r)))[-1] for _ in range(50)])


@both
@pytest.mark.parametrize("pose", [STRETCHED, TOOL_NEAR_PAN_AXIS], ids=["stretched", "near_pan_axis"])
def test_singular_poses_nearly_lose_a_direction(jacobian, pose):
    assert _singular_values(jacobian(pose))[-1] < 1e-3
    assert _singular_values(jacobian(pose))[-1] < 0.05 * _typical_smallest(jacobian)


@both
def test_singular_poses_still_move_in_other_directions(jacobian):
    # Only one direction is lost. The other two remain usable.
    assert _singular_values(jacobian(STRETCHED))[1] > 0.05


@both
def test_stretched_arm_is_singular_at_any_shoulder_angle(jacobian):
    # Stretched is about the arm's shape, not where it points.
    for lift in (-0.8, -0.3, 0.4, 0.9):
        q = STRETCHED.copy()
        q[1] = lift
        assert _singular_values(jacobian(q))[-1] < 2e-3, f"shoulder_lift={lift}"


@both
def test_bending_the_elbow_leaves_the_singularity(jacobian):
    q = STRETCHED.copy()
    q[2] += 0.8
    assert _singular_values(jacobian(q))[-1] > 0.02


@both
def test_pan_does_not_change_the_singular_values(jacobian):
    # Panning turns the whole arm without changing its shape.
    r = np.random.default_rng(61)
    for _ in range(10):
        q = random_q(r, 0.8)
        panned = q.copy()
        panned[0] = r.uniform(-1.5, 1.5)
        assert np.allclose(_singular_values(jacobian(q)), _singular_values(jacobian(panned)), atol=1e-5)


@both
def test_tool_barely_moves_in_the_weak_direction(jacobian):
    # Whichever way the joints move, tool motion along the weak direction
    # stays far smaller than motion along the strong direction.
    U, _, _ = np.linalg.svd(jacobian(STRETCHED))
    strong, weak = U[:, 0], U[:, 2]
    r = np.random.default_rng(62)
    start = fk(STRETCHED)[:3, 3]
    for _ in range(20):
        dq = r.normal(size=5)
        dq *= 1e-3 / np.linalg.norm(dq)
        move = fk(STRETCHED + dq)[:3, 3] - start
        assert abs(move @ weak) < 1e-5
    best = np.linalg.svd(jacobian(STRETCHED))[2][0] * 1e-3
    assert abs((fk(STRETCHED + best)[:3, 3] - start) @ strong) > 1e-4


@both
def test_plain_inverse_blows_up_but_damping_does_not(jacobian):
    # Asking for 1 mm along the weak direction. See the methods listed in ik.py.
    J = jacobian(STRETCHED)
    e = 1e-3 * np.linalg.svd(J)[0][:, 2]
    plain = np.linalg.pinv(J) @ e
    damped = J.T @ np.linalg.solve(J @ J.T + 0.01**2 * np.eye(3), e)
    assert np.linalg.norm(plain) > 1.0, "a 1 mm request should demand a huge joint move"
    assert np.linalg.norm(damped) < 0.1, "damping should keep the joint move small"


def test_both_jacobians_agree_at_singularities():
    for pose in (STRETCHED, TOOL_NEAR_PAN_AXIS):
        assert np.allclose(numeric_jacobian(pose), geometric_jacobian(pose), atol=1e-5)
