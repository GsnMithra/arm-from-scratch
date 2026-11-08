import mujoco
import numpy as np
import armlab
from armlab.fk import fk, fk_frames, LINKS, TOOL, JOINT_NAMES
from armlab.ik import LOWER, UPPER
from armlab.viz import truth, random_q

rng = np.random.default_rng(2)


def test_links_filled():
    assert len(LINKS) == 5, "copy the 5 body pos/quat pairs from so101.xml"
    assert TOOL is not None, "copy the gripperframe site pos/quat"


def test_home_position():
    p, _ = truth(np.zeros(5))
    assert np.allclose(fk(np.zeros(5))[:3, 3], p, atol=1e-6)


def test_each_joint_alone():
    # if this fails but home passes, check the order of make_T vs rot_z
    for i in range(5):
        q = np.zeros(5)
        q[i] = 0.7
        p, _ = truth(q)
        assert np.allclose(fk(q)[:3, 3], p, atol=1e-6), f"joint {i} wrong"


def test_random_poses_position_and_rotation():
    for _ in range(200):
        q = random_q(rng)
        p, R = truth(q)
        T = fk(q)
        assert np.allclose(T[:3, 3], p, atol=1e-6)
        assert np.allclose(T[:3, :3], R, atol=1e-6)


def test_fk_frames_ends_at_tool():
    q = random_q(rng)
    frames = fk_frames(q)
    assert len(frames) == 6
    assert np.allclose(frames[-1], fk(q))


# ---------- fk ----------

def _assert_rigid(T):
    assert T.shape == (4, 4)
    assert np.allclose(T[3], [0, 0, 0, 1])
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3))
    assert np.isclose(np.linalg.det(T[:3, :3]), 1)


def test_fk_home_matches_the_known_point():
    assert np.allclose(fk(np.zeros(5))[:3, 3], [0.391, -0.001, 0.246], atol=1e-3)


def test_fk_is_always_a_rigid_transform():
    r = np.random.default_rng(20)
    for _ in range(50):
        _assert_rigid(fk(random_q(r)))


def test_fk_matches_mujoco_at_the_joint_limits():
    for q in (LOWER, UPPER):
        p, R = truth(q)
        T = fk(q)
        assert np.allclose(T[:3, 3], p, atol=1e-6)
        assert np.allclose(T[:3, :3], R, atol=1e-6)


def test_fk_accepts_lists_tuples_and_arrays():
    q = [0.1, -0.2, 0.3, -0.4, 0.5]
    want = fk(np.array(q))
    assert np.allclose(fk(q), want)
    assert np.allclose(fk(tuple(q)), want)


def test_fk_does_not_modify_input():
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    before = q.copy()
    fk(q)
    assert np.array_equal(q, before)


def test_fk_uses_every_joint():
    r = np.random.default_rng(21)
    q = random_q(r, 0.5)
    for i in range(5):
        moved = q.copy()
        moved[i] += 0.3
        assert not np.allclose(fk(moved), fk(q)), f"joint {i} has no effect"


def test_fk_full_turn_of_a_joint_changes_nothing():
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    for i in range(5):
        turned = q.copy()
        turned[i] += 2 * np.pi
        assert np.allclose(fk(turned), fk(q))


def test_pan_keeps_height_and_distance_from_its_axis():
    # Turning the pan joint swings the tool around a vertical axis.
    axis_xy = np.array(LINKS[0][0][:2])
    r = np.random.default_rng(22)
    q = random_q(r, 0.5)
    p0 = fk(q)[:3, 3]
    for pan in (-1.0, 0.4, 1.3):
        moved = q.copy()
        moved[0] = pan
        p = fk(moved)[:3, 3]
        assert np.isclose(p[2], p0[2])
        assert np.isclose(np.linalg.norm(p[:2] - axis_xy), np.linalg.norm(p0[:2] - axis_xy))


# ---------- fk_frames ----------

def _mujoco_body_poses(q):
    m = mujoco.MjModel.from_xml_path(armlab.MODEL_XML)
    d = mujoco.MjData(m)
    for name, value in zip(JOINT_NAMES, q):
        d.joint(name).qpos[0] = value
    mujoco.mj_kinematics(m, d)
    bodies = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
    return [(d.body(b).xpos.copy(), d.body(b).xmat.reshape(3, 3).copy()) for b in bodies]


def test_frames_match_mujoco_for_every_joint():
    r = np.random.default_rng(23)
    for _ in range(20):
        q = random_q(r)
        for i, ((p, R), T) in enumerate(zip(_mujoco_body_poses(q), fk_frames(q)[:5])):
            assert np.allclose(T[:3, 3], p, atol=1e-6), f"frame {i} position"
            assert np.allclose(T[:3, :3], R, atol=1e-6), f"frame {i} rotation"


def test_frames_are_all_rigid_transforms():
    r = np.random.default_rng(24)
    for T in fk_frames(random_q(r)):
        _assert_rigid(T)


def test_first_frame_at_home_is_the_first_link():
    assert np.allclose(fk_frames(np.zeros(5))[0][:3, 3], LINKS[0][0])


def test_frames_are_separate_matrices():
    # A list holding one matrix 6 times usually means a missing copy.
    r = np.random.default_rng(25)
    frames = fk_frames(random_q(r, 0.5))
    for i in range(6):
        for j in range(i + 1, 6):
            assert not np.allclose(frames[i], frames[j]), f"frames {i} and {j} are identical"


def test_a_frame_ignores_the_joints_after_it():
    r = np.random.default_rng(26)
    q = random_q(r, 0.5)
    base_frames = fk_frames(q)
    for i in range(5):
        moved = q.copy()
        moved[i + 1:] += 0.4
        assert np.allclose(fk_frames(moved)[i], base_frames[i]), f"frame {i} moved"


def test_a_joint_turning_leaves_its_own_origin_and_axis_fixed():
    # This is what "after its rotation" means for the frame's position and z.
    r = np.random.default_rng(27)
    q = random_q(r, 0.5)
    base_frames = fk_frames(q)
    for i in range(5):
        moved = q.copy()
        moved[i] += 0.5
        T = fk_frames(moved)[i]
        assert np.allclose(T[:3, 3], base_frames[i][:3, 3]), f"joint {i} origin moved"
        assert np.allclose(T[:3, 2], base_frames[i][:3, 2]), f"joint {i} axis moved"
        assert not np.allclose(T[:3, 0], base_frames[i][:3, 0]), f"frame {i} lacks its rotation"


def test_link_lengths_do_not_change_with_pose():
    # The arm is rigid, so distances between neighboring frames stay fixed.
    def lengths(q):
        origins = np.array([T[:3, 3] for T in fk_frames(q)])
        return np.linalg.norm(np.diff(origins, axis=0), axis=1)

    r = np.random.default_rng(28)
    want = lengths(np.zeros(5))
    for _ in range(20):
        assert np.allclose(lengths(random_q(r)), want)
