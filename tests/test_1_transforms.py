import numpy as np
from scipy.spatial.transform import Rotation
from armlab.transforms import quat_to_rot, rot_z, make_T, invert_T

rng = np.random.default_rng(1)


def test_quat_identity():
    assert np.allclose(quat_to_rot([1, 0, 0, 0]), np.eye(3))


def test_quat_random_matches_scipy():
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        want = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()  # scipy is xyzw
        assert np.allclose(quat_to_rot(q), want, atol=1e-9)


def test_quat_unnormalized():
    # straight from so101.xml: quat="1 -1 -1 -1"
    R = quat_to_rot([1, -1, -1, -1])
    assert np.allclose(R @ R.T, np.eye(3)), "not a rotation - did you normalize?"
    assert np.isclose(np.linalg.det(R), 1)


def test_rot_z():
    T = rot_z(np.pi / 2)
    assert T.shape == (4, 4)
    assert np.allclose(T @ [1, 0, 0, 1], [0, 1, 0, 1])
    assert np.allclose(T[:3, 3], 0)


def test_make_T_and_invert():
    for _ in range(20):
        q = rng.normal(size=4)
        p = rng.normal(size=3)
        T = make_T(p, q)
        assert T.shape == (4, 4) and np.allclose(T[3], [0, 0, 0, 1])
        assert np.allclose(T[:3, 3], p)
        assert np.allclose(invert_T(T) @ T, np.eye(4))


# ---------- quat_to_rot ----------

def test_quat_known_rotations():
    # 90 deg about z (from the elbow link in so101.xml): x -> y
    assert np.allclose(quat_to_rot([1, 0, 0, 1]) @ [1, 0, 0], [0, 1, 0])
    # 90 deg about x: y -> z
    assert np.allclose(quat_to_rot([1, 1, 0, 0]) @ [0, 1, 0], [0, 0, 1])
    # 90 deg about y: z -> x
    assert np.allclose(quat_to_rot([1, 0, 1, 0]) @ [0, 0, 1], [1, 0, 0])
    # 180 deg about -y (from the shoulder link): flips x and z
    assert np.allclose(quat_to_rot([0, 0, -1, 0]), np.diag([-1, 1, -1]))


def test_quat_is_always_a_proper_rotation():
    r = np.random.default_rng(10)
    for _ in range(50):
        R = quat_to_rot(r.normal(size=4))
        assert np.allclose(R @ R.T, np.eye(3))
        assert np.isclose(np.linalg.det(R), 1), "det -1 is a reflection, not a rotation"


def test_quat_q_and_minus_q_are_the_same_rotation():
    r = np.random.default_rng(11)
    for _ in range(20):
        q = r.normal(size=4)
        assert np.allclose(quat_to_rot(q), quat_to_rot(-q))


def test_quat_scale_does_not_matter():
    r = np.random.default_rng(12)
    for _ in range(20):
        q = r.normal(size=4)
        assert np.allclose(quat_to_rot(q), quat_to_rot(5.0 * q))


def test_quat_does_not_modify_input():
    q = np.array([1.0, -1.0, -1.0, -1.0])
    quat_to_rot(q)
    assert np.array_equal(q, [1.0, -1.0, -1.0, -1.0])


# ---------- rot_z ----------

def test_rot_z_zero_and_full_turn_are_identity():
    assert np.allclose(rot_z(0.0), np.eye(4))
    assert np.allclose(rot_z(2 * np.pi), np.eye(4))


def test_rot_z_angles_add():
    assert np.allclose(rot_z(0.3) @ rot_z(0.5), rot_z(0.8))


def test_rot_z_negative_is_the_inverse():
    assert np.allclose(rot_z(0.7) @ rot_z(-0.7), np.eye(4))


def test_rot_z_leaves_the_z_axis_alone():
    assert np.allclose(rot_z(1.2) @ [0, 0, 1, 1], [0, 0, 1, 1])


# ---------- make_T ----------

def test_make_T_rotates_then_translates():
    # Rotate x to y, then shift by (1, 2, 3).
    T = make_T([1, 2, 3], [1, 0, 0, 1])
    assert np.allclose(T @ [1, 0, 0, 1], [1, 3, 3, 1])


def test_make_T_identity_quat_is_pure_translation():
    T = make_T([1, 2, 3], [1, 0, 0, 0])
    assert np.allclose(T[:3, :3], np.eye(3))
    assert np.allclose(T @ [0, 0, 0, 1], [1, 2, 3, 1])


def test_make_T_accepts_lists_tuples_and_arrays():
    want = make_T([1, 2, 3], [1, 0, 0, 1])
    assert np.allclose(make_T((1, 2, 3), (1, 0, 0, 1)), want)
    assert np.allclose(make_T(np.array([1, 2, 3]), np.array([1, 0, 0, 1])), want)


# ---------- invert_T ----------

def _random_T(r):
    return make_T(r.normal(size=3), r.normal(size=4))


def test_invert_works_on_both_sides():
    r = np.random.default_rng(13)
    for _ in range(20):
        T = _random_T(r)
        assert np.allclose(T @ invert_T(T), np.eye(4))
        assert np.allclose(invert_T(T) @ T, np.eye(4))


def test_invert_matches_numpy():
    r = np.random.default_rng(14)
    for _ in range(20):
        T = _random_T(r)
        assert np.allclose(invert_T(T), np.linalg.inv(T))


def test_invert_twice_gets_back_the_original():
    r = np.random.default_rng(15)
    T = _random_T(r)
    assert np.allclose(invert_T(invert_T(T)), T)


def test_invert_of_a_chain_reverses_the_order():
    r = np.random.default_rng(16)
    A, B = _random_T(r), _random_T(r)
    assert np.allclose(invert_T(A @ B), invert_T(B) @ invert_T(A))


def test_invert_undoes_a_point_transform():
    r = np.random.default_rng(17)
    T = _random_T(r)
    x = np.array([0.1, -0.2, 0.3, 1.0])
    assert np.allclose(invert_T(T) @ (T @ x), x)


def test_invert_does_not_modify_input():
    r = np.random.default_rng(18)
    T = _random_T(r)
    before = T.copy()
    invert_T(T)
    assert np.array_equal(T, before)
