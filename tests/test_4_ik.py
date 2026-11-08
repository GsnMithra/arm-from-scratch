import numpy as np
from armlab.fk import fk
from armlab.ik import ik, LOWER, UPPER
from armlab.viz import random_q

rng = np.random.default_rng(4)


def _reach(q, target):
    return np.linalg.norm(fk(q)[:3, 3] - target)


def test_warm_start():
    for _ in range(50):
        qt = random_q(rng, 0.8)
        t = fk(qt)[:3, 3]
        q = ik(t, q0=qt + rng.normal(size=5) * 0.1)
        assert _reach(q, t) < 1e-3


def test_respects_limits():
    for _ in range(30):
        q = ik(fk(random_q(rng, 0.9))[:3, 3])
        assert np.all(q >= LOWER - 1e-9) and np.all(q <= UPPER + 1e-9)


def test_cold_start_success_rate():
    ok = 0
    for _ in range(100):
        t = fk(random_q(rng, 0.8))[:3, 3]
        ok += _reach(ik(t), t) < 1e-3
    assert ok >= 95, f"only {ok}/100 - try random restarts"


def test_unreachable_does_not_crash():
    q = ik(np.array([2.0, 0, 0]))  # 2 m away, way out of reach
    assert q.shape == (5,) and np.all(np.isfinite(q))


def _in_limits(q):
    return np.all(q >= LOWER - 1e-9) and np.all(q <= UPPER + 1e-9)


def test_returns_a_float_array():
    r = np.random.default_rng(40)
    q = ik(fk(random_q(r, 0.8))[:3, 3])
    assert isinstance(q, np.ndarray) and q.shape == (5,)
    assert np.issubdtype(q.dtype, np.floating)


def test_accepts_a_list_target():
    r = np.random.default_rng(41)
    t = fk(random_q(r, 0.8))[:3, 3]
    assert _reach(ik(list(t)), t) < 1e-3


def test_does_not_modify_target_or_q0():
    r = np.random.default_rng(42)
    t = fk(random_q(r, 0.8))[:3, 3]
    q0 = random_q(r, 0.8)
    t_before, q0_before = t.copy(), q0.copy()
    ik(t, q0=q0)
    assert np.array_equal(t, t_before)
    assert np.array_equal(q0, q0_before)


def test_starting_at_the_answer_stays_there():
    # Otherwise the arm would jump when it is already in place.
    r = np.random.default_rng(43)
    for _ in range(20):
        qt = random_q(r, 0.8)
        q = ik(fk(qt)[:3, 3], q0=qt)
        assert np.allclose(q, qt, atol=1e-3)


def test_tighter_tol_gets_closer():
    r = np.random.default_rng(44)
    for _ in range(10):
        qt = random_q(r, 0.8)
        t = fk(qt)[:3, 3]
        q = ik(t, q0=qt + r.normal(size=5) * 0.1, tol=1e-6)
        assert _reach(q, t) < 2e-6


def test_targets_from_poses_near_the_limits():
    r = np.random.default_rng(45)
    ok = 0
    for _ in range(50):
        t = fk(random_q(r, 0.98))[:3, 3]
        q = ik(t)
        assert _in_limits(q)
        ok += _reach(q, t) < 1e-3
    assert ok >= 43, f"only {ok}/50 - are restarts sampling the whole joint range?"


def test_q0_outside_the_limits_still_gives_a_legal_answer():
    r = np.random.default_rng(46)
    t = fk(random_q(r, 0.8))[:3, 3]
    q = ik(t, q0=UPPER + 1.0)
    assert _in_limits(q)
    assert _reach(q, t) < 1e-3


def test_unreachable_stays_legal_and_gets_about_as_close_as_possible():
    r = np.random.default_rng(47)
    t = np.array([2.0, 0.0, 0.0])
    q = ik(t)
    assert _in_limits(q)
    best_random = min(_reach(random_q(r), t) for _ in range(2000))
    assert _reach(q, t) <= best_random + 1e-3


def test_unreachable_targets_in_any_direction_do_not_blow_up():
    for t in ([0, 0, 2.0], [0, 0, -2.0], [-2.0, 0, 0], [0, 2.0, 0], [0, 0, 0]):
        q = ik(np.array(t))
        assert np.all(np.isfinite(q)) and _in_limits(q)


def test_stays_stable_near_a_stretched_out_arm():
    # Fully stretched is a singularity, which is why plain inverses blow up.
    far = fk(np.zeros(5))[:3, 3]
    for scale in (0.999, 1.0, 1.001):
        q = ik(far * scale, q0=np.zeros(5) + 1e-3)
        assert np.all(np.isfinite(q)) and _in_limits(q)


def test_one_iteration_returns_something_legal():
    r = np.random.default_rng(48)
    t = fk(random_q(r, 0.8))[:3, 3]
    q = ik(t, q0=random_q(r, 0.8), max_iters=1)
    assert q.shape == (5,) and np.all(np.isfinite(q)) and _in_limits(q)


def test_following_a_path_keeps_the_joints_smooth():
    # Warm starts matter for teleop: small target moves should be small joint moves.
    r = np.random.default_rng(49)
    qt = random_q(r, 0.5)
    start = fk(qt)[:3, 3]
    q = qt
    for s in np.linspace(0, 0.02, 11)[1:]:
        t = start + np.array([s, 0, 0])
        new = ik(t, q0=q)
        assert _reach(new, t) < 1e-3
        assert np.max(np.abs(new - q)) < 0.3, "the joints jumped between nearby targets"
        q = new
