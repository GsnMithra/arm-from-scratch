"""Stage 6: smooth trajectories. Everything here runs without the arm."""
import numpy as np
import pytest

import armlab.hardware as hw
from armlab.fk import fk
from armlab.trajectory import (DEFAULT_RATE, MAX_JOINT_ACCELERATION, MAX_JOINT_VELOCITY,
                               cartesian_path, check_trajectory, duration_for,
                               ik_along_path, joint_trajectory, time_scaling)

Q_A = np.array([0.0, -0.6, 0.6, 0.4, 0.0])
Q_B = np.array([0.3, -0.3, 0.9, 0.1, 0.5])


# ---------- time_scaling ----------

def test_scaling_starts_and_ends_in_the_right_place():
    s, _, _ = time_scaling(np.array([0.0, 2.0]), 2.0)
    assert np.allclose(s, [0.0, 1.0])


def test_scaling_starts_and_ends_at_rest():
    _, s_dot, s_ddot = time_scaling(np.array([0.0, 2.0]), 2.0)
    assert np.allclose(s_dot, 0.0, atol=1e-9)
    assert np.allclose(s_ddot, 0.0, atol=1e-9)


def test_scaling_only_moves_forward():
    s, s_dot, _ = time_scaling(np.linspace(0, 1.5, 301), 1.5)
    assert np.all(np.diff(s) >= -1e-12)
    assert np.all(s_dot >= -1e-12)


def test_scaling_is_half_way_at_half_time():
    s, _, _ = time_scaling(1.0, 2.0)
    assert np.isclose(s, 0.5)


def test_scaling_derivatives_match_finite_differences():
    t = np.linspace(0, 1.0, 2001)
    s, s_dot, s_ddot = time_scaling(t, 1.0)
    dt = t[1] - t[0]
    assert np.allclose(np.gradient(s, dt)[5:-5], s_dot[5:-5], atol=1e-3)
    assert np.allclose(np.gradient(s_dot, dt)[5:-5], s_ddot[5:-5], atol=1e-2)


def test_scaling_holds_still_outside_the_move():
    s, s_dot, s_ddot = time_scaling(np.array([-1.0, 5.0]), 2.0)
    assert np.allclose(s, [0.0, 1.0])
    assert np.allclose(s_dot, 0.0) and np.allclose(s_ddot, 0.0)


def test_scaling_accepts_a_single_number():
    s, s_dot, s_ddot = time_scaling(0.5, 1.0)
    assert np.ndim(s) == 0 and np.ndim(s_dot) == 0 and np.ndim(s_ddot) == 0


# ---------- duration_for ----------

def _peaks(q_start, q_goal, duration):
    _, _, q_dot = joint_trajectory(q_start, q_goal, duration, rate=1000)
    q_ddot = np.gradient(q_dot, 1 / 1000, axis=0)
    return np.max(np.abs(q_dot)), np.max(np.abs(q_ddot[3:-3]))


def test_duration_respects_both_limits():
    for goal in (Q_B, Q_A + np.array([1.2, 0, 0, 0, 0]), Q_A + 0.01):
        duration = duration_for(Q_A, goal)
        velocity, acceleration = _peaks(Q_A, goal, duration)
        assert velocity <= MAX_JOINT_VELOCITY * 1.01
        assert acceleration <= MAX_JOINT_ACCELERATION * 1.02


def test_duration_is_as_short_as_the_limits_allow():
    # One of the two limits should be nearly reached, or the move is slower
    # than it needs to be.
    duration = duration_for(Q_A, Q_B)
    velocity, acceleration = _peaks(Q_A, Q_B, duration)
    assert (velocity >= 0.95 * MAX_JOINT_VELOCITY
            or acceleration >= 0.95 * MAX_JOINT_ACCELERATION)


def test_no_move_takes_no_time():
    assert duration_for(Q_A, Q_A.copy()) == 0


def test_bigger_moves_take_longer():
    assert duration_for(Q_A, Q_A + 1.0) > duration_for(Q_A, Q_A + 0.2)


# ---------- joint_trajectory ----------

def test_trajectory_shapes_and_timing():
    times, q, q_dot = joint_trajectory(Q_A, Q_B, 1.0, rate=50)
    assert q.shape == (len(times), 5) and q_dot.shape == q.shape
    assert np.isclose(times[0], 0.0) and np.isclose(times[-1], 1.0)
    assert np.allclose(np.diff(times), 1 / 50)


def test_trajectory_starts_and_ends_exactly():
    _, q, q_dot = joint_trajectory(Q_A, Q_B, 1.0)
    assert np.allclose(q[0], Q_A) and np.allclose(q[-1], Q_B)
    assert np.allclose(q_dot[0], 0) and np.allclose(q_dot[-1], 0)


def test_all_joints_start_and_stop_together():
    _, q, _ = joint_trajectory(Q_A, Q_B, 1.0)
    progress = (q - Q_A) / (Q_B - Q_A)
    assert np.allclose(progress, progress[:, :1], atol=1e-9)


def test_velocity_matches_the_positions():
    times, q, q_dot = joint_trajectory(Q_A, Q_B, 1.0, rate=500)
    assert np.allclose(np.gradient(q, times, axis=0)[2:-2], q_dot[2:-2], atol=1e-2)


def test_steps_get_small_near_the_ends():
    # The opposite of a lurch: the first and last steps are tiny.
    _, q, _ = joint_trajectory(Q_A, Q_B, 1.0, rate=60)
    steps = np.max(np.abs(np.diff(q, axis=0)), axis=1)
    assert steps[0] < 0.1 * steps.max() and steps[-1] < 0.1 * steps.max()


def test_zero_duration_returns_just_the_goal():
    times, q, _ = joint_trajectory(Q_A, Q_B, 0.0)
    assert len(times) == 1 and np.allclose(q[0], Q_B)


# ---------- cartesian_path ----------

P_A = fk(Q_A)[:3, 3]
P_B = P_A + np.array([0.0, 0.03, 0.02])


def test_path_is_a_straight_line():
    _, points = cartesian_path(P_A, P_B, 1.0)
    direction = (P_B - P_A) / np.linalg.norm(P_B - P_A)
    offsets = points - P_A
    sideways = offsets - np.outer(offsets @ direction, direction)
    assert np.max(np.linalg.norm(sideways, axis=1)) < 1e-9


def test_path_starts_and_ends_exactly_and_slowly():
    _, points = cartesian_path(P_A, P_B, 1.0, rate=60)
    assert np.allclose(points[0], P_A) and np.allclose(points[-1], P_B)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert steps[0] < 0.1 * steps.max() and steps[-1] < 0.1 * steps.max()


# ---------- ik_along_path ----------

def test_ik_reaches_every_point_smoothly():
    _, points = cartesian_path(P_A, P_B, 1.0, rate=60)
    q = ik_along_path(points, Q_A)
    assert q.shape == (len(points), 5)
    reached = np.array([fk(row)[:3, 3] for row in q])
    assert np.max(np.linalg.norm(reached - points, axis=1)) < 1e-3
    assert np.max(np.abs(np.diff(q, axis=0))) < 0.1


def test_ik_refuses_a_path_that_leaves_the_workspace():
    points = np.linspace(P_A, np.array([2.0, 0.0, 0.2]), 20)
    with pytest.raises(ValueError):
        ik_along_path(points, Q_A)


# ---------- check_trajectory ----------

def test_check_accepts_a_planned_trajectory():
    duration = duration_for(Q_A, Q_B)
    _, q, _ = joint_trajectory(Q_A, Q_B, duration)
    check_trajectory(q)


@pytest.mark.parametrize("bad", [
    np.vstack([np.tile(Q_A, (10, 1)), np.tile(Q_A + 0.5, (10, 1))]),   # a sudden jump
    np.full((10, 5), np.nan),
    Q_A,                                                                # 1-D, not (N, n)
])
def test_check_rejects_unsafe_trajectories(bad):
    with pytest.raises(ValueError):
        check_trajectory(bad)


def test_check_rejects_too_much_acceleration():
    # A move that suddenly speeds up: velocity fine, acceleration not.
    t = np.arange(0, 1, 1 / DEFAULT_RATE)
    q = np.zeros((len(t), 5))
    q[len(t) // 2:, 0] = (t[len(t) // 2:] - t[len(t) // 2]) * MAX_JOINT_VELOCITY * 0.9
    with pytest.raises(ValueError):
        check_trajectory(q)


# ---------- follow_trajectory / smooth_move_to (fake arm) ----------

class FakeBus:
    sent = []

    def __init__(self, port):
        pass

    def read(self):
        return START_TICKS.copy()

    def write(self, ticks):
        FakeBus.sent.append(hw.check_ticks(ticks))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


START_TICKS = hw.rad_to_ticks(np.append(Q_A, 0.0))
START_TICKS[5] = (hw.MIN[5] + hw.MAX[5]) // 2


@pytest.fixture
def fake_arm(monkeypatch):
    FakeBus.sent = []
    monkeypatch.setattr(hw, "Bus", FakeBus)
    monkeypatch.setattr(hw, "read_ticks", lambda port: START_TICKS.copy())
    monkeypatch.setattr(hw, "write_ticks", lambda port, ticks: FakeBus.sent.append(hw.check_ticks(ticks)))
    monkeypatch.setattr(hw.time, "sleep", lambda seconds: None)
    return FakeBus


def test_follow_sends_every_point_in_order(fake_arm):
    _, q, _ = joint_trajectory(Q_A, Q_B, 1.0, rate=30)
    sent = hw.follow_trajectory("fake", q, rate=30)
    assert len(fake_arm.sent) == len(q)
    assert all(np.array_equal(a, b) for a, b in zip(sent, fake_arm.sent))
    assert all(c[5] == START_TICKS[5] for c in fake_arm.sent), "the gripper must not move"


def test_follow_refuses_a_bad_plan_before_sending_anything(fake_arm):
    q = np.tile(Q_A, (10, 1))
    q[7, 1] = 50.0                       # far outside any joint range
    with pytest.raises(ValueError):
        hw.follow_trajectory("fake", q)
    assert fake_arm.sent == []


def test_smooth_move_reaches_the_target(fake_arm):
    target = fk(Q_A)[:3, 3] + np.array([0.0, 0.0, 0.02])
    final = hw.smooth_move_to("fake", target)
    assert np.linalg.norm(fk(final)[:3, 3] - target) < 2e-3
    assert len(fake_arm.sent) > 1


@pytest.mark.parametrize("target", [
    [0.0, 0.0, 0.0],                     # inside the base
    [2.0, 0.0, 0.2],                     # far out of reach
])
def test_smooth_move_refuses_unsafe_targets_before_moving(fake_arm, target):
    with pytest.raises(ValueError):
        hw.smooth_move_to("fake", target)
    assert fake_arm.sent == []
