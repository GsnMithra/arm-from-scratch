"""Math-only checks for stage 5. Nothing here opens a port or moves a servo.

read_ticks() needs the real arm, so test it by hand with the LEADER arm.
Each joint's zero offset and sign are yours to discover, so these tests only
check properties that hold for any correct calibration.
"""
import numpy as np
from armlab.hardware import TICKS_PER_REV, rad_to_ticks, ticks_to_rad

MID = np.full(6, TICKS_PER_REV // 2)


def test_ticks_per_rev_matches_the_servo():
    assert TICKS_PER_REV == 4096


def test_ticks_to_rad_returns_finite_floats():
    q = np.asarray(ticks_to_rad(MID))
    assert q.ndim == 1 and np.issubdtype(q.dtype, np.floating)
    assert np.all(np.isfinite(q))


def test_round_trip_from_ticks_is_within_one_tick():
    r = np.random.default_rng(50)
    for _ in range(50):
        ticks = r.integers(1000, 3000, size=6)
        back = np.asarray(rad_to_ticks(ticks_to_rad(ticks)))
        assert back.shape == ticks.shape
        assert np.all(np.abs(back - ticks) <= 1)


def test_round_trip_from_radians_is_within_one_tick_of_error():
    q = np.asarray(ticks_to_rad(MID), dtype=float)
    one_tick = 2 * np.pi / TICKS_PER_REV
    again = np.asarray(ticks_to_rad(rad_to_ticks(q + 0.1)), dtype=float)
    assert np.all(np.abs(again - (q + 0.1)) <= one_tick + 1e-9)


def test_a_quarter_turn_of_ticks_is_a_quarter_turn_of_radians():
    # The size must be right for every joint. The sign is calibration.
    start = np.asarray(ticks_to_rad(MID), dtype=float)
    for i in range(len(start)):
        ticks = MID.copy()
        ticks[i] += TICKS_PER_REV // 4
        moved = np.asarray(ticks_to_rad(ticks), dtype=float)
        assert np.isclose(abs(moved[i] - start[i]), np.pi / 2), f"joint {i} scale"


def test_moving_one_servo_changes_only_its_joint():
    start = np.asarray(ticks_to_rad(MID), dtype=float)
    for i in range(len(start)):
        ticks = MID.copy()
        ticks[i] += 100
        moved = np.asarray(ticks_to_rad(ticks), dtype=float)
        others = np.delete(moved - start, i)
        assert np.allclose(others, 0), f"servo {i} changed another joint"


def test_rad_to_ticks_gives_whole_numbers_the_servo_can_accept():
    # Goal_Position is a whole-number register, so fractions and values out
    # of range are not valid commands.
    # The small offset lands between ticks, so the result has to be rounded.
    q = np.asarray(ticks_to_rad(MID), dtype=float) + 0.0137
    ticks = np.asarray(rad_to_ticks(q))
    assert np.allclose(ticks, np.round(ticks))
    assert np.all(ticks >= 0) and np.all(ticks < TICKS_PER_REV)


def test_conversions_do_not_modify_input():
    ticks = MID.copy()
    ticks_to_rad(ticks)
    assert np.array_equal(ticks, MID)
    q = np.asarray(ticks_to_rad(MID), dtype=float)
    before = q.copy()
    rad_to_ticks(q)
    assert np.array_equal(q, before)


# ---------- invalid cases: nothing here can reach the real arm ----------
#
# Every test below replaces the port and servo classes with fakes, so even a
# bug in hardware.py could not open the real port or move a servo.

import pytest
import armlab.hardware as hw
from armlab.fk import fk
from scservo_sdk import COMM_SUCCESS

COMM_FAIL = -1001   # any value other than COMM_SUCCESS


class FakePort:
    opened = []

    def __init__(self, name):
        self.name, self.closed = name, False
        FakePort.opened.append(self)

    def openPort(self):
        return True

    def setBaudRate(self, rate):
        return True

    def closePort(self):
        self.closed = True


class FakePacket:
    """Fails the first `failures` messages, then succeeds. Records goal writes."""

    def __init__(self, failures=0, position=2048):
        self.failures, self.position, self.writes = failures, position, []

    def _result(self):
        if self.failures > 0:
            self.failures -= 1
            return COMM_FAIL
        return COMM_SUCCESS

    def read2ByteTxRx(self, port, servo, address):
        return self.position, self._result(), 0

    def write1ByteTxRx(self, port, servo, address, value):
        return self._result(), 0

    def write2ByteTxRx(self, port, servo, address, value):
        result = self._result()
        if result == COMM_SUCCESS:
            self.writes.append((servo, address, value))
        return result, 0

    def getTxRxResult(self, result):
        return "[TxRxResult] fake failure"

    def getRxPacketError(self, error):
        return "[RxPacketError] fake error"


@pytest.fixture
def fake_bus(monkeypatch):
    """Swap in fake hardware. Returns the fake packet handler to inspect."""
    packet = FakePacket()
    FakePort.opened = []
    monkeypatch.setattr(hw, "PortHandler", FakePort)
    monkeypatch.setattr(hw, "PacketHandler", lambda protocol: packet)
    monkeypatch.setattr(hw.time, "sleep", lambda seconds: None)
    return packet


@pytest.fixture
def no_port(monkeypatch):
    """Fail the test if anything tries to open a port at all."""
    def refuse(name):
        raise AssertionError("tried to open a port")
    monkeypatch.setattr(hw, "PortHandler", refuse)


# A comfortable pose inside the safe zone, as ticks.
SAFE_Q = np.array([0.0, -0.6, 0.6, 0.4, 0.0, 0.0])
SAFE_TICKS = hw.rad_to_ticks(SAFE_Q)
SAFE_TICKS[5] = (hw.MIN[5] + hw.MAX[5]) // 2   # gripper half open, inside any calibration
SAFE_POS = fk(SAFE_Q[:5])[:3, 3]


def test_safe_pose_assumption_holds():
    assert np.all((SAFE_TICKS >= hw.MIN) & (SAFE_TICKS <= hw.MAX))
    assert hw.in_safe_zone(SAFE_POS)


# ---- check_ticks / write_ticks ----

@pytest.mark.parametrize("bad, why", [
    (SAFE_TICKS[:5], "too few values"),
    (np.append(SAFE_TICKS, 2000), "too many values"),
    (np.where(np.arange(6) == 2, np.nan, SAFE_TICKS), "NaN"),
    (np.where(np.arange(6) == 2, np.inf, SAFE_TICKS), "infinity"),
    (SAFE_TICKS + 0.5, "not whole numbers"),
    (np.where(np.arange(6) == 1, hw.MIN[1] - 1, SAFE_TICKS), "below the safe range"),
    (np.where(np.arange(6) == 1, hw.MAX[1] + 1, SAFE_TICKS), "above the safe range"),
    ("2000", "a string"),
    (None, "None"),
])
def test_write_ticks_rejects_bad_commands_before_opening_the_port(no_port, bad, why):
    with pytest.raises(ValueError):
        hw.write_ticks("fake", bad)


def test_write_ticks_sends_a_valid_command_to_all_six_servos(fake_bus):
    hw.write_ticks("fake", SAFE_TICKS)
    assert [(s, a) for s, a, _ in fake_bus.writes] == [(s, 42) for s in range(1, 7)]
    assert [v for _, _, v in fake_bus.writes] == list(SAFE_TICKS)


# ---- set_torque ----

@pytest.mark.parametrize("bad", [1, 0, "on", None])
def test_set_torque_only_accepts_true_or_false(no_port, bad):
    with pytest.raises(TypeError):
        hw.set_torque("fake", bad)


# ---- communication failures ----

def test_one_garbled_reply_is_retried(fake_bus):
    fake_bus.failures = 1
    assert len(hw.read_ticks("fake")) == 6


def test_repeated_failures_raise_and_still_close_the_port(fake_bus):
    fake_bus.failures = 100
    with pytest.raises(RuntimeError):
        hw.read_ticks("fake")
    assert FakePort.opened and all(p.closed for p in FakePort.opened)


def test_a_failed_write_still_closes_the_port(fake_bus):
    fake_bus.failures = 100
    with pytest.raises(RuntimeError):
        hw.write_ticks("fake", SAFE_TICKS)
    assert all(p.closed for p in FakePort.opened)


# ---- plan_move: rejected targets and paths ----

@pytest.mark.parametrize("bad, why", [
    ([0.3, 0.0], "two numbers"),
    ([0.3, 0.0, 0.2, 0.1], "four numbers"),
    ([np.nan, 0.0, 0.2], "NaN"),
    ([np.inf, 0.0, 0.2], "infinity"),
    ("far away", "a string"),
    (None, "None"),
])
def test_plan_rejects_malformed_targets(bad, why):
    with pytest.raises(ValueError):
        hw.plan_move(SAFE_TICKS, bad)


@pytest.mark.parametrize("steps", [0, -5, 2.5, "10"])
def test_plan_rejects_bad_step_counts(steps):
    with pytest.raises(ValueError):
        hw.plan_move(SAFE_TICKS, SAFE_POS + [0, 0, 0.01], steps=steps)


def test_plan_rejects_a_target_that_is_too_far():
    with pytest.raises(ValueError, match="cm away"):
        hw.plan_move(SAFE_TICKS, SAFE_POS + [0, 0, hw.MAX_MOVE_DISTANCE + 0.01])


def test_plan_rejects_the_base_origin(monkeypatch):
    # The [0, 0, 0] mistake: inside the base. Even with no distance limit,
    # the safe zone must refuse it.
    monkeypatch.setattr(hw, "MAX_MOVE_DISTANCE", 10.0)
    with pytest.raises(ValueError, match="safe zone"):
        hw.plan_move(SAFE_TICKS, [0.0, 0.0, 0.0])


def test_plan_rejects_targets_below_the_minimum_height(monkeypatch):
    monkeypatch.setattr(hw, "MIN_TOOL_HEIGHT", SAFE_POS[2] + 0.005)
    with pytest.raises(ValueError, match="safe zone"):
        hw.plan_move(SAFE_TICKS, SAFE_POS + [0.01, 0, 0])


def test_plan_rejects_targets_too_close_to_the_pan_axis(monkeypatch):
    monkeypatch.setattr(hw, "MAX_MOVE_DISTANCE", 10.0)
    near_axis = np.array([hw.PAN_AXIS_XY[0] + 0.03, hw.PAN_AXIS_XY[1], 0.2])
    with pytest.raises(ValueError, match="safe zone"):
        hw.plan_move(SAFE_TICKS, near_axis)


def test_plan_rejects_unreachable_targets(monkeypatch):
    monkeypatch.setattr(hw, "MAX_MOVE_DISTANCE", 10.0)
    with pytest.raises(ValueError, match="can't reach"):
        hw.plan_move(SAFE_TICKS, [2.0, 0.0, 0.2])


def test_plan_rejects_a_large_joint_turn(monkeypatch):
    # A solver answer that swings the pan a long way, even though the tool
    # only has to move a little.
    swung = SAFE_Q[:5] + np.array([hw.MAX_JOINT_CHANGE + 0.2, 0, 0, 0, 0])
    monkeypatch.setattr(hw, "MAX_MOVE_DISTANCE", 10.0)
    monkeypatch.setattr(hw, "ik", lambda target, q0: swung)
    with pytest.raises(ValueError, match="would turn"):
        hw.plan_move(SAFE_TICKS, fk(swung)[:3, 3])


def test_plan_rejects_steps_that_jump(monkeypatch):
    with pytest.raises(ValueError, match="step too large"):
        hw.plan_move(SAFE_TICKS, SAFE_POS + [0, 0, 0.04], steps=1)


def test_plan_rejects_a_path_that_dips_out_of_the_safe_zone(monkeypatch):
    # The end is safe but the path in between is not.
    monkeypatch.setattr(hw, "in_safe_zone", lambda p: not (0.4 < np.linalg.norm(p - SAFE_POS) / 0.02 < 0.6))
    with pytest.raises(ValueError, match="path leaves"):
        hw.plan_move(SAFE_TICKS, SAFE_POS + [0, 0, 0.02])


def test_plan_rejects_a_start_pose_far_outside_the_servo_range():
    bad_start = np.where(np.arange(6) == 0, hw.MAX[0] + hw.START_TOLERANCE + 1, SAFE_TICKS)
    with pytest.raises(ValueError, match="outside its safe range"):
        hw.plan_move(bad_start, SAFE_POS + [0, 0, 0.01])


def test_plan_accepts_a_start_slightly_outside_and_pulls_it_inside(monkeypatch):
    # Like the elbow reading 3073 against a maximum of 3069. The target is a
    # small move from the pulled-in pose, so the plan should succeed. The safe
    # zone is opened up here because this test is only about the start reading.
    monkeypatch.setattr(hw, "MIN_TOOL_HEIGHT", -10.0)
    monkeypatch.setattr(hw, "MIN_TOOL_RADIUS", 0.0)
    start = SAFE_TICKS.copy()
    start[2] = hw.MAX[2] + 4
    pulled_in = np.clip(start, hw.MIN, hw.MAX)
    target = fk(hw.ticks_to_rad(pulled_in)[:5])[:3, 3] + np.array([0.0, 0.0, 0.005])
    goal, commands = hw.plan_move(start, target, steps=20)
    assert all(np.all((c >= hw.MIN) & (c <= hw.MAX)) for c in commands)


@pytest.mark.parametrize("offset", [0, 4, hw.START_TOLERANCE])
def test_check_start_accepts_small_overshoots(offset):
    start = SAFE_TICKS.copy()
    start[2] = hw.MAX[2] + offset
    out = hw.check_start(start)
    assert out[2] == hw.MAX[2]
    assert np.array_equal(np.delete(out, 2), np.delete(SAFE_TICKS, 2))


@pytest.mark.parametrize("bad", [
    np.where(np.arange(6) == 2, hw.MAX[2] + hw.START_TOLERANCE + 1, SAFE_TICKS),
    np.where(np.arange(6) == 1, hw.MIN[1] - hw.START_TOLERANCE - 1, SAFE_TICKS),
    SAFE_TICKS[:5],
    np.where(np.arange(6) == 0, np.nan, SAFE_TICKS),
])
def test_check_start_rejects_large_overshoots_and_bad_readings(bad):
    with pytest.raises(ValueError):
        hw.check_start(bad)


# ---- plan_move: a valid move ----

def test_plan_for_a_small_valid_move():
    target = SAFE_POS + np.array([0.0, 0.0, 0.02])
    goal, commands = hw.plan_move(SAFE_TICKS, target, steps=50)
    assert len(commands) == 50
    assert all(c.shape == (6,) and np.issubdtype(c.dtype, np.integer) for c in commands)
    assert all(c[5] == SAFE_TICKS[5] for c in commands), "the gripper must not move"
    final = fk(ticks_to_rad(commands[-1])[:5])[:3, 3]
    assert np.linalg.norm(final - target) < 0.002
    steps = np.diff(np.vstack([SAFE_TICKS] + commands), axis=0)
    assert np.max(np.abs(steps)) <= hw.MAX_TICK_STEP


# ---- move_to: nothing is sent when the plan is rejected ----

@pytest.mark.parametrize("seconds", [0, -1, np.nan, np.inf])
def test_move_to_rejects_bad_durations(fake_bus, seconds):
    with pytest.raises(ValueError):
        hw.move_to("fake", SAFE_POS + [0, 0, 0.01], seconds=seconds)
    assert fake_bus.writes == []


def test_move_to_sends_nothing_for_an_unsafe_target(fake_bus, monkeypatch):
    monkeypatch.setattr(hw, "read_ticks", lambda port: SAFE_TICKS.copy())
    with pytest.raises(ValueError):
        hw.move_to("fake", [0.0, 0.0, 0.0])
    assert fake_bus.writes == [], "a rejected move must not write any goal"


def test_move_to_sends_every_planned_step_for_a_valid_target(fake_bus, monkeypatch):
    monkeypatch.setattr(hw, "read_ticks", lambda port: SAFE_TICKS.copy())
    hw.move_to("fake", SAFE_POS + [0, 0, 0.01], steps=20)
    assert len(fake_bus.writes) == 20 * 6


# ---- mirror ----

class FakeArms:
    """Separate fake readings for the leader and follower, and a log of what was sent."""

    def __init__(self, monkeypatch, leader_readings, follower_start):
        self.leader_readings = [np.asarray(r) for r in leader_readings]
        self.follower = np.asarray(follower_start)
        self.sent = {"leader": [], "follower": []}
        self.torque = {}
        arms = self

        class FakeBus:
            def __init__(self, port):
                self.port_name = port

            def read(self):
                return arms.read(self.port_name)

            def write(self, ticks):
                arms.write(self.port_name, ticks)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

        monkeypatch.setattr(hw, "Bus", FakeBus)
        monkeypatch.setattr(hw, "configure_follower", lambda port: [])
        monkeypatch.setattr(hw, "read_ticks", self.read)
        monkeypatch.setattr(hw, "write_ticks", self.write)
        monkeypatch.setattr(hw, "set_torque", lambda port, on: self.torque.__setitem__(port, on))
        monkeypatch.setattr(hw.time, "sleep", lambda seconds: None)

    def read(self, port):
        if port == "leader":
            reading = self.leader_readings[0]
            if len(self.leader_readings) > 1:
                self.leader_readings.pop(0)
            return reading.copy()
        return self.follower.copy()

    def write(self, port, ticks):
        ticks = hw.check_ticks(ticks)   # the real safety check still applies
        self.sent[port].append(ticks)
        if port == "follower":
            self.follower = ticks


def test_mirror_never_moves_the_leader(monkeypatch):
    arms = FakeArms(monkeypatch, [SAFE_TICKS], SAFE_TICKS)
    hw.mirror("leader", "follower", max_updates=5)
    assert arms.sent["leader"] == []
    assert arms.torque["leader"] is False


def test_mirror_eases_in_instead_of_jumping(monkeypatch):
    far_start = SAFE_TICKS + np.array([300, -300, 300, -300, 0, 0])
    arms = FakeArms(monkeypatch, [SAFE_TICKS], far_start)
    hw.mirror("leader", "follower", ease_steps=60, max_updates=0)
    path = np.vstack([far_start] + arms.sent["follower"])
    assert np.max(np.abs(np.diff(path, axis=0))) <= 10, "the first moves should be small"
    assert np.array_equal(arms.sent["follower"][-1], hw.leader_to_follower(SAFE_TICKS))


def test_mirror_clamps_leader_readings_outside_the_follower_range(monkeypatch):
    # The case that stopped the old version: the leader's shoulder_lift is
    # below the follower's minimum.
    low = SAFE_TICKS.copy()
    low[1] = hw.MIN[1] - 200
    arms = FakeArms(monkeypatch, [low], SAFE_TICKS)
    hw.mirror("leader", "follower", max_updates=50)
    sent = np.vstack(arms.sent["follower"])
    assert np.all(sent >= hw.MIN) and np.all(sent <= hw.MAX)
    assert sent[-1][1] == hw.MIN[1]


def test_mirror_ease_in_respects_its_speed_limit_for_large_gaps(monkeypatch):
    # Like the real arms: elbow about 900 ticks apart. The ease must take long
    # enough that no update moves faster than EASE_TICKS_PER_SECOND allows.
    target = hw.leader_to_follower(SAFE_TICKS)
    far = target.copy()
    far[2] = max(hw.MIN[2], target[2] - 900)
    arms = FakeArms(monkeypatch, [SAFE_TICKS], far)
    hw.mirror("leader", "follower", fps=60, ease_steps=10, max_updates=0)
    sent = np.vstack([far] + arms.sent["follower"])
    per_update = np.max(np.abs(np.diff(sent, axis=0)))
    assert per_update <= np.ceil(hw.EASE_TICKS_PER_SECOND / 60) + 1
    assert np.array_equal(sent[-1], target)


def test_mirror_limits_glitch_sized_jumps(monkeypatch):
    jumped = SAFE_TICKS + np.array([400, 0, 0, 0, 0, 0])
    arms = FakeArms(monkeypatch, [SAFE_TICKS, jumped], SAFE_TICKS)
    hw.mirror("leader", "follower", ease_steps=1, max_step=40, max_updates=20)
    sent = np.vstack(arms.sent["follower"])
    assert np.max(np.abs(np.diff(sent, axis=0))) <= 40
    assert np.array_equal(sent[-1], hw.leader_to_follower(jumped)), "it should still get there"


def test_mirror_follows_normal_hand_speed_without_lag(monkeypatch):
    # Like LeRobot: a normal move (here 100 ticks in one update, about 9 degrees
    # in 1/60 s) is copied straight away, not spread over several updates.
    moved = SAFE_TICKS + np.array([0, 100, 0, 0, 0, 0])
    arms = FakeArms(monkeypatch, [SAFE_TICKS, moved], SAFE_TICKS)
    hw.mirror("leader", "follower", ease_steps=1, max_updates=2)
    assert np.array_equal(arms.sent["follower"][-1], hw.leader_to_follower(moved))


# ---- leader_to_follower ----

def test_leader_midpoint_maps_to_follower_midpoint():
    leader_mid = np.round((hw.LEADER_MIN + hw.LEADER_MAX) / 2)
    follower_mid = np.round((hw.MIN + hw.MAX) / 2)
    assert np.all(np.abs(hw.leader_to_follower(leader_mid)[:5] - follower_mid[:5]) <= 1)


def test_arm_joint_moves_carry_over_tick_for_tick():
    base = np.round((hw.LEADER_MIN + hw.LEADER_MAX) / 2)
    moved = base + np.array([120, -80, 60, -40, 200, 0])
    diff = hw.leader_to_follower(moved) - hw.leader_to_follower(base)
    assert np.array_equal(diff[:5], [120, -80, 60, -40, 200])


def test_gripper_maps_by_fraction_of_its_range():
    base = np.round((hw.LEADER_MIN + hw.LEADER_MAX) / 2)
    for fraction in (0.0, 0.25, 1.0):
        reading = base.copy()
        reading[5] = hw.LEADER_MIN[5] + fraction * (hw.LEADER_MAX[5] - hw.LEADER_MIN[5])
        expected = hw.MIN[5] + fraction * (hw.MAX[5] - hw.MIN[5])
        assert abs(hw.leader_to_follower(reading)[5] - expected) <= 1


def test_leader_readings_past_the_follower_range_are_clamped():
    reading = np.round((hw.LEADER_MIN + hw.LEADER_MAX) / 2)
    reading[1] = -5000
    reading[2] = 9000
    out = hw.leader_to_follower(reading)
    assert out[1] == hw.MIN[1] and out[2] == hw.MAX[2]
    assert np.all((out >= hw.MIN) & (out <= hw.MAX))


@pytest.mark.parametrize("bad", [SAFE_TICKS[:5], np.where(np.arange(6) == 0, np.nan, SAFE_TICKS), "x"])
def test_leader_to_follower_rejects_bad_readings(bad):
    with pytest.raises(ValueError):
        hw.leader_to_follower(bad)


def test_calibration_files_are_the_ones_the_servos_use():
    # The older follower_arm.json had different ranges; MIN and MAX must come
    # from my_awesome_follower_arm.json, which matched the servos' registers.
    assert hw.MAX[2] == 3104 and hw.MIN[5] == 1521 and hw.MAX[5] == 3008


def test_mirror_stops_cleanly_on_interrupt(monkeypatch, capsys):
    arms = FakeArms(monkeypatch, [SAFE_TICKS], SAFE_TICKS)
    calls = {"n": 0}
    real_read = arms.read

    def read_then_interrupt(port):
        if port == "leader":
            calls["n"] += 1
            if calls["n"] > 3:
                raise KeyboardInterrupt
        return real_read(port)

    arms.read = read_then_interrupt   # the fake bus reads through this
    hw.mirror("leader", "follower", max_updates=None)
    assert "holding its last position" in capsys.readouterr().out


def test_mirror_starts_when_the_follower_is_slightly_past_its_range(monkeypatch):
    # The real case: elbow at 3073 with a recorded maximum of 3069.
    start = SAFE_TICKS.copy()
    start[2] = hw.MAX[2] + 4
    arms = FakeArms(monkeypatch, [SAFE_TICKS], start)
    hw.mirror("leader", "follower", max_updates=5)
    sent = np.vstack(arms.sent["follower"])
    assert np.all(sent >= hw.MIN) and np.all(sent <= hw.MAX)


def test_mirror_refuses_to_start_if_the_follower_reading_is_bad(monkeypatch):
    bad = SAFE_TICKS.copy()
    bad[0] = hw.MAX[0] + hw.START_TOLERANCE + 50
    arms = FakeArms(monkeypatch, [SAFE_TICKS], bad)
    with pytest.raises(ValueError):
        hw.mirror("leader", "follower", max_updates=1)
    assert arms.sent["follower"] == []


# ---- Bus: one open port, one message for all 6 servos ----

class FakeSyncRead:
    fail = 0
    positions = list(range(2001, 2007))

    def __init__(self, port, ph, address, length):
        self.ids = []

    def addParam(self, servo):
        self.ids.append(servo)
        return True

    def txRxPacket(self):
        if FakeSyncRead.fail > 0:
            FakeSyncRead.fail -= 1
            return COMM_FAIL
        return COMM_SUCCESS

    def isAvailable(self, servo, address, length):
        return True

    def getData(self, servo, address, length):
        return FakeSyncRead.positions[servo - 1]


class FakeSyncWrite:
    fail = 0
    sent = []

    def __init__(self, port, ph, address, length):
        self.address, self.params = address, {}

    def clearParam(self):
        self.params = {}

    def addParam(self, servo, data):
        self.params[servo] = data
        return True

    def txPacket(self):
        if FakeSyncWrite.fail > 0:
            FakeSyncWrite.fail -= 1
            return COMM_FAIL
        FakeSyncWrite.sent.append((self.address, dict(self.params)))
        return COMM_SUCCESS


@pytest.fixture
def fake_sync(fake_bus, monkeypatch):
    FakeSyncRead.fail = FakeSyncWrite.fail = 0
    FakeSyncWrite.sent = []
    monkeypatch.setattr(hw, "GroupSyncRead", FakeSyncRead)
    monkeypatch.setattr(hw, "GroupSyncWrite", FakeSyncWrite)


def test_bus_reads_all_six_in_one_message(fake_sync):
    with hw.Bus("fake") as bus:
        assert list(bus.read()) == FakeSyncRead.positions


def test_bus_write_sends_one_message_to_goal_position(fake_sync):
    with hw.Bus("fake") as bus:
        bus.write(SAFE_TICKS)
    assert len(FakeSyncWrite.sent) == 1
    address, params = FakeSyncWrite.sent[0]
    assert address == 42
    decoded = [params[s][0] + 256 * params[s][1] for s in range(1, 7)]
    assert decoded == list(SAFE_TICKS)


def test_bus_retries_one_garbled_message(fake_sync):
    FakeSyncRead.fail = FakeSyncWrite.fail = 1
    with hw.Bus("fake") as bus:
        bus.read()
        bus.write(SAFE_TICKS)


def test_bus_gives_up_after_repeated_failures(fake_sync):
    FakeSyncRead.fail = 100
    with pytest.raises(RuntimeError):
        with hw.Bus("fake") as bus:
            bus.read()
    assert all(p.closed for p in FakePort.opened), "the port must close after an error"


@pytest.mark.parametrize("bad", [
    np.where(np.arange(6) == 1, hw.MAX[1] + 1, SAFE_TICKS),
    SAFE_TICKS[:5],
    SAFE_TICKS + 0.5,
])
def test_bus_write_checks_before_sending(fake_sync, bad):
    with hw.Bus("fake") as bus:
        with pytest.raises(ValueError):
            bus.write(bad)
    assert FakeSyncWrite.sent == []


# ---- configure_follower: LeRobot's servo settings ----

class RegisterPacket(FakePacket):
    """A fake bus that remembers register values per servo."""

    def __init__(self, registers):
        super().__init__()
        self.registers = registers   # {servo: {address: value}}
        self.register_writes = []

    def read1ByteTxRx(self, port, servo, address):
        return self.registers[servo].get(address, 0), COMM_SUCCESS, 0

    def read2ByteTxRx(self, port, servo, address):
        return self.registers[servo].get(address, 0), COMM_SUCCESS, 0

    def write1ByteTxRx(self, port, servo, address, value):
        self.registers[servo][address] = value
        self.register_writes.append((servo, address, value))
        return COMM_SUCCESS, 0

    def write2ByteTxRx(self, port, servo, address, value):
        return self.write1ByteTxRx(port, servo, address, value)


def lerobot_registers(torque=0):
    regs = {}
    for servo in range(1, 7):
        wanted = hw.FOLLOWER_SETTINGS + (hw.GRIPPER_SETTINGS if servo == 6 else [])
        regs[servo] = {address: value for _, address, _, value in wanted}
        regs[servo][40] = torque
    return regs


@pytest.fixture
def registers(monkeypatch):
    def install(regs):
        packet = RegisterPacket(regs)
        FakePort.opened = []
        monkeypatch.setattr(hw, "PortHandler", FakePort)
        monkeypatch.setattr(hw, "PacketHandler", lambda protocol: packet)
        return packet
    return install


def test_configure_does_nothing_when_settings_already_match(registers):
    packet = registers(lerobot_registers(torque=1))
    assert hw.configure_follower("fake") == []
    assert packet.register_writes == []


def test_configure_restores_settings_lost_after_a_power_cycle(registers):
    regs = lerobot_registers(torque=0)
    for servo in range(1, 7):
        regs[servo][41] = 0     # acceleration back to 0, as seen after power-up
        regs[servo][85] = 0
    packet = registers(regs)
    changes = hw.configure_follower("fake")
    assert len(changes) == 12
    assert all(packet.registers[s][41] == 254 and packet.registers[s][85] == 254 for s in range(1, 7))


def test_configure_never_writes_while_the_arm_is_powered(registers):
    regs = lerobot_registers(torque=1)
    regs[3][21] = 32            # one setting differs, and torque is on
    packet = registers(regs)
    with pytest.raises(RuntimeError, match="torque is on"):
        hw.configure_follower("fake")
    assert packet.register_writes == [], "it must not change anything on a powered arm"
    assert all(p.closed for p in FakePort.opened)


def test_configure_applies_the_gripper_limits_only_to_the_gripper(registers):
    regs = lerobot_registers(torque=0)
    regs[6][16] = 1000
    packet = registers(regs)
    changes = hw.configure_follower("fake")
    assert [(s, name) for s, name, _, _ in changes] == [(6, "Max_Torque_Limit")]
    assert packet.registers[6][16] == 500
    assert all(16 not in packet.registers[s] for s in range(1, 6))


def test_configure_matches_lerobot_values():
    settings = {name: value for name, _, _, value in hw.FOLLOWER_SETTINGS}
    assert settings == {"Return_Delay_Time": 0, "Maximum_Acceleration": 254, "Acceleration": 254,
                        "Operating_Mode": 0, "P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 32}
