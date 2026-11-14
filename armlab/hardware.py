"""STAGE 5 - Talk to the real servos yourself (no LeRobot).

!! Do this stage with the arm in a safe pose, clear of the table, and with
!! Claude watching the first time. A wrong sign or offset makes the arm
!! slam into its limit.

The STS3215 is 4096 ticks per revolution. Registers you need (address, bytes):
    Torque_Enable      40, 1     0 = limp, 1 = holds position
    Goal_Position      42, 2
    Present_Position   56, 2
Library: scservo_sdk (already installed):  PortHandler, PacketHandler(0),
GroupSyncRead / GroupSyncWrite to talk to all 6 motors in one packet.

Ports:  follower (white) /dev/cu.usbmodem5B901029181
        leader   (black) /dev/cu.usbmodem5B901005521
Baud 1_000_000. Motor IDs 1..6 = pan, lift, elbow, wrist_flex, wrist_roll, gripper.

Your job:
  1. read_ticks(): read Present_Position for IDs 1-6. Move the LEADER by hand
     and watch numbers change (leader is safe: it never moves on its own).
  2. ticks_to_rad / rad_to_ticks: figure out the mapping so that your fk()
     on the real reading matches where the real gripper is. You'll have to
     discover the zero offset and the SIGN of each joint vs. the MuJoCo model.
     (Calibration files in ~/.cache/huggingface/lerobot/calibration help.)
  3. Then: leader -> your FK -> your IK -> follower. Your own teleop, through
     Cartesian space.
"""
import json
import numpy as np
import time
from pathlib import Path
from .ik import ik
from .fk import fk, LINKS
from scservo_sdk import (PortHandler, PacketHandler, COMM_SUCCESS,
                         GroupSyncRead, GroupSyncWrite, SCS_LOBYTE, SCS_HIBYTE)

TICKS_PER_REV = 4096
MAX_TICK_STEP = 40          # biggest change for any servo between two commands

# Limits on what move_to is allowed to do in one call. Adjust these for your setup.
MAX_MOVE_DISTANCE = 0.05    # metres the tool may travel in one call
MAX_JOINT_CHANGE = 0.5      # radians (about 29 degrees) any joint may turn in one call
MIN_TOOL_HEIGHT = 0.0       # metres: the tool must stay at or above this z
MIN_TOOL_RADIUS = 0.10      # metres: the tool must stay this far from the pan axis

COMM_RETRIES = 3            # attempts per servo message before giving up

# MIN and MAX are just the furthest points seen during calibration, so a
# resting arm can read slightly past them. A starting reading up to this many
# ticks outside is accepted and pulled back inside on the first command.
START_TOLERANCE = 50        # ticks, about 4 degrees

# The pan joint turns about a vertical axis through the first link's position.
PAN_AXIS_XY = np.array (LINKS[0][0][:2])

FOLLOWER_PORT = "/dev/cu.usbmodem5B901029181"
LEADER_PORT = "/dev/cu.usbmodem5B901005521"

ZERO = [2000, 2000, 2000, 2000, 2000, 1500]
SIGN = [+1, +1, +1, +1, +1, +1]

# LeRobot's calibration files. These are the ones whose homing offsets and
# ranges match what is actually stored in each arm's servos (checked by
# reading registers 31, 9 and 11). The older follower_arm.json and
# leader_arm.json match neither arm.
CALIBRATION_DIR = Path ("~/.cache/huggingface/lerobot/calibration").expanduser ()
CALIBRATION = json.loads ((CALIBRATION_DIR / "robots/so_follower/my_awesome_follower_arm.json").read_text ())
LEADER_CALIBRATION = json.loads ((CALIBRATION_DIR / "teleoperators/so_leader/my_awesome_leader_arm.json").read_text ())

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MIN = np.array([CALIBRATION[n]["range_min"] for n in JOINT_NAMES])
MAX = np.array([CALIBRATION[n]["range_max"] for n in JOINT_NAMES])
LEADER_MIN = np.array([LEADER_CALIBRATION[n]["range_min"] for n in JOINT_NAMES])
LEADER_MAX = np.array([LEADER_CALIBRATION[n]["range_max"] for n in JOINT_NAMES])

MIRROR_FPS = 60             # LeRobot's teleop rate
MIRROR_MAX_STEP = 150       # ticks per update, only to catch glitches: about 9000 ticks/s at 60 Hz
EASE_TICKS_PER_SECOND = 500 # how fast the follower may move while easing into the leader's pose (about 44 deg/s)

def _open (port_name):
    """Open a port at the servos' speed. Returns (port, packet)."""
    port = PortHandler (port_name)
    if not port.openPort():
        raise RuntimeError(f"could not open {port_name}")
    port.setBaudRate (1_000_000)
    return port, PacketHandler (0)


def _talk (packet, servo, send):
    """Run one servo message, retrying if the reply comes back garbled.

    `send` does the read or write and returns its result tuple, whose
    second-to-last item is the communication result and last is the servo error.
    """
    for attempt in range (COMM_RETRIES):
        reply = send ()
        result, error = reply[-2], reply[-1]
        if result == COMM_SUCCESS:
            if error != 0:
                print(f"warning: servo {servo}: {packet.getRxPacketError(error)}")
            return reply
    raise RuntimeError(f"servo {servo}: {packet.getTxRxResult(result)} "
                       f"(failed {COMM_RETRIES} times)")


def read_ticks(port_name):
    port, packet = _open (port_name)
    try:
        readings = list ()
        for servo in range (1, 6 + 1):
            value, _, _ = _talk (packet, servo, lambda: packet.read2ByteTxRx (port, servo, 56))
            readings.append (value)
    finally:
        port.closePort ()   # runs even after an error, so the port never stays open
    return np.array (readings)

def ticks_to_rad(ticks):
    q = np.zeros (len (ticks)) 

    for i in range (len (ticks)):
        si = SIGN[i]
        zi = ZERO[i]
        qi = si * (ticks[i] - zi) * ((2 * np.pi) / TICKS_PER_REV)
        q[i] = qi

    return q

def rad_to_ticks(q):
    ticks = np.zeros (len (q))

    for i in range (len (q)):
        ticks[i] = SIGN[i] * q[i] * (TICKS_PER_REV / (2 * np.pi)) + ZERO[i]

    return np.round(ticks).astype (int)

def set_torque(port_name, on):
    if not isinstance (on, (bool, np.bool_)):
        raise TypeError(f"on must be True or False, got {on!r}")
    value = 1 if on else 0

    port, packet = _open (port_name)
    try:
        for servo in range (1, 6 + 1):
            _talk (packet, servo, lambda: packet.write1ByteTxRx (port, servo, 40, value))
    finally:
        port.closePort ()


# The servo settings LeRobot applies every time it connects to the follower
# (SOFollower.configure and FeetechMotorsBus.configure_motors), as
# (name, address, bytes, value). Some reset when the arm loses power, which is
# why they need setting again rather than once.
FOLLOWER_SETTINGS = [
    ("Return_Delay_Time",    7,  1, 0),     # reply in 2 us instead of 500 us
    ("Maximum_Acceleration", 85, 1, 254),   # fastest acceleration and deceleration
    ("Acceleration",         41, 1, 254),
    ("Operating_Mode",       33, 1, 0),     # position control
    ("P_Coefficient",        21, 1, 16),    # softer than the default 32, to avoid shaking
    ("I_Coefficient",        23, 1, 0),
    ("D_Coefficient",        22, 1, 32),
]
# Extra limits LeRobot puts on the gripper so it can't burn out when squeezing.
GRIPPER_SETTINGS = [
    ("Max_Torque_Limit",   16, 2, 500),     # 50% of maximum torque
    ("Protection_Current", 28, 2, 250),     # 50% of maximum current
    ("Overload_Torque",    36, 1, 25),      # 25% torque when overloaded
]


def configure_follower (port_name):
    """Apply LeRobot's follower servo settings. Returns the list of changes made.

    Only settings that differ are written. LeRobot turns torque off while it
    writes these, which would drop a powered arm, so if anything needs changing
    while torque is on, this raises instead: support the arm, turn torque off
    with set_torque(port, False), and run it again.
    """
    port, packet = _open (port_name)
    try:
        def read (servo, address, size):
            fn = packet.read2ByteTxRx if size == 2 else packet.read1ByteTxRx
            value, _, _ = _talk (packet, servo, lambda: fn (port, servo, address))
            return value

        def write (servo, address, size, value):
            fn = packet.write2ByteTxRx if size == 2 else packet.write1ByteTxRx
            _talk (packet, servo, lambda: fn (port, servo, address, value))

        changes = []
        for servo in range (1, 6 + 1):
            wanted = FOLLOWER_SETTINGS + (GRIPPER_SETTINGS if servo == 6 else [])
            for name, address, size, value in wanted:
                current = read (servo, address, size)
                if current != value:
                    changes.append ((servo, name, address, size, current, value))

        if not changes:
            return []

        torque_on = [s for s in range (1, 6 + 1) if read (s, 40, 1) == 1]
        if torque_on:
            raise RuntimeError(
                f"{len (changes)} servo settings need changing, but torque is on for servos "
                f"{torque_on}. Support the arm, run set_torque(port, False), then try again.")

        for servo, name, address, size, current, value in changes:
            write (servo, address, size, value)
        return [(servo, name, current, value) for servo, name, _, _, current, value in changes]
    finally:
        port.closePort ()


def check_ticks (ticks):
    """Raise ValueError unless ticks is 6 whole numbers inside the safe range."""
    try:
        ticks = np.asarray (ticks, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"ticks must be 6 numbers, got {ticks!r}")
    if ticks.shape != (6,):
        raise ValueError(f"ticks must be 6 numbers, got shape {ticks.shape}")
    if not np.all (np.isfinite (ticks)):
        raise ValueError(f"ticks contain NaN or infinity: {ticks}")
    if not np.all (ticks == np.round (ticks)):
        raise ValueError(f"ticks must be whole numbers: {ticks}")
    if np.any (ticks < MIN) or np.any (ticks > MAX):
        raise ValueError(f"ticks out of safe range: {ticks}")
    return ticks.astype (int)


def check_start (ticks):
    """Accept a starting reading slightly outside the range, and pull it inside.

    Raises ValueError if any joint is more than START_TOLERANCE outside,
    which suggests a calibration or sensor problem rather than normal sag.
    """
    ticks = np.asarray (ticks, dtype=float)
    if ticks.shape != (6,) or not np.all (np.isfinite (ticks)):
        raise ValueError(f"start reading must be 6 numbers, got {ticks}")
    outside = np.maximum (MIN - ticks, ticks - MAX)
    if np.any (outside > START_TOLERANCE):
        joint = JOINT_NAMES[int (np.argmax (outside))]
        raise ValueError(f"{joint} reads {int (np.max (outside))} ticks outside its safe range "
                         f"(more than {START_TOLERANCE}); check calibration before moving: {ticks}")
    return np.clip (np.round (ticks), MIN, MAX).astype (int)


def write_ticks(port_name, ticks):
    # Writing Goal_Position also turns torque on, so this moves the arm.
    # Everything is checked before the port is even opened.
    ticks = check_ticks (ticks)

    port, packet = _open (port_name)
    try:
        for servo in range (1, 6 + 1):
            goal = int (ticks[servo - 1])
            _talk (packet, servo, lambda: packet.write2ByteTxRx (port, servo, 42, goal))
    finally:
        port.closePort ()

class Bus:
    """A port kept open for repeated use, talking to all 6 servos per message.

    read_ticks and write_ticks reopen the port every call, which costs about
    11 ms each time. For a fast loop, open a Bus once instead:

        with Bus(FOLLOWER_PORT) as bus:
            ticks = bus.read()
            bus.write(ticks)
    """

    def __init__ (self, port_name):
        self.port, self.packet = _open (port_name)
        self.reader = GroupSyncRead (self.port, self.packet, 56, 2)    # Present_Position
        self.writer = GroupSyncWrite (self.port, self.packet, 42, 2)   # Goal_Position
        for servo in range (1, 6 + 1):
            self.reader.addParam (servo)

    def read (self):
        """All 6 positions in one message, retrying if a reply is garbled."""
        for attempt in range (COMM_RETRIES):
            result = self.reader.txRxPacket ()
            if result == COMM_SUCCESS and all (
                    self.reader.isAvailable (s, 56, 2) for s in range (1, 6 + 1)):
                return np.array ([self.reader.getData (s, 56, 2) for s in range (1, 6 + 1)])
        raise RuntimeError(f"group read failed {COMM_RETRIES} times: "
                           f"{self.packet.getTxRxResult (result)}")

    def write (self, ticks):
        """All 6 goals in one message. Checked first, like write_ticks."""
        ticks = check_ticks (ticks)
        self.writer.clearParam ()
        for servo in range (1, 6 + 1):
            value = int (ticks[servo - 1])
            self.writer.addParam (servo, [SCS_LOBYTE (value), SCS_HIBYTE (value)])
        for attempt in range (COMM_RETRIES):
            result = self.writer.txPacket ()
            if result == COMM_SUCCESS:
                return
        raise RuntimeError(f"group write failed {COMM_RETRIES} times: "
                           f"{self.packet.getTxRxResult (result)}")

    def close (self):
        self.port.closePort ()

    def __enter__ (self):
        return self

    def __exit__ (self, *exc):
        self.close ()   # closes the port even after an error


def leader_to_follower (leader_ticks):
    """Convert a leader reading to the follower ticks for the same pose.

    This is how LeRobot matches the arms: each arm is measured relative to its
    own calibration, so they agree even though their raw ticks differ.
      - Arm joints: the same angle away from each arm's range midpoint. Both
        arms use 4096 ticks per turn, so this is a shift by the midpoints.
      - Gripper: the same fraction of each gripper's open-to-closed range,
        because the two grippers travel different amounts.
    The result is clamped to the follower's safe range.
    """
    leader_ticks = np.asarray (leader_ticks, dtype=float)
    if leader_ticks.shape != (6,) or not np.all (np.isfinite (leader_ticks)):
        raise ValueError(f"leader reading must be 6 numbers, got {leader_ticks}")

    leader_mid = (LEADER_MIN + LEADER_MAX) / 2
    follower_mid = (MIN + MAX) / 2
    out = leader_ticks - leader_mid + follower_mid

    grip = np.clip (leader_ticks[5], LEADER_MIN[5], LEADER_MAX[5])
    fraction = (grip - LEADER_MIN[5]) / (LEADER_MAX[5] - LEADER_MIN[5])
    out[5] = MIN[5] + fraction * (MAX[5] - MIN[5])

    return np.clip (np.round (out), MIN, MAX).astype (int)


def mirror (leader, follower, fps=MIRROR_FPS, max_step=MIRROR_MAX_STEP,
            ease_steps=60, max_updates=None):
    """Make the follower copy the leader, which you move by hand.

    Works like LeRobot's teleop: a fixed-rate loop that reads the leader,
    converts each joint through both arms' calibrations, and sends the result
    straight to the follower. The leader is never commanded to move.

    Safety, beyond LeRobot's defaults: the follower eases into the leader's
    pose first, every command stays in the follower's safe range, and no joint
    jumps more than max_step ticks in one update (to catch glitches, not to
    slow normal motion). Stop with Interrupt (Ctrl-C): the follower holds its
    last position.

    max_updates stops after that many updates, for testing.
    """
    period = 1.0 / fps
    set_torque (leader, False)   # keep the leader limp so you can move it

    # Same servo settings LeRobot applies, such as full acceleration. Some of
    # them reset when the arm loses power.
    changed = configure_follower (follower)
    if changed:
        print(f"applied {len (changed)} LeRobot servo settings to the follower")

    with Bus (leader) as lead, Bus (follower) as follow:
        current = check_start (follow.read ())
        target = leader_to_follower (lead.read ())

        # Ease to the leader's pose, so the first command is not a sudden swing.
        # Larger gaps get more steps, so the ease never goes faster than
        # EASE_TICKS_PER_SECOND.
        gap = int (np.max (np.abs (target - current)))
        steps = max (ease_steps, int (np.ceil (gap * fps / EASE_TICKS_PER_SECOND)))
        for s in np.linspace (0, 1, steps + 1)[1:]:
            follow.write (np.round (current + s * (target - current)).astype (int))
            time.sleep (period)
        current = target

        updates = 0
        started = time.perf_counter ()
        next_tick = started
        try:
            while max_updates is None or updates < max_updates:
                target = leader_to_follower (lead.read ())
                change = np.clip (target - current, -max_step, max_step)
                current = current + change
                follow.write (current)
                updates += 1

                # Sleep only for what is left of this update's time slot, so the
                # rate stays at fps however long the reads and writes took.
                next_tick += period
                remaining = next_tick - time.perf_counter ()
                if remaining > 0:
                    time.sleep (remaining)
                else:
                    next_tick = time.perf_counter ()   # running late: don't try to catch up
        except KeyboardInterrupt:
            seconds = time.perf_counter () - started
            rate = updates / seconds if seconds > 0 else 0
            print(f"stopped after {updates} updates ({rate:.0f} per second): "
                  f"the follower is holding its last position")

def in_safe_zone (point):
    """True if a tool position is high enough and far enough from the pan axis."""
    radius = np.linalg.norm (np.asarray (point)[:2] - PAN_AXIS_XY)
    return point[2] >= MIN_TOOL_HEIGHT and radius >= MIN_TOOL_RADIUS


def plan_move (start_ticks, target, steps=100):
    """Work out every command for a move, checking all of them before any are sent.

    Returns (goal angles, list of tick commands). Raises ValueError for any
    target or path that isn't safe, so nothing moves.
    """
    try:
        target = np.asarray (target, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"target must be 3 numbers (x, y, z in metres), got {target!r}")
    if target.shape != (3,):
        raise ValueError(f"target must be 3 numbers (x, y, z in metres), got shape {target.shape}")
    if not np.all (np.isfinite (target)):
        raise ValueError(f"target contains NaN or infinity: {target}")
    if not isinstance (steps, (int, np.integer)) or steps < 1:
        raise ValueError(f"steps must be a whole number of at least 1, got {steps!r}")

    start_ticks = check_start (start_ticks)
    q_init = ticks_to_rad (start_ticks)
    start_pos = fk (q_init[:5])[:3, 3]

    distance = np.linalg.norm (target - start_pos)
    if distance > MAX_MOVE_DISTANCE:
        raise ValueError(f"target is {distance * 100:.1f} cm away; the limit is "
                         f"{MAX_MOVE_DISTANCE * 100:.0f} cm per move")
    if not in_safe_zone (target):
        raise ValueError(f"target {np.round (target, 3)} is outside the safe zone "
                         f"(z >= {MIN_TOOL_HEIGHT} m and >= {MIN_TOOL_RADIUS} m from the pan axis)")

    goal = ik (target, q0=q_init[:5])
    miss = np.linalg.norm (fk (goal)[:3, 3] - target)
    if miss > 0.002:
        raise ValueError(f"IK can't reach that target (off by {miss * 1000:.1f} mm)")

    turn = np.abs (goal - q_init[:5])
    if np.max (turn) > MAX_JOINT_CHANGE:
        joint = JOINT_NAMES[int (np.argmax (turn))]
        raise ValueError(f"{joint} would turn {np.degrees (np.max (turn)):.0f} degrees; the limit is "
                         f"{np.degrees (MAX_JOINT_CHANGE):.0f} per move")

    commands = []
    prev = start_ticks
    for s in np.linspace (0, 1, steps + 1)[1:]:
        q = q_init[:5] + s * (goal - q_init[:5])
        if not in_safe_zone (fk (q)[:3, 3]):
            raise ValueError(f"the path leaves the safe zone at {np.round (fk (q)[:3, 3], 3)}")

        ticks = np.append (rad_to_ticks (q), start_ticks[5])   # keep the gripper where it is
        check_ticks (ticks)
        if np.max (np.abs (ticks - prev)) > MAX_TICK_STEP:
            raise ValueError(f"step too large: {ticks - prev}; use more steps")

        commands.append (ticks)
        prev = ticks

    return goal, commands


def move_to (port_name, target, steps=100, seconds=3.0):
    """Move the tool to target (x, y, z in metres) slowly, after checking the whole path."""
    if not np.isfinite (seconds) or seconds <= 0:
        raise ValueError(f"seconds must be a positive number, got {seconds!r}")

    goal, commands = plan_move (read_ticks (port_name), target, steps)

    # Only now does anything get sent. If a write fails partway, the arm
    # holds its last position rather than going limp.
    for ticks in commands:
        write_ticks (port_name, ticks)
        time.sleep (seconds / len (commands))

    return goal


# ---------- STAGE 6: playing smooth trajectories on the arm ----------
#
# These use armlab/trajectory.py, which plans the motion. Write that first;
# its tests don't need the arm.

def follow_trajectory (port_name, q, rate=60):
    """Play a planned joint trajectory on the arm, one point per 1/rate seconds.

    q has shape (N, 5): the 5 arm joints at each time step. The gripper keeps
    the value it had when this started.

    Must, before sending anything:
      - read the arm once and keep the gripper's current ticks
      - convert every row of q to 6 ticks, and check every command with
        check_ticks, so a bad plan is refused before the arm moves

    Then, on one open Bus, send each command on a fixed schedule: sleep only
    for what's left of each 1/rate slot, as mirror does, so the timing stays
    even. If a write fails partway, stop; the arm holds its last position.

    Returns the list of tick commands that were sent.
    """
    raise NotImplementedError


def smooth_move_to (port_name, target, rate=60):
    """Move the tool to target (x, y, z in metres) along a smooth straight line.

    The smooth version of move_to. Must, in order, before anything moves:
      1. read the arm, and pull the start reading inside the range (check_start)
      2. refuse targets that are too far or outside the safe zone, using the
         same checks as plan_move
      3. pick a duration (trajectory.duration_for), sample a straight tool
         path (trajectory.cartesian_path) and solve IK along it
         (trajectory.ik_along_path)
      4. refuse the plan if check_trajectory or in_safe_zone fails anywhere
    Then call follow_trajectory.

    Returns the final joint angles.
    """
    raise NotImplementedError

