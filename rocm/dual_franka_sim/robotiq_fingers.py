"""The fingers of a Robotiq 2F-85 in a MuJoCo model, moved as the gripper moves them.

The gripper model of the Robot Control Stack assets drives its fingers with a
spring: the further the fingers are from the commanded position, the harder it
pushes. Its grip therefore grows with the width of the object (19 N on 2.5 mm,
135 N on 20 mm, measured in the model), it ignores the force byte, and a load
on the fingers pushes them open. The gripper of the rig does none of that
(2F-85 & 2F-140 Instruction Manual, 2026-03-17):

* section 4.5.1: the force byte fixes the motor current, and with it the force
  of the grip; Fig. 4-4 gives the force for each speed and force byte
  (`robotiq_modbus.grip_force_n`);
* section 5.2.1: "The Gripper is self-locking": a load does not move the
  fingers back;
* section 4.5.2, re-grasp: with a force byte above 0 the fingers go on closing
  when the object gives way, until they are at the requested position; with
  force byte 0 they stay where the object stopped them;
* section 4.3.4 and the pages named at `robotiq_modbus.OPEN_POSITION`: the
  stroke of 85 mm lies between the reported positions 3 and 229.

`MujocoGripperBody` gives the model's fingers this behaviour. It moves the
commanded tendon length at the speed of the speed byte, limits the actuator's
force to the force of the grip, and sets the limits of the tendon so that the
fingers cannot move back. The simulation thread calls `pre_step` and
`post_step`; the Modbus thread calls the rest.
"""

from __future__ import annotations

import queue
import threading

import robotiq_modbus
import scene

# Stiffness of the position controller on the tendon (N m / rad). With the
# force of RLinf's grip (79 N, 9 N m on the tendon) the fingers press with
# the full force on anything thicker than 1 mm. The model's own 100 N m / rad
# needs 9 mm for that.
STIFFNESS = 1000.0
# How far the fingers can be moved back against the screw (rad of tendon
# length; 0.003 rad is 0.3 mm of opening): the play in which the pads settle
# on an object.
LOCK_MARGIN = 0.003
# Below this tendon velocity (rad/s; 2 mm/s of opening) the fingers stand.
STALL_VELOCITY = 0.02
# The fingers count as stopped when they have stood this long (s).
STALL_TIME = 0.03
# Limits of the tendon while nothing holds the fingers.
FREE_RANGE = (-1.0, 2.0)


class MujocoGripperBody:
    """The fingers of one Robotiq gripper in a MuJoCo model."""

    def __init__(self, step_s: float) -> None:
        self._step_s = step_s
        self._travel = scene.robotiq_travel()
        # Tendon lengths at which the gripper reports open and closed: the
        # pads 85 mm apart, and the pads on each other.
        self.open_length = self._travel.length_at(robotiq_modbus.STROKE_M)
        self.closed_length = self._travel.length_at(0.0)
        # Requests of the Modbus thread, taken by the simulation thread. The
        # lock keeps `_moving` and `_activating` true from the request until
        # the simulation thread has acted on it.
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._handoff = threading.Lock()
        self._model = None
        self._data = None
        self._actuator = -1
        self._tendon = -1

        # Read by the Modbus thread.
        self._position = robotiq_modbus.OPEN_POSITION
        self._moving = False
        self._activating = False

        # The motion under way (simulation thread).
        self._target = self.open_length
        self._reference = self.open_length
        self._rate = 0.0
        self._force_n = 0.0
        self._regrasp = False
        self._closing = True
        self._held = False
        self._lock = FREE_RANGE
        self._stood_s = 0.0
        self._started = False
        # Goals of the activation routine still to be reached, and the goal
        # that was requested while it ran.
        self._routine: list[tuple[int, int, int]] = []
        self._after_routine: tuple[int, int, int] | None = None

    # ------------------------------------------------------------------
    # Modbus thread
    # ------------------------------------------------------------------

    def activate(self) -> None:
        with self._handoff:
            self._activating = self._moving = True
            self._inbox.put(("activate",))

    def is_activating(self) -> bool:
        return self._activating

    def set_goal(self, position: int, speed: int, force: int) -> None:
        with self._handoff:
            self._moving = True
            self._inbox.put(("goal", position, speed, force))

    def stop(self) -> None:
        self._inbox.put(("stop",))

    def position(self) -> int:
        return self._position

    def is_moving(self) -> bool:
        return self._moving

    # ------------------------------------------------------------------
    # Simulation thread
    # ------------------------------------------------------------------

    def bind(self, model, data, actuator: int, tendon: int) -> None:
        """Take over the gripper's actuator and tendon in a compiled model."""
        self._model, self._data = model, data
        self._actuator, self._tendon = actuator, tendon
        damping = -model.actuator_biasprm[actuator, 2]
        # Force = STIFFNESS * (control - length) - damping * velocity: the
        # control is the commanded tendon length.
        model.actuator_gainprm[actuator, 0] = STIFFNESS
        model.actuator_biasprm[actuator, :3] = (0.0, -STIFFNESS, -damping)
        model.actuator_ctrlrange[actuator] = FREE_RANGE
        # The screw: limits of the tendon, as stiff as the joint limits of the
        # gripper model.
        model.tendon_limited[tendon] = 1
        model.tendon_range[tendon] = FREE_RANGE
        model.tendon_solref_lim[tendon] = (0.004, 1.0)
        model.tendon_solimp_lim[tendon, :3] = (0.95, 0.99, 0.001)
        self._started = False

    def length_of(self, position: float) -> float:
        """Tendon length at which the gripper reports `position`."""
        share = (position - robotiq_modbus.OPEN_POSITION) / (
            robotiq_modbus.CLOSED_POSITION - robotiq_modbus.OPEN_POSITION
        )
        return self.open_length + share * (self.closed_length - self.open_length)

    def position_of(self, length: float) -> float:
        share = (length - self.open_length) / (self.closed_length - self.open_length)
        return robotiq_modbus.OPEN_POSITION + share * (
            robotiq_modbus.CLOSED_POSITION - robotiq_modbus.OPEN_POSITION
        )

    def _start(self, position: int, speed: int, force: int) -> None:
        length = float(self._data.ten_length[self._tendon])
        self._target = self.length_of(position)
        self._rate = (
            (self.closed_length - self.open_length)
            * robotiq_modbus.speed_register_to_m_per_s(speed)
            / robotiq_modbus.STROKE_M
        )
        self._force_n = robotiq_modbus.grip_force_n(speed, force)
        self._regrasp = force > 0
        self._closing = self._target >= length
        self._reference = length
        self._held = False
        self._stood_s = 0.0
        # The fingers go to the target and not beyond, and not back.
        if self._closing:
            self._lock = (length - LOCK_MARGIN, self._target + LOCK_MARGIN)
        else:
            self._lock = (self._target - LOCK_MARGIN, length + LOCK_MARGIN)

    def _take_requests(self) -> None:
        while True:
            try:
                request = self._inbox.get_nowait()
            except queue.Empty:
                return
            if request[0] == "activate":
                speed = robotiq_modbus.ACTIVATION_SPEED
                self._routine = [
                    (robotiq_modbus.CLOSED_POSITION, speed, 0),
                    (robotiq_modbus.OPEN_POSITION, speed, 0),
                ]
                self._after_routine = None
                self._start(*self._routine[0])
            elif request[0] == "goal":
                if self._routine:
                    self._after_routine = request[1:]
                else:
                    self._start(*request[1:])
            else:
                self._routine = []
                self._after_routine = None
                length = float(self._data.ten_length[self._tendon])
                self._target = self._reference = length
                self._lock = (length - LOCK_MARGIN, length + LOCK_MARGIN)
                self._held = True

    def pre_step(self) -> None:
        """Set the actuator and the tendon's limits for the next step."""
        model, data = self._model, self._data
        if not self._started:
            # Until the driver activates it, the gripper stands open.
            self._started = True
            self._start(robotiq_modbus.OPEN_POSITION, 255, 0)
        self._take_requests()
        length = float(data.ten_length[self._tendon])
        velocity = float(data.ten_velocity[self._tendon])

        # The force of the grip, as a force on the tendon.
        limit = self._force_n * self._travel.opening_per_length(length)
        lead = limit / STIFFNESS
        blocked = False
        if not self._held:
            step = self._rate * self._step_s
            if abs(self._target - self._reference) <= step:
                self._reference = self._target
            else:
                self._reference += step if self._target > self._reference else -step
            # The commanded length runs ahead of the fingers only as far as
            # the force allows: fingers that an object stops press with the
            # force, and go on at the commanded speed when the object gives way.
            if abs(self._reference - length) > lead:
                blocked = True
                self._reference = length + (lead if self._reference > length else -lead)

        standing = abs(velocity) < STALL_VELOCITY
        arrived = self._reference == self._target
        if standing and (arrived or blocked or self._held):
            self._stood_s += self._step_s
        else:
            self._stood_s = 0.0
        stopped = self._stood_s >= STALL_TIME
        if stopped and blocked and not self._regrasp:
            # Force byte 0: the fingers stay where the object stopped them.
            self._held = True
            self._lock = (length - LOCK_MARGIN, length + LOCK_MARGIN)
        if not self._held:
            # The screw: the fingers do not move back from where they are.
            low, high = self._lock
            if self._closing:
                low = min(max(low, length - LOCK_MARGIN), self._target - LOCK_MARGIN)
            else:
                high = max(min(high, length + LOCK_MARGIN), self._target + LOCK_MARGIN)
            self._lock = (low, high)

        data.ctrl[self._actuator] = self._reference
        model.actuator_forcerange[self._actuator] = (-limit, limit)
        model.tendon_range[self._tendon] = self._lock

        if self._routine and stopped:
            self._routine.pop(0)
            goal = self._routine[0] if self._routine else self._after_routine
            if goal is not None:
                self._start(*goal)
            stopped = False
        with self._handoff:
            if self._inbox.empty():
                self._activating = bool(self._routine)
                self._moving = not stopped

    def post_step(self) -> None:
        """Store what the gripper reports of the fingers."""
        length = float(self._data.ten_length[self._tendon])
        self._position = int(round(max(0.0, min(255.0, self.position_of(length)))))
