"""The MJCF parts of the simulated dual-Franka rig that franky-sim does not bring.

franky-sim builds a scene of Franka Research 3 arms with the Franka Hand. The
rig of RPent's `dual_franka` robot carries Robotiq 2F-85 grippers and stands at
a table with dishes, a wire basket and a cardboard box. This module puts the
Robotiq gripper in the Franka Hand's place and adds the table, the objects and
the cameras to franky-sim's scene tree (`MujocoSimulator.scene`).

The gripper model is the one of the Robot Control Stack assets
(`~/.rcs/assets/grippers/robotiq_2f85`, installed for the DuoBench demo).
"""

from __future__ import annotations

import copy
import functools
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import renderer
import robotiq_modbus

ROBOTIQ_DIR = Path.home() / ".rcs" / "assets" / "grippers" / "robotiq_2f85"
ROBOTIQ_XML = ROBOTIQ_DIR / "robotiq_2f85.xml"
# Names of the gripper's assets and default classes get this prefix, because
# the arm model has classes and materials of the same names ("visual",
# "collision", "black").
ROBOTIQ_PREFIX = "2f85_"
ROBOTIQ_ROOT_CLASS = "2f85"
# The gripper's actuator pulls the tendon `split`, whose length is the mean
# angle of the two driver joints (rad).
ROBOTIQ_ACTUATOR = "fingers_actuator"
ROBOTIQ_TENDON = "split"
ROBOTIQ_PADS = ("left_pad1", "left_pad2", "right_pad1", "right_pad2")
# Tendon length with the finger pads 85 mm apart, the gripper's stroke, and
# with the fingertips pressed on each other by the grip force; both measured
# on the gripper model. The driver joints stop at the first, and the position
# the gripper reports (`robotiq_modbus.OPEN_POSITION` and `CLOSED_POSITION`)
# lies between the two.
ROBOTIQ_TENDON_OPEN = 0.0212
ROBOTIQ_TENDON_CLOSED = 0.8037
# Force limit of the actuator on the tendon. The pads press with 79 N, the
# grip force of Fig. 4-4 of the manual (60A silicone on an aluminium
# fingertip) for what RLinf's driver writes to close, speed byte 76 and force
# byte 130. The pads move 0.1171 m apart per radian of tendon length at an
# opening of 2.5 mm, so 79 N between them are 79 * 0.1171 = 9.25 on the
# tendon. One limit holds for every command: the speed and force bytes do not
# change it.
ROBOTIQ_FORCE_LIMIT = 9.25
# Stiffness and damping of the actuator towards the requested position. With
# this stiffness the limit is reached 0.00925 rad, 1.1 mm of opening, before
# the requested position.
ROBOTIQ_STIFFNESS = 1000.0
ROBOTIQ_DAMPING = 10.0
# Mass, centre of mass and moments of inertia of the 2F-85 with its coupling,
# fingers open (2F-85 & 2F-140 Instruction Manual, 2026-03-17, section 5.2.3
# and Fig. 5-13), in the frame the manual gives the tool point in: origin on
# the face the coupling is bolted to the robot with, z towards the fingers, x
# along the fingers' stroke. The manual does not say about which point the
# moments are taken. They are taken here about that origin: about the centre
# of mass, 4180 kg mm2 would need the 921 g at 67 mm from it on both sides,
# in a gripper that is 149 mm long.
ROBOTIQ_MASS_KG = 0.921
ROBOTIQ_COM_M = (0.0, 0.0, 0.060)
ROBOTIQ_INERTIA_KG_M2 = (4180e-6, 5080e-6, 1250e-6)
# Flange of the arm in the frame of `fr3_link7`, as in franky-sim's fr3.xml.
FLANGE_Z = 0.107


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def yaw_quat(yaw_rad: float) -> tuple[float, float, float, float]:
    """MuJoCo quaternion (w, x, y, z) of a rotation about z."""
    return (math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2))


def _quat_mul(a, b) -> tuple[float, float, float, float]:
    """Product of two quaternions (w, x, y, z): first `b`, then `a`."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


# ----------------------------------------------------------------------
# Robotiq 2F-85
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class RobotiqParts:
    """The gripper model, renamed so it can stand in a scene with the arm."""

    assets: list[ET.Element]
    default: ET.Element
    body: ET.Element
    contact: list[ET.Element]
    tendon: list[ET.Element]
    equality: list[ET.Element]
    actuator: list[ET.Element]


def _rename_class(name: str) -> str:
    return name if name == ROBOTIQ_ROOT_CLASS else ROBOTIQ_PREFIX + name


def _origin_inertia(model, data, bodies) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, mass times centre of mass, and inertia about the origin of `bodies`."""
    mass, moment, inertia = 0.0, np.zeros(3), np.zeros((3, 3))
    for body in bodies:
        rot = data.ximat[body].reshape(3, 3)
        at = data.xipos[body]
        mass += model.body_mass[body]
        moment += model.body_mass[body] * at
        inertia += rot @ np.diag(model.body_inertia[body]) @ rot.T
        inertia += model.body_mass[body] * (np.dot(at, at) * np.eye(3) - np.outer(at, at))
    return mass, moment, inertia


@functools.lru_cache(maxsize=1)
def _robotiq_xml() -> str:
    """The gripper's MJCF with the mass and the drive of the Robotiq 2F-85.

    The model's links have the mass of their shapes: 0.893 kg with the centre
    of mass 39 mm from the mounting face, against the manual's 0.921 kg at
    60 mm. The fingers keep their mass; the base body gets what is left of the
    manual's mass, centre of mass and moments of inertia.

    The model's actuator keeps its form, a spring on the tendon with a force
    limit; its values are the constants `ROBOTIQ_...` above.
    """
    root = ET.parse(ROBOTIQ_XML).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str(ROBOTIQ_DIR / compiler.get("meshdir", "")))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    fingers = [b for b in range(1, model.nbody) if b != base]
    mass, moment, inertia = _origin_inertia(model, data, fingers)

    base_mass = ROBOTIQ_MASS_KG - mass
    base_com = (ROBOTIQ_MASS_KG * np.array(ROBOTIQ_COM_M) - moment) / base_mass
    about_com = (
        np.diag(ROBOTIQ_INERTIA_KG_M2)
        - inertia
        - base_mass * (np.dot(base_com, base_com) * np.eye(3) - np.outer(base_com, base_com))
    )
    inertial = next(b for b in root.iter("body") if b.get("name") == "base").find("inertial")
    for attr in ("quat", "diaginertia"):
        inertial.attrib.pop(attr, None)
    inertial.set("mass", f"{base_mass:.9g}")
    inertial.set("pos", " ".join(f"{v:.9g}" for v in base_com))
    order = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    inertial.set("fullinertia", " ".join(f"{about_com[i, j]:.9g}" for i, j in order))

    # The drive. The actuator's control is the requested position in register
    # units; its force is the stiffness times the distance of the tendon from
    # the length of that position, within the force limit.
    tendon = next(t for t in root.find("tendon") if t.get("name") == ROBOTIQ_TENDON)
    per_joint = sum(float(j.get("coef")) for j in tendon)
    driver = next(d for d in root.iter("default") if d.get("class") == "driver").find("joint")
    upper = driver.get("range").split()[1]
    driver.set("range", f"{ROBOTIQ_TENDON_OPEN / per_joint:.6g} {upper}")
    per_unit = _tendon_per_position()
    actuator = next(a for a in root.find("actuator") if a.get("name") == ROBOTIQ_ACTUATOR)
    actuator.set("ctrlrange", "0 255")
    actuator.set("forcerange", f"{-ROBOTIQ_FORCE_LIMIT} {ROBOTIQ_FORCE_LIMIT}")
    actuator.set("gainprm", f"{ROBOTIQ_STIFFNESS * per_unit:.9g} 0 0")
    at_zero = ROBOTIQ_TENDON_OPEN - robotiq_modbus.OPEN_POSITION * per_unit
    actuator.set(
        "biasprm", f"{ROBOTIQ_STIFFNESS * at_zero:.9g} {-ROBOTIQ_STIFFNESS} {-ROBOTIQ_DAMPING}"
    )
    return ET.tostring(root, encoding="unicode")


def _tendon_per_position() -> float:
    """Tendon length (rad) per unit of the position the gripper reports."""
    return (ROBOTIQ_TENDON_CLOSED - ROBOTIQ_TENDON_OPEN) / (
        robotiq_modbus.CLOSED_POSITION - robotiq_modbus.OPEN_POSITION
    )


def robotiq_position(tendon_length: float) -> int:
    """The position the gripper reports (0 ... 255) for a length of its tendon."""
    units = robotiq_modbus.OPEN_POSITION + (tendon_length - ROBOTIQ_TENDON_OPEN) / (
        _tendon_per_position()
    )
    return int(round(max(0.0, min(255.0, units))))


def load_robotiq() -> RobotiqParts:
    """Read the gripper's MJCF and prefix its assets and default classes."""
    root = ET.fromstring(_robotiq_xml())
    mesh_dir = Path(root.find("compiler").get("meshdir"))

    assets = []
    for elem in root.find("asset"):
        elem = copy.deepcopy(elem)
        elem.set("name", ROBOTIQ_PREFIX + elem.get("name"))
        if elem.tag == "mesh":
            elem.set("file", str(mesh_dir / elem.get("file")))
        assets.append(elem)

    default = copy.deepcopy(root.find("default").find("default"))
    for elem in default.iter():
        if elem.tag == "default" and "class" in elem.attrib:
            elem.set("class", _rename_class(elem.get("class")))
        for attr in ("mesh", "material"):
            if attr in elem.attrib:
                elem.set(attr, ROBOTIQ_PREFIX + elem.get(attr))

    def renamed(section: str) -> list[ET.Element]:
        out = []
        found = root.find(section)
        for elem in found if found is not None else []:
            elem = copy.deepcopy(elem)
            for sub in elem.iter():
                for attr in ("class", "childclass"):
                    if attr in sub.attrib:
                        sub.set(attr, _rename_class(sub.get(attr)))
                for attr in ("mesh", "material"):
                    if attr in sub.attrib:
                        sub.set(attr, ROBOTIQ_PREFIX + sub.get(attr))
            out.append(elem)
        return out

    (body,) = renamed("worldbody")
    return RobotiqParts(
        assets=assets,
        default=default,
        body=body,
        contact=renamed("contact"),
        tendon=renamed("tendon"),
        equality=renamed("equality"),
        actuator=renamed("actuator"),
    )


_NAME_ATTRS = ("name", "joint", "joint1", "joint2", "body1", "body2", "tendon")


def prefixed(elem: ET.Element, prefix: str) -> ET.Element:
    """A copy of `elem` whose names and references to names carry `prefix`."""
    elem = copy.deepcopy(elem)
    for sub in elem.iter():
        for attr in _NAME_ATTRS:
            if attr in sub.attrib:
                sub.set(attr, prefix + sub.get(attr))
    return elem


def add_robotiq_assets(scene: ET.Element, parts: RobotiqParts) -> None:
    """Add the gripper's assets and default classes to the scene, once."""
    asset = scene.find("asset")
    for elem in parts.assets:
        asset.append(copy.deepcopy(elem))
    scene.find("default").append(copy.deepcopy(parts.default))
    # The gripper model asks for elliptic friction cones with impratio 10, so
    # that a pinched object does not creep out of the pads.
    option = scene.find("option")
    option.set("cone", "elliptic")
    option.set("impratio", "10")


def replace_hand_with_robotiq(
    scene: ET.Element,
    robot_body: ET.Element,
    robot_prefix: str,
    parts: RobotiqParts,
    gripper_yaw_rad: float,
) -> str:
    """Take the Franka Hand off one arm of the scene and mount the Robotiq.

    Returns the prefix of the gripper's names in the scene.
    """
    link7 = next(
        b for b in robot_body.iter("body") if b.get("name") == robot_prefix + "fr3_link7"
    )
    hand = next(b for b in link7 if b.get("name") == robot_prefix + "hand")
    link7.remove(hand)

    def drop(section: str, attr: str, names: set[str]) -> None:
        parent = scene.find(section)
        for elem in list(parent):
            if elem.get(attr) in names:
                parent.remove(elem)

    drop("actuator", "name", {robot_prefix + "hand"})
    drop("tendon", "name", {robot_prefix + "split"})
    drop("equality", "joint1", {robot_prefix + "finger_joint1"})

    prefix = robot_prefix + ROBOTIQ_PREFIX
    body = prefixed(parts.body, prefix)
    body.set("pos", _fmt((0, 0, FLANGE_Z)))
    body.set("quat", _fmt(yaw_quat(gripper_yaw_rad)))
    link7.append(body)
    for section, elems in (
        ("contact", parts.contact),
        ("tendon", parts.tendon),
        ("equality", parts.equality),
        ("actuator", parts.actuator),
    ):
        parent = scene.find(section)
        for elem in elems:
            parent.append(prefixed(elem, prefix))
    return prefix


@dataclass(frozen=True)
class RobotiqGeometry:
    """What the arm's controller must know of the gripper it carries."""

    mass: float
    # Centre of mass and inertia in the gripper's own frame (its mounting face).
    com: np.ndarray
    inertia: np.ndarray
    # Height of the point between the closed finger pads above the mounting face.
    pad_center_z: float


def robotiq_geometry() -> RobotiqGeometry:
    """Compile the gripper alone and read its mass and finger pad position."""
    model = mujoco.MjModel.from_xml_string(_robotiq_xml())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mass, moment, about_origin = _origin_inertia(model, data, range(1, model.nbody))
    com = moment / mass
    inertia = about_origin - mass * (np.dot(com, com) * np.eye(3) - np.outer(com, com))
    # Close the fingers to find where the pads meet.
    act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, ROBOTIQ_ACTUATOR)
    data.ctrl[act] = 255
    for _ in range(2000):
        mujoco.mj_step(model, data)
    pads = [
        data.geom_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)]
        for name in ROBOTIQ_PADS
    ]
    return RobotiqGeometry(
        mass=mass, com=com, inertia=inertia, pad_center_z=float(np.mean(pads, axis=0)[2])
    )


# ----------------------------------------------------------------------
# Table, objects and cameras
# ----------------------------------------------------------------------

# Collision geoms of the objects: group 3, as in the arm and gripper models.
# Visual-only geoms: group 2, no contacts.
# What is only seen has no mass: a geom without `mass` gets one from its volume
# (MuJoCo's default density, 1000 kg/m3), on top of the mass of what collides.
_VISUAL = {"contype": "0", "conaffinity": "0", "group": "2", "mass": "0"}
_SOLID = {"group": "3", "condim": "4", "friction": "0.9 0.02 0.001"}
_SEEN_SOLID = {**_SOLID, "group": "2"}


def _geom(parent: ET.Element, **attrs) -> ET.Element:
    return ET.SubElement(parent, "geom", {k: str(v) for k, v in attrs.items()})


def _rgba(color, alpha: float = 1.0) -> str:
    return _fmt((*color, alpha))


def _ring(
    body: ET.Element,
    *,
    radius_bottom: float,
    radius_top: float,
    z_bottom: float,
    z_top: float,
    thickness: float,
    segments: int,
    rgba: str,
    mass: float,
) -> None:
    """A wall of revolution (the rim of a plate, the wall of a cup) from boxes."""
    slant = math.hypot(radius_top - radius_bottom, z_top - z_bottom)
    tilt = math.atan2(radius_top - radius_bottom, z_top - z_bottom)
    mid_r = (radius_bottom + radius_top) / 2
    half_width = mid_r * math.tan(math.pi / segments) + thickness / 2
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        _geom(
            body,
            type="box",
            size=_fmt((thickness / 2, half_width, slant / 2)),
            pos=_fmt((mid_r * math.cos(angle), mid_r * math.sin(angle), (z_bottom + z_top) / 2)),
            quat=_fmt(_quat_mul(yaw_quat(angle), (math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0))),
            mass=mass / segments,
            **_SOLID,
        )


def _revolved_mesh(asset: ET.Element, name: str, profile: list[tuple[float, float]]) -> None:
    """A mesh of revolution about z from a closed profile of (radius, z) points.

    The profile runs up the outside and back down the inside of the dish.
    """
    segments = 64
    vertices = []
    for radius, z in profile:
        for i in range(segments):
            angle = 2 * math.pi * i / segments
            vertices.extend((radius * math.cos(angle), radius * math.sin(angle), z))
    faces = []
    rings = len(profile)
    for ring in range(rings):
        nxt = (ring + 1) % rings
        for i in range(segments):
            j = (i + 1) % segments
            a, b = ring * segments + i, ring * segments + j
            c, d = nxt * segments + i, nxt * segments + j
            faces.extend((a, b, d, a, d, c))
    ET.SubElement(
        asset,
        "mesh",
        name=name,
        vertex=" ".join(f"{v:.5f}" for v in vertices),
        face=" ".join(str(f) for f in faces),
    )


def _dish(
    body: ET.Element,
    asset: ET.Element,
    spec: dict,
    *,
    foot_r: float,
    rim_r: float,
    height: float,
    mass: float,
    outline: tuple[tuple[float, float], ...] = (),
    wall: float = 0.004,
) -> None:
    """A plate, a bowl or a cup: a flat bottom and a wall of revolution, `wall` thick.

    The wall is straight from the foot to the rim, or follows `outline`: points
    of its outer surface between the foot and the rim, as (distance inside the
    rim, height below the rim), from the rim down. What collides is a disc and
    rings of boxes; what is seen is a smooth mesh of the same shape.
    """
    rgba = _rgba(spec["color"])
    bottom = 0.004
    half = wall / 2
    _geom(
        body,
        type="cylinder",
        size=_fmt((foot_r, bottom / 2)),
        pos=_fmt((0, 0, bottom / 2)),
        mass=mass / 2,
        **_SOLID,
    )
    # The middle of the wall as (radius, z), and the direction out of the dish.
    if outline:
        outer = [(foot_r, 0.0)]
        outer += [(rim_r - inside, height - below) for inside, below in reversed(outline)]
        outer.append((rim_r, height))
        # Out of the dish, square to each piece of the wall; at a point between
        # two pieces, between their two directions.
        square = [
            ((z1 - z0) / math.hypot(r1 - r0, z1 - z0), -(r1 - r0) / math.hypot(r1 - r0, z1 - z0))
            for (r0, z0), (r1, z1) in zip(outer, outer[1:])
        ]
        outward = []
        for i in range(len(outer)):
            nr, nz = map(sum, zip(*square[max(i - 1, 0) : i + 1]))
            outward.append((nr / math.hypot(nr, nz), nz / math.hypot(nr, nz)))
        # The rim ends flat, at one height inside and outside.
        outward[-1] = (1.0, 0.0)
        centre = [(r - half * nr, z - half * nz) for (r, z), (nr, nz) in zip(outer, outward)]
        centre[0] = (foot_r, bottom / 2)
    else:
        centre = [(foot_r, bottom / 2), (rim_r, height)]
        outward = [(1.0, 0.0), (1.0, 0.0)]
    for (r0, z0), (r1, z1) in zip(centre, centre[1:]):
        _ring(
            body,
            radius_bottom=r0,
            radius_top=r1,
            z_bottom=z0,
            z_top=z1,
            thickness=wall,
            segments=20,
            rgba=rgba,
            mass=mass / 2 / (len(centre) - 1),
        )
    outside = [(r + half * nr, z + half * nz) for (r, z), (nr, nz) in zip(centre, outward)]
    inside = [(r - half * nr, z - half * nz) for (r, z), (nr, nz) in zip(centre, outward)]
    outside[0] = (outside[0][0], 0.0)
    inside[0] = (inside[0][0], bottom)
    _revolved_mesh(
        asset,
        spec["name"],
        [(0.0005, 0.0), *outside, *reversed(inside), (0.0005, bottom)],
    )
    _geom(body, type="mesh", mesh=spec["name"], rgba=rgba, **_VISUAL)


def _open_box(
    body: ET.Element,
    *,
    half_x: float,
    half_y: float,
    height: float,
    wall: float,
    rgba_out: str,
    rgba_in: str,
    mass: float,
    visible: bool = True,
) -> None:
    """A tray open at the top: a bottom and four walls, two-coloured."""
    show = {} if visible else {"rgba": "0 0 0 0"}
    parts = [
        ((half_x, half_y, wall / 2), (0, 0, wall / 2)),
        ((wall / 2, half_y, height / 2), (half_x - wall / 2, 0, height / 2)),
        ((wall / 2, half_y, height / 2), (-half_x + wall / 2, 0, height / 2)),
        ((half_x, wall / 2, height / 2), (0, half_y - wall / 2, height / 2)),
        ((half_x, wall / 2, height / 2), (0, -half_y + wall / 2, height / 2)),
    ]
    for size, pos in parts:
        attrs = {"rgba": rgba_in, **(_SEEN_SOLID if visible else _SOLID), **show}
        _geom(body, type="box", size=_fmt(size), pos=_fmt(pos), mass=mass / len(parts), **attrs)
    if not visible:
        return
    # The outside colour, as thin plates on the four walls.
    skin = 0.001
    for size, pos in (
        ((skin, half_y + skin, height / 2), (half_x + skin, 0, height / 2)),
        ((skin, half_y + skin, height / 2), (-half_x - skin, 0, height / 2)),
        ((half_x + skin, skin, height / 2), (0, half_y + skin, height / 2)),
        ((half_x + skin, skin, height / 2), (0, -half_y - skin, height / 2)),
    ):
        _geom(body, type="box", size=_fmt(size), pos=_fmt(pos), rgba=rgba_out, **_VISUAL)


def _wire_basket(body: ET.Element, spec: dict) -> None:
    """A metal wire basket: a tray that collides, drawn as wires.

    measured: the basket's rim in two pictures of the demo video
    (real-world-demo01.mp4), on the plane of the rim, with a plate's rim of
    200 mm as the scale: 0.289 m by 0.215 m in the picture the rig's D455
    recorded (16 s), 0.275 m by 0.200 m in the filmed frame at 0.9 s, read to
    0.03 m. Its height is not measured and assumed.
    """
    half_x, half_y, height = 0.145, 0.108, 0.10
    _open_box(
        body,
        half_x=half_x,
        half_y=half_y,
        height=height,
        wall=0.004,
        rgba_out="0 0 0 0",
        rgba_in="0 0 0 0",
        mass=0.5,
        visible=False,
    )
    rgba = _rgba(spec.get("color", (0.75, 0.75, 0.77)))
    wire = 0.0015

    def line(p0, p1, radius=wire):
        _geom(body, type="capsule", size=radius, fromto=_fmt((*p0, *p1)), rgba=rgba, **_VISUAL)

    for z in (0.004, height):
        r = 0.003 if z == height else wire
        line((-half_x, -half_y, z), (half_x, -half_y, z), r)
        line((-half_x, half_y, z), (half_x, half_y, z), r)
        line((-half_x, -half_y, z), (-half_x, half_y, z), r)
        line((half_x, -half_y, z), (half_x, half_y, z), r)
    step = 0.027
    for x in np.arange(-half_x + step, half_x - 1e-6, step):
        line((x, -half_y, 0.004), (x, half_y, 0.004))
        line((x, -half_y, 0.004), (x, -half_y, height))
        line((x, half_y, 0.004), (x, half_y, height))
    for y in np.arange(-half_y + step, half_y - 1e-6, step):
        line((-half_x, y, 0.004), (-half_x, y, height))
        line((half_x, y, 0.004), (half_x, y, height))
    line((-half_x, 0, 0.004), (half_x, 0, 0.004))


def _cardboard_box(body: ET.Element, asset: ET.Element, spec: dict) -> None:
    # measured: the side of the box that the rig's D455 recorded
    # (real-world-demo01.mp4, 16 s) is 0.226 m long on the table, read to
    # 0.03 m, and 0.10 m high. The other side is not seen and assumed equal.
    _open_box(
        body,
        half_x=0.113,
        half_y=0.113,
        height=0.10,
        wall=0.005,
        rgba_out=_rgba(spec.get("color", (0.07, 0.07, 0.08))),
        rgba_in=_rgba(spec.get("inside_color", (0.93, 0.93, 0.91))),
        mass=0.35,
    )


_OBJECT_KINDS = {
    # The plates of the demo video are deep plates: a thin wall that is round
    # from the rim to a wide foot. `outline` is the wall whose outline, drawn
    # over three views of the video (real-world-demo01.mp4) through the
    # ellipse of the rim in each, lies on the plate's: the blue plate on the
    # table at 0.9 s (rim 154.6 px across, seen 14.6 degrees from above), the
    # blue plate held by a gripper at 5.5 s (166.6 px, 11 degrees from
    # below) and the green plate in the basket at 5.5 s (179 px, 4.9 degrees
    # from above), read to 1.5 px, 2 mm. The rim of 200 mm is the scale (the
    # pink cup beside the plate is 54 px across at 0.9 s). The plate is 0.33
    # of its rim's radius high in the first and the third view and 0.30 in
    # the second; the ring of its foot, seen from below at 5.5 s, is 100 px
    # across, 0.60 of the rim.
    "plate": lambda body, asset, spec: _dish(
        body,
        asset,
        spec,
        foot_r=0.061,
        rim_r=0.100,
        height=0.033,
        mass=0.12,
        outline=((0.0020, 0.0070), (0.0040, 0.0115), (0.0120, 0.0205), (0.0215, 0.0265)),
        wall=0.0025,
    ),
    # measured: the bowl under the green plate in the basket, in the video's
    # frame at 5.5 s, with that plate's rim (179 px, 200 mm) as the scale.
    # The bowl is 103 px across where it comes out under the plate, 115 mm,
    # read to 6 mm, and 50 mm high, read to 4 mm; its rim is behind the
    # plate. `outline` is the round wall whose outline lies on the bowl's,
    # read to 2 px, 2.2 mm. The bowl in the cardboard box at 27 s is 104 to
    # 115 mm across, against the blue plate that lies on it at 32.5 s.
    "bowl": lambda body, asset, spec: _dish(
        body,
        asset,
        spec,
        foot_r=0.026,
        rim_r=0.0575,
        height=0.050,
        mass=0.10,
        outline=((0.0012, 0.0086), (0.0048, 0.0236), (0.0150, 0.0374), (0.0259, 0.0460)),
        wall=0.003,
    ),
    # measured: the two cups in the picture the rig's D455 recorded
    # (real-world-demo01.mp4, 16 s), on the table's plane, with the rim of the
    # plate in the basket (200 mm, 144 px) as the scale: 67 and 66 mm across
    # the rim, 90 and 91 mm high, 42 and 47 mm across the foot, read to 5 mm.
    "cup": lambda body, asset, spec: _dish(
        body, asset, spec, foot_r=0.022, rim_r=0.0335, height=0.090, mass=0.06
    ),
    "basket": lambda body, asset, spec: _wire_basket(body, spec),
    "cardboard_box": _cardboard_box,
}


def set_lighting(scene: ET.Element, worldbody: ET.Element, lighting: dict) -> None:
    """Replace franky-sim's three directional lights by the room's ceiling lights.

    `room_color` is what a camera sees where the scene has nothing: the walls
    of the room beyond the table and its partitions.
    """
    for light in worldbody.findall("light"):
        worldbody.remove(light)
    if "room_color" in lighting:
        room = _fmt(lighting["room_color"])
        ET.SubElement(
            scene.find("asset"),
            "texture",
            type="skybox",
            builtin="flat",
            rgb1=room,
            rgb2=room,
            width="32",
            height="192",
        )
    headlight = scene.find("visual").find("headlight")
    headlight.set("ambient", _fmt((lighting["ambient"],) * 3))
    headlight.set("diffuse", _fmt((lighting["headlight"],) * 3))
    for index, spec in enumerate(lighting["ceiling"]):
        ET.SubElement(
            worldbody,
            "light",
            name=f"ceiling_{index}",
            pos=_fmt(spec["pos_m"]),
            dir="0 0 -1",
            directional="false",
            diffuse=_fmt((spec["intensity"],) * 3),
            specular="0.1 0.1 0.1",
            attenuation="1 0 0.03",
            castshadow="true" if spec.get("shadow", False) else "false",
        )


def set_arm_accent(asset: ET.Element, color) -> None:
    """Colour the parts franky-sim's arm model draws dark (its material `black`).

    The model has the dark joint covers of the Panda; the FR3 of the rig is
    white all over.
    """
    material = next(m for m in asset.findall("material") if m.get("name") == "black")
    material.set("rgba", _rgba(color))


def add_table(worldbody: ET.Element, asset: ET.Element, table: dict) -> None:
    """The table top, the black partitions behind it and the stands of the arms."""
    x0, x1 = table["x_range_m"]
    y0, y1 = table["y_range_m"]
    top = table["top_z_m"]
    thickness = 0.04
    if table.get("texture"):
        ET.SubElement(asset, "texture", name="table_wood", type="2d", file=str(table["texture"]))
        ET.SubElement(
            asset,
            "material",
            name="table_wood",
            texture="table_wood",
            texrepeat=_fmt(table.get("texture_repeat", (1, 1))),
            specular="0.15",
            shininess="0.2",
        )
        material = {"material": "table_wood"}
    else:
        material = {"rgba": _rgba(table["color"])}
    _geom(
        worldbody,
        name="table_top",
        type="box",
        size=_fmt(((x1 - x0) / 2, (y1 - y0) / 2, thickness / 2)),
        pos=_fmt(((x0 + x1) / 2, (y0 + y1) / 2, top - thickness / 2)),
        friction="0.8 0.02 0.001",
        condim="4",
        group="2",
        **material,
    )
    floor = table["floor_z_m"]
    wall_rgba = _rgba(table["partition_color"])
    wall_top = top + table["partition_height_m"]
    wall_half_z = (wall_top - floor) / 2
    wall_z = (wall_top + floor) / 2
    gap = table["partition_gap_m"]
    for name, size, pos in (
        ("partition_far", (0.01, (y1 - y0) / 2 + gap, wall_half_z), (x1 + gap, (y0 + y1) / 2, wall_z)),
        ("partition_right", ((x1 - x0) / 2 + gap, 0.01, wall_half_z), ((x0 + x1) / 2, y0 - gap, wall_z)),
    ):
        _geom(worldbody, name=name, type="box", size=_fmt(size), pos=_fmt(pos), rgba=wall_rgba, **_VISUAL)
    for leg_x in (x0 + 0.05, x1 - 0.05):
        for leg_y in (y0 + 0.05, y1 - 0.05):
            _geom(
                worldbody,
                type="box",
                size=_fmt((0.025, 0.025, (top - thickness - floor) / 2)),
                pos=_fmt((leg_x, leg_y, (top - thickness + floor) / 2)),
                rgba="0.8 0.8 0.8 1",
                **_VISUAL,
            )


def add_floor(worldbody: ET.Element, table: dict, arm_positions: list) -> None:
    """Lower franky-sim's ground plane to the floor and put the arms on stands."""
    floor = table["floor_z_m"]
    ground = next(g for g in worldbody.findall("geom") if g.get("name") == "ground")
    ground.set("pos", _fmt((0, 0, floor)))
    ground.attrib.pop("material", None)
    ground.set("rgba", _rgba(table["floor_color"]))
    for i, position in enumerate(arm_positions):
        _geom(
            worldbody,
            name=f"arm_stand_{i}",
            type="box",
            size=_fmt((0.12, 0.12, (position[2] - floor) / 2)),
            pos=_fmt((position[0] - 0.03, position[1], (position[2] + floor) / 2)),
            rgba="0.78 0.79 0.8 1",
            **_VISUAL,
        )


def add_objects(
    worldbody: ET.Element, asset: ET.Element, objects: list[dict], table_top_z: float
) -> list[str]:
    """Add each object as a free body standing on the table; return the names."""
    names = []
    for spec in objects:
        name = spec["name"]
        x, y = spec["pos_m"]
        z = table_top_z + spec.get("z_above_table_m", 0.0) + 0.002
        body = ET.SubElement(
            worldbody,
            "body",
            name=name,
            pos=_fmt((x, y, z)),
            quat=_fmt(yaw_quat(math.radians(spec.get("yaw_deg", 0.0)))),
        )
        ET.SubElement(body, "freejoint", name=name)
        _OBJECT_KINDS[spec["kind"]](body, asset, spec)
        names.append(name)
    return names


def look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo camera axes (x to the right, y up) for a camera looking at a point."""
    forward = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=float))
    right /= np.linalg.norm(right)
    return np.concatenate([right, np.cross(right, forward)])


def optical_frame_xyaxes(quat_xyzw) -> np.ndarray:
    """MuJoCo camera axes (x to the right, y up) of a colour optical frame.

    The quaternion (x, y, z, w) is the orientation easy_handeye stores for a
    camera: x to the right of the picture, y down, z along the line of sight.
    """
    x, y, z, w = (float(v) for v in quat_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    right = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])
    down = np.array([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)])
    return np.concatenate([right, -down])


def add_fixed_camera(worldbody: ET.Element, name: str, spec: dict) -> None:
    """A camera given by the point it looks at, or by its optical frame."""
    if "optical_quat_xyzw" in spec:
        xyaxes = optical_frame_xyaxes(spec["optical_quat_xyzw"])
    else:
        xyaxes = look_at_xyaxes(spec["pos_m"], spec["look_at_m"])
    ET.SubElement(
        worldbody,
        "camera",
        name=name,
        pos=_fmt(spec["pos_m"]),
        xyaxes=_fmt(xyaxes),
        fovy=_fmt((spec["fovy_deg"],)),
    )


# The camera module on the rig's wrists (length along its plate, width,
# thickness), and the half width of the plate that carries it, which is the
# radius of the gripper's body.
WRIST_MODULE_M = (0.11, 0.045, 0.025)
WRIST_PLATE_INNER_M = 0.0375
# The lens stands out of the module's face by this much, so that the rays of
# the fisheye that point behind the lens meet that face from outside.
WRIST_LENS_M = 0.002


def add_wrist_camera(gripper_body: ET.Element, name: str, spec: dict) -> None:
    """A camera on the gripper's base, with its module and its plate to be seen.

    A fisheye camera gets the field of view of the square pinhole pictures
    that renderer.py warps into the fisheye picture. The module is the black
    box of the rig's photos, 0.11 m long, with the lens in the middle of its
    side towards the fingers; the white plate that carries it reaches from the
    flange to the module's outer end (world.toml gives the photos).
    """
    pos = spec["pos_m"]
    fovy = renderer.FISHEYE_FACE_FOVY_DEG if "fisheye_field_deg" in spec else spec["fovy_deg"]
    ET.SubElement(
        gripper_body,
        "camera",
        name=name,
        pos=_fmt(pos),
        xyaxes=_fmt(look_at_xyaxes(pos, spec["look_at_m"], up=spec["up_m"])),
        fovy=_fmt((fovy,)),
    )
    outwards = np.array([pos[0], pos[1], 0.0]) / math.hypot(pos[0], pos[1])
    quat = yaw_quat(math.atan2(outwards[1], outwards[0]))
    _geom(
        gripper_body,
        type="box",
        size=_fmt((WRIST_MODULE_M[0] / 2, WRIST_MODULE_M[1] / 2, WRIST_MODULE_M[2] / 2)),
        pos=_fmt((pos[0], pos[1], pos[2] - WRIST_LENS_M - WRIST_MODULE_M[2] / 2)),
        quat=_fmt(quat),
        rgba="0.1 0.1 0.1 1",
        **_VISUAL,
    )
    reach = math.hypot(pos[0], pos[1]) + WRIST_MODULE_M[0] / 2
    middle = outwards * (reach - WRIST_PLATE_INNER_M) / 2
    plate_m = pos[2] - WRIST_LENS_M - WRIST_MODULE_M[2]
    _geom(
        gripper_body,
        type="box",
        size=_fmt(((reach + WRIST_PLATE_INNER_M) / 2, WRIST_PLATE_INNER_M, plate_m / 2)),
        pos=_fmt((middle[0], middle[1], plate_m / 2)),
        quat=_fmt(quat),
        rgba="0.92 0.92 0.9 1",
        **_VISUAL,
    )


def camera_intrinsics(width: int, height: int, fovy_deg: float) -> dict:
    """Pinhole intrinsics of a MuJoCo camera (square pixels, centred).

    The principal point is given for pixel indices, as librealsense gives it:
    the centre of pixel 0 is at 0, so the optical axis meets the picture half
    a pixel before its middle index.
    """
    focal = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
    return {
        "width": width,
        "height": height,
        "fx": focal,
        "fy": focal,
        "ppx": (width - 1) / 2,
        "ppy": (height - 1) / 2,
    }


def camera_description(width: int, height: int, spec: dict) -> dict:
    """What a camera of world.toml delivers: the picture's size and its intrinsics.

    A fisheye camera (`fisheye_field_deg`) has no pinhole intrinsics; it gets
    the focal lengths its picture has at the centre, in pixels per radian, and
    its field of view. renderer.py warps no depth, so it has no depth.
    """
    if "fisheye_field_deg" not in spec:
        return camera_intrinsics(width, height, spec["fovy_deg"])
    if spec["depth"]:
        raise ValueError("a fisheye camera of the simulated rig renders no depth")
    half_field = math.radians(spec["fisheye_field_deg"]) / 2
    return {
        "width": width,
        "height": height,
        "fx": (width / 2) / half_field,
        "fy": (height / 2) / half_field,
        "ppx": (width - 1) / 2,
        "ppy": (height - 1) / 2,
        "fisheye_field_deg": spec["fisheye_field_deg"],
        "fisheye_diagonal_field_deg": spec["fisheye_diagonal_field_deg"],
    }


def optical_pose_in_world(cam_pos: np.ndarray, cam_mat: np.ndarray) -> np.ndarray:
    """4x4 pose of the camera's optical frame (x right, y down, z forward).

    MuJoCo's camera frame has y up and looks along -z.
    """
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(cam_mat).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = cam_pos
    return pose
