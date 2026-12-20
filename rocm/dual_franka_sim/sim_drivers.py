"""The camera driver of the simulated rig, for RLinf's driver registry.

The arms and the grippers of the simulated rig need no driver of their own:
RLinf's `franky` and `robotiq` drivers reach them over the arms' network
protocol and the grippers' serial lines. A camera is a sensor without such a
line, so the simulated cameras get a driver: camera type `sim`, whose frames
are the pictures renderer.py writes for world.py.

RLinf loads this module in every worker when the environment names it, which
is RLinf's own way to add drivers (`rlinf/scheduler/cluster/utils.py`,
`load_user_extension_module`)::

    export PYTHONPATH=<RPent>/rocm/dual_franka_sim:<RPent>
    export RLINF_EXT_MODULE=sim_drivers

The driver is a `RealSenseCamera`, because RPent's perception reads the
intrinsics of a camera from its RealSense stream profile
(`robots/franka/rpent_env.py`, `realsense_color_intrinsics`), and it is an
`RPentRealSenseCamera`, because RPent's environment reads the intrinsics of
the observation cameras from that class only (`robots/dual_franka/
rpent_env.py`, `get_raw_camera_metadata`). The `serial` of a simulated camera
in the robot configuration is its name in world.toml.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import simlink
from rlinf.robotics.parts.cameras import Camera, CameraInfo

from robots.dual_franka.rpent_env import RPentRealSenseCamera

CAMERA_TYPE = "sim"


class _SimStreamProfile:
    """The part of a RealSense pipeline profile that RPent reads."""

    def __init__(self, spec: dict) -> None:
        import pyrealsense2 as rs

        intrinsics = rs.intrinsics()
        intrinsics.width = int(spec["width"])
        intrinsics.height = int(spec["height"])
        intrinsics.fx = float(spec["fx"])
        intrinsics.fy = float(spec["fy"])
        intrinsics.ppx = float(spec["ppx"])
        intrinsics.ppy = float(spec["ppy"])
        # A rendered picture has no lens distortion. A fisheye picture is an
        # ideal equidistant one: librealsense's Kannala-Brandt model with all
        # coefficients zero, whose focal lengths are pixels per radian.
        fisheye = "fisheye_field_deg" in spec
        intrinsics.model = rs.distortion.kannala_brandt4 if fisheye else rs.distortion.none
        intrinsics.coeffs = [0.0] * 5
        self._intrinsics = intrinsics

    def get_stream(self, stream: Any) -> "_SimStreamProfile":
        return self

    def as_video_stream_profile(self) -> "_SimStreamProfile":
        return self

    def get_intrinsics(self) -> Any:
        return self._intrinsics


class SimCamera(RPentRealSenseCamera):
    """A camera of world.py, read from the shared memory its renderer writes."""

    SDK = None

    def __init__(self, camera_info: CameraInfo) -> None:
        super().__init__(camera_info)
        self._reader: Optional[simlink.FrameReader] = None
        self.profile = None

    def _open(self) -> Any:
        info = self._camera_info
        reader = simlink.FrameReader(simlink.sim_dir(), self._serial_number)
        spec = reader.spec
        if (spec["width"], spec["height"]) != tuple(info.resolution):
            raise ValueError(
                f"camera {self._serial_number!r} of the simulated rig renders "
                f"{spec['width']}x{spec['height']}, the configuration asks for "
                f"{info.resolution[0]}x{info.resolution[1]}"
            )
        if self._enable_depth and not spec["depth"]:
            raise ValueError(
                f"camera {self._serial_number!r} of the simulated rig renders no depth; "
                "set `depth = true` for it in world.toml"
            )
        self._depth_scale = simlink.DEPTH_UNIT_M
        self.profile = _SimStreamProfile(spec)
        self._reader = reader
        return reader

    def _read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        number, _, color, depth = self._reader.read()
        if number == 0:
            # The renderer has not written a frame.
            return False, None
        if self._enable_depth:
            # As the RealSense driver does: depth counts as a fourth channel.
            return True, np.concatenate((color, depth[..., None]), axis=-1)
        return True, color

    def _release(self, device: Any) -> None:
        self._reader = None
        self.profile = None

    @classmethod
    def discover(cls) -> set[str]:
        return set()


def register() -> None:
    """Register the camera type `sim`. RLinf calls this once per worker."""
    if Camera.backends().get(CAMERA_TYPE) is not SimCamera:
        Camera.register(CAMERA_TYPE)(SimCamera)
