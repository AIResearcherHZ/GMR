from __future__ import annotations

import enum
import importlib
import platform
import sys

REBOCAP_JOINT_NAMES = [
    "Pelvis",
    "L_Hip",
    "R_Hip",
    "Spine1",
    "L_Knee",
    "R_Knee",
    "Spine2",
    "L_Ankle",
    "R_Ankle",
    "Spine3",
    "L_Foot",
    "R_Foot",
    "Neck",
    "L_Collar",
    "R_Collar",
    "Head",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
    "L_Hand",
    "R_Hand",
]


class CoordinateType(enum.Enum):
    DefaultCoordinate = 0
    UnityCoordinate = 1
    BlenderCoordinate = 2
    MayaCoordinate = 3
    MaxCoordinate = 4
    UECoordinate = 5


class RebocapWsSdk:
    __slots__ = (
        "_ext",
        "coordinate_type",
        "exception_close_callback_f",
        "handle",
        "pose_msg_callback_f",
    )

    def __init__(
        self,
        coordinate_type: CoordinateType = CoordinateType.DefaultCoordinate,
        use_global_rotation: bool = False,
    ):
        if (
            sys.platform not in {"win32", "linux"}
            or platform.machine().lower() not in {"amd64", "x86_64"}
            or sys.maxsize <= 2**32
        ):
            raise RuntimeError(
                "Rebocap SDK requires Windows x64 or Linux x86-64; "
                "use a supported host to forward UDP to this machine"
            )
        self._ext = importlib.import_module(".rebocap_ws_sdk_ext", __package__)
        self.pose_msg_callback_f = None
        self.exception_close_callback_f = None
        self.coordinate_type = coordinate_type
        self.handle = self._ext.rebocap_ws_sdk_new(
            self,
            RebocapWsSdk.pose_msg_callback,
            RebocapWsSdk.exception_close_callback,
            coordinate_type.value,
            1 if use_global_rotation else 0,
        )

    def __del__(self):
        handle = getattr(self, "handle", None)
        if handle is not None:
            self.handle = None
            self._ext.rebocap_ws_sdk_release(handle)

    def set_pose_msg_callback(self, callback):
        self.pose_msg_callback_f = callback

    def set_exception_close_callback(self, callback):
        self.exception_close_callback_f = callback

    def open(
        self,
        port: int,
        name: str = "reborn_app",
        uid: int | None = None,
        host: str | None = None,
    ) -> int:
        return self._ext.rebocap_ws_sdk_open(self.handle, port, name, uid or 0, host)

    def close(self):
        self._ext.rebocap_ws_sdk_close(self.handle)

    def pose_msg_callback(self, trans, pose24, static_index: int, tp: int):
        cb = self.pose_msg_callback_f
        if cb is not None:
            cb(self, trans, pose24, static_index, tp / 1000.0)

    def exception_close_callback(self):
        cb = self.exception_close_callback_f
        if cb is not None:
            cb(self)

    def get_last_msg(self):
        return self._ext.rebocap_ws_sdk_get_last_msg(self.handle)
