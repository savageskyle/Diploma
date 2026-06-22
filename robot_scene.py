"""Robot scene module: PyBullet humanoid scene, gestures and the indicator light.

Run directly (`python robot_scene.py`) to enter joint-exploration mode: it
connects to PyBullet, loads humanoid.urdf, and prints every joint's
name/index/type so play_gesture() can be implemented using real joint names
instead of guessed ones.
"""
import json
import logging
import math
import time
from pathlib import Path

import pybullet as p
import pybullet_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

JOINT_TYPE_NAMES = {
    p.JOINT_REVOLUTE: "REVOLUTE",
    p.JOINT_PRISMATIC: "PRISMATIC",
    p.JOINT_SPHERICAL: "SPHERICAL",
    p.JOINT_PLANAR: "PLANAR",
    p.JOINT_FIXED: "FIXED",
}

RESPONSE_MAPPING_PATH = Path(__file__).parent / "data" / "response_mapping.json"
with open(RESPONSE_MAPPING_PATH, "r", encoding="utf-8") as f:
    _response_mapping: dict = json.load(f)

# Spherical (ball) joints are posed with a target euler rotation (converted to
# a quaternion for setJointMotorControlMultiDof); revolute joints with a
# single target angle in radians for setJointMotorControl2. Joints not
# touched by a gesture stay at the neutral pose below.
NEUTRAL_POSE: dict[str, tuple[float, float, float] | float] = {
    "chest": (0.0, 0.0, 0.0),
    "neck": (0.0, 0.0, 0.0),
    "right_shoulder": (0.0, 0.0, 0.0),
    "right_elbow": 0.0,
    "left_shoulder": (0.0, 0.0, 0.0),
    "left_elbow": 0.0,
}

GESTURE_POSES: dict[str, dict[str, tuple[float, float, float] | float]] = {
    "angry": {
        "chest": (0.35, 0.0, 0.0),
        "neck": (0.15, 0.0, 0.0),
        "right_shoulder": (0.2, 0.0, -0.3),
        "right_elbow": -1.2,
        "left_shoulder": (0.2, 0.0, 0.3),
        "left_elbow": -1.2,
    },
    "disgust": {
        "chest": (0.0, 0.0, 0.25),
        "neck": (0.0, 0.0, 0.5),
        "right_shoulder": (0.0, 0.0, -0.1),
        "right_elbow": -0.2,
        "left_shoulder": (0.0, 0.0, 0.1),
        "left_elbow": -0.2,
    },
    "fear": {
        "chest": (-0.3, 0.0, 0.0),
        "neck": (-0.1, 0.0, 0.0),
        "right_shoulder": (0.1, 0.0, -0.2),
        "right_elbow": -1.4,
        "left_shoulder": (0.1, 0.0, 0.2),
        "left_elbow": -1.4,
    },
    "happy": {
        "chest": (-0.1, 0.0, 0.0),
        "neck": (-0.1, 0.0, 0.0),
        "right_shoulder": (-1.3, 0.0, -0.5),
        "right_elbow": 0.0,
        "left_shoulder": (-1.3, 0.0, 0.5),
        "left_elbow": 0.0,
    },
    "neutral": dict(NEUTRAL_POSE),
    "sad": {
        "chest": (0.25, 0.0, 0.0),
        "neck": (0.4, 0.0, 0.0),
        "right_shoulder": (0.3, 0.0, -0.1),
        "right_elbow": -0.3,
        "left_shoulder": (0.3, 0.0, 0.1),
        "left_elbow": -0.3,
    },
    "surprise": {
        "chest": (-0.2, 0.0, 0.0),
        "neck": (-0.2, 0.0, 0.0),
        "right_shoulder": (-0.2, 0.0, -0.75),
        "right_elbow": -0.2,
        "left_shoulder": (-0.2, 0.0, 0.75),
        "left_elbow": -0.2,
    },
}

GESTURE_HOLD_SECONDS = 0.8
TO_GESTURE_SECONDS = 1.2
TO_NEUTRAL_SECONDS = 1.2

# Kinematic jump (base height offset, in meters) added on top of the gesture
# for emotions that should visibly leap, e.g. happy. The base is fixed, so
# this is animated directly via resetBasePositionAndOrientation rather than
# physics, in the same smooth/eased style as the joint interpolation.
JUMP_HEIGHT_BY_EMOTION: dict[str, float] = {
    "happy": 0.3,
}

_client_id: int | None = None
_connected = False
_humanoid_id: int | None = None
_indicator_id: int | None = None
_joint_name_to_index: dict[str, int] = {}
_base_neutral_pos: tuple[float, float, float] = (0.0, 0.0, 1.0)
_base_orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

# Animation state advanced by step().
_anim_phase: str | None = None  # None | "to_gesture" | "hold" | "to_neutral"
_anim_start_time = 0.0
_anim_start_pose: dict[str, tuple[float, float, float] | float] = {}
_anim_target_pose: dict[str, tuple[float, float, float] | float] = {}
_anim_jump_height = 0.0


def connect(gui: bool = True) -> int:
    """Connect to PyBullet and load the ground, humanoid and indicator light."""
    global _client_id, _connected, _humanoid_id, _indicator_id, _joint_name_to_index
    global _base_neutral_pos, _base_orientation

    _client_id = p.connect(p.GUI if gui else p.DIRECT)
    _connected = True
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    p.loadURDF("plane.urdf")
    # humanoid.urdf's own rest pose extends along its local Y axis, not Z, so
    # without this base rotation the body lies flat instead of standing.
    _base_neutral_pos = (0.0, 0.0, 1.0)
    _base_orientation = p.getQuaternionFromEuler([math.pi / 2, 0, 0])
    _humanoid_id = p.loadURDF(
        "humanoid/humanoid.urdf", _base_neutral_pos, _base_orientation, globalScaling=0.25, useFixedBase=True
    )

    _joint_name_to_index = {}
    for joint_index in range(p.getNumJoints(_humanoid_id)):
        info = p.getJointInfo(_humanoid_id, joint_index)
        _joint_name_to_index[info[1].decode("utf-8")] = joint_index

    indicator_visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.08, rgbaColor=[0.8, 0.8, 0.8, 1.0])
    _indicator_id = p.createMultiBody(baseVisualShapeIndex=indicator_visual, basePosition=[0, 0, 1.85])

    _lock_all_joints_at_neutral()
    return _client_id


def _lock_all_joints_at_neutral() -> None:
    """Hold every non-fixed joint with position control at a neutral angle.

    useFixedBase only pins the pelvis in place; the limbs are otherwise
    unactuated and immediately collapse under gravity. Gestures only ever
    touch the joints listed in NEUTRAL_POSE/GESTURE_POSES, so every other
    joint (hips, knees, ankles) needs an explicit zero-target motor to keep
    the humanoid standing like a posed mannequin.
    """
    for joint_index in range(p.getNumJoints(_humanoid_id)):
        info = p.getJointInfo(_humanoid_id, joint_index)
        joint_type = info[2]
        if joint_type == p.JOINT_FIXED:
            continue
        if joint_type == p.JOINT_SPHERICAL:
            p.setJointMotorControlMultiDof(
                _humanoid_id, joint_index, p.POSITION_CONTROL, targetPosition=[0, 0, 0, 1], force=[200, 200, 200]
            )
        else:
            p.setJointMotorControl2(_humanoid_id, joint_index, p.POSITION_CONTROL, targetPosition=0.0, force=200)


def _interpolate_pose(
    start_pose: dict[str, tuple[float, float, float] | float],
    target_pose: dict[str, tuple[float, float, float] | float],
    t: float,
) -> dict[str, tuple[float, float, float] | float]:
    eased = t * t * (3 - 2 * t)  # smoothstep, avoids a linear "teleport" feel at the edges
    result: dict[str, tuple[float, float, float] | float] = {}
    for joint_name, target in target_pose.items():
        start = start_pose[joint_name]
        if isinstance(target, tuple):
            start_quat = p.getQuaternionFromEuler(start)
            target_quat = p.getQuaternionFromEuler(target)
            result[joint_name] = p.getQuaternionSlerp(start_quat, target_quat, eased)
        else:
            result[joint_name] = start + (target - start) * eased
    return result


def _apply_interpolated_pose(pose: dict[str, tuple[float, float, float] | float]) -> None:
    for joint_name, target in pose.items():
        joint_index = _joint_name_to_index[joint_name]
        if isinstance(target, tuple):
            p.setJointMotorControlMultiDof(
                _humanoid_id, joint_index, p.POSITION_CONTROL, targetPosition=target, force=[200, 200, 200]
            )
        else:
            p.setJointMotorControl2(
                _humanoid_id, joint_index, p.POSITION_CONTROL, targetPosition=target, force=200
            )


def play_gesture(emotion: str) -> None:
    """Start a smooth transition from the current pose to the gesture for emotion, then back to neutral."""
    global _anim_phase, _anim_start_time, _anim_start_pose, _anim_target_pose, _anim_jump_height

    gesture_pose = GESTURE_POSES.get(emotion)
    if gesture_pose is None:
        logger.warning("No gesture mapping for emotion: %s", emotion)
        return

    logger.info("Playing gesture for emotion: %s (%s)", emotion, _response_mapping.get(emotion, {}).get("gesture"))
    _anim_start_pose = dict(NEUTRAL_POSE)
    _anim_target_pose = gesture_pose
    _anim_phase = "to_gesture"
    _anim_start_time = time.time()
    _anim_jump_height = JUMP_HEIGHT_BY_EMOTION.get(emotion, 0.0)

    color = _response_mapping.get(emotion, {}).get("color_rgb")
    if color is not None:
        set_indicator_color(color)


def _apply_base_height(offset: float) -> None:
    if _anim_jump_height == 0.0:
        return
    x, y, z = _base_neutral_pos
    p.resetBasePositionAndOrientation(_humanoid_id, [x, y, z + offset], _base_orientation)


def is_connected() -> bool:
    """Whether the PyBullet connection is still alive (the user may have closed the GUI window directly)."""
    return _connected and bool(p.isConnected(_client_id))


def step() -> None:
    """Advance physics and the current gesture interpolation by one tick. Call once per main-loop iteration.

    No-ops if the physics server is no longer connected (e.g. the user closed
    the PyBullet window directly instead of pressing 'q') instead of raising.
    """
    global _anim_phase, _anim_start_time, _anim_start_pose, _anim_target_pose, _connected

    if not is_connected():
        return

    try:
        if _anim_phase is not None:
            elapsed = time.time() - _anim_start_time

            if _anim_phase == "to_gesture":
                t = min(elapsed / TO_GESTURE_SECONDS, 1.0)
                eased = t * t * (3 - 2 * t)
                pose = _interpolate_pose(_anim_start_pose, _anim_target_pose, t)
                _apply_interpolated_pose(pose)
                _apply_base_height(_anim_jump_height * eased)
                if t >= 1.0:
                    _anim_phase = "hold"
                    _anim_start_time = time.time()

            elif _anim_phase == "hold":
                _apply_base_height(_anim_jump_height)
                if elapsed >= GESTURE_HOLD_SECONDS:
                    _anim_start_pose = _anim_target_pose
                    _anim_target_pose = dict(NEUTRAL_POSE)
                    _anim_phase = "to_neutral"
                    _anim_start_time = time.time()

            elif _anim_phase == "to_neutral":
                t = min(elapsed / TO_NEUTRAL_SECONDS, 1.0)
                eased = t * t * (3 - 2 * t)
                pose = _interpolate_pose(_anim_start_pose, _anim_target_pose, t)
                _apply_interpolated_pose(pose)
                _apply_base_height(_anim_jump_height * (1 - eased))
                if t >= 1.0:
                    _anim_phase = None

        p.stepSimulation()
    except p.error:
        logger.warning("Lost connection to the PyBullet physics server")
        _connected = False


def set_indicator_color(rgb: tuple[float, float, float]) -> None:
    """Change the indicator light color (RGB components in 0-1 range)."""
    if not is_connected():
        return
    p.changeVisualShape(_indicator_id, -1, rgbaColor=[rgb[0], rgb[1], rgb[2], 1.0])


def disconnect() -> None:
    global _connected
    if is_connected():
        p.disconnect(_client_id)
    _connected = False


def _explore_joints() -> None:
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    p.loadURDF("plane.urdf")
    humanoid_id = p.loadURDF("humanoid/humanoid.urdf", [0, 0, 1])

    num_joints = p.getNumJoints(humanoid_id)
    logger.info("humanoid.urdf has %d joints", num_joints)
    logger.info("%-5s %-30s %-12s %-20s", "index", "name", "type", "parent_link")
    for joint_index in range(num_joints):
        info = p.getJointInfo(humanoid_id, joint_index)
        joint_name = info[1].decode("utf-8")
        joint_type = JOINT_TYPE_NAMES.get(info[2], str(info[2]))
        parent_link = info[12].decode("utf-8")
        logger.info("%-5d %-30s %-12s %-20s", joint_index, joint_name, joint_type, parent_link)

    p.disconnect(client)


if __name__ == "__main__":
    _explore_joints()
