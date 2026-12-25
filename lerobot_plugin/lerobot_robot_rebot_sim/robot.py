"""Simulated reBot B601-RS follower on the MuJoCo twin (twin/rebot_twin.py).

The MJCF kinematics equal the URDF the real plugin uses for gravity compensation with raw
motor radians, so MJCF joint angle (rad) == real motor angle (rad) for joints 1-6.
"""
from __future__ import annotations

import json
import logging
import math
from functools import cached_property

import numpy as np
from lerobot.robots.robot import Robot
from lerobot.robots.utils import ensure_safe_goal_position

from .config import MOTOR_NAMES, RebotB601RSSimConfig

logger = logging.getLogger(__name__)
_ACTIVE: "RebotB601RSSim | None" = None  # the connected sim robot, used by the expert teleop

ARM = MOTOR_NAMES[:6]
GRIPPER = MOTOR_NAMES[6]


def active_sim() -> "RebotB601RSSim | None":
    return _ACTIVE


class RebotB601RSSim(Robot):
    config_class = RebotB601RSSimConfig
    name = "rebot_b601_rs_sim"

    def __init__(self, config: RebotB601RSSimConfig):
        super().__init__(config)
        self.config = config
        self.env = None
        self.episode_id = -1
        self.rng = np.random.default_rng(config.seed)
        self._replay = None
        self._last_motor_deg: dict[str, float] = {}
        self.results: list[dict] = []
        # lerobot-record sizes its image writer from len(robot.cameras); sim cameras are rendered
        self.cameras = dict(config.sim_cameras)

    # ------------------------------------------------------------------ features (same keys as the real follower)
    @cached_property
    def observation_features(self) -> dict:
        ft: dict = {f"{m}.pos": float for m in MOTOR_NAMES}
        for cam in self.config.sim_cameras:
            ft[cam] = (self.config.height, self.config.width, 3)
        return ft

    @cached_property
    def action_features(self) -> dict:
        return {f"{m}.pos": float for m in MOTOR_NAMES}

    @property
    def is_connected(self) -> bool:
        return self.env is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    # ------------------------------------------------------------------ unit conversion
    def gripper_m_to_deg(self, g_m: float) -> float:
        return float(g_m) / self.config.gripper_open_m * self.config.gripper_motor_max_deg

    def gripper_deg_to_m(self, deg: float) -> float:
        return float(deg) / self.config.gripper_motor_max_deg * self.config.gripper_open_m

    def q_to_action(self, q7) -> dict[str, float]:
        """MJCF joint vector (rad x6, m) -> leader/action-space dict (inverse of send_action's mapping)."""
        d = self.config.joint_directions
        out = {f"{m}.pos": math.degrees(q7[i]) / d[m] for i, m in enumerate(ARM)}
        out[f"{GRIPPER}.pos"] = self.gripper_m_to_deg(q7[6]) / d[GRIPPER]
        return out

    # ------------------------------------------------------------------ lifecycle
    def connect(self, calibrate: bool = True) -> None:
        global _ACTIVE
        from .twin.rebot_twin import RebotTwin

        self.env = RebotTwin(img_hw=(self.config.height, self.config.width), scene=self.config.scene_xml)
        if self.config.replay_layouts:
            with open(self.config.replay_layouts) as f:
                self._replay = [json.loads(line) for line in f if line.strip()]
        _ACTIVE = self
        self._viewer = None
        if self.config.viewer:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.env.m, self.env.d)
        self.new_episode()
        logger.info("%s connected (MuJoCo twin, target=%s)", self, self.config.target)

    def _sample_task(self):
        from .twin.expert import sample_task
        from .twin.rebot_twin import OBJECTS, TaskSpec

        if self._replay is not None:
            k = self.config.replay_episode if self.config.replay_episode is not None else self.episode_id
            rec = self._replay[k]
            return TaskSpec(rec["target"], {b: tuple(v) for b, v in rec["positions"].items()})
        target = None if self.config.target == "random" else self.config.target
        if target is not None and target not in OBJECTS:
            raise ValueError(f"unknown target {target!r}; choose from {list(OBJECTS)} or 'random'")
        return sample_task(self.rng, target=target)

    def new_episode(self) -> None:
        """Log the finished episode and reset the scene with a new layout."""
        if self.episode_id >= 0:
            ok = bool(self.env.success())
            self.results.append({"episode": self.episode_id, "success": ok, "frames": self.env.t})
            logger.info("sim episode %d finished: success=%s frames=%d", self.episode_id, ok, self.env.t)
        self.episode_id += 1
        task = self._sample_task()
        self.env.reset(task, q0=np.radians(self.config.start_deg))
        self._last_motor_deg = {}
        if self.config.layout_log and self._replay is None:
            with open(self.config.layout_log, "a") as f:
                f.write(json.dumps({"episode": self.episode_id, "target": task.target,
                                    "instruction": task.instruction,
                                    "positions": {b: list(map(float, v)) for b, v in task.positions.items()}}) + "\n")

    @property
    def task_instruction(self) -> str:
        return self.env.task.instruction

    def disconnect(self) -> None:
        global _ACTIVE
        if self.env is not None and self.episode_id >= 0:
            ok = bool(self.env.success())
            self.results.append({"episode": self.episode_id, "success": ok, "frames": self.env.t})
            logger.info("sim episode %d finished: success=%s frames=%d", self.episode_id, ok, self.env.t)
        if getattr(self, "_viewer", None) is not None:
            self._viewer.close()
            self._viewer = None
        self.env = None
        if _ACTIVE is self:
            _ACTIVE = None

    # ------------------------------------------------------------------ io
    def get_observation(self) -> dict:
        q = self.env.joint_state()
        obs = {f"{m}.pos": math.degrees(q[i]) for i, m in enumerate(ARM)}
        obs[f"{GRIPPER}.pos"] = self.gripper_m_to_deg(q[6])
        for cam, mj_cam in self.config.sim_cameras.items():
            obs[cam] = self.env.render(mj_cam)
        return obs

    def send_action(self, action: dict) -> dict:
        """Same mapping as SeeedB601FollowerBase.send_action: motor deg = action * direction,
        clipped to joint_limits, optional max_relative_target; returns motor-space goals."""
        cfg = self.config
        goal = {k.removesuffix(".pos"): float(v) for k, v in action.items() if k.endswith(".pos")}
        for m, v in goal.items():
            v *= cfg.joint_directions.get(m, 0.0)
            if m in cfg.joint_limits:
                lo, hi = cfg.joint_limits[m]
                v = min(max(v, lo), hi)
            goal[m] = v
        goal.setdefault("wrist_yaw", 0.0)
        if cfg.max_relative_target is not None:
            q = self.env.joint_state()
            present = {m: math.degrees(q[i]) for i, m in enumerate(ARM)}
            present[GRIPPER] = self.gripper_m_to_deg(q[6])
            goal = ensure_safe_goal_position({m: (g, present[m]) for m, g in goal.items()}, cfg.max_relative_target)

        tgt = self.env.q_target.copy()
        for i, m in enumerate(ARM):
            if m in goal:
                tgt[i] = math.radians(goal[m])
        if GRIPPER in goal:
            tgt[6] = self.gripper_deg_to_m(goal[GRIPPER])
        # advance the physics by one control period (env.step would also render, done in get_observation)
        self.env.q_target = np.clip(tgt, self.env.lo, self.env.hi)
        self.env._substeps()
        self.env.t += 1
        if getattr(self, "_viewer", None) is not None and self._viewer.is_running():
            self._viewer.sync()
        return {f"{m}.pos": v for m, v in goal.items()}
