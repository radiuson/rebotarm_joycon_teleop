"""Scripted-expert 'teleoperator': plans a pick-and-place on the active sim robot's scene at the
start of every episode and streams it as leader-space joint actions (what the 102 leader would send)."""
from __future__ import annotations

import logging
from functools import cached_property

import numpy as np
from lerobot.teleoperators.teleoperator import Teleoperator

from .config import MOTOR_NAMES, RebotSimExpertConfig
from .robot import active_sim

logger = logging.getLogger(__name__)


class RebotSimExpert(Teleoperator):
    config_class = RebotSimExpertConfig
    name = "rebot_sim_expert"

    def __init__(self, config: RebotSimExpertConfig):
        super().__init__(config)
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self._connected = False
        self._ep = None
        self._plan = None
        self._i = 0

    @cached_property
    def action_features(self) -> dict:
        return {f"{m}.pos": float for m in MOTOR_NAMES}

    @cached_property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        if active_sim() is None:
            raise RuntimeError("rebot_sim_expert needs a connected rebot_b601_rs_sim robot (connect the robot first)")
        self._connected = True

    def _replan(self, robot) -> None:
        from .twin.expert import Expert

        speed = float(self.rng.uniform(self.config.speed_min, self.config.speed_max))
        plan = Expert(robot.env, speed=speed).plan()
        if plan is None:
            logger.warning("expert found no plan for episode %d; holding position", robot.episode_id)
        self._plan, self._i, self._ep = plan, 0, robot.episode_id
        if plan is not None:
            logger.info("expert plan for episode %d: %d frames (%.1f s) speed=%.2f",
                        robot.episode_id, len(plan), len(plan) / 30, speed)

    def get_action(self) -> dict:
        robot = active_sim()
        if robot.episode_id != self._ep:
            self._replan(robot)
        if self._plan is None:
            q = robot.env.q_target
        else:
            q = self._plan[min(self._i, len(self._plan) - 1)]
            self._i += 1
        return robot.q_to_action(q)

    @property
    def plan_done(self) -> bool:
        return self._plan is None or self._i >= len(self._plan)

    def send_feedback(self, feedback: dict) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False
