"""LeRobot plugin for the reBot B601-RS without hardware, plus a Joy-Con teleop.

  --robot.type=rebot_b601_rs_sim     MuJoCo twin, same interface as seeed_b601_rs_follower
  --teleop.type=rebot_sim_expert     scripted pick-and-place expert (stands in for the leader arm)
  --teleop.type=rebot_joycon         Joy-Con teleop (works with any B601-RS follower; core logic in
                                     the rebotarm_joycon_teleop package, shared with the ROS 2 node)

Hooks installed when lerobot-record / lerobot-teleoperate import this plugin:
  * teleops with an `observe(obs)` method get every robot observation (the Joy-Con teleop uses the
    first one as its start pose, so the arm does not jump);
  * teleops with a `home_actions()` method (the Joy-Con teleop) drive a real follower home along a
    collision-checked path when the run ends, before the follower's own disconnect (which safe-zeros
    and disables the motors) runs;
  * lerobot-record never resets a scene (except unitree_g1), so before each *recorded* episode the
    sim robot draws a new layout. Real robots pass through unchanged.
"""
import functools
import logging
import sys
import time

from .config import RebotB601RSSimConfig, RebotSimExpertConfig
from .robot import RebotB601RSSim
from .teleop import RebotSimExpert
from .teleop_joycon import RebotJoyCon, RebotJoyConConfig

__all__ = ["RebotB601RSSimConfig", "RebotB601RSSim", "RebotSimExpertConfig", "RebotSimExpert",
           "RebotJoyConConfig", "RebotJoyCon"]


def _forward_observations(robot, teleop):
    if teleop is None or not hasattr(teleop, "observe") or getattr(robot, "_obs_forwarded", False):
        return
    orig = robot.get_observation

    def get_observation(*a, **kw):
        obs = orig(*a, **kw)
        teleop.observe(obs)
        # the teleop must start from a real measured pose: retry until the motors report one
        tries = 0
        while getattr(teleop, "needs_sync", False) and tries < 50:
            time.sleep(0.02)
            obs = orig(*a, **kw)
            teleop.observe(obs)
            tries += 1
        if getattr(teleop, "needs_sync", False):
            raise RuntimeError("no valid joint feedback from the robot after 1 s; not sending any command")
        return obs

    robot.get_observation = get_observation
    robot._obs_forwarded = True
    if hasattr(teleop, "home_actions") and not isinstance(robot, RebotB601RSSim):
        _home_before_disconnect(robot, teleop)


def _home_before_disconnect(robot, teleop):
    orig = robot.disconnect

    def disconnect(*a, **kw):
        try:
            if getattr(teleop.config, "home_on_exit", True) and robot.is_connected:
                _drive_home(robot, teleop)
        except Exception:  # never keep the follower from disabling its motors
            logging.getLogger(__name__).exception("going home before disconnect failed")
        return orig(*a, **kw)

    robot.disconnect = disconnect


def _drive_home(robot, teleop, fps: float = 30.0):
    log = logging.getLogger(__name__)
    actions = teleop.home_actions(fps)
    if not actions:
        log.warning("no collision-checked home path; leaving it to the follower's own disconnect")
        return
    log.info("going home along the checked path (%.1f s); Ctrl+C to skip to the follower's disconnect",
             len(actions) / fps)
    t = time.perf_counter()
    try:
        for act in actions:
            robot.send_action(act)
            t += 1.0 / fps
            time.sleep(max(0.0, t - time.perf_counter()))
        time.sleep(0.3)
    except KeyboardInterrupt:
        log.warning("going home interrupted")


def _wrap(modname, fname, before):
    mod = sys.modules.get(modname)
    if mod is None or getattr(getattr(mod, fname), "_rebot_hook", False):
        return
    orig = getattr(mod, fname)

    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        before(args, kwargs)
        return orig(*args, **kwargs)

    wrapper._rebot_hook = True
    setattr(mod, fname, wrapper)


def _before_record_loop(args, kwargs):
    robot = kwargs.get("robot", args[0] if args else None)
    _forward_observations(robot, kwargs.get("teleop"))
    if isinstance(robot, RebotB601RSSim) and kwargs.get("dataset") is not None and robot.env.t > 0:
        robot.new_episode()  # the first episode already starts from a fresh scene at connect()


def _before_teleop_loop(args, kwargs):
    teleop = kwargs.get("teleop", args[0] if args else None)
    robot = kwargs.get("robot", args[1] if len(args) > 1 else None)
    _forward_observations(robot, teleop)


_wrap("lerobot.scripts.lerobot_record", "record_loop", _before_record_loop)
_wrap("lerobot.scripts.lerobot_teleoperate", "teleop_loop", _before_teleop_loop)
