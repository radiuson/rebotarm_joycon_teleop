"""Locate and load the reBot B601-RS MuJoCo model (kinematics + collision hulls).

Search order for the arm MJCF (rs_arm.xml):
  1. an explicit path (ROS parameter `arm_xml`, LeRobot `--teleop.arm_xml`);
  2. the environment variable REBOTARM_RS_MJCF;
  3. $REBOT_DEVARM_DIR/Rebot_Arm_description/RS/mjcf/rs_arm.xml (a clone of Seeed's reBot-DevArm);
  4. the installed ROS 2 package `rebotarm_mujoco_rs` (share/rebotarm_mujoco_rs/models/rs_arm.xml),
     whose meshes come from the installed `rebotarm_bringup` description.

Either source works: the reBot-DevArm repository
(Rebot_Arm_description/RS/mjcf/rs_arm.xml) or the Seeed ROS 2 workspace. The model is not bundled
here; it belongs to those projects.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

ENV_XML = "REBOTARM_RS_MJCF"
ENV_MESHES = "REBOTARM_RS_MESHES"
ENV_DEVARM = "REBOT_DEVARM_DIR"
DEVARM_XML = Path("Rebot_Arm_description", "RS", "mjcf", "rs_arm.xml")


def _ament_share(package: str) -> Path | None:
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    except ImportError:
        return None
    try:
        return Path(get_package_share_directory(package))
    except PackageNotFoundError:
        return None


def find_arm_xml(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"arm model {p} does not exist")
        return p
    env = os.environ.get(ENV_XML)
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"{ENV_XML}={env} does not exist")
        return p
    devarm = os.environ.get(ENV_DEVARM)
    if devarm:
        p = Path(devarm).expanduser() / DEVARM_XML
        if not p.is_file():
            raise FileNotFoundError(f"{ENV_DEVARM}={devarm}: {DEVARM_XML} not found there")
        return p
    share = _ament_share("rebotarm_mujoco_rs")
    if share is not None and (share / "models" / "rs_arm.xml").is_file():
        return share / "models" / "rs_arm.xml"
    raise FileNotFoundError(
        "reBot B601-RS model not found. Source a ROS 2 workspace that has rebotarm_mujoco_rs "
        "installed, or set REBOT_DEVARM_DIR to a clone of https://github.com/Seeed-Projects/reBot-DevArm, "
        "or set REBOTARM_RS_MJCF to rs_arm.xml.")


def _mesh_dir(xml: Path) -> Path | None:
    env = os.environ.get(ENV_MESHES)
    if env:
        return Path(env).expanduser()
    for cand in (xml.parents[2] / "rebotarm_bringup" / "description" / "RS" / "meshes",):
        if cand.is_dir():
            return cand
    share = _ament_share("rebotarm_bringup")
    if share is not None and (share / "description" / "RS" / "meshes").is_dir():
        return share / "description" / "RS" / "meshes"
    return None


def load_model(xml: str | os.PathLike) -> mujoco.MjModel:
    """Load an MJCF; if its meshes are not next to it (the rebotarm_mujoco_rs layout), take them
    from the rebotarm_bringup description, as that package's own loader does."""
    xml = Path(xml).resolve()
    try:
        return mujoco.MjModel.from_xml_path(str(xml))
    except ValueError as exc:
        if "mesh" not in str(exc).lower() and "file" not in str(exc).lower():
            raise
        mesh_dir = _mesh_dir(xml)
        if mesh_dir is None:
            raise
        arm = ET.parse(xml.with_name("rs_arm.xml"))
        meshdir = (arm.find("./compiler").attrib.get("meshdir", "") if arm.find("./compiler") is not None
                   else "")
        files = {m.attrib["file"] for m in arm.findall("./asset/mesh")}
        assets = {}
        for name in files:
            f = mesh_dir / name
            if f.is_file():
                assets[f"{meshdir}/{name}" if meshdir else name] = f.read_bytes()
        return mujoco.MjModel.from_xml_path(str(xml), assets)
