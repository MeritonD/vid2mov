"""Official Unitree G1 geometry with separate visual and collision layers."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .pose import ASSETS, NAMES

SIDES = ("left", "right")
FEET = tuple(s + "_ankle_roll_link" for s in SIDES)
PARTS = {
    "shoulder": "shoulder_roll",
    "elbow": "elbow",
    "wrist": "wrist_yaw",
    "hip": "hip_roll",
    "knee": "knee",
    "ankle": "ankle_roll",
}
WHITE = ".79 .85 .91 1"
BLACK = ".10 .13 .18 1"


def vendor_model():
    """Original Unitree MJCF, including its factory collision geometry."""
    return mj.MjModel.from_xml_path(str(ASSETS / "g1_29dof.xml"))


def load_robot(*, payload=None):
    tree = ET.parse(ASSETS / "g1_29dof.xml").getroot()
    tree.find("compiler").set("meshdir", str(ASSETS / "meshes"))
    # Keep Unitree's non-colliding visual layer. The motion controller still
    # uses the same approximate colliders and contact masks it was tuned with.
    for parent in tree.iter():
        for node in list(parent):
            if node.tag == "geom" and node.get("mesh") and node.get("group") != "1":
                parent.remove(node)
    for geom in tree.iter("geom"):
        if geom.get("type") == "plane":
            geom.set("contype", "2")
            geom.set("conaffinity", "1")
        elif not geom.get("mesh"):
            geom.set("conaffinity", "2")
            geom.set("group", "3")

    def proxy(link, kind, size, rgba=WHITE, **attrs):
        body = tree.find(f".//body[@name='{link}']")
        ET.SubElement(
            body, "geom", type=kind, size=size, rgba=rgba, conaffinity="2", group="3", **attrs
        )

    proxy("pelvis", "box", ".065 .095 .065", BLACK, pos="0 0 -.041")
    proxy("torso_link", "box", ".072 .105 .13", pos="0 0 .127")
    proxy("torso_link", "ellipsoid", ".085 .076 .105", BLACK, pos="0 0 .365")
    for side in SIDES:
        for part, radius, end in [
            ("hip_roll", ".052", "-.047 0 -.28"),
            ("knee", ".041", "0 0 -.265"),
            ("shoulder_roll", ".035", ".014 0 -.18"),
            ("elbow", ".031", ".18 0 -.01"),
            ("wrist_yaw", ".031", ".09 0 0"),
        ]:
            proxy(
                f"{side}_{part}_link",
                "capsule",
                radius,
                BLACK if part == "wrist_yaw" else WHITE,
                fromto="0 0 0 " + end,
            )
        proxy(side + "_ankle_roll_link", "box", ".092 .04 .015", BLACK, pos=".035 0 -.017")
    if payload is not None:
        # Bit 4 is reserved for the free payload. Pad collisions are enabled
        # only against the ground and payload. Robot self-collision stays off.
        for side in SIDES:
            body = tree.find(f".//body[@name='{side}_wrist_yaw_link']")
            ET.SubElement(
                body,
                "geom",
                name=side + "_pad",
                group="2",
                rgba=".07 .63 .73 1",
                type="sphere",
                size=".035",
                pos=".078 0 0",
                conaffinity="6",
                friction="1.3 .01 .001",
                condim="4",
                solref=".006 1",
            )
        body = ET.SubElement(tree.find("worldbody"), "body", name="payload", pos=".355 0 .17")
        ET.SubElement(body, "freejoint", name="payload_joint")
        ET.SubElement(
            body,
            "geom",
            name="load",
            group="2",
            rgba=".92 .46 .13 1",
            type="box",
            size=".11 .13 .17",
            contype="4",
            conaffinity="3",
            mass=str(payload),
            friction="1 .01 .001",
            solref=".006 1",
        )
    model = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    model.opt.timestep = 0.002
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    model.dof_armature[6:35] = 0.018
    model.dof_damping[6:35] = 0.4
    if (
        model.nq != (36 if payload is None else 43)
        or model.nu != 29
        or not np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 30))
    ):
        raise ValueError("Expected a floating 29-joint model with motors in joint order")
    return model


def landmarks(model):
    ids = []
    for name in NAMES:
        side, part = name.split("_")
        ids.append(model.body(f"{side}_{PARTS[part]}_link").id)
    return np.array(ids)


def neutral(model):
    q = model.qpos0.copy()
    for s, sign in zip(SIDES, [1, -1]):
        for part, angle in {
            "hip_pitch": -0.18,
            "knee": 0.36,
            "ankle_pitch": -0.18,
            "shoulder_roll": 0.18 * sign,
            "elbow": 1.35,
        }.items():
            q[model.joint(f"{s}_{part}_joint").qposadr[0]] = angle
    d = mj.MjData(model)
    d.qpos[:] = q
    mj.mj_forward(model, d)
    q[2] += 0.035 - np.min(d.xpos[landmarks(model)[10:], 2])
    return q
