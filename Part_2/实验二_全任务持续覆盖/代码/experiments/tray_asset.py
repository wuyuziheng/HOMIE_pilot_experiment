"""Build the tray mount and solve the G1 arm reset poses for either attachment geometry."""
from copy import deepcopy
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SOURCE = Path(__file__).resolve().parents[1] / "OpenHomie/HomieRL/legged_gym/resources/robots/g1_description/g1.urdf"
TRAY = (0.36, 0.28, 0.012)
TRAY_MASS = 0.32
# Coordinates relative to the zero-yaw pelvis and the left palm, respectively.
CENTER = np.array([0.32, 0., 0.15])
MOUNT = np.array([0.055, -0.16, 0.038])


def palm_in_tray(side):
    # Turn the finger fan under the tray and keep the thumb clear of the load surface.
    sign = 1 if side == 'left' else -1
    return np.array([-.055,sign*.115,-.0370]), Rotation.from_euler('xyz',[sign*90.,-7.,0.],degrees=True)


def reset_pose(robot, side, flat_palms=False):
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    link = side + "_hand_palm_link"
    chain = []
    while link != "pelvis":
        joint = joints[link]
        origin = joint.find("origin")
        vector = lambda key: np.fromstring(origin.get(key, "0 0 0"), sep=" ")
        axis = joint.find("axis")
        moving = joint.get("name").startswith(side) and joint.get("type") == "revolute"
        chain.append((vector("xyz"), Rotation.from_euler("xyz", vector("rpy")),
                      np.fromstring(axis.get("xyz"), sep=" ") if moving else None, joint))
        link = joint.find("parent").get("link")
    chain.reverse()
    free = [j for _, _, a, j in chain if a is not None]
    target = CENTER - MOUNT
    if side == "right":
        target[1] *= -1

    target_rot = Rotation.identity()
    if flat_palms:
        hand,target_rot = palm_in_tray(side)
        target = CENTER + hand

    def errors(q):
        pos = np.zeros(3)
        rot = Rotation.identity()
        i = 0
        for xyz, fixed_rot, axis, _ in chain:
            pos += rot.apply(xyz)
            rot = rot * fixed_rot
            if axis is not None:
                rot = rot * Rotation.from_rotvec(axis*q[i])
                i += 1
        return np.r_[pos-target, (target_rot.inv()*rot).as_rotvec() * 0.25]

    bounds = [[float(j.find("limit").get(key)) for j in free] for key in ("lower", "upper")]
    neutral = np.array([-0.65, 0., 0., 0.8, 0., -0.15, 0.])
    solution = least_squares(lambda q: np.r_[errors(q), 0.0003*(q-neutral)], neutral, bounds=bounds)
    if np.linalg.norm(errors(solution.x)) > 0.001:
        raise ValueError("Unreachable reset grasp: " + str(errors(solution.x)))
    jacobian = solution.jac[:6].copy()
    jacobian[3:] /= 0.25
    return dict(zip([j.get("name") for j in free], solution.x)), jacobian


def hand_links(robot):
    """All rigid surfaces from the wrist through the fingertips on either hand."""
    return [link for link in robot.findall("link")
            if "_hand_" in link.get("name") or "_wrist_" in link.get("name")]


def make_asset(flat_palms=False):
    robot = ET.parse(SOURCE).getroot()
    for hand in hand_links(robot):
        if hand.find("collision") is None:
            for visual in hand.findall("visual"):
                collision = ET.SubElement(hand, "collision")
                if visual.find("origin") is not None:
                    collision.append(deepcopy(visual.find("origin")))
                collision.append(deepcopy(visual.find("geometry")))
    left, jl = reset_pose(robot, "left",flat_palms)
    right, jr = reset_pose(robot, "right",flat_palms)
    angles = {**left, **right}
    x, y, z = TRAY
    inertia = [TRAY_MASS * v / 12 for v in (y*y+z*z, x*x+z*z, x*x+y*y)]
    link = ET.SubElement(robot, "link", name="carrying_tray")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value=str(TRAY_MASS))
    ET.SubElement(inertial, "inertia", ixx=str(inertia[0]), iyy=str(inertia[1]), izz=str(inertia[2]),
                  ixy="0", ixz="0", iyz="0")
    for element in ("visual", "collision"):
        shape = ET.SubElement(link, element)
        ET.SubElement(ET.SubElement(shape, "geometry"), "box", size=" ".join(map(str, TRAY)))
    joint = ET.SubElement(robot, "joint", name="tray_mount", type="fixed")
    ET.SubElement(joint, "parent", link="left_hand_palm_link")
    ET.SubElement(joint, "child", link="carrying_tray")
    mount, rotation = MOUNT, Rotation.identity()
    if flat_palms:
        hand,palm_rot = palm_in_tray('left')
        rotation = palm_rot.inv()
        mount = rotation.apply(-hand)
    ET.SubElement(joint, "origin", xyz=" ".join(map(str,mount)), rpy=" ".join(map(str,rotation.as_euler('xyz'))))
    folder = tempfile.TemporaryDirectory(prefix="homie_tray_")
    path = Path(folder.name) / "g1_tray.urdf"
    (path.parent / "meshes").symlink_to(SOURCE.parent / "meshes")
    ET.ElementTree(robot).write(path)
    return folder, path, angles, (jl, jr)


if __name__ == "__main__":
    print(make_asset()[2])
