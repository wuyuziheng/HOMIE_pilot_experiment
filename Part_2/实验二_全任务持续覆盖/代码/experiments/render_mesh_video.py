"""Render recorded rigid-body trajectories with the real G1 meshes.

This is a CPU/off-screen post-processing step.  It deliberately does not load
Isaac Gym or a policy checkpoint; bodies.npz is the source of truth for motion.
"""
import os

# Linux headless nodes use OSMesa.  On Windows, pyrender uses the native
# OpenGL context and must not try to load the Linux-only OSMesa library.
if os.name == "nt":
    if os.environ.get("PYOPENGL_PLATFORM", "").lower() == "osmesa":
        os.environ.pop("PYOPENGL_PLATFORM")
else:
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import argparse
import csv
import json
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyrender
import trimesh


def ffmpeg_executable():
    """Use system FFmpeg, or imageio-ffmpeg's bundled Windows binary."""
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg is unavailable; install ffmpeg or imageio-ffmpeg") from exc


CASE_LABELS = {
    "straight": ("直线稳态行走", "Straight walking"),
    "gentle_turn": ("缓转弯行走", "Gentle turn"),
    "reverse_turn": ("转向反转", "Reverse turn"),
    "stop_restart": ("急停后重新起步", "Stop and restart"),
    "turn_stop_restart": ("转向中急停反向起步", "Turn, stop and reverse"),
    "pivot_stop_restart": ("原地转向急停再起步", "Pivot, stop and restart"),
}

# Keep the post-processing geometry identical to the simulator.  These values
# are the source constants in tray_asset.py and ball_contact.py; the former
# renderer exaggerated both objects, which made the tray and ball look roughly
# twice their physical size in the replay.
SIM_TRAY_EXTENTS = (0.36, 0.28, 0.012)
SIM_BALL_RADIUS = 0.025


def get_font(size, bold=False):
    names = ([
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    ] if bold else [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ])
    names += [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    ]
    for name in names:
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def xyz(text):
    return np.array([float(x) for x in (text or "0 0 0").split()], dtype=float)


def rpy_matrix(value):
    r, p, y = value
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
        [-sp, cp*sr, cp*cr],
    ])


def quat_matrix(q):
    x, y, z, w = np.asarray(q, dtype=float)
    n = x*x + y*y + z*z + w*w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w)],
        [s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w)],
        [s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)],
    ])


def transform(position=(0, 0, 0), rotation=None):
    out = np.eye(4)
    out[:3, :3] = np.eye(3) if rotation is None else rotation
    out[:3, 3] = position
    return out


def pose_matrix(pose):
    return transform(pose[:3], quat_matrix(pose[3:7]))


def look_at(eye, target):
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    forward = target - eye
    forward /= max(np.linalg.norm(forward), 1e-9)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= max(np.linalg.norm(right), 1e-9)
    up = np.cross(right, forward)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = right, up, -forward, eye
    return out


def material_for(link):
    if any(word in link for word in ("torso", "pelvis", "head", "shoulder", "hip")):
        color = (0.46, 0.50, 0.54, 1.0)
    elif any(word in link for word in ("ankle", "wrist", "hand")):
        color = (0.10, 0.12, 0.14, 1.0)
    else:
        color = (0.24, 0.27, 0.30, 1.0)
    return pyrender.MetallicRoughnessMaterial(
        baseColorFactor=color, metallicFactor=0.35, roughnessFactor=0.52)


def load_visuals(urdf, wanted):
    root = ET.parse(urdf).getroot()
    result = {}
    for link in root.findall("link"):
        name = link.attrib.get("name", "")
        if name not in wanted:
            continue
        visuals = []
        for visual in link.findall("visual"):
            origin = visual.find("origin")
            local = transform(
                xyz(origin.attrib.get("xyz")) if origin is not None else (0, 0, 0),
                rpy_matrix(xyz(origin.attrib.get("rpy"))) if origin is not None else np.eye(3),
            )
            geometry = visual.find("geometry")
            if geometry is None:
                continue
            mesh_el = geometry.find("mesh")
            box_el = geometry.find("box")
            sphere_el = geometry.find("sphere")
            cylinder_el = geometry.find("cylinder")
            mesh = None
            if mesh_el is not None:
                filename = mesh_el.attrib["filename"].replace("package://", "")
                path = (urdf.parent / filename).resolve()
                loaded = trimesh.load(path, force="mesh", process=False)
                if isinstance(loaded, trimesh.Scene):
                    loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
                scale = xyz(mesh_el.attrib.get("scale", "1 1 1"))
                loaded.apply_scale(scale)
                mesh = loaded
            elif box_el is not None:
                mesh = trimesh.creation.box(extents=xyz(box_el.attrib["size"]))
            elif sphere_el is not None:
                mesh = trimesh.creation.icosphere(radius=float(sphere_el.attrib["radius"]), subdivisions=3)
            elif cylinder_el is not None:
                mesh = trimesh.creation.cylinder(
                    radius=float(cylinder_el.attrib["radius"]),
                    height=float(cylinder_el.attrib["length"]), sections=32)
            if mesh is not None:
                visuals.append((pyrender.Mesh.from_trimesh(mesh, material=material_for(name), smooth=False), local))
        if visuals:
            result[name] = visuals
    return result


def add_grid(scene):
    ground = trimesh.creation.box(extents=(30.0, 30.0, 0.018))
    ground.apply_translation((0, 0, -0.014))
    scene.add(pyrender.Mesh.from_trimesh(ground, material=pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.83, 0.89, 0.91, 1), metallicFactor=0, roughnessFactor=0.9)))
    line_mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.55, 0.70, 0.73, 1), metallicFactor=0, roughnessFactor=1)
    for i in range(-20, 21):
        x = i * 0.5
        a = trimesh.creation.box(extents=(0.006, 20.0, 0.006))
        a.apply_translation((x, 0, 0.001))
        b = trimesh.creation.box(extents=(20.0, 0.006, 0.006))
        b.apply_translation((0, x, 0.001))
        scene.add(pyrender.Mesh.from_trimesh(a, material=line_mat))
        scene.add(pyrender.Mesh.from_trimesh(b, material=line_mat))


def panel_text(draw, xy, text, font, fill="#D6E5E8", anchor=None):
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)


def yaw_from_quat(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def smooth(values, width=7):
    if len(values) < 2:
        return values
    kernel = np.ones(width) / width
    return np.convolve(values, kernel, mode="same")


def write_video(pose, ball, names, trace, episode, out, fps, urdf, method_label,
                split_label, max_frames=None):
    left_w, width, height = 900, 1280, 720
    name_to_idx = {name: i for i, name in enumerate(names)}
    torso = name_to_idx.get("torso_link", name_to_idx.get("pelvis", 0))
    tray = name_to_idx.get("carrying_tray")
    total = min(len(pose), len(ball), len(trace["vx"]))
    duration = float(episode.get("duration") or 0)
    if duration > 0:
        total = min(total, int(math.ceil(duration * fps)))
    if max_frames is not None:
        total = min(total, max_frames)
    total = max(total, 1)

    scene = pyrender.Scene(bg_color=(0.80, 0.88, 0.91, 1), ambient_light=(0.45, 0.45, 0.45))
    add_grid(scene)
    visuals = load_visuals(urdf, set(names))
    nodes = {}
    for link, entries in visuals.items():
        nodes[link] = [(scene.add(mesh, pose=np.eye(4)), local) for mesh, local in entries]

    tray_mesh = pyrender.Mesh.from_trimesh(
        trimesh.creation.box(extents=SIM_TRAY_EXTENTS),
        material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(0.05, 0.62, 0.63, 1), metallicFactor=0.15, roughnessFactor=0.38))
    tray_node = scene.add(tray_mesh, pose=np.eye(4)) if tray is not None else None
    ball_mesh = pyrender.Mesh.from_trimesh(
        trimesh.creation.icosphere(radius=SIM_BALL_RADIUS, subdivisions=3),
        material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(0.93, 0.25, 0.08, 1), metallicFactor=0.05, roughnessFactor=0.38))
    ball_node = scene.add(ball_mesh, pose=np.eye(4))
    camera_node = scene.add(pyrender.PerspectiveCamera(yfov=np.deg2rad(48), aspectRatio=left_w/height), pose=np.eye(4))
    key = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    fill = pyrender.DirectionalLight(color=np.array([0.78, 0.90, 1.0]), intensity=1.8)
    key_node = scene.add(key, pose=look_at((4, -4, 7), (0, 0, 1)))
    fill_node = scene.add(fill, pose=look_at((-4, 2, 4), (0, 0, 1)))
    renderer = pyrender.OffscreenRenderer(left_w, height)

    root_xyz = pose[:total, torso, :3]
    rot = np.asarray([quat_matrix(q) for q in pose[:total, torso, 3:7]])
    heading = rot[:, :, 0]
    forward_speed = smooth(np.sum(np.gradient(root_xyz, axis=0) * fps * heading, axis=1))
    root_yaw = yaw_from_quat(pose[:total, torso, 3:7])
    actual_yaw = smooth(np.gradient(root_yaw) * fps)

    cmd = [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    title_font, h2_font = get_font(38, True), get_font(28, True)
    body_font, small_font, tiny_font = get_font(21), get_font(18), get_font(16)
    case = episode.get("case", "unknown")
    cn_title, en_title = CASE_LABELS.get(case, (case, case))
    success = str(episode.get("success", "")).lower() in ("true", "1")
    strategy_note = ("全局奖励  ·  单一策略" if method_label.startswith("B") else
                     "局部奖励  ·  独立策略" if method_label.startswith("D") else
                     "全局奖励  ·  集中训练")

    try:
        for frame in range(total):
            for link, entries in nodes.items():
                base = pose_matrix(pose[frame, name_to_idx[link]])
                for node, local in entries:
                    scene.set_pose(node, base @ local)
            if tray_node is not None:
                scene.set_pose(tray_node, pose_matrix(pose[frame, tray]))
            scene.set_pose(ball_node, transform(ball[frame]))

            torso_pose = pose[frame, torso]
            torso_rot = quat_matrix(torso_pose[3:7])
            fwd = torso_rot[:, 0].copy(); fwd[2] = 0; fwd /= max(np.linalg.norm(fwd), 1e-8)
            side = np.array([-fwd[1], fwd[0], 0.0])
            target = torso_pose[:3] + np.array([0, 0, -0.08])
            # Follow from a slightly rearward side view.  The lateral angle
            # makes leg swing, arm/tray pitch, and ball motion easier to read
            # than the former mostly rear-facing camera.
            eye = target - 0.45*fwd - 2.65*side + np.array([0, 0, 0.68])
            camera_pose = look_at(eye, target)
            scene.set_pose(camera_node, camera_pose)
            scene.set_pose(key_node, look_at(eye + np.array([1, -1, 4]), target))
            scene.set_pose(fill_node, look_at(eye + np.array([-2, 2, 2]), target))
            rgb, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            image = Image.new("RGB", (width, height), "#0B3540")
            image.paste(Image.fromarray(rgb[:, :, :3]), (0, 0))
            draw = ImageDraw.Draw(image)

            # Main-scene typography is intentionally restrained, matching the reference.
            draw.rounded_rectangle((24, 22, 560, 122), radius=12, fill=(237, 244, 244, 225))
            panel_text(draw, (44, 30), cn_title, title_font, "#16353A")
            panel_text(draw, (44, 84), "Unitree G1  |  离线实体网格回放", small_font, "#46666B")
            panel_text(draw, (36, 678), f"t = {frame/fps:05.2f} s", small_font, "#35565B")

            x0 = left_w
            draw.rectangle((x0, 0, width, height), fill="#0B3540")
            panel_text(draw, (x0+28, 28), method_label, h2_font, "#FFFFFF")
            panel_text(draw, (x0+28, 64), split_label, small_font, "#83B4BA")
            state = "PASS" if success else "FAIL"
            panel_text(draw, (width-28, 37), state, body_font,
                       "#64D9AF" if success else "#FF8A7A", "ra")
            draw.line((x0+28, 94, width-28, 94), fill="#2A5962", width=2)

            # Tray inset: true ball position in the recorded tray coordinate frame.
            inset = (x0+45, 124, width-45, 386)
            draw.rounded_rectangle(inset, radius=14, fill="#124751", outline="#39727A", width=2)
            panel_text(draw, (x0+62, 137), "托盘俯视 / TRAY TOP VIEW", tiny_font, "#9EC7CC")
            cx, cy = (inset[0]+inset[2])//2, (inset[1]+inset[3])//2 + 13
            scale = 360
            tray_half_x = round(SIM_TRAY_EXTENTS[0] * scale / 2)
            tray_half_y = round(SIM_TRAY_EXTENTS[1] * scale / 2)
            ball_px = max(5, round(SIM_BALL_RADIUS * scale))
            draw.rounded_rectangle((cx-tray_half_x, cy-tray_half_y,
                                    cx+tray_half_x, cy+tray_half_y), radius=10,
                                   fill="#13A1A0", outline="#7DDFD7", width=2)
            if tray is not None:
                tray_pose = pose[frame, tray]
                local_ball = quat_matrix(tray_pose[3:7]).T @ (ball[frame] - tray_pose[:3])
                bx, by = cx + int(local_ball[0]*scale), cy - int(local_ball[1]*scale)
            else:
                bx, by = cx, cy
            bx = int(np.clip(bx, cx-tray_half_x+ball_px, cx+tray_half_x-ball_px))
            by = int(np.clip(by, cy-tray_half_y+ball_px, cy+tray_half_y-ball_px))
            draw.ellipse((bx-ball_px, by-ball_px, bx+ball_px, by+ball_px),
                         fill="#F15A24", outline="#FFD0B9", width=2)
            draw.line((cx-8, cy, cx+8, cy), fill="#D9FFFF", width=1)
            draw.line((cx, cy-8, cx, cy+8), fill="#D9FFFF", width=1)

            y = 414
            panel_text(draw, (x0+30, y), "运动指令与响应", body_font, "#FFFFFF")
            panel_text(draw, (x0+30, y+38), "目标前向速度", small_font, "#89B7BC")
            panel_text(draw, (width-30, y+38), f"{float(trace['vx'][frame]):+.2f} m/s", body_font, "#FFFFFF", "ra")
            panel_text(draw, (x0+30, y+69), "实际前向速度", small_font, "#89B7BC")
            panel_text(draw, (width-30, y+69), f"{float(forward_speed[frame]):+.2f} m/s", body_font, "#56D6C9", "ra")
            panel_text(draw, (x0+30, y+108), "目标偏航角速度", small_font, "#89B7BC")
            panel_text(draw, (width-30, y+108), f"{float(trace['yaw'][frame]):+.2f} rad/s", body_font, "#FFFFFF", "ra")
            panel_text(draw, (x0+30, y+139), "实际偏航角速度", small_font, "#89B7BC")
            panel_text(draw, (width-30, y+139), f"{float(actual_yaw[frame]):+.2f} rad/s", body_font, "#56D6C9", "ra")
            draw.line((x0+28, 600, width-28, 600), fill="#2A5962", width=2)
            panel_text(draw, (x0+30, 622), en_title, small_font, "#C6DCDF")
            panel_text(draw, (x0+30, 650), f"Frame {frame+1:04d}/{total:04d}", tiny_font, "#7FA8AD")
            panel_text(draw, (width-30, 650), f"{fps} FPS", tiny_font, "#7FA8AD", "ra")
            panel_text(draw, (x0+30, 683), strategy_note, tiny_font, "#5F9299")
            proc.stdin.write(np.asarray(image, dtype=np.uint8).tobytes())
    finally:
        renderer.delete()
        if proc.stdin:
            proc.stdin.close()
        code = proc.wait()
        if code:
            raise RuntimeError(f"ffmpeg failed with exit code {code}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bodies", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--method-label", default="D / IPPO")
    parser.add_argument("--split-label", default="held-out test replay")
    parser.add_argument("--prefix", default="D")
    parser.add_argument("--success-only", action="store_true")
    parser.add_argument("--chinese-filenames", action="store_true",
                        help="Use the Chinese action label in each output filename")
    parser.add_argument("--case", action="append", choices=tuple(CASE_LABELS),
                        help="Render only this action family; repeat for multiple cases")
    parser.add_argument("--max-frames", type=int,
                        help="Limit frames per video (intended for CPU smoke tests)")
    args = parser.parse_args()

    bodies = np.load(args.bodies, allow_pickle=True)
    traces = np.load(args.traces, allow_pickle=True)
    pose, ball = np.asarray(bodies["pose"]), np.asarray(bodies["ball"])
    names, ids = [str(x) for x in bodies["names"]], [int(x) for x in bodies["ids"]]
    rows = list(csv.DictReader(args.episodes.open()))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, missing = [], []
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    selected_cases = args.case or tuple(CASE_LABELS)
    for case in selected_cases:
        candidates = [(slot, env_id, rows[env_id]) for slot, env_id in enumerate(ids)
                      if rows[env_id].get("case") == case]
        if args.success_only:
            candidates = [c for c in candidates if str(c[2].get("success", "")).lower() in ("true", "1")]
        if not candidates:
            missing.append(case)
            continue
        def rank(item):
            row = item[2]
            return (str(row.get("clean_success", "")).lower() in ("true", "1"),
                    str(row.get("success", "")).lower() in ("true", "1"),
                    float(row.get("duration") or 0))
        slot, env_id, episode = max(candidates, key=rank)
        action_name = CASE_LABELS[case][0] if args.chinese_filenames else case
        out = args.out / f"{args.prefix}_{env_id:03d}_{action_name}.mp4"
        trace = {}
        for key in ("vx", "yaw"):
            values = np.asarray(traces[key])[:, slot]
            # gait_eval records command traces at the control rate (normally
            # 50 Hz) and body poses at the video rate (normally 25 Hz).
            if len(values) != pose.shape[0]:
                sample = np.rint(np.linspace(0, len(values)-1, pose.shape[0])).astype(int)
                values = values[sample]
            trace[key] = values
        write_video(pose[:, slot], ball[:, slot], names, trace, episode, out, args.fps,
                    args.urdf, args.method_label, args.split_label, args.max_frames)
        manifest.append({"env_id": env_id, "case": case, "success": episode.get("success"), "file": out.name})
        print(out, flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (args.out / "missing_success_cases.json").write_text(json.dumps(missing, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
