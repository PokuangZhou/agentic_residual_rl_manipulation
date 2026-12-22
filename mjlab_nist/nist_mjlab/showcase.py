"""Showcase videos: polished renders of trained policies (1080p, 50 fps, studio lighting, two shots per clip).

Each clip is one episode of one task, rolled out on the GPU exactly as `visualize video` does (`record`), then
rendered on the CPU twice:
  wide      the whole episode at `wide_speed` (default half speed: episodes last 1-3 s), from a slowly orbiting
            three-quarter view framing robot, board and part over the whole episode;
  close-up  the insertion again, in slow motion (`slow`), from the moment the part comes within `near` of its goal
            (at most `close_s` before success), on the seated part, from the view with the most of part and fixture
            and the least of arm and base in sight (low-resolution segmentation renders of candidate views).
The caption clock always shows simulated time.
Frames between control steps (25 Hz) are interpolated: joints linearly, the part orientation by slerp. The scene
changes (lights, soft shadows, 8x anti-aliasing, gradient background, darker floor) are visual only and applied to
`build_xml(task, visual=True)`; the robot, parts and fixtures are those of the simulation.

MUJOCO_GL=egl python -m nist_mjlab.visualize showcase --clip runs/rebot_pegs_e8192/model_010000.pt:P8 \
    --clip runs/rebot_rods_e8192/model_010000.pt:R8 --clip runs/rebot_gears_e4096/model_010000.pt:Gm \
    --out runs/rebot_showcase/highlights.mp4
"""
from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROBOT_LABEL = {"rebot": "reBot B601-DM", "franka": "Franka Panda"}


def robot_label(robot: str) -> str:
    """'rebot@0.14' -> 'reBot B601-DM (board 10 cm farther)': variants name their base offset from the default."""
    base, _, x = robot.partition("@")
    lbl = ROBOT_LABEL.get(base, robot)
    if x and base == "rebot":
        from .robots.rebot import BASE_POS
        lbl += f" (board {round((BASE_POS[0] - float(x)) * 100):g} cm farther)"
    return lbl
# named colours for --fixture-color (the target fixture: hole block, deep hole or gear base); the simulation's own
# colour is blue (0.15 0.35 0.85)
FIXTURE_COLORS = {"blue": (0.15, 0.35, 0.85), "green": (0.16, 0.62, 0.28), "white": (1.0, 1.0, 1.0)}
# named colours for --board-color; the showcase default is light (0.74 0.75 0.77)
BOARD_COLORS = {"light": (0.74, 0.75, 0.77), "grey": (0.42, 0.43, 0.46), "gray": (0.42, 0.43, 0.46)}


def _rgba(spec, names, flag):
    if not spec:
        return None
    rgb = names.get(spec.lower())
    if rgb is None:
        try:
            rgb = tuple(float(v) for v in spec.replace(",", " ").split())
        except ValueError:
            rgb = ()
        if len(rgb) != 3 or not all(0.0 <= v <= 1.0 for v in rgb):
            raise SystemExit(f"{flag} expects {' / '.join(names)} or 'R G B' in 0..1, got {spec!r}")
    return " ".join(f"{v:g}" for v in rgb) + " 1"


def fixture_rgba(spec: str | None):
    """'green' / 'blue' / 'white' / 'R G B' (0..1) -> an rgba string, or None (keep the simulation's colour)."""
    return _rgba(spec, FIXTURE_COLORS, "--fixture-color")


def board_rgba(spec: str | None):
    """'grey' / 'light' / 'R G B' (0..1) -> an rgba string, or None (the showcase's light grey)."""
    return _rgba(spec, BOARD_COLORS, "--board-color")


# ----------------------------------------------------------------------------------------------------- scene
def studio_xml(xml: str, width: int, height: int, fixture_color: str | None = None,
               board_color: str | None = None) -> str:
    """The visual scene with showcase lighting and rendering quality (no change to bodies, joints or geometry).
    `fixture_color` (an rgba string) recolours the target fixture, i.e. every geom of the body `fixture`;
    `board_color` (an rgba string) the board."""
    root = ET.fromstring(xml)

    def child(parent, tag):
        e = parent.find(tag)
        return e if e is not None else ET.SubElement(parent, tag)

    vis = child(root, "visual")
    child(vis, "quality").attrib.update(offsamples="8", shadowsize="8192")
    child(vis, "headlight").attrib.update(ambient="0.22 0.22 0.22", diffuse="0.18 0.18 0.18", specular="0.02 0.02 0.02")
    child(vis, "map").attrib.update(haze="0", shadowclip="0.5", znear="0.005")
    child(vis, "global").attrib.update(offwidth=str(max(width, 640)), offheight=str(max(height, 480)), fovy="38")
    asset = child(root, "asset")
    ET.SubElement(asset, "texture", name="sc_sky", type="skybox", builtin="gradient", rgb1="0.80 0.84 0.89",
                  rgb2="0.20 0.22 0.25", width="800", height="800")
    ET.SubElement(asset, "texture", name="sc_floor_tex", type="2d", builtin="checker", rgb1="0.25 0.27 0.30",
                  rgb2="0.23 0.25 0.28", width="512", height="512")
    ET.SubElement(asset, "material", name="sc_floor", texture="sc_floor_tex", texrepeat="12 12", texuniform="true",
                  reflectance="0.12", specular="0.2", shininess="0.4")
    ET.SubElement(asset, "material", name="sc_board", rgba=board_color or "0.74 0.75 0.77 1", specular="0.25",
                  shininess="0.5")
    wb = root.find("worldbody")
    for g in wb.findall("geom"):
        if g.get("name") == "table":
            g.attrib.pop("rgba", None); g.set("material", "sc_floor")
        elif g.get("name") == "board":
            g.attrib.pop("rgba", None); g.set("material", "sc_board")
    if fixture_color:
        for b in wb.iter("body"):
            if b.get("name") == "fixture":
                for g in b.iter("geom"):
                    g.attrib.pop("material", None); g.set("rgba", fixture_color)
    light = {l.get("name"): l for l in wb.iter("light")}
    if "key" in light:
        light["key"].attrib.update(diffuse="0.62 0.61 0.58", specular="0.25 0.25 0.25")
    if "fill1" in light:
        light["fill1"].set("diffuse", "0.22 0.23 0.25")
    if "fill2" in light:
        light["fill2"].set("diffuse", "0.12 0.12 0.13")
    ET.SubElement(wb, "light", name="sc_rim", pos="-0.6 0.0 1.4", dir="0.6 0 -0.8", directional="true",
                  castshadow="false", diffuse="0.18 0.18 0.2", specular="0.15 0.15 0.15")
    return ET.tostring(root, encoding="unicode")


def part_label(task: str) -> str:
    from .tasks import TASKS
    a = TASKS[task].part_asset
    if m := re.match(r"(rectangular|round)_peg_(\d+)mm", a):
        return f"{m.group(1).capitalize()} peg, {m.group(2)} mm"
    if m := re.match(r"gear_(small|medium|large)", a):
        return f"{m.group(1).capitalize()} gear"
    return task


# ----------------------------------------------------------------------------------------------------- motion
def _slerp(a, b, f):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    d = float(a @ b)
    if d < 0.0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + f * (b - a)
        return r / np.linalg.norm(r)
    th = math.acos(d)
    return (math.sin((1 - f) * th) * a + math.sin(f * th) * b) / math.sin(th)


def interp_qpos(qpos: np.ndarray, u: float, pq: int) -> np.ndarray:
    """State at `u` control steps into the episode (clamped): joints linearly, the part's free-joint quaternion
    (qpos[pq+3:pq+7]) by slerp."""
    K = len(qpos) - 1
    if K <= 0:
        return qpos[0].copy()
    u = min(max(u, 0.0), float(K))
    i = min(int(u), K - 1); f = u - i
    q = (1.0 - f) * qpos[i] + f * qpos[i + 1]
    q[pq + 3:pq + 7] = _slerp(qpos[i, pq + 3:pq + 7], qpos[i + 1, pq + 3:pq + 7], f)
    return q


# ----------------------------------------------------------------------------------------------------- cameras
def _cam(lookat, distance, azimuth, elevation):
    import mujoco
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat; c.distance, c.azimuth, c.elevation = float(distance), float(azimuth), float(elevation)
    return c


def _basis(az, el):
    a, e = math.radians(az), math.radians(el)
    f = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])   # MuJoCo free camera
    up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
    return f, np.cross(f, up), up


def _robot_base(m, d):
    return d.xpos[m.body_parentid[m.jnt_bodyid[0]]].copy()


def _board_corners(m, d):
    import mujoco
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "board")
    if g < 0:
        return np.zeros((0, 3))
    sx, sy, sz = m.geom_size[g]
    R = d.geom_xmat[g].reshape(3, 3)
    return np.array([d.geom_xpos[g] + R @ [x * sx, y * sy, sz] for x in (-1, 1) for y in (-1, 1)])


def wide_view(m, pts, base, aspect, fovy=38.0, margin=0.94, top=0.0):
    """Three-quarter front view framing all `pts` (robot bodies over the episode, part, fixture): lookat at the
    centre of their bounding box, distance the smallest that keeps every point inside `margin` of the frame.
    top: fraction of the frame height kept free at the top (for a large clock): the points are fitted into the rest
    and the lookat is raised so that they are centred in it."""
    lo, hi = pts.min(0), pts.max(0)
    c = 0.5 * (lo + hi)
    v = c[:2] - base[:2]
    az = math.degrees(math.atan2(v[1], v[0])) + 180.0 - 38.0          # facing the robot, 38 deg to its side
    el = -22.0
    f, r, u = _basis(az, el)
    T = math.tan(math.radians(fovy) / 2)
    ty = T * margin * (1.0 - top)
    tx = T * margin * aspect
    dist = 0.3
    for _ in range(200):                                             # grow until all points fit (orbit: +-8 deg)
        ok = True
        for daz in (-8.0, 3.0, 14.0):
            f, r, u = _basis(az + daz, el)
            depth = dist + (pts - c) @ f
            if (depth <= 0.05).any() or (np.abs((pts - c) @ r) > tx * depth).any() or \
                    (np.abs((pts - c) @ u) > ty * depth).any():
                ok = False; break
        if ok:
            break
        dist *= 1.03
    if top > 0:
        c = c + _basis(az + 3.0, el)[2] * T * top * dist              # scene centred below the free band
    return c, dist, az, el


def _body_classes(m):
    """Per body: 1 part, 2 fixture, 3 gripper (hand and fingers), 4 rest of the robot, 0 other."""
    import mujoco
    cls = np.zeros(m.nbody, np.int8)
    base = m.body_parentid[m.jnt_bodyid[0]]
    for b in range(m.nbody):
        a = b
        while a not in (0, base):
            a = m.body_parentid[a]
        if a == base:
            cls[b] = 4
    for name, c in (("part", 1), ("fixture", 2), ("hand", 3), ("left_finger", 3), ("right_finger", 3)):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if b >= 0:
            for k in range(m.nbody):                             # the body and its descendants
                a = k
                while a not in (0, b):
                    a = m.body_parentid[a]
                if a == b:
                    cls[k] = c
    return cls


def close_view(m, states, pq, dists=(0.2, 0.26)):
    """Close-up of the insertion: lookat on the seated part; azimuth, elevation and distance chosen from 24 x 2 x 2
    candidates by low-resolution segmentation renders of `states` (the last one the seated pose): as much of the part and
    the fixture visible as possible, as little of the arm or base (anything of the robot but the gripper)."""
    import mujoco
    d = mujoco.MjData(m)
    d.qpos[:] = states[-1]; mujoco.mj_forward(m, d)
    look = d.qpos[pq:pq + 3] + np.array([0.0, 0.0, 0.012])
    cls = _body_classes(m)
    geom_cls = cls[m.geom_bodyid]
    r = mujoco.Renderer(m, 90, 160)
    r.enable_segmentation_rendering()
    best = None
    try:
        for el, dist, az in ((e, r_, a) for e in (-18.0, -32.0) for r_ in dists for a in np.arange(0.0, 360.0, 15.0)):
            cam = _cam(look, dist, az, el)
            score = 0.0
            for q in states:
                d.qpos[:] = q; mujoco.mj_forward(m, d)
                r.update_scene(d, camera=cam)
                seg = r.render()
                ids, typ = seg[..., 0], seg[..., 1]
                g = np.where((typ == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0), ids, -1)
                c = np.where(g >= 0, geom_cls[np.clip(g, 0, None)], 0)
                n = c.size
                score += 3.0 * min((c == 1).sum() / n, 0.04) / 0.04 + 1.0 * min((c == 2).sum() / n, 0.08) / 0.08 \
                    - 4.0 * (c == 4).sum() / n - 0.5 * max(0.0, (c == 3).sum() / n - 0.25)
            score -= 0.1 * (el < -25)                              # prefer the lower, more cinematic angle on ties
            if best is None or score > best[0]:
                best = (score, az, el, dist)
    finally:
        r.close()
    return look, best[3], best[1], best[2]


def plan_shots(m, ep, control_dt, close_s, aspect, near=0.06, top=0.0):
    """(wide view, close-up view, close-up start time) of one episode; a view is (lookat, distance, azimuth,
    elevation) of a free camera."""
    import mujoco
    pq, Q = ep.get("part_qpos", 9), ep["qpos"]
    t_end = ep["steps"] * control_dt
    d = mujoco.MjData(m)
    pts = []
    for q in list(Q[::2]) + [Q[-1]]:                     # robot bodies, part and fixture over the episode
        d.qpos[:] = q; mujoco.mj_forward(m, d)
        pts.append(d.xpos[1:].copy())
    pts.append(_board_corners(m, d))
    wide = wide_view(m, np.concatenate(pts), _robot_base(m, d), aspect, float(m.vis.global_.fovy), top=top)
    goal = Q[-1, pq:pq + 3]
    far = np.nonzero(np.linalg.norm(Q[:, pq:pq + 3] - goal, axis=1) > near)[0]
    t_near = (far[-1] + 1) * control_dt if len(far) else 0.0          # part stays within `near` of its goal after this
    t0 = max(0.0, t_end - close_s, t_near - 0.15)
    close = close_view(m, [interp_qpos(Q, u / control_dt, pq) for u in (t0, 0.5 * (t0 + t_end), t_end)], pq)
    return wide, close, t0


# ----------------------------------------------------------------------------------------------------- overlay
class Overlay:
    def __init__(self, width, height, clock_scale=1.0):
        import matplotlib.font_manager as fm
        from PIL import ImageFont
        s = height / 1080.0
        reg = fm.findfont(fm.FontProperties(family="DejaVu Sans"))
        bold = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))
        mono = fm.findfont(fm.FontProperties(family="DejaVu Sans Mono"))
        self.s, self.w, self.h = s, width, height
        self.f_title = ImageFont.truetype(bold, int(36 * s)); self.f_sub = ImageFont.truetype(reg, int(26 * s))
        self.cs = float(clock_scale)
        self.f_small = ImageFont.truetype(reg, int(21 * s)); self.f_mono = ImageFont.truetype(mono, int(26 * s * self.cs))
        self.f_big = ImageFont.truetype(bold, int(64 * s)); self.f_badge = ImageFont.truetype(bold, int(28 * s))

    def caption(self, img, robot, label, family, shot, t, t_end, success):
        from PIL import Image, ImageDraw
        s = self.s
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(layer)
        x0, y1 = int(40 * s), self.h - int(40 * s)
        lines = [(robot, self.f_title), (f"{label}  ·  {family} start", self.f_sub), (shot, self.f_small)]
        hs = [dr.textbbox((0, 0), txt, font=f)[3] for txt, f in lines]
        ws = [dr.textlength(txt, font=f) for txt, f in lines]
        pad, gap = int(18 * s), int(8 * s)
        box_h = sum(hs) + gap * (len(lines) - 1) + 2 * pad
        box_w = int(max(ws)) + 2 * pad + int(6 * s)
        dr.rounded_rectangle([x0, y1 - box_h, x0 + box_w, y1], radius=int(12 * s), fill=(12, 14, 17, 165))
        dr.rectangle([x0, y1 - box_h + int(10 * s), x0 + int(5 * s), y1 - int(10 * s)], fill=(186, 214, 31, 255))
        y = y1 - box_h + pad
        for (txt, f), hh, col in zip(lines, hs, ((255, 255, 255, 255), (225, 228, 232, 255), (170, 176, 184, 255))):
            dr.text((x0 + pad + int(6 * s), y), txt, font=f, fill=col); y += hh + gap
        tt = f"t = {min(t, t_end):5.2f} s"
        tw = dr.textlength(tt, font=self.f_mono)
        cs, cp = self.cs, int(18 * s * self.cs)                  # clock size factor and padding
        bx1, by0 = self.w - int(40 * s), int(36 * s)
        dr.rounded_rectangle([bx1 - tw - 2 * cp, by0, bx1, by0 + int(52 * s * cs)], radius=int(10 * s * cs),
                             fill=(12, 14, 17, 165))
        dr.text((bx1 - tw - cp, by0 + int(11 * s * cs)), tt, font=self.f_mono, fill=(255, 255, 255, 255))
        if t >= t_end:
            msg = f"✓  Inserted in {t_end:.2f} s" if success else "Not inserted"
            mw = dr.textlength(msg, font=self.f_badge)
            col = (46, 160, 67, 230) if success else (200, 60, 50, 230)
            by = by0 + int(52 * s * cs) + int(14 * s)
            dr.rounded_rectangle([bx1 - mw - 2 * pad, by, bx1, by + int(54 * s)], radius=int(10 * s), fill=col)
            dr.text((bx1 - mw - pad, by + int(10 * s)), msg, font=self.f_badge, fill=(255, 255, 255, 255))
        return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")

    def tag(self, img, text, divider=True):
        """A small label at the top left (and a dark divider along the right edge) of a view."""
        from PIL import Image, ImageDraw
        s = self.s
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(layer)
        pad, x0, y0 = int(16 * s), int(28 * s), int(36 * s)
        tw = dr.textlength(text, font=self.f_sub)
        dr.rounded_rectangle([x0, y0, x0 + tw + 2 * pad, y0 + int(48 * s)], radius=int(10 * s), fill=(12, 14, 17, 165))
        dr.text((x0 + pad, y0 + int(9 * s)), text, font=self.f_sub, fill=(255, 255, 255, 255))
        if divider:
            dr.rectangle([self.w - int(4 * s), 0, self.w, self.h], fill=(12, 14, 17, 255))
        return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")

    def title_card(self, img, title, subtitle):
        from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
        bg = ImageEnhance.Brightness(img.filter(ImageFilter.GaussianBlur(radius=int(14 * self.s)))).enhance(0.45)
        dr = ImageDraw.Draw(bg)
        tw = dr.textlength(title, font=self.f_big); sw = dr.textlength(subtitle, font=self.f_sub)
        cy = self.h // 2
        dr.text(((self.w - tw) / 2, cy - int(70 * self.s)), title, font=self.f_big, fill=(255, 255, 255))
        dr.rectangle([(self.w - int(120 * self.s)) / 2, cy + int(16 * self.s), (self.w + int(120 * self.s)) / 2,
                      cy + int(21 * self.s)], fill=(186, 214, 31))
        dr.text(((self.w - sw) / 2, cy + int(40 * self.s)), subtitle, font=self.f_sub, fill=(225, 228, 232))
        return bg


# ----------------------------------------------------------------------------------------------------- render
def _fade(frame, k, n, fade):
    a = min(1.0, (k + 1) / fade, (n - k) / fade) if fade > 0 else 1.0
    return frame if a >= 1.0 else (frame.astype(np.float32) * a).astype(np.uint8)


def zoom_distance(task: str) -> float:
    """Camera distance of the zoomed-in view: the gear base is wider than the peg and rod fixtures."""
    return 0.30 if task.startswith("G") else 0.22


def render_showcase(clips, out, control_dt, width=1920, height=1080, fps=50, slow=0.3, close_s=1.2,
                    title=None, subtitle=None, wide_speed=0.5, hold_wide=0.6, hold_close=1.2, fixture_color=None,
                    panel=None, panel_width=0, headings=None, zoom_width=0, board_color=None, clock_scale=1.0,
                    notes=None):
    """clips: episodes from `record` (one per clip). Writes one H.264 MP4.
    panel: optional callable (clip index, simulated time) -> uint8 (height, panel_width, 3), placed right of the 3D
    view, which is then width - panel_width wide. headings: optional caption heading per clip (default: the robot).
    zoom_width > 0: the wide shot gets a zoomed-in view, zoom_width wide, left of the main view: the main camera's
    (orbiting) direction, closer (zoom_distance), centred on the part's centre of mass (smoothed); the close-up
    shot keeps the whole width. board_color / fixture_color: rgba strings; clock_scale: size of the clock.
    notes: optional per-clip text put in front of the shot line of the caption."""
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image
    from .robots import get_robot

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=None, macro_block_size=8,
                                ffmpeg_params=["-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p",
                                               "-movflags", "+faststart"])
    fw = width - (panel_width if panel is not None else 0)          # the 3D area: title card and close-up shot
    zw = int(zoom_width)
    mw = fw - zw                                                     # main view of the wide shot
    ov, ov_full = Overlay(mw, height, clock_scale), Overlay(fw, height, clock_scale)
    ov_card, ov_zoom = Overlay(width, height), (Overlay(zw, height) if zw else None)
    top = 0.0 if clock_scale <= 1 else min(0.3, (36 + 52 * clock_scale + 12) / 1080)   # wide shot: free band for the clock
    models = {}
    fade = int(0.25 * fps)
    n_frames = 0
    for ci, ep in enumerate(clips):
        t_name, robot = ep["task"], ep.get("robot", "franka")
        if (t_name, robot) not in models:
            m = mujoco.MjModel.from_xml_string(studio_xml(get_robot(robot).build_xml(t_name, visual=True), fw, height,
                                                          fixture_color, board_color))
            rs = {"full": mujoco.Renderer(m, height, fw)}
            rs["main"] = mujoco.Renderer(m, height, mw) if zw else rs["full"]
            if zw:
                rs["zoom"] = mujoco.Renderer(m, height, zw)
            models[(t_name, robot)] = (m, mujoco.MjData(m), rs)
        m, d, rs = models[(t_name, robot)]
        pq, Q, K = ep.get("part_qpos", 9), ep["qpos"], ep["steps"]
        t_end = K * control_dt
        (look, dist, az, el), (look_c, dist_c, az_c, el_c), t0 = plan_shots(m, ep, control_dt, close_s, mw / height,
                                                                            top=top)
        label, robot_lbl = part_label(t_name), robot_label(robot)
        if headings is not None:
            robot_lbl = headings[ci]
        P = None
        if zw:                                    # the zoom follows the part's centre of mass (smoothed over 3 steps)
            jf = [j for j in range(m.njnt) if m.jnt_qposadr[j] == pq and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
            P = []
            for q in Q:
                d.qpos[:] = q; mujoco.mj_kinematics(m, d)
                P.append(d.xipos[m.jnt_bodyid[jf[0]]].copy() if jf else q[pq:pq + 3].copy())
            P = np.pad(np.asarray(P), ((1, 1), (0, 0)), mode="edge")
            P = np.stack([np.convolve(P[:, j], np.ones(3) / 3, mode="valid") for j in range(3)], 1)

        def side(img, t_sim, ci=ci):
            img = np.asarray(img)
            return img if panel is None else np.concatenate([img, panel(ci, t_sim)], 1)

        def frame(t_sim, cam, view="main"):
            d.qpos[:] = interp_qpos(Q, t_sim / control_dt, pq)
            mujoco.mj_forward(m, d)
            rs[view].update_scene(d, camera=cam)
            return Image.fromarray(rs[view].render())

        def with_zoom(img, t_sim, cam, P=P, t_name=t_name):
            """[zoomed-in view | main view]; d still holds the state of t_sim (frame() was just called)."""
            if not zw:
                return np.asarray(img)
            u = min(max(t_sim / control_dt, 0.0), len(P) - 1.0)
            i = min(int(u), max(len(P) - 2, 0)); f = u - i
            j = min(i + 1, len(P) - 1)
            zc = _cam((1 - f) * P[i] + f * P[j], zoom_distance(t_name), cam.azimuth, cam.elevation)
            rs["zoom"].update_scene(d, camera=zc)
            z = ov_zoom.tag(Image.fromarray(rs["zoom"].render()), "Zoom")
            return np.concatenate([np.asarray(z), np.asarray(img)], 1)

        if ci == 0 and title:
            wcam = _cam(look, dist, az, el)
            base = with_zoom(frame(0.0, wcam), 0.0, wcam)
            card = ov_card.title_card(Image.fromarray(side(base, 0.0)), title, subtitle or "")
            n = int(2.2 * fps)
            for k in range(n):
                writer.append_data(_fade(np.asarray(card), k, n, fade)); n_frames += 1
        # wide shot: the whole episode at wide_speed, slow orbit (and the zoomed-in view, if any)
        n = int((t_end / wide_speed + hold_wide) * fps)
        wide_lbl = "real time" if wide_speed == 1 else f"{wide_speed:g}x speed"
        note = f"{notes[ci]}  ·  " if notes else ""
        for k in range(n):
            t_sim = k / fps * wide_speed
            cam = _cam(look, dist, az - 8.0 + 22.0 * k / max(n - 1, 1), el)
            img = ov.caption(frame(t_sim, cam), robot_lbl, label, ep["family"], note + wide_lbl, t_sim, t_end,
                             ep["success"])
            writer.append_data(_fade(side(with_zoom(img, t_sim, cam), t_sim), k, n, fade)); n_frames += 1
        # close-up: the end of the episode again, in slow motion, over the whole 3D area
        n = int(((t_end - t0) / slow + hold_close) * fps)
        for k in range(n):
            t_sim = t0 + k / fps * slow
            cam = _cam(look_c, dist_c, az_c - 8.0 * k / max(n - 1, 1), el_c)
            img = ov_full.caption(frame(t_sim, cam, "full"), robot_lbl, label, ep["family"],
                                  f"{note}close-up  ·  {slow:g}x slow motion", t_sim, t_end, ep["success"])
            writer.append_data(_fade(side(img, t_sim), k, n, fade)); n_frames += 1
    writer.close()
    for _, _, rs in models.values():
        for r in {id(r): r for r in rs.values()}.values():
            r.close()
    return n_frames / fps


def save_episodes(path, episodes, control_dt, robot):
    """The chosen episodes (qpos trajectories + outcomes) as .npz, so that a video can be re-rendered (restyled) from
    the same episodes: the GPU rollouts are not bit-reproducible."""
    meta = [dict(task=e["task"], family=e["family"], success=bool(e["success"]), safety=bool(e.get("safety", False)),
                 steps=int(e["steps"]), robot=e.get("robot", robot), part_qpos=int(e.get("part_qpos", 9)))
            for e in episodes]
    np.savez_compressed(path, meta=np.array(json.dumps(dict(control_dt=control_dt, robot=robot, episodes=meta))),
                        **{f"qpos_{i}": e["qpos"] for i, e in enumerate(episodes)})


def load_episodes(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return [dict(e, qpos=z[f"qpos_{i}"]) for i, e in enumerate(meta["episodes"])], meta["control_dt"], meta["robot"]


def cmd_showcase(a):
    import torch
    from .evaluate import default_bank_dir
    from .visualize import record

    if a.episodes:
        episodes, dt, robot = load_episodes(a.episodes)
        return _render_cmd(a, episodes, dt, robot)
    if not a.clip:
        raise SystemExit("give --clip POLICY:TASK (repeatable) or --episodes FILE")
    clips = []
    for c in a.clip:
        pol, _, task = c.rpartition(":")
        if not pol or not task:
            raise SystemExit(f"--clip expects POLICY:TASK, got {c!r}")
        clips.append((pol, task))
    chosen, robot, dt = {}, None, None
    for pol in dict.fromkeys(p for p, _ in clips):                  # one GPU rollout per policy, all its tasks
        tasks = list(dict.fromkeys(t for p, t in clips if p == pol))
        ck = torch.load(pol, map_location="cpu", weights_only=False)
        robot = ck["args"].get("robot", "franka")
        eps, dt = record(pol, tasks, a.bank_dir or default_bank_dir(robot), a.family, a.candidates, a.seed,
                         a.deterministic, a.device)
        for t in tasks:
            mine = [e for e in eps if e["task"] == t]
            ok = sorted((e for e in mine if e["success"]), key=lambda e: e["steps"])
            chosen[(pol, t)] = ok[len(ok) // 2] if ok else mine[0]       # the median-length success
    episodes = [chosen[c] for c in clips]
    if a.save_episodes:
        save_episodes(a.save_episodes, episodes, dt, robot)
    return _render_cmd(a, episodes, dt, robot)


def _render_cmd(a, episodes, dt, robot):
    title = None if a.no_title_card else (a.title or f"{robot_label(robot)}  ·  NIST assembly")
    subtitle = a.subtitle or "PPO policies trained in MuJoCo Warp (mjlab)  ·  learned pick, transport and insertion"
    secs = render_showcase(episodes, a.out, dt, a.width, a.height, a.fps, a.slow, a.close_s, title, subtitle,
                           a.wide_speed, fixture_color=fixture_rgba(a.fixture_color), zoom_width=a.zoom_width,
                           board_color=board_rgba(a.board_color), clock_scale=a.clock_scale)
    print(json.dumps(dict(out=str(a.out), seconds=round(secs, 1),
                          clips=[(e["task"], e["family"], e["success"], round(e["steps"] * dt, 2)) for e in episodes])))


def add_parser(sub):
    s = sub.add_parser("showcase", help="polished 1080p video: per clip a wide shot of the episode and a slow-motion "
                                        "close-up of the insertion")
    s.add_argument("--clip", action="append", default=[], help="POLICY:TASK, repeatable; one episode each, in order")
    s.add_argument("--episodes", default=None, help="render the episodes saved by --save-episodes (no rollout)")
    s.add_argument("--save-episodes", default=None, help="also save the chosen episodes (.npz) for re-rendering")
    s.add_argument("--family", default="loose", help="reset family of the starts (loose / pickup / inhand / partial / near)")
    s.add_argument("--candidates", type=int, default=8,
                   help="episodes rolled out per clip; the successful one of median length is shown")
    s.add_argument("--bank-dir", default=None)
    s.add_argument("--deterministic", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--width", type=int, default=1920)
    s.add_argument("--height", type=int, default=1080)
    s.add_argument("--fps", type=int, default=50)
    s.add_argument("--wide-speed", type=float, default=0.5, help="playback speed of the wide shot (1 = real time)")
    s.add_argument("--slow", type=float, default=0.3, help="playback speed of the close-up")
    s.add_argument("--close-s", type=float, default=1.2, help="longest stretch before success replayed in the close-up")
    s.add_argument("--title", default=None)
    s.add_argument("--subtitle", default=None)
    s.add_argument("--no-title-card", action="store_true")
    s.add_argument("--fixture-color", default=None,
                   help="colour of the target fixture: green / blue / white / 'R G B' in 0..1 (default: the "
                        "simulation's blue)")
    s.add_argument("--board-color", default=None, help="colour of the board: grey / light / 'R G B' (default: light)")
    s.add_argument("--zoom-width", type=int, default=0,
                   help="width of a zoomed-in view of the part left of the main view in the wide shot (0: none)")
    s.add_argument("--clock-scale", type=float, default=1.0, help="size of the time counter (1: default)")
    s.add_argument("--out", required=True)
    return s
