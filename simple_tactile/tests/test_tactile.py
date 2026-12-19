"""Tactile sensor on the real Franka / reBot finger (kinematic bench, no physics): geometry, contact maps,
tolerance, robot exclusion, resolution and update rate."""
import numpy as np
import pytest
import torch
import warp as wp

from simple_tactile import TactileSensorCfg
from simple_tactile.bench import HEX_H, HEX_R, OBJECTS, Bench, Scenario, quat_axis_angle, quat_mul, quat_to_mat

ROBOTS = ("franka", "rebot")
Z, X, Y = [0, 0, 1], [1, 0, 0], [0, 1, 0]


@pytest.fixture(scope="module", params=ROBOTS)
def bench(request):
    return Bench(request.param, nworld=32)


def lying(theta):
    return tuple(quat_mul(quat_axis_angle(Z, theta), quat_axis_angle(Y, 90)))


# ------------------------------------------------------------------------------------------------ reference
def inside(kind, size, p):
    """Point-in-solid for points p (k, 3) in the object frame."""
    if kind == "box":
        return (np.abs(p) <= np.asarray(size)).all(1)
    if kind == "sphere":
        return (p ** 2).sum(1) <= size[0] ** 2
    if kind == "cylinder":
        return ((p[:, :2] ** 2).sum(1) <= size[0] ** 2) & (np.abs(p[:, 2]) <= size[1])
    if kind == "capsule":
        z = np.clip(p[:, 2], -size[1], size[1])
        return (p[:, 0] ** 2 + p[:, 1] ** 2 + (p[:, 2] - z) ** 2) <= size[0] ** 2
    if kind == "ellipsoid":
        return ((p / np.asarray(size)) ** 2).sum(1) <= 1.0
    if kind == "mesh":      # hexagonal prism
        a = np.arange(6) * np.pi / 3 + np.pi / 6
        nrm = np.c_[np.cos(a), np.sin(a)]
        return (np.abs(p[:, 2]) <= HEX_H) & ((p[:, :2] @ nrm.T) <= HEX_R * np.cos(np.pi / 6)).all(1)
    raise ValueError(kind)


def reference_map(bench, sc, samples=801):
    """Independent CPU map: sample each taxel's segment densely, test point-in-solid."""
    fq = 0.5 * bench.robot.finger_open if sc.finger_q is None else sc.finger_q
    o, n, seg = bench.taxel_rays(fq)
    s = bench.sensor
    out = np.zeros(s.rows * s.cols)
    if sc.obj is not None:
        kind, size = OBJECTS[sc.obj]
        pos, q = bench.object_pose(sc, fq)
        R = quat_to_mat(q)
        t = np.linspace(0.0, seg, samples)
        pts = o[:, None, :] + t[None, :, None] * n                       # (taxels, samples, 3)
        loc = (pts - pos) @ R
        out = inside(kind, size, loc.reshape(-1, 3)).reshape(len(o), samples).any(1).astype(float)
    if s.cfg.mask_outside_pad:
        out *= s.mask.cpu().numpy().ravel()
    return out.reshape(s.rows, s.cols)


def coords_mm(bench, img):
    """Metric (u, v) of contact taxels in mm, pad frame."""
    s = bench.sensor
    r, c = np.nonzero(img > 0.5)
    return np.c_[(c + 0.5) * s.pitch[0] - s.size[0] / 2, (r + 0.5) * s.pitch[1] - s.size[1] / 2] * 1e3


def axis_deg(uv):
    """Principal axis angle in [0, 180) of a point set."""
    w, V = np.linalg.eigh(np.cov((uv - uv.mean(0)).T))
    a = V[:, np.argmax(w)]
    return np.degrees(np.arctan2(a[1], a[0])) % 180


# ------------------------------------------------------------------------------------------------ geometry
def test_pad_detection(bench):
    s, name = bench.sensor, bench.robot.name
    d = s.describe()
    assert s.image.shape == (32, 1, 32, 32) and s.image.dtype == torch.float32
    assert np.allclose(s.pad.normal, [0, -1, 0], atol=1e-6)        # left finger: towards the right finger
    if name == "franka":      # the 17 x 17 mm main pad (Menagerie fingertip_pad_collision_1), one box
        assert np.allclose(s.size, (0.017, 0.017)) and d["active_taxels"] == 1024 and len(s.pad.geom_ids) == 1
        assert np.allclose(s.pad.rot[:, 1], [0, 0, -1], atol=1e-6)   # rows: fingertip (+z) -> palm
    else:                     # three coplanar pads: front (30 mm x 21 mm), mid, rear (39.2 mm high)
        assert np.allclose(s.size, (0.0392, 0.0648)) and len(s.pad.geom_ids) == 3
        assert np.allclose(s.pad.rot[:, 1], [-1, 0, 0], atol=1e-6)   # rows: fingertip (x = 0) -> palm (-x)
        mask = s.mask.cpu().numpy()
        assert mask[0].sum() < mask[-1].sum() == 32                   # narrow fingertip pad, full-width rear pad
        assert 0.5 < mask.mean() < 0.9
    # the robot's own geoms are never candidates
    m = bench.mj_model
    root = m.body_rootid[s.pad.body_id]
    assert all(m.body_rootid[m.geom_bodyid[g]] != root for g in s.candidates)


# ------------------------------------------------------------------------------------------------ contact maps
def test_no_contact_tolerance_and_depth(bench):
    sc = [Scenario("far", "box", depth=-5e-3), Scenario("gap 0.5", "box", depth=-5e-4),
          Scenario("gap 0.3", "box", depth=-3e-4), Scenario("gap 0.1", "box", depth=-1e-4),
          Scenario("touch", "box", depth=0.0), Scenario("0.3", "box", depth=3e-4),
          Scenario("deep 3 mm", "box", depth=3e-3), Scenario("nothing", None)]
    img = bench.run(sc).cpu().numpy()[:, 0]
    n = img.reshape(len(sc), -1).sum(1)
    assert n[0] == n[1] == n[2] == n[7] == 0                         # beyond the 0.2 mm tolerance: no contact
    assert n[3] == n[4] == n[5] > 0                                   # within tolerance / touching / pressed
    assert n[6] == n[5]                                               # deeper than the 1 mm ray start: still felt
    assert set(np.unique(img)) <= {0.0, 1.0}


def test_robot_geometry_excluded(bench):
    """Closed gripper with nothing in it: the other finger's pad touches (reBot: closed gap 0), the map is 0."""
    img = bench.run([Scenario("closed", None, finger_q=0.0)]).cpu().numpy()
    assert img.sum() == 0


def test_matches_reference_all_shapes(bench):
    rng = np.random.default_rng(0)
    sc = []
    for kind in OBJECTS:
        for _ in range(4):
            q = quat_axis_angle(rng.normal(size=3), rng.uniform(0, 180))
            sc.append(Scenario(kind, kind, u=rng.uniform(-4e-3, 4e-3), v=rng.uniform(-6e-3, 6e-3),
                               depth=rng.uniform(-3e-4, 2.5e-3), quat=tuple(q)))
    img = bench.run(sc).cpu().numpy()[:, 0]
    total = 0
    for s, im in zip(sc, img):
        ref = reference_map(bench, s)
        diff = int(np.abs(im - ref).sum())
        assert diff <= max(2, 0.01 * ref.sum()), (s.name, diff, ref.sum())   # boundary taxels only
        total += ref.sum()
    assert total > 200                                                # not vacuous: most poses touch the pad


def test_flat_contact_area_and_position(bench):
    s = bench.sensor
    sc = [Scenario("flat", "box"), Scenario("shift", "box", u=3e-3, v=2e-3), Scenario("plate", "plate")]
    img = bench.run(sc).cpu().numpy()[:, 0]
    for k in range(3):
        assert np.array_equal(img[k], reference_map(bench, sc[k]))
    # whole-pad contact = every pad taxel
    assert img[2].sum() == s.mask.sum().item() or bench.robot.name == "rebot"   # rebot pad is longer than the plate
    # translation: the box face (u in [-10, 10] mm, v in [-6, 6] mm) moves by (+3, +2) mm; its low-u and low-v
    # edges stay on the pad of both robots, so the first contact taxels follow them to within one pitch
    a, b = coords_mm(bench, img[0]), coords_mm(bench, img[1])
    pu, pv = np.asarray(s.pitch) * 1e3
    assert 0 <= a[:, 1].min() - (-6.0) <= pv and 0 <= b[:, 1].min() - (-4.0) <= pv
    assert 0 <= b[:, 0].min() - (-7.0) <= pu


@pytest.mark.parametrize("theta", [0, 30, 60, 90, 135])
def test_orientation_follows_object(bench, theta):
    """Edges and lying cylinders: the contact line's direction follows the object's rotation about the normal."""
    if bench.robot.name == "rebot" and theta not in (0, 90):
        pytest.skip("rebot taxels are 1.2 x 2.0 mm: oblique lines are checked on the finer Franka grid")
    edge = tuple(quat_mul(quat_axis_angle(Z, theta), quat_axis_angle(X, 45)))
    img = bench.run([Scenario("cyl", "cylinder", quat=lying(theta)), Scenario("edge", "box", quat=edge)]).cpu().numpy()[:, 0]
    for im in img:
        uv = coords_mm(bench, im)
        assert len(uv) >= 8
        err = abs((axis_deg(uv) - theta + 90) % 180 - 90)
        assert err < 4.0, (theta, axis_deg(uv))


def test_cylinder_band_width_and_disk(bench):
    s = bench.sensor
    r = OBJECTS["cylinder"][1][0]
    depth = 3e-4
    img = bench.run([Scenario("lying", "cylinder", quat=lying(0), depth=depth),
                     Scenario("end-on", "cylinder", depth=depth)]).cpu().numpy()[:, 0]
    width = 2 * np.sqrt(2 * r * (depth + s.cfg.tolerance))            # chord of the circle at the band depth
    rows_hit = np.nonzero(img[0].sum(1))[0]
    assert abs(len(rows_hit) * s.pitch[1] - width) <= s.pitch[1] + 1e-9
    area = img[1].sum() * s.pitch[0] * s.pitch[1]
    assert abs(area - np.pi * r ** 2) / (np.pi * r ** 2) < (0.06 if bench.robot.name == "franka" else 0.3)


def test_resolution_and_size_config():
    b = Bench("franka", TactileSensorCfg(resolution=(16, 24), size=(0.012, 0.016), tolerance=0.0), nworld=2)
    s = b.sensor
    assert s.image.shape == (2, 1, 16, 24) and np.allclose(s.pitch, (0.0005, 0.001))
    img = b.run([Scenario("gap 0.1", "box", depth=-1e-4), Scenario("flat", "box")]).cpu().numpy()[:, 0]
    assert img[0].sum() == 0 and img[1].sum() > 0                     # tolerance 0: a 0.1 mm gap is no contact


def test_policy_helpers():
    from simple_tactile.policy import TactileEncoder, flat_tactile
    x = (torch.rand(5, 1, 32, 32) > 0.7).float()
    assert flat_tactile({"tactile": x}).shape == (5, 1024)
    assert flat_tactile(x, pool=4).shape == (5, 64) and torch.allclose(flat_tactile(x, pool=4).mean(1), x.mean((1, 2, 3)))
    assert TactileEncoder((32, 32), 48)(x).shape == (5, 48)
    assert TactileEncoder((16, 24), 8)(x[:, :, :16, :24]).shape == (5, 8)


# ------------------------------------------------------------------------------------------------ update rate
@pytest.mark.parametrize("hz,dt,expected", [(30.0, 0.0025, 30), (25.0, 0.0025, 25), (30.0, 0.0005, 30), (None, 0.0025, 400)])
def test_update_rate(hz, dt, expected):
    b = Bench("franka", TactileSensorCfg(update_hz=hz), nworld=2)
    s = b.sensor
    b.run([Scenario("flat", "box")])
    s.image.zero_()
    steps = int(round(1.0 / dt))
    for _ in range(steps):
        s.update(dt)
    assert s.frames == expected
    assert s.image[0].sum() > 0                                       # the scheduled casts wrote the frame


def test_update_in_cuda_graph():
    """update() inside a captured graph: the conditional cast runs only on due steps."""
    b = Bench("franka", TactileSensorCfg(update_hz=30.0), nworld=2)
    s = b.sensor
    b.run([Scenario("flat", "box")])
    s.reset_clock()
    with wp.ScopedDevice(b.device):
        with wp.ScopedCapture() as cap:
            for _ in range(16):
                s.update(0.0025)
    s.image.zero_()
    s.reset_clock()
    for _ in range(25):                                               # 25 control steps = 1 s
        wp.capture_launch(cap.graph)
    assert s.frames == 30 and s.image[0].sum() > 0
