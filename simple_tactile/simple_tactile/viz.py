"""Grayscale visualization of binary tactile maps: still images, frames for videos, and a live window.

Convention: white = contact (1), black = no contact (0), dark grey = taxels off the pad (stepped pads; always 0).
Images are drawn with the true taxel pitch, row 0 (fingertip end) at the top, as seen from inside the finger.
"""
from __future__ import annotations

import numpy as np

OFF_PAD = 0.22


def to_gray(img, mask=None, off_pad: float = OFF_PAD) -> np.ndarray:
    """(rows, cols) binary map (+ optional pad mask) -> float gray image in [0, 1]."""
    g = np.asarray(img, np.float32).reshape(np.shape(img)[-2:]).copy()
    if mask is not None:
        g[~np.asarray(mask, bool)] = off_pad
    return g


def upsample(gray, pitch, px_per_mm: float = 8.0, grid: bool = True) -> np.ndarray:
    """Nearest-neighbour upsampling to the physical aspect ratio -> uint8 (H, W); thin taxel grid lines."""
    rows, cols = gray.shape
    ph = max(1, int(round(pitch[1] * 1e3 * px_per_mm)))
    pw = max(1, int(round(pitch[0] * 1e3 * px_per_mm)))
    big = np.repeat(np.repeat(gray, ph, 0), pw, 1)
    out = (255 * big).astype(np.uint8)
    if grid and ph >= 4 and pw >= 4:
        out[::ph, :] = (0.85 * out[::ph, :] + 0.15 * 90).astype(np.uint8)
        out[:, ::pw] = (0.85 * out[:, ::pw] + 0.15 * 90).astype(np.uint8)
    return out


def draw_map(ax, img, mask, size, title=None, extent_mm=True):
    """Draw one map on a matplotlib axis with mm axes (x: columns, y: rows, fingertip at the top)."""
    W, H = size[0] * 1e3, size[1] * 1e3
    ax.imshow(to_gray(img, mask), cmap="gray", vmin=0, vmax=1, interpolation="nearest",
              extent=(-W / 2, W / 2, H / 2, -H / 2) if extent_mm else None)
    if title:
        ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)


class LiveTactileView:
    """Live matplotlib window (TkAgg): an optional scene image next to the grayscale tactile map."""

    def __init__(self, sensor, scene_shape=None, title="tactile"):
        import matplotlib
        if matplotlib.get_backend().lower() == "agg":
            raise RuntimeError("no interactive matplotlib backend (set DISPLAY, or use --video)")
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.sensor = sensor
        n = 2 if scene_shape is not None else 1
        self.fig, axs = plt.subplots(1, n, figsize=(5.5 * n, 5.5), gridspec_kw=dict(width_ratios=[1.6, 1][:n]))
        axs = np.atleast_1d(axs)
        self.ax_scene = axs[0] if n == 2 else None
        self.ax_tac = axs[-1]
        W, H = sensor.size[0] * 1e3, sensor.size[1] * 1e3
        self.mask = sensor.mask.cpu().numpy()
        self.im = self.ax_tac.imshow(to_gray(np.zeros(self.mask.shape), self.mask), cmap="gray", vmin=0, vmax=1,
                                     interpolation="nearest", extent=(-W / 2, W / 2, H / 2, -H / 2))
        self.ax_tac.set_xlabel("mm (columns)"); self.ax_tac.set_ylabel("mm (rows, fingertip at top)")
        if self.ax_scene is not None:
            self.sim = self.ax_scene.imshow(np.zeros((*scene_shape, 3), np.uint8))
            self.ax_scene.axis("off")
        self.fig.suptitle(title)
        self.fig.tight_layout()

    def update(self, img, scene=None, text=""):
        self.im.set_data(to_gray(img, self.mask))
        self.ax_tac.set_title(f"{int(np.asarray(img).sum())} taxels in contact  {text}", fontsize=9)
        if scene is not None and self.ax_scene is not None:
            self.sim.set_data(scene)
        self.fig.canvas.draw_idle()
        self.plt.pause(0.001)

    @property
    def open(self) -> bool:
        return self.plt.fignum_exists(self.fig.number)
