"""Pose predictor: RGB cameras (+ optional tactile map) + proprioception + task id -> part pose in the TCP frame.

  camera c   uint8 (B, 3, H, W) -> ResNet-18 from scratch (BatchNorm, no max-pool: stride 16, an 8 x 8 map at 128 px;
             minibatches are drawn at random from a replay buffer, so batch statistics are not episode-correlated.
             norm="gn": GroupNorm, 1.7x slower)
             -> [spatial softmax of 32 keypoint maps (64 coordinates), global average pool (512 -> 256)]
  tactile    (B, 1, 32, 32) -> simple_tactile.TactileEncoder (64)                         (optional)
  proprio    the policy's proprio history, normalized by the policy's own running statistics -> 256
  task       embedding (16)
  head       concat -> 1024 -> 512 -> 9: translation (decimetres) and a 6D rotation (Gram-Schmidt)

The pose is relative to the TCP: the wrist camera is rigid with it, and the policy's point cloud is expressed in it, so
an error of the prediction is an error of the policy input one to one. World pose = TCP pose (forward kinematics) o it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18


def rot6d_to_mat(x: torch.Tensor) -> torch.Tensor:
    """(B, 6) -> (B, 3, 3): columns from Gram-Schmidt of the two 3-vectors (Zhou et al. 2019)."""
    a, b = x[:, :3], x[:, 3:]
    e1 = F.normalize(a, dim=-1)
    e2 = F.normalize(b - (e1 * b).sum(-1, keepdim=True) * e1, dim=-1)
    return torch.stack([e1, e2, torch.cross(e1, e2, dim=-1)], -1)


class SpatialSoftmax(nn.Module):
    def __init__(self, c_in: int, k: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(c_in, k, 1)

    def forward(self, x):
        h = self.conv(x)
        B, K, H, W = h.shape
        p = h.flatten(2).float().softmax(-1).view(B, K, H, W)
        ys = torch.linspace(-1, 1, H, device=x.device)
        xs = torch.linspace(-1, 1, W, device=x.device)
        return torch.cat([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], 1)      # (B, 2K)


class CameraEncoder(nn.Module):
    def __init__(self, keypoints: int = 32, pooled: int = 256, norm: str = "bn"):
        super().__init__()
        r = resnet18(weights=None, norm_layer=(lambda c: nn.GroupNorm(32, c)) if norm == "gn" else nn.BatchNorm2d)
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.layer1, r.layer2, r.layer3, r.layer4)   # no max-pool
        self.kp = SpatialSoftmax(512, keypoints)
        self.pool = nn.Sequential(nn.Linear(512, pooled), nn.SiLU())
        self.out_dim = 2 * keypoints + pooled
        # gradient checkpointing per residual block (a run-time switch, not saved): the same result in a fraction of
        # the activation memory, at the cost of a second forward pass in backward. Needed by 256 px cameras.
        self.grad_checkpoint = False
        self._recompute = False

    def _segments(self):
        t = self.trunk
        return [t[:3]] + [blk for layer in t[3:] for blk in layer]

    def _run(self, seg, x):
        if not self._recompute:
            return seg(x)
        # backward's recomputation sees the same batch again: keep it from updating the BatchNorm running statistics
        # a second time (momentum 0 leaves them unchanged; normalization still uses the batch statistics)
        bns = [m for m in seg.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        saved = [(m.momentum, m.num_batches_tracked.clone()) for m in bns]
        for m in bns:
            m.momentum = 0.0
        try:
            return seg(x)
        finally:
            for m, (v, n) in zip(bns, saved):
                m.momentum = v
                m.num_batches_tracked.copy_(n)

    def forward(self, img_u8):
        x = (img_u8.float() / 255.0 - 0.5) / 0.25
        x = x.contiguous(memory_format=torch.channels_last)
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            self._recompute = False
            for seg in self._segments():
                x = checkpoint(self._run, seg, x, use_reentrant=False)
            self._recompute = True                     # from here on, calls of _run are backward's recomputation
            f = x
        else:
            f = self.trunk(x)
        return torch.cat([self.kp(f), self.pool(f.mean((2, 3)).float())], 1)


class PosePredictor(nn.Module):
    def __init__(self, cameras, n_tasks: int, proprio_dim: int, tactile: bool = False, tactile_res=(32, 32),
                 norm: str = "bn"):
        super().__init__()
        self.cameras = tuple(cameras)
        self.use_tactile = bool(tactile)
        self.enc = nn.ModuleDict({c: CameraEncoder(norm=norm) for c in self.cameras})
        dim = sum(e.out_dim for e in self.enc.values())
        if self.use_tactile:
            from simple_tactile.policy import TactileEncoder
            self.tac = TactileEncoder(tactile_res, out_dim=64)
            dim += 64
        self.prop = nn.Sequential(nn.Linear(proprio_dim, 256), nn.LayerNorm(256), nn.SiLU())
        self.task = nn.Embedding(n_tasks, 16)
        dim += 256 + 16
        self.head = nn.Sequential(nn.Linear(dim, 1024), nn.LayerNorm(1024), nn.SiLU(),
                                  nn.Linear(1024, 512), nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, 9))
        self.register_buffer("prop_mean", torch.zeros(proprio_dim))
        self.register_buffer("prop_std", torch.ones(proprio_dim))

    def set_proprio_stats(self, mean, var, eps=1e-5):
        self.prop_mean.copy_(mean); self.prop_std.copy_(torch.sqrt(var + eps))

    def forward(self, imgs: dict, proprio, task, tactile=None):
        """-> (t (B, 3) metres, R (B, 3, 3)): the part pose in the TCP frame."""
        feats = [self.enc[c](imgs[c]) for c in self.cameras]
        if self.use_tactile:
            feats.append(self.tac(tactile.float()))
        p = ((proprio - self.prop_mean) / self.prop_std).clamp(-10, 10)
        feats += [self.prop(p), self.task(task)]
        y = self.head(torch.cat([f.float() for f in feats], 1)).float()
        return 0.1 * y[:, :3], rot6d_to_mat(y[:, 3:])

    @torch.no_grad()
    def predict(self, imgs: dict, proprio, task, tactile=None, chunk: int = 256):
        """forward in eval mode, `chunk` samples at a time (bf16 autocast): the same result as one batch, whose
        activations would not fit for large cameras (1024 worlds at 256 px: ~10 GB, which then starves MuJoCo Warp)."""
        self.eval()
        out_t, out_R = [], []
        for s in range(0, proprio.shape[0], chunk):
            sl = slice(s, s + chunk)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t, R = self({c: imgs[c][sl] for c in self.cameras}, proprio[sl], task[sl],
                            None if tactile is None else tactile[sl])
            out_t.append(t); out_R.append(R)
        return torch.cat(out_t), torch.cat(out_R)
