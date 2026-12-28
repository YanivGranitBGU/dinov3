# Line-teacher distillation: teach the wavelet student to read the waveform FORM its Re/Im stripes carry.
#
# tools/stage_cnn_synth.py showed the rendered wavelet image keeps short-motif phase (a CNN on the image: 100%) but
# DINOv3 does not use it (tokens: Hilb_m20 ~50%), while the windows encoder reads the same series drawn as a line
# plot at 94-100%. So, next to the unchanged DINO / iBOT / KoLeo losses, every wavelet crop (both globals and the
# first `n_local` locals) also predicts what a FROZEN windows encoder sees in the line plot of the same time span
# (crop geometry from BandAwareResizedCrop.last_tgeom, line from augmentations.crop_line_image).
#
#   target   frozen windows encoder on the line plot: [CLS | patch mean] (2 x 1024), layer-normed
#   student  [CLS | patch mean] of the wavelet crop -> LineHead (2-layer MLP) -> prediction
#   loss     weight * mean(1 - cos(prediction, target))
#
# loss = "infonce" (phase-hard negatives): the cosine regression above was satisfied by spectrum-level features
# (loss 1.00 -> 0.32 in one epoch, phase still at chance), so instead every crop must pick ITS line out of
#   - the line of the same span of a PHASE-ROTATED copy of its series (augmentations.phase_rotate, theta 90-270):
#     same |W| = identical R channel, only the Re/Im stripes differ -> R alone cannot separate them
#   - the lines of every other crop in the batch (other crops of the same sample are masked out)
# logits = cos(pred, [T+; T-]) / temperature, cross-entropy on the own positive.
#
# Plain lines, not band-passed ones: tools/bandline_probe.py (job 24310581) found the windows encoder reads
# band-passed Re W lines at chance on Hilb_m10-m40 (47-59%) and ~6pp below windows on UCR.
#
# The teacher is NOT part of the model's state (not in student / teacher ModuleDicts, not sharded, not
# checkpointed): it is built lazily on the first step from a merged eval .pth and kept frozen.

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LineHead(nn.Module):
    """[CLS | patch mean] of a student crop -> prediction of the line teacher's [CLS | patch mean]."""

    def __init__(self, in_dim, out_dim, hidden_dim=2048):
        super().__init__()
        # hidden_dim <= 0: ONE linear map. A 2-layer MLP can learn the phase discrimination itself (pk_distill reached
        # 0.73 hard-negative accuracy while the backbone's own features stayed at chance); a linear head cannot, so
        # the backbone has to carry it.
        self.linear = int(hidden_dim) <= 0
        self.fc1 = nn.Linear(in_dim, out_dim if self.linear else hidden_dim)
        self.fc2 = nn.Identity() if self.linear else nn.Linear(hidden_dim, out_dim)

    def init_weights(self):
        for m in (self.fc1, self.fc2):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.fc1(x) if self.linear else self.fc2(F.gelu(self.fc1(x)))


def magnitude_weights(images, patch_size, mean_r, std_r, power=0.25):
    """Per-patch |W| share of each image: the R channel is |W|^power (min-max per image), so |W| ~ R^(1/power).
    images [N, 3, H, W] normalized -> [N, (H/ps)(W/ps)] summing to 1 (patch-token order)."""
    r = (images[:, 0].float() * std_r + mean_r).clamp(0.0, 1.0) ** (1.0 / power)
    w = F.avg_pool2d(r[:, None], patch_size).flatten(1)
    return w / w.sum(1, keepdim=True).clamp_min(1e-8)


def build_line_teacher(checkpoint_path, arch="dinov3_vitl16"):
    """The frozen windows encoder (merged eval .pth, the same loader the probes use)."""
    from dinov3.scripts.eval_ucr_clsa import _build_backbone

    model = _build_backbone(arch, checkpoint_path, "model", False)
    model = getattr(model, "module", model)
    return model.cuda().eval().requires_grad_(False)


@torch.no_grad()
def line_teacher_targets(teacher, lines):
    """lines: [N, 1, H, W] in [0, 1] -> layer-normed [CLS | patch mean] [N, 2D], float32."""
    x = lines.cuda(non_blocking=True).float().repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device)[:, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ((p, c),) = teacher.get_intermediate_layers((x - mean) / std, n=1, return_class_token=True, norm=True)
    t = torch.cat([c.float(), p.float().mean(1)], 1)
    return F.layer_norm(t, t.shape[-1:])


def student_features(student_global, student_local, n_local):
    """[CLS | patch mean] of both global crops and the first n_local local crops, crop-major: [(2 + n_local) B, 2D]."""
    g = torch.cat([student_global["cls_pre_head"], student_global["patch_pre_head"].mean(2)], -1).flatten(0, 1)
    if n_local <= 0:
        return g
    loc = torch.cat(
        [student_local["cls_pre_head"][:n_local], student_local["patch_pre_head"][:n_local].mean(2)], -1
    ).flatten(0, 1)
    return torch.cat([g, loc], 0)


def line_distill_loss(pred, target):
    return (1.0 - F.cosine_similarity(pred.float(), target, dim=-1)).mean()


def line_infonce_loss(pred, pos, neg, batch_size, temperature=0.1):
    """pred, pos, neg: [N, 2D] crop-major (index = crop * batch_size + sample). Returns loss and diagnostics."""
    p = F.normalize(pred.float(), dim=-1)
    tp, tn = F.normalize(pos, dim=-1), F.normalize(neg, dim=-1)
    n = p.shape[0]
    idx = torch.arange(n, device=p.device)
    sample = idx % batch_size
    lp, ln = p @ tp.T, p @ tn.T
    # other crops of the same sample overlap in time with the positive: not negatives
    same = (sample[:, None] == sample[None, :]) & (idx[:, None] != idx[None, :])
    lp = lp.masked_fill(same, float("-inf"))
    logits = torch.cat([lp, ln], 1) / temperature
    loss = F.cross_entropy(logits, idx)
    with torch.no_grad():
        own_p, own_n = lp[idx, idx], ln[idx, idx]
        stats = {
            "line_hardneg_acc": (own_p > own_n).float().mean(),  # > 0.5: the student separates x from x_theta
            "line_top1": (logits.argmax(1) == idx).float().mean(),
            "line_teacher_pos_neg_cos": (tp * tn).sum(-1).mean(),  # how different the teacher sees x and x_theta
        }
    return loss, stats
