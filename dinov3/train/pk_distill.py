# Peak-phase teacher: teach the stripe (Re/Im) student to read phase from a FROZEN wavelet encoder that sees the
# same crop rendered in peak-referenced phase (one flat colour per event), which DINOv3 reads zero-shot
# (Hilb_m20 97%, Shift 100%) while it reads the stripes at chance.
#
# Same crop geometry in both renders (BandAwareResizedCrop.replay), so the tokens are PIXEL-ALIGNED and the loss is
# per patch token, not pooled:
#   positive  teacher token at the same position of peakphase(x)
#   hard neg  teacher token at the same position of peakphase(x_theta), x_theta = phase_rotate(x, 90-270 deg):
#             same |W| (identical R), different flat colour, and x's own magnitude band pasted in
#   in-batch  the other selected tokens' positives / negatives (positives from the SAME crop are masked: neighbours
#             in one blob are near-duplicates, not negatives)
# Only body tokens (the top patch row holds the magnitude band) where the teacher's pos / neg differ most are used:
# where |W| is ~0 the phase is noise and peakphase(x) ~ peakphase(x_theta), so those tokens carry no phase signal.

import torch
import torch.nn.functional as F
from torch import nn


class PatchHead(nn.Module):
    """Student patch token -> prediction of the peak-phase teacher's token at the same position."""

    def __init__(self, in_dim, out_dim, hidden_dim=2048):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def init_weights(self):
        for m in (self.fc1, self.fc2):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


@torch.no_grad()
def pk_teacher_tokens(teacher, images, chunk=64):
    """images: [N, 3, H, W] normalized crops -> layer-normed patch tokens [N, P, D] float32."""
    out = []
    for i in range(0, images.shape[0], chunk):
        x = images[i : i + chunk].cuda(non_blocking=True).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            (p,) = teacher.get_intermediate_layers(x, n=1, norm=True)
        p = p.float()
        out.append(F.layer_norm(p, p.shape[-1:]))
    return torch.cat(out, 0)


def pk_patch_infonce(pred_fn, student_tokens, pos, neg, side, n_tokens=1024, top_frac=0.25, temperature=0.1):
    """student_tokens [N, P, Ds] (with grad), pos / neg teacher tokens [N, P, Dt]; side = patches per row."""
    N, P, _ = pos.shape
    body = torch.arange(P, device=pos.device) >= side  # drop the top patch row (magnitude band)
    with torch.no_grad():
        diff = 1.0 - F.cosine_similarity(pos, neg, dim=-1)  # [N, P]: how much the teacher sees the phase here
        diff = diff.masked_fill(~body[None], -1.0).flatten()
        k = max(1, int(top_frac * N * int(body.sum())))
        cand = diff.topk(k).indices
        sel = cand[torch.randperm(cand.numel(), device=cand.device)[: min(n_tokens, cand.numel())]]
        img = sel // P
    s = student_tokens.flatten(0, 1)[sel]
    tp = F.normalize(pos.flatten(0, 1)[sel], dim=-1)
    tn = F.normalize(neg.flatten(0, 1)[sel], dim=-1)
    p = F.normalize(pred_fn(s).float(), dim=-1)
    n = p.shape[0]
    idx = torch.arange(n, device=p.device)
    lp, ln = p @ tp.T, p @ tn.T
    same = (img[:, None] == img[None, :]) & (idx[:, None] != idx[None, :])
    lp = lp.masked_fill(same, float("-inf"))
    loss = F.cross_entropy(torch.cat([lp, ln], 1) / temperature, idx)
    with torch.no_grad():
        stats = {
            "pk_hardneg_acc": (lp[idx, idx] > ln[idx, idx]).float().mean(),
            "pk_teacher_pos_neg_cos": (tp * tn).sum(-1).mean(),
            "pk_sel_diff": diff[sel].mean(),
        }
    return loss, stats
