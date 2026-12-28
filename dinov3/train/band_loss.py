# Auxiliary band-level DINO loss.
#
# The eval readout B4w (tools/band_concat.py) concatenates CLS with four band means of the
# patch-token grid: the magnitude strip (patch row 0) and three wavelet-scale ranges. This
# trains each band mean to be a view-invariant representation on its own, with its own
# student/teacher DINO head.
#
# The crops stay 2D (BandAwareResizedCrop): time-only crops cost ~1.5pp over 30 epochs
# (run 21431825, see augmentations.py). A 2D crop changes which scales a patch row holds, so
# a band is defined by ABSOLUTE scale position, not row index: each view's crop geometry
# maps its patch rows back onto the full image, rows are assigned to the band their centre
# falls in, and a band the view does not sufficiently cover is masked out of the loss.

import torch
import torch.nn.functional as F


def band_row_weights(geom, *, n_rows, crop_size, patch_size, band_frac, bounds, min_cover):
    """Row-pooling weights and validity for the 4 bands of every view.

    geom: [V, 2] body-crop (top, height) as fractions of the body height.
    bounds: (b1, b2) body-fraction boundaries splitting the body into 3 scale bands. The
        defaults (0.314, 0.695) reproduce B4's patch rows 1-4 / 5-9 / 10-13 on the uncropped
        224px eval image (band 14px, body 210px).
    Returns weights [V, 4, n_rows] (each band's row weights sum to 1) and valid [V, 4] bool.
    Band 0 is the magnitude strip: valid only when the strip fills >= 3/4 of patch row 0,
    i.e. global crops (14px of 16) but not 96px local crops (6px of 16).
    """
    V = geom.shape[0]
    dev = geom.device
    band_px = max(1, round(crop_size * band_frac))
    rows = torch.arange(n_rows, device=dev, dtype=torch.float32)
    # Rows whose patch lies entirely in the scalogram body; row 0 always overlaps the strip.
    body_row = rows * patch_size >= band_px
    centre = (rows + 0.5) * patch_size
    rel = ((centre - band_px) / (crop_size - band_px)).clamp(0, 1)  # position within the crop's body
    top, height = geom[:, :1], geom[:, 1:]
    f = top + rel[None] * height  # [V, n_rows] absolute body fraction of each row centre

    edges = [0.0, float(bounds[0]), float(bounds[1]), 1.0 + 1e-6]
    w = torch.zeros(V, 4, n_rows, device=dev)
    valid = torch.zeros(V, 4, dtype=torch.bool, device=dev)

    if band_px >= 0.75 * patch_size:
        w[:, 0, 0] = 1.0
        valid[:, 0] = True
    for k in range(3):
        a, b = edges[k], edges[k + 1]
        in_band = (f >= a) & (f < b) & body_row[None]
        w[:, k + 1] = in_band.float()
        # Coverage of the band's scale range by this view's crop, not just "some row landed here":
        # a crop grazing the edge of a band would otherwise stand in for the whole band.
        overlap = (torch.minimum(top + height, torch.tensor(min(b, 1.0), device=dev)) - torch.clamp(top, min=a)).clamp(
            min=0
        )
        cover = overlap.squeeze(1) / (min(b, 1.0) - a)
        valid[:, k + 1] = in_band.any(1) & (cover >= min_cover)

    # Invalid bands fall back to uniform pooling over the body rows so every feature stays finite
    # (the teacher's Sinkhorn-Knopp sees all rows); the loss masks them out.
    fallback = body_row.float()[None, None].expand(V, 4, n_rows)
    w = torch.where(w.sum(-1, keepdim=True) > 0, w, fallback)
    w = w / w.sum(-1, keepdim=True)
    return w, valid


def pool_bands(patch_tokens, weights):
    """patch_tokens [V, n*n, D] -> band means [V, 4, D] using row weights [V, 4, n]."""
    V, P, D = patch_tokens.shape
    n = round(P**0.5)
    row_mean = patch_tokens.view(V, n, n, D).mean(2)  # [V, n_rows, D], average over time
    return torch.einsum("vrd,vkr->vkd", row_mean, weights.to(row_mean.dtype))


def masked_dino_loss(student_logits, teacher_probs, s_valid, t_valid, student_temp, n_diag):
    """Cross-entropy over (student view, teacher view) pairs where the band is valid in both.

    student_logits [S, B, K]; teacher_probs [T, B, K]; s_valid [S, B]; t_valid [T, B].
    The first `n_diag` student views are the same crops as the teacher views, so s == t is
    skipped for them (DINO's global_ignore_diagonal). Averaging over all valid pairs weights
    global and local terms by their counts, exactly as compute_losses' dino scales do.
    """
    S = student_logits.shape[0]
    T = teacher_probs.shape[0]
    log_p = F.log_softmax(student_logits.float() / student_temp, dim=-1)
    ce = -torch.einsum("sbk,tbk->stb", log_p, teacher_probs.float())
    w = s_valid[:, None, :].float() * t_valid[None, :, :].float()
    diag = torch.zeros(S, T, 1, device=w.device)
    idx = torch.arange(min(n_diag, T), device=w.device)
    diag[idx, idx] = 1.0
    w = w * (1 - diag)
    return (ce * w).sum() / w.sum().clamp(min=1.0), w.sum()


class BandHeads(torch.nn.Module):
    """The 4 band DINO heads behind ONE forward. FSDP2 unshards a fully_shard-ed module's
    parameters in its forward pre-hook, so the heads must be called through this module --
    indexing a sharded ModuleList and calling a child directly would see sharded DTensors."""

    def __init__(self, head_factory, n_bands=4):
        super().__init__()
        self.heads = torch.nn.ModuleList([head_factory() for _ in range(n_bands)])

    def init_weights(self):
        for h in self.heads:
            h.init_weights()

    def forward(self, xs):
        return [h(x) for h, x in zip(self.heads, xs)]
