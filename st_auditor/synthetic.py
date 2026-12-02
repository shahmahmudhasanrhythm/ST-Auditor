"""A synthetic tissue generator with *known* failure modes.

Real data (HEST) is the only evidence that counts. This generator exists so the
whole pipeline can be built and tested on a laptop with no downloads, and so we
can check that the auditor finds failure modes we planted on purpose.

How a synthetic slide is made:

1. Each spot gets a hidden cell state z with 8 numbers. Dims 0-3 are *visible*
   (they change how the tissue looks); dims 4-7 are *hidden* (they change genes
   but not morphology, like a signalling state you can't see on H&E).
2. Slides are split into regions (tumour, stroma, immune, necrosis). Each region
   type has its own average state, plus a smooth random field across the slide.
3. Image features = a non-linear function of the visible dims, plus a per-patient
   "stain shift" (different hospitals stain differently), plus noise. Necrotic
   regions get extra image noise (blurry, low quality tiles).
4. Genes come in three kinds:
      visible genes      driven by visible dims  -> predictable from H&E
      hidden genes       driven by hidden dims   -> NOT predictable from H&E
      conditional genes  visible everywhere, but in tumour/immune regions a hidden
                         signal is added         -> predictable only in some places
5. Counts are Poisson-sampled with a random library size, then normalised and
   log1p-transformed like real data.

So a good auditor should learn: hidden genes are untrustworthy, conditional genes
are untrustworthy inside tumour/immune regions, necrotic tiles are untrustworthy,
and patients with strong stain shift are untrustworthy.
"""
from __future__ import annotations

import numpy as np

from .data import STTask

REGION_TYPES = ("tumour", "stroma", "immune", "necrosis")


def _smooth_field(rng, coords, dim, n_waves=12, length_scale=6.0):
    """A smooth random field over the slide via random Fourier features."""
    w = rng.normal(0, 1.0 / length_scale, size=(n_waves, 2))
    b = rng.uniform(0, 2 * np.pi, size=n_waves)
    basis = np.cos(coords @ w.T + b) * np.sqrt(2.0 / n_waves)
    return basis @ rng.normal(0, 1, size=(n_waves, dim))


def make_synthetic_task(
    name: str = "synthetic",
    n_patients: int = 8,
    slides_per_patient: int = 1,
    grid: int = 24,
    n_genes: int = 40,
    n_features: int = 64,
    stain_shift: float = 0.6,
    seed: int = 0,
    world_seed: int = 12345,
) -> STTask:
    d_vis, d_hid = 4, 4

    # The "world": the image encoder and what each region type looks like are
    # shared by every organ (necrosis looks blurry everywhere; one encoder is
    # used for all slides). This is what makes auditing a new organ possible.
    world = np.random.default_rng(world_seed)
    A1 = world.normal(0, 1, size=(d_vis, 32))
    A2 = world.normal(0, 1 / np.sqrt(32), size=(32, n_features))
    vis_mean = world.normal(0, 1.2, size=(len(REGION_TYPES), d_vis))

    # Organ-level biology: hidden states and gene programs differ per organ.
    rng = np.random.default_rng(seed)
    type_mean = np.hstack([vis_mean + rng.normal(0, 0.3, size=vis_mean.shape),
                           rng.normal(0, 1.2, size=(len(REGION_TYPES), d_hid))])
    hidden_amp = np.array([1.6, 0.4, 1.6, 0.8])  # tumour & immune are heterogeneous

    n_vis = int(0.4 * n_genes)
    n_hid = int(0.3 * n_genes)
    n_cond = n_genes - n_vis - n_hid
    gene_kind = np.array(["visible"] * n_vis + ["hidden"] * n_hid + ["conditional"] * n_cond)
    B_vis = rng.normal(0, 1, size=(d_vis, n_genes))
    B_hid = rng.normal(0, 1, size=(d_hid, n_genes))
    base = rng.uniform(0.0, 2.5, size=n_genes)  # some genes are lowly expressed

    xs, ys, cs, sl, pt, reg = [], [], [], [], [], []
    gx, gy = np.meshgrid(np.arange(grid), np.arange(grid))
    coords_slide = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)

    for p in range(n_patients):
        stain = rng.normal(0, stain_shift, size=n_features)
        stain_scale = np.exp(rng.normal(0, stain_shift / 3, size=n_features))
        for s in range(slides_per_patient):
            n = coords_slide.shape[0]
            centres = rng.uniform(0, grid, size=(6, 2))
            centre_type = rng.integers(0, len(REGION_TYPES), size=6)
            centre_type[:4] = rng.permutation(4)  # every slide has all 4 types
            d2 = ((coords_slide[:, None, :] - centres[None]) ** 2).sum(-1)
            region = centre_type[d2.argmin(1)]

            field = _smooth_field(rng, coords_slide, d_vis + d_hid)
            z = type_mean[region] + 0.6 * field + 0.3 * rng.normal(size=(n, d_vis + d_hid))
            z[:, d_vis:] *= hidden_amp[region][:, None]

            img = np.tanh(z[:, :d_vis] @ A1) @ A2
            img = img * stain_scale + stain
            img_noise = np.where(region == REGION_TYPES.index("necrosis"), 1.2, 0.25)
            img = img + img_noise[:, None] * rng.normal(size=img.shape)

            eta = np.zeros((n, n_genes))
            vis = gene_kind == "visible"
            hid = gene_kind == "hidden"
            cond = gene_kind == "conditional"
            eta[:, vis] = z[:, :d_vis] @ B_vis[:, vis] / 2
            eta[:, hid] = z[:, d_vis:] @ B_hid[:, hid] / 2
            hot = np.isin(region, [REGION_TYPES.index("tumour"), REGION_TYPES.index("immune")])
            eta[:, cond] = (z[:, :d_vis] @ B_vis[:, cond] / 2
                            + hot[:, None] * (z[:, d_vis:] @ B_hid[:, cond]) / 1.5)
            rate = np.exp(base + 0.6 * np.clip(eta, -4, 4))
            lib = np.exp(rng.normal(0, 0.4, size=(n, 1)))
            counts = rng.poisson(rate * lib)
            y = np.log1p(counts / lib)

            xs.append(img); ys.append(y); cs.append(coords_slide.copy())
            sl += [f"{name}_P{p}_S{s}"] * n
            pt += [f"{name}_P{p}"] * n
            reg.append(region)

    task = STTask(
        name=name, X=np.vstack(xs), Y=np.vstack(ys), coords=np.vstack(cs),
        slide=np.array(sl), patient=np.array(pt),
        genes=[f"{name}_{k[:3]}{i}" for i, k in enumerate(gene_kind)],
    )
    # Ground truth about the planted failure modes, for checking only.
    # The auditor never sees this.
    task.meta["region"] = np.concatenate(reg)
    task.meta["region_names"] = REGION_TYPES
    task.meta["gene_kind"] = gene_kind
    return task


def make_synthetic_suite(n_tasks: int = 4, seed: int = 0, **kwargs) -> list[STTask]:
    """Several synthetic 'organs', each with its own biology and genes."""
    return [make_synthetic_task(name=f"organ{i}", seed=seed * 100 + i, **kwargs)
            for i in range(n_tasks)]
