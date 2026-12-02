"""Turn HEST-Benchmark tasks into ST-Auditor .npz files (run this on Colab with a GPU).

    # once: accept the HEST terms on Hugging Face, then `huggingface-cli login`
    python scripts/hest_to_npz.py --download --tasks IDC PRAD --encoder resnet50 --out data

For every task folder it reads:
    splits/train_i.csv, splits/test_i.csv   patient-level splits (columns sample_id,
                                            patches_path, expr_path)
    var_50genes.json                        the task's 50 genes
    patches/<sample>.h5                     224x224 H&E tiles + barcodes + coords
    adata/<sample>.h5ad                     expression per barcode
and writes data/<task>_<encoder>.npz with image features, log1p expression,
coordinates, slide ids and patient ids.

Patient ids: HEST's test splits each hold out one group of patients, so a
sample's "patient" is the index of the test split it belongs to. That keeps
every ST-Auditor split patient-level, the same as the official benchmark.

This script needs: torch, timm, h5py, anndata, huggingface_hub (all on Colab
after `pip install timm h5py anndata`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from st_auditor.data import STTask, save_task  # noqa: E402

ENCODERS = {
    # name: (timm id, kwargs, mean, std). UNI is gated: request access on its HF page first.
    "resnet50": ("resnet50.tv_in1k", {}, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "uni": ("hf-hub:MahmoodLab/uni", {"init_values": 1e-5, "dynamic_img_size": True},
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # H-optimus-0 is gated too; its model card gives these normalisation values.
    "hoptimus0": ("hf-hub:bioptimus/H-optimus-0", {"init_values": 1e-5, "dynamic_img_size": False},
                  (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),
}


def _first_key(h5, options):
    for k in options:
        if k in h5:
            return k
    raise KeyError(f"none of {options} found; keys are {list(h5.keys())}")


def load_encoder(name, device):
    import timm
    import torch
    tid, kw, mean, std = ENCODERS[name]
    model = timm.create_model(tid, pretrained=True, num_classes=0, **kw).eval().to(device)
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(imgs_uint8):  # (n, H, W, 3) uint8
        x = torch.from_numpy(imgs_uint8).to(device).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != 224:
            x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", antialias=True)
        with torch.autocast(device_type=device.split(":")[0], enabled=device.startswith("cuda")):
            return model((x - mean) / std).float().cpu().numpy()

    return encode


def _read_rows(dset, take, block=2048):
    """Read rows `take` (sorted) from an h5 dataset.

    h5py is very slow at picking thousands of scattered rows (f[...][idx]), so read
    the file in contiguous blocks and keep only the wanted rows from each block.
    """
    n = dset.shape[0]
    if len(take) == n:
        return dset[:]
    out, pos = [], 0
    for start in range(0, n, block):
        stop = min(start + block, n)
        j = np.searchsorted(take, stop)
        if j > pos:
            out.append(dset[start:stop][take[pos:j] - start])
            pos = j
    return np.concatenate(out)


def read_sample(root, row, genes, max_spots, rng):
    import anndata
    import h5py
    with h5py.File(os.path.join(root, row["patches_path"]), "r") as f:
        k_img = _first_key(f, ("img", "imgs"))
        k_bc = _first_key(f, ("barcode", "barcodes"))
        bc = np.asarray(f[k_bc][:]).reshape(-1)
        bc = np.array([b.decode() if isinstance(b, bytes) else str(b) for b in bc])
        coords = np.asarray(f["coords"][:]).reshape(len(bc), -1)[:, :2] if "coords" in f else np.zeros((len(bc), 2))
        take = np.arange(len(bc))
        if max_spots and len(take) > max_spots:
            take = np.sort(rng.choice(len(take), size=max_spots, replace=False))
        imgs = _read_rows(f[k_img], take)
    bc, coords = bc[take], coords[take]

    ad = anndata.read_h5ad(os.path.join(root, row["expr_path"]))
    keep = np.isin(bc, ad.obs_names)
    missing = [g for g in genes if g not in ad.var_names]
    if missing:
        raise ValueError(f"{row['sample_id']}: genes missing from expression file: {missing[:5]}")
    X = ad[bc[keep], genes].X
    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)
    looks_like_counts = np.allclose(X, np.round(X)) and X.max() > 20
    Y = np.log1p(X) if looks_like_counts else X  # HEST-Benchmark uses log1p expression
    return imgs[keep], Y, coords[keep]


def convert_task(root, task, encoder_name, encode, out_dir, max_spots, batch, seed):
    import pandas as pd
    tdir = os.path.join(root, task)
    split_files = sorted(glob.glob(os.path.join(tdir, "splits", "test_*.csv")))
    if not split_files:
        raise FileNotFoundError(f"no splits/test_*.csv under {tdir}")
    samples, patient_of = {}, {}
    for i, fp in enumerate(split_files):
        for _, r in pd.read_csv(fp).iterrows():
            samples.setdefault(r["sample_id"], r)
            patient_of.setdefault(r["sample_id"], f"{task}_group{i}")
    for fp in glob.glob(os.path.join(tdir, "splits", "train_*.csv")):
        for _, r in pd.read_csv(fp).iterrows():
            samples.setdefault(r["sample_id"], r)
            patient_of.setdefault(r["sample_id"], f"{task}_{r['sample_id']}")
    with open(os.path.join(tdir, "var_50genes.json")) as f:
        genes = json.load(f)["genes"]

    rng = np.random.default_rng(seed)
    feats, Ys, cs, sl, pt = [], [], [], [], []
    for sid, row in samples.items():
        imgs, Y, coords = read_sample(tdir, row, genes, max_spots, rng)
        F = np.vstack([encode(imgs[s:s + batch]) for s in range(0, len(imgs), batch)])
        feats.append(F.astype(np.float16)); Ys.append(Y); cs.append(coords)
        sl += [sid] * len(Y); pt += [patient_of[sid]] * len(Y)
        print(f"  {task}/{sid}: {len(Y)} spots -> features {F.shape[1]}d")

    t = STTask(name=task, X=np.vstack(feats), Y=np.vstack(Ys), coords=np.vstack(cs),
               slide=np.array(sl), patient=np.array(pt), genes=genes)
    path = os.path.join(out_dir, f"{task}_{encoder_name}.npz")
    save_task(t, path)
    print(f"wrote {path}: {t.n_spots} spots, {t.n_genes} genes, {len(t.patients)} patient groups")


def list_remote_tasks() -> list[str]:
    """Task folders in the HEST-Benchmark repo (those that contain splits/)."""
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files("MahmoodLab/hest-bench", repo_type="dataset")
    return sorted({f.split("/")[0] for f in files if "/splits/" in f})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="hest_bench", help="where HEST-Benchmark is (or will be) stored")
    ap.add_argument("--tasks", nargs="+", default=["IDC"], help="task folder names, or 'all'")
    ap.add_argument("--encoder", default="resnet50", choices=sorted(ENCODERS))
    ap.add_argument("--out", default="data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--cleanup", action="store_true",
                    help="delete each task's raw download after converting it (saves disk)")
    ap.add_argument("--max-spots", type=int, default=4000, help="random spots kept per slide (0 = all)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tasks = a.tasks
    if tasks == ["all"]:
        tasks = list_remote_tasks() if a.download else sorted(
            d for d in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, d, "splits")))
    print("tasks:", tasks)

    import shutil

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    encode = load_encoder(a.encoder, device)
    os.makedirs(a.out, exist_ok=True)
    for t in tasks:
        out_path = os.path.join(a.out, f"{t}_{a.encoder}.npz")
        if os.path.exists(out_path):
            print(f"{t}: {out_path} already exists, skipping")
            continue
        try:
            if a.download:
                from huggingface_hub import snapshot_download
                print(f"{t}: downloading ...")
                snapshot_download(repo_id="MahmoodLab/hest-bench", repo_type="dataset",
                                  local_dir=a.root, allow_patterns=[f"{t}/*"])
            convert_task(a.root, t, a.encoder, encode, a.out, a.max_spots, a.batch, a.seed)
        except Exception as e:  # one broken task should not stop the others
            print(f"!! {t} failed: {type(e).__name__}: {e}")
        finally:
            if a.cleanup and os.path.isdir(os.path.join(a.root, t)):
                shutil.rmtree(os.path.join(a.root, t))
                print(f"{t}: deleted raw files")


if __name__ == "__main__":
    main()
