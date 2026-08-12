"""Download free panoramas and render a Kannala-Brandt (KB4) training set.

Used by ``train_kb4_kaggle.ipynb`` and usable standalone:

    python -m siclib.datasets.utils.prepare_kb4_data --out data/openpano --n-train 40
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

# flake8: noqa
# mypy: ignore-errors

POLYHAVEN_ASSETS = "https://api.polyhaven.com/assets?t=hdris"
POLYHAVEN_FILES = "https://api.polyhaven.com/files/{asset_id}"

# Direct fallbacks if the PolyHaven API is unreachable.
FALLBACK_PANOS = [
    # Wikimedia Commons equirectangular panoramas (CC licensed).
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/83/"
        "Equirectangular_projection_SW.jpg/2560px-Equirectangular_projection_SW.jpg",
        "wikimedia_equirect.jpg",
    ),
]


def _download(url: str, dest: Path, timeout: int = 60) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "GeoCalib-KB4/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as f:
            f.write(resp.read())
        return dest.exists() and dest.stat().st_size > 10_000
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  download failed: {url} ({exc})")
        if dest.exists():
            dest.unlink()
        return False


def _json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "GeoCalib-KB4/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_polyhaven_ids(limit: int = 80) -> List[str]:
    """Return a stable-ish list of PolyHaven HDRI ids."""
    assets = _json(POLYHAVEN_ASSETS)
    ids = sorted(assets.keys())
    # Prefer outdoor / indoor natural scenes over studio / abstract.
    preferred = [
        i
        for i in ids
        if any(
            tag in i
            for tag in (
                "park",
                "street",
                "city",
                "indoor",
                "room",
                "hall",
                "forest",
                "beach",
                "mountain",
                "sunset",
                "sky",
                "night",
                "studio",
                "courtyard",
                "square",
            )
        )
    ]
    rest = [i for i in ids if i not in preferred]
    ordered = preferred + rest
    return ordered[:limit]


def download_polyhaven_pano(asset_id: str, dest: Path) -> bool:
    """Download a tonemapped / LDR panorama for one PolyHaven HDRI."""
    try:
        files = _json(POLYHAVEN_FILES.format(asset_id=asset_id))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
        return False

    # Prefer a JPEG (small) over HDR.
    candidates = []
    hdri = files.get("hdri", {})
    for res in ("2k", "1k", "4k"):
        block = hdri.get(res, {})
        for fmt in ("jpg", "jpeg", "png"):
            if fmt in block and "url" in block[fmt]:
                candidates.append(block[fmt]["url"])
        # extra tonemapped often lives under the same block
        extra = block.get("jpg", {})
        if isinstance(extra, dict) and "url" in extra:
            candidates.append(extra["url"])

    # Some assets expose a dedicated tonemapped entry.
    for key in ("tonemapped", "ldr", "extra"):
        block = files.get(key, {})
        if isinstance(block, dict):
            url = block.get("url") or (block.get("jpg") or {}).get("url")
            if url:
                candidates.append(url)

    seen = set()
    for url in candidates:
        if url in seen:
            continue
        seen.add(url)
        if _download(url, dest):
            return True
    return False


def download_panoramas(
    pano_root: Path,
    n_train: int = 40,
    n_val: int = 8,
    n_test: int = 4,
    seed: int = 0,
) -> dict:
    """Download panoramas into ``pano_root/{train,val,test}``."""
    rng = random.Random(seed)
    needed = n_train + n_val + n_test
    print(f"Fetching up to {needed} panoramas into {pano_root}")

    ids: List[str] = []
    try:
        ids = list_polyhaven_ids(limit=max(needed * 3, 40))
        rng.shuffle(ids)
        print(f"  PolyHaven listed {len(ids)} assets")
    except Exception as exc:  # noqa: BLE001
        print(f"  PolyHaven API unavailable ({exc}), using fallbacks")

    splits = {
        "train": (pano_root / "train", n_train),
        "val": (pano_root / "val", n_val),
        "test": (pano_root / "test", n_test),
    }
    for _, (d, _) in splits.items():
        d.mkdir(parents=True, exist_ok=True)

    id_iter = iter(ids)
    counts = {s: len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png"))) for s, (d, _) in splits.items()}

    for split, (dest_dir, target) in splits.items():
        while counts[split] < target:
            asset_id = next(id_iter, None)
            if asset_id is None:
                break
            dest = dest_dir / f"{asset_id}.jpg"
            if dest.exists() or download_polyhaven_pano(asset_id, dest):
                counts[split] += 1
                print(f"  [{split}] {counts[split]}/{target}  {asset_id}")

    # Fallbacks if we still don't have enough images.
    for split, (dest_dir, target) in splits.items():
        fb = 0
        while counts[split] < target and fb < len(FALLBACK_PANOS):
            url, name = FALLBACK_PANOS[fb]
            dest = dest_dir / f"fallback_{split}_{fb}_{name}"
            if _download(url, dest):
                counts[split] += 1
                print(f"  [{split}] fallback {counts[split]}/{target}")
            fb += 1

    print("Panorama counts:", counts)
    return counts


def _tonemap_if_hdr(path: Path) -> Optional[Path]:
    """Convert an HDR file to an 8-bit JPEG next to it. Returns the LDR path."""
    suffix = path.suffix.lower()
    if suffix not in {".hdr", ".exr"}:
        return path
    try:
        import cv2
    except ImportError:
        return None
    hdr = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if hdr is None:
        return None
    hdr = np.nan_to_num(hdr, nan=0.0, posinf=0.0, neginf=0.0)
    ldr = hdr / (1.0 + hdr)
    ldr = np.clip(ldr ** (1.0 / 2.2), 0, 1)
    out = path.with_suffix(".jpg")
    cv2.imwrite(str(out), (ldr * 255).astype(np.uint8))
    return out


def render_kb4_dataset(
    pano_dir: Path,
    out_dir: Path,
    device: str = "cpu",
    images_per_pano: int = 8,
    overwrite: bool = False,
) -> Path:
    """Render KB4 perspective crops from panoramas using DatasetGenerator."""
    import pandas as pd
    from omegaconf import OmegaConf

    from siclib.datasets.create_dataset_from_pano import DatasetGenerator

    conf = {
        "name": out_dir.name,
        "base_dir": str(out_dir.parent),
        "pano_dir": str(pano_dir),
        "pano_train": str(pano_dir / "train"),
        "pano_val": str(pano_dir / "val"),
        "pano_test": str(pano_dir / "test"),
        "perspective_dir": str(out_dir),
        "perspective_train": str(out_dir / "train"),
        "perspective_val": str(out_dir / "val"),
        "perspective_test": str(out_dir / "test"),
        "train_csv": str(out_dir / "train.csv"),
        "val_csv": str(out_dir / "val.csv"),
        "test_csv": str(out_dir / "test.csv"),
        "camera_model": "kb4",
        "images_per_pano": images_per_pano,
        "n_workers": 1,
        "device": device,
        "overwrite": overwrite,
        "parameter_dists": {
            "roll": {"type": "uniform", "options": {"loc": -0.7853981633974483, "scale": 1.5707963267948966}},
            "pitch": {"type": "uniform", "options": {"loc": -0.7853981633974483, "scale": 1.5707963267948966}},
            "vfov": {"type": "uniform", "options": {"loc": 1.0471975511965976, "scale": 1.7453292519943295}},
            "k1": {"type": "truncnorm", "options": {"a": -2.5, "b": 2.5, "loc": 0.0, "scale": 0.06}},
            "k2": {"type": "truncnorm", "options": {"a": -2.5, "b": 2.5, "loc": 0.0, "scale": 0.03}},
            "k3": {"type": "truncnorm", "options": {"a": -2.5, "b": 2.5, "loc": 0.0, "scale": 0.015}},
            "k4": {"type": "truncnorm", "options": {"a": -2.5, "b": 2.5, "loc": 0.0, "scale": 0.008}},
            "resize_factor": {"type": "uniform", "options": {"loc": 1.1, "scale": 0.4}},
            "shape": {"type": "fix", "value": (512, 512)},
        },
    }
    # Sequential, in-process rendering: ProcessPool + CUDA is unreliable on Kaggle.
    gen = DatasetGenerator(OmegaConf.create(conf))
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(gen.conf, out_dir / "config.yaml")
    gen.infos = {}
    for split in ("train", "val", "test"):
        pano_split = Path(conf[f"pano_{split}"])
        persp_split = Path(conf[f"perspective_{split}"])
        persp_split.mkdir(parents=True, exist_ok=True)
        panos = [p for p in pano_split.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".hdr", ".exr"}]
        print(f"Rendering {len(panos)} {split} panoramas on {device} ...")
        rows = []
        failures = []
        for pano in panos:
            try:
                rows.extend(gen.generate_images_from_pano(pano, persp_split))
            except Exception as exc:  # noqa: BLE001
                failures.append((pano.name, exc))
                print(f"  skip {pano.name}: {exc}")
        if panos and not rows:
            first_name, first_error = failures[0] if failures else (panos[0].name, "no valid crops")
            raise RuntimeError(
                f"Rendering produced no {split} images; first failure was "
                f"{first_name}: {first_error}"
            )
        gen.infos[split] = rows
        import pandas as pd

        pd.DataFrame(rows).to_csv(conf[f"{split}_csv"])
        print(f"  wrote {len(rows)} {split} images ({len(failures)} panoramas skipped)")
    try:
        gen.plot_distributions()
    except Exception as exc:  # noqa: BLE001
        print(f"  (skip distribution plots: {exc})")
    return out_dir


def dataset_is_ready(out_dir: Path, min_train: int = 16) -> bool:
    """Check that every split has metadata and enough rendered images."""
    minimums = {"train": min_train, "val": 1, "test": 1}
    for split, minimum in minimums.items():
        csv = out_dir / f"{split}.csv"
        img_dir = out_dir / split
        if not csv.exists() or not img_dir.exists():
            return False
        if len(list(img_dir.glob("*.jpg"))) < minimum:
            return False
    return True


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/openpano"))
    p.add_argument("--n-train", type=int, default=40)
    p.add_argument("--n-val", type=int, default=8)
    p.add_argument("--n-test", type=int, default=4)
    p.add_argument("--images-per-pano", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip-download", action="store_true")
    args = p.parse_args(argv)

    pano_dir = args.out / "panoramas"
    ds_dir = args.out / "openpano_kb4"
    if not args.skip_download:
        download_panoramas(pano_dir, args.n_train, args.n_val, args.n_test)
    if dataset_is_ready(ds_dir) and not args.overwrite:
        print(f"Dataset already present at {ds_dir}, skipping render.")
        return
    render_kb4_dataset(pano_dir, ds_dir, device=args.device, images_per_pano=args.images_per_pano, overwrite=args.overwrite)
    print(f"Wrote KB4 dataset to {ds_dir}")


if __name__ == "__main__":
    main()
