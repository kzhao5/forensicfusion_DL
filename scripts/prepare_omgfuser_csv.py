import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import csv
from typing import Dict

from forensicfusion.data import DatasetIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--split", default=None, help="optional: write one split only; otherwise keep train/val/test from meta.csv")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--dataset_root", default=None, help="root used by OMG-Fuser reader; defaults to current working dir if omitted")
    ap.add_argument(
        "--signal",
        action="append",
        default=[],
        help=(
            "Signal mapping of the form name=DIR or name=COLON_SPEC. "
            "Example: image=data/CASIA_v1/images or trufor=predictions/CASIA_v1/TruFor"
        ),
    )
    args = ap.parse_args()

    ds = DatasetIndex.from_folder(args.dataset, Path(args.data_root) / args.dataset)
    signal_dirs: Dict[str, Path] = {}
    for spec in args.signal:
        if "=" not in spec:
            raise ValueError(f"Invalid --signal: {spec}")
        k, v = spec.split("=", 1)
        signal_dirs[k.strip()] = Path(v.strip())

    rows = []
    for s in ds.samples:
        if args.split and s.split != args.split:
            continue
        row = {
            "split": s.split,
            "detection": "True" if int(s.label) == 1 else "False",
            "mask": str(s.mask_path.resolve()) if s.mask_path is not None else "",
        }
        for name, root in signal_dirs.items():
            if name == "image":
                row[name] = str(Path(s.image_path).resolve())
                continue
            cands = []
            for ext in [".png", ".jpg", ".jpeg", ".npy", ".csv", ".bmp", ".tif", ".tiff"]:
                cands.append(root / f"{s.sample_id}{ext}")
            for cand in cands:
                if cand.exists():
                    row[name] = str(cand.resolve())
                    break
            else:
                row[name] = ""
        rows.append(row)

    fieldnames = ["split", "detection", "mask"] + list(signal_dirs.keys())
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    main()
