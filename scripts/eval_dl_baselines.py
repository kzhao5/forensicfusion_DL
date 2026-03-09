import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import pandas as pd

from forensicfusion.data import DatasetIndex
from forensicfusion.evaluate import evaluate_method_on_split, summarize_detection, summarize_localization
from forensicfusion.external import ExternalPredictionStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--predictions_root", default="predictions")
    ap.add_argument("--methods", default="TruFor,MMFusion,ManTraNet,CAT-Net")
    ap.add_argument("--split", default="test")
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()

    ds = DatasetIndex.from_folder(args.dataset, Path(args.data_root) / args.dataset)
    store = ExternalPredictionStore(Path(args.predictions_root))
    rows = []
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        df = evaluate_method_on_split(
            ds,
            args.split,
            method,
            lambda s, _m=method: store.load_with_score(ds.name, _m, s.sample_id),
            thr=0.5,
        )
        loc = summarize_localization(df)
        det = summarize_detection(df)
        rows.append({
            "method": method,
            "LocAUC": loc["AUC"],
            "LocF1": loc["F1"],
            "DetAUC": det["AUC"],
            "DetAcc": det["Acc"],
        })
    out_df = pd.DataFrame(rows)
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"dl_baselines_{args.dataset}_{args.split}.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")
    print(out_df)


if __name__ == "__main__":
    main()
