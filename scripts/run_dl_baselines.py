import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

from DL_baselines import get_adapter
from forensicfusion.data import DatasetIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--methods", default="TruFor,MMFusion,ManTraNet,CAT-Net")
    ap.add_argument("--predictions_root", default="predictions")
    ap.add_argument("--repos_root", default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--use_current_python", action="store_true")

    # Method-specific knobs.
    ap.add_argument("--trufor_auto_download_weights", action="store_true")
    ap.add_argument("--trufor_save_np", action="store_true")
    ap.add_argument("--mmfusion_ckpt", default=None)
    ap.add_argument("--mmfusion_exp", default="experiments/ec_example_phase2.yaml")
    ap.add_argument("--catnet_mode", default="full", choices=["full", "dct"])
    ap.add_argument("--mantranet_pretrain_index", type=int, default=4)

    # OMG-Fuser specific.
    ap.add_argument("--omgfuser_dataset_csv", default=None)
    ap.add_argument("--omgfuser_checkpoint", default=None)
    ap.add_argument("--omgfuser_model_name", default=None)
    ap.add_argument("--omgfuser_input_signals", default=None)
    ap.add_argument("--omgfuser_signals_channels", default=None)
    ap.add_argument("--omgfuser_loss_function", default="class_aware_localization_detection_bce_dice")
    ap.add_argument("--omgfuser_export_best_samples", action="store_true")
    args = ap.parse_args()

    ds = DatasetIndex.from_folder(args.dataset, Path(args.data_root) / args.dataset)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for name in methods:
        adapter = get_adapter(name, project_root=ROOT, repos_root=args.repos_root)
        kwargs = {}
        lname = adapter.spec.name.lower()
        if lname == "trufor":
            kwargs.update(auto_download_weights=args.trufor_auto_download_weights, save_np=args.trufor_save_np)
        elif lname == "mmfusion":
            kwargs.update(ckpt=args.mmfusion_ckpt, exp=args.mmfusion_exp)
        elif lname == "cat-net":
            kwargs.update(mode=args.catnet_mode)
        elif lname == "mantranet":
            kwargs.update(pretrain_index=args.mantranet_pretrain_index)
        elif lname == "omg-fuser":
            kwargs.update(
                dataset_csv=args.omgfuser_dataset_csv,
                checkpoint_path=args.omgfuser_checkpoint,
                model_name=args.omgfuser_model_name,
                input_signals=args.omgfuser_input_signals,
                signals_channels=args.omgfuser_signals_channels,
                loss_function=args.omgfuser_loss_function,
                export_best_samples=args.omgfuser_export_best_samples,
            )
        out = adapter.run_dataset(
            ds,
            args.split,
            predictions_root=args.predictions_root,
            gpu=args.gpu,
            use_current_python=args.use_current_python,
            **kwargs,
        )
        print(f"[OK] {adapter.spec.name} outputs -> {out}")


if __name__ == "__main__":
    main()
