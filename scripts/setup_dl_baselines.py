import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

from DL_baselines import get_adapter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="TruFor,MMFusion,ManTraNet,CAT-Net,OMG-Fuser")
    ap.add_argument("--repos_root", default=None)
    ap.add_argument("--clone_only", action="store_true")
    ap.add_argument("--create_envs", action="store_true")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--download_weights", action="store_true", help="currently used only by TruFor")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for name in methods:
        adapter = get_adapter(name, project_root=ROOT, repos_root=args.repos_root)
        repo = adapter.clone_or_update(update=args.update)
        print(f"[OK] repo ready: {adapter.spec.name} -> {repo}")
        if args.create_envs:
            try:
                adapter.create_env()
                print(f"[OK] env created: {adapter.spec.env_name}")
            except Exception as e:
                print(f"[WARN] could not fully create env for {adapter.spec.name}: {e}")
        if args.download_weights and adapter.spec.name.lower() == "trufor":
            try:
                adapter.ensure_weights(auto_download=True)  # type: ignore[attr-defined]
                print("[OK] downloaded TruFor weights")
            except Exception as e:
                print(f"[WARN] could not download TruFor weights: {e}")


if __name__ == "__main__":
    main()
