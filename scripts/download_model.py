"""Download a model's weights (and its plain J-lens, if one is registered) into HF_HOME without
loading them (T-051).

    uv run python scripts/download_model.py --model Qwen/Qwen3.5-9B-Base

On Modal, run it on a CPU container first, so no GPU is billed while ~19 GB download into the
`neuro240-hf` volume:

    make remote-cpu CMD="scripts/download_model.py --model Qwen/Qwen3.5-9B-Base"
"""

from __future__ import annotations

import argparse
import time

from huggingface_hub import hf_hub_download, snapshot_download

from icl_geometry.lens.jlens_wrapper import LENS_FILES, LENS_REPO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-lens", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    print("weights:", snapshot_download(args.model), flush=True)
    if args.model in LENS_FILES and not args.no_lens:
        print("lens:", hf_hub_download(LENS_REPO, LENS_FILES[args.model]), flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
