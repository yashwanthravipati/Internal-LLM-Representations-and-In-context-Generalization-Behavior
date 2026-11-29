"""Method A, step 1 (D-024; T-047): J-lens and logit-lens codes of the neutral item states.

    uv run python scripts/make_lens_codes.py --model Qwen/Qwen3.5-2B-Base [--layers 8,11,13]

Needs the model and the neutral cache (run_neutral.py): run it on Modal (`make remote`, or
`make remote-large` for 9B-Base). For every item in the neutral cache (carrier mean) and each
lens layer: the J-space component (gradient pursuit over the concept vocabulary, k atoms) and
the lens scores of a smaller concept vocabulary (lens/codes.py), under the J-lens and under the
logit lens as the control. Single-token category names are always in both vocabularies.

Writes data/cache/<model>/lenscodes_<neutral cache name>/ (layer_<l>.npz, items.parquet,
meta.json) and a results run with variance explained and example codes.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from run_exp1_analysis import neutral_reps

from icl_geometry import io
from icl_geometry.lens.codes import item_codes
from icl_geometry.lens.jlens_wrapper import Lens, state_index
from icl_geometry.lens.jspace import concept_vocabulary
from icl_geometry.models.loading import load_model
from icl_geometry.tasks.prompts import load_domains


def category_name_ids(tok) -> list[int]:
    """Single-token ids (leading space) of the Exp 1 category names and their plurals."""
    exp1 = load_domains()["exp1"]
    names = set(pd.read_csv(io.REPO_ROOT / exp1["items"]).category)
    names |= set(exp1.get("category_names", {}).values())
    ids = set()
    for n in names:
        for w in (n, n + "s"):
            t = tok.encode(" " + w, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    return sorted(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default=None, help="lens layers (default: 3 middle layers)")
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--vocab-size", type=int, default=8000, help="J-space dictionary")
    ap.add_argument("--concepts", type=int, default=512, help="words in the score code")
    args = ap.parse_args()

    states, row_of, neutral_dir = neutral_reps(args.model)
    items = sorted(row_of, key=row_of.get)
    out_dir = io.CACHE_DIR / io.model_short_name(args.model) / f"lenscodes_{neutral_dir.name}"
    cfg = io.RunConfig(exp="lenscodes", model=args.model, prompt_set=str(neutral_dir),
                       desc="neutral", extra=vars(args) | {"out_dir": str(out_dir)})
    with io.Run(cfg) as run:
        lm = load_model(args.model)
        lenses = {"jlens": Lens.load(args.model),
                  "logit": Lens.logit_lens(args.model, lm.n_layers, lm.d_model)}
        n = lm.n_layers
        layers = sorted({int(x) for x in args.layers.split(",")} if args.layers
                        else {round(n / 3 + i * n / 9) for i in range(3)})
        cats = category_name_ids(lm.tokenizer)
        vocab = concept_vocabulary(lm.tokenizer, required=cats, max_size=args.vocab_size)
        concepts = concept_vocabulary(lm.tokenizer, required=cats, max_size=args.concepts)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows_items = np.array([row_of[i] for i in items])
        ve, examples = {}, []
        for layer in layers:
            H = torch.from_numpy(np.asarray(states[rows_items, :, state_index(layer)],
                                            dtype=np.float32).mean(1))
            arrays = {}
            for name, lens in lenses.items():
                c = item_codes(lm, lens, H, layer, vocab, concepts, args.k)
                ve.setdefault(name, {})[layer] = float(c["variance_explained"])
                for key in ("recon", "atoms", "coefs", "scores"):
                    arrays[f"{key}_{name}"] = c[key]
                for i in range(0, len(items), max(1, len(items) // 8)):
                    top = [lm.tokenizer.decode([int(t)]).strip()
                           for t in c["atoms"][i][np.argsort(-c["coefs"][i])][:6] if t >= 0]
                    examples.append({"layer": layer, "lens": name, "item": items[i],
                                     "top_atoms": ", ".join(top)})
            np.savez(out_dir / f"layer_{layer}.npz", **arrays)
            print(f"layer {layer}: variance explained", {k: round(v[layer], 3)
                                                         for k, v in ve.items()}, flush=True)
        io.write_parquet(pd.DataFrame({"row": range(len(items)), "item": items}),
                         out_dir / "items.parquet")
        meta = {"model": args.model, "layers": layers, "states": [state_index(x) for x in layers],
                "k": args.k, "vocab_size": len(vocab), "concept_ids": concepts,
                "concept_words": [lm.tokenizer.decode([t]).strip() for t in concepts],
                "category_name_ids": cats, "neutral_cache": io.rel_path(neutral_dir),
                "variance_explained": ve}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        run.metadata["lens_codes"] = io.rel_path(out_dir)
        ex = pd.DataFrame(examples)
        lines = [f"# J-lens codes of neutral item states ({args.model})", "",
                 f"Codes: `{io.rel_path(out_dir)}`; {len(items)} items; lens layers "
                 f"{layers}; k = {args.k}; J-space vocabulary {len(vocab)} words; score "
                 f"vocabulary {len(concepts)} words ({len(cats)} category-name tokens).", "",
                 "Variance explained by the J-space component (centred):", "",
                 pd.DataFrame(ve).round(3).to_markdown(), "",
                 "Example codes (largest atoms first):", "", ex.to_markdown(index=False), ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:8]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
