"""Download the THINGS human similarity embedding and concept metadata (D-026, T-029).

    uv run python scripts/fetch_things.py

Files (OSF, checked 2026-11-29 through the OSF API; CC BY / CC-BY-4.0, cite Hebart et al. 2019,
PLoS ONE, and Hebart et al. 2023, eLife):

* spose_embedding_66d_sorted.txt: the 66-dimensional embedding of the 1,854 THINGS concepts,
  learned from 4.7 million human odd-one-out judgements (THINGS-data, osf.io/f5rn6)
* unique_id.txt: its row order (osf.io/f5rn6, variables/)
* concepts-metadata_things.tsv: words, WordNet senses and categories (osf.io/jum2f)

Writes data/external/things/ (gitignored) with a meta.json of sizes and SHA-256 hashes, and
checks that the three files have 1,854 rows in the same order.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request

import pandas as pd

from icl_geometry import io

OUT = io.REPO_ROOT / "data" / "external" / "things"
FILES = {
    "spose_embedding_66d_sorted.txt": "https://osf.io/download/nfbp3/",
    "unique_id.txt": "https://osf.io/download/7zuah/",
    "concepts-metadata_things.tsv": "https://osf.io/download/um6a9/",
}


def check(out=OUT) -> None:
    """The embedding, the id list and the metadata describe the same 1,854 concepts in order."""
    emb = pd.read_csv(out / "spose_embedding_66d_sorted.txt", sep=r"\s+", header=None)
    ids = [x.strip() for x in (out / "unique_id.txt").read_text().splitlines() if x.strip()]
    meta = pd.read_csv(out / "concepts-metadata_things.tsv", sep="\t")
    if not (len(emb) == len(ids) == len(meta) == 1854):
        raise SystemExit(f"unexpected sizes: {len(emb)}, {len(ids)}, {len(meta)}")
    if list(meta.uniqueID) != ids:
        raise SystemExit("metadata order differs from unique_id.txt")
    if emb.shape[1] != 66:
        raise SystemExit(f"expected 66 dimensions, got {emb.shape[1]}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, url in FILES.items():
        path = OUT / name
        with urllib.request.urlopen(url) as r:
            data = r.read()
        path.write_bytes(data)
        meta[name] = {"url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        print(name, len(data), "bytes")
    check()
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("ok:", OUT)


if __name__ == "__main__":
    main()
