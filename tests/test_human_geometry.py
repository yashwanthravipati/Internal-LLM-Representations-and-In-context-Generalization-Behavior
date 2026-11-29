"""THINGS matching and model-human RSA (D-026), on small synthetic files."""

import numpy as np
import pandas as pd
import pytest

from icl_geometry.analysis.human_geometry import load_things, match_items, rsa


def write_things(d, words, ids, emb):
    d.mkdir(parents=True, exist_ok=True)
    np.savetxt(d / "spose_embedding_66d_sorted.txt", emb)
    (d / "unique_id.txt").write_text("\n".join(ids) + "\n")
    pd.DataFrame({"Word": words, "uniqueID": ids}).to_csv(d / "concepts-metadata_things.tsv",
                                                          sep="\t", index=False)


def test_matching_leaves_ambiguous_words_out(tmp_path):
    words = ["dog", "bat", "bat", "air conditioner"]
    ids = ["dog", "bat1", "bat2", "air_conditioner"]
    write_things(tmp_path, words, ids, np.random.default_rng(0).random((4, 66)))
    emb, meta = load_things(tmp_path)
    found, ambiguous = match_items(["Dog", "bat", "air_conditioner", "unicorn"], meta)
    assert found == {"Dog": 0, "air_conditioner": 3} and ambiguous == ["bat"]
    assert emb.shape == (4, 66)


def test_misaligned_files_are_refused(tmp_path):
    write_things(tmp_path, ["a", "b"], ["a", "b"], np.zeros((2, 66)))
    (tmp_path / "unique_id.txt").write_text("b\na\n")
    with pytest.raises(ValueError):
        load_things(tmp_path)


def test_rsa_known_answers():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 10))
    assert rsa(X, 3 * X + 1) > 0.999  # same geometry up to scale and shift
    assert abs(rsa(X, rng.standard_normal((30, 10)))) < 0.2
