"""Learners on in-context states and answer decoders (T-027), with known answers."""

import numpy as np

from icl_geometry.analysis.incontext import cv_decoder_scores, learner_margins


def test_prototype_and_exemplar_margins_by_hand():
    # 1-D, two demos per class: correct class at 0 and 2, other class at 10 and 12
    D = np.array([[[0.0], [10.0], [2.0], [12.0]]])
    A = np.array([[True, False, True, False]])
    out = learner_margins(np.array([[1.0]]), D, A, gcm_c=(), recency=())
    # prototypes 1 and 11: (1 - 6) * (1 - 11) / 100 = 0.5 (query on its own prototype)
    assert np.isclose(out["prototype"][0], 0.5)
    # nearest correct demo at squared distance 1, nearest other at 81
    assert np.isclose(out["exemplar"][0], (81 - 1) / (81 + 1))


def test_prototype_and_exemplar_can_disagree():
    # correct-class demos at -10 and 4 (mean -3); other class at 6.5 and 7 (mean 6.75); the
    # query at 5 is nearer the other prototype but nearest to a correct-class demo
    D = np.array([[[-10.0], [6.5], [4.0], [7.0]]])
    A = np.array([[True, False, True, False]])
    out = learner_margins(np.array([[5.0]]), D, A, gcm_c=(50.0, 1e-6), recency=())
    assert out["prototype"][0] < 0 < out["exemplar"][0]
    assert out["gcm_50"][0] > 0  # sharp similarity: follows the nearest exemplar
    assert abs(out["gcm_1e-06"][0]) < 1e-3  # flat similarity: indifferent


def test_recency_weights_follow_demo_order():
    # early demos say "correct class near the query", late demos say the opposite
    D = np.array([[[0.0], [10.0], [10.0], [0.0]]])  # A, B, A, B in prompt order
    A = np.array([[True, False, True, False]])
    q = np.array([[1.0]])
    out = learner_margins(q, D, A, gcm_c=(), recency=(0.0, 8.0))
    assert np.isclose(out["recency_0"][0], out["prototype"][0])
    assert out["recency_8"][0] < 0  # the late demos put the other class next to the query


def test_cv_decoder_recovers_a_planted_answer_and_respects_masks():
    rng = np.random.default_rng(0)
    n, d = 600, 40
    y = rng.random(n) < 0.5
    groups = rng.integers(0, 30, n)
    X = rng.standard_normal((n, d)).astype(np.float32)
    X[:, 0] += 2.5 * (2 * y - 1)
    for kind in ("prototype", "ridge"):
        s = cv_decoder_scores(X, y, groups, kind=kind)
        assert np.isfinite(s).all() and ((s > 0) == y).mean() > 0.9
    # trained only on half the rows, it still scores every row
    mask = np.arange(n) % 2 == 0
    s = cv_decoder_scores(X, y, groups, kind="prototype", train_mask=mask)
    assert np.isfinite(s).all() and ((s > 0) == y)[~mask].mean() > 0.9
    # a decoder of pure noise stays near chance
    s = cv_decoder_scores(rng.standard_normal((n, d)), y, groups, kind="ridge")
    assert abs(((s > 0) == y).mean() - 0.5) < 0.1


def test_two_class_geometry_orders_separations():
    from icl_geometry.analysis.incontext import two_class_geometry

    rng = np.random.default_rng(0)
    y = np.repeat([True, False], 12)
    noise = rng.standard_normal((24, 20))
    shift = np.zeros(20)
    shift[0] = 1.0
    far = two_class_geometry(noise + 5 * shift * y[:, None], y, capacity_draws=20)
    near = two_class_geometry(noise + 0.3 * shift * y[:, None], y, capacity_draws=20)
    assert far["loo_accuracy"] == 1.0 and near["loo_accuracy"] < 0.8
    assert far["signal"] > 5 * near["signal"]
    assert far["n_star"] < near["n_star"]
    assert 1 < far["dimension"] < 20
    assert np.isnan(two_class_geometry(noise[:3], y[:3])["signal"])
