import numpy as np
import pandas as pd

from icl_geometry.tasks.knowledge import debias, template_bias, validity_table


def exp2_rows(rng, bias=3.0, signal=1.0, n=40):
    """Items of two values; phrasing 0 favours the answer "x" by `bias` nats, phrasing 1 is
    unbiased. Every item is known (true margin = signal) except the last item of each value."""
    rows = []
    for v, other in (("x", "y"), ("y", "x")):
        for i in range(n):
            known = i < n - 1
            for ph, b in ((0, bias), (1, 0.0)):
                margin = (signal if known else -signal) + (b if v == "x" else -b)
                margin += 0.05 * rng.standard_normal()
                rows.append({"bank": "dom", "item": f"{v}{i}", "attribute": "a", "true": v,
                             "foil": other, "phrasing": ph, "order": 0, "margin": margin,
                             "correct": margin > 0})
    return pd.DataFrame(rows)


def test_template_bias_is_recovered_and_removed():
    scored = exp2_rows(np.random.default_rng(0))
    bias = template_bias(scored).set_index("phrasing").bias
    assert abs(bias[0] - 3.0) < 0.05 and abs(bias[1]) < 0.05
    cal = debias(scored)
    known = ~cal.item.isin(["x39", "y39"])
    assert cal.correct_cal[known].all() and not cal.correct_cal[~known].any()
    # raw: the biased phrasing gets every "y" item wrong, although the model knows them
    assert not scored.correct[(scored.true == "y") & (scored.phrasing == 0)].any()


def test_validity_table_pass_rules():
    rng = np.random.default_rng(1)
    exp2 = exp2_rows(rng)
    # Exp 1: 12 questions per item; items get 12, 10 and 9 right
    exp1 = pd.DataFrame([{"bank": "categories", "item": f"i{k}", "attribute": "category",
                          "true": "c", "foil": "f", "phrasing": q % 2, "order": q % 2,
                          "margin": 1.0 if q < k else -1.0, "correct": q < k}
                         for k in (12, 10, 9) for q in range(12)])
    t = validity_table(pd.concat([exp1, exp2], ignore_index=True)).set_index(["bank", "item"])
    assert t.loc[("categories", "i12"), "pass"] and t.loc[("categories", "i10"), "pass"]
    assert not t.loc[("categories", "i9"), "pass"]
    assert t.loc[("categories", "i12"), "pass_strict"]
    assert not t.loc[("categories", "i10"), "pass_strict"]
    e2 = t.loc["dom"]
    assert e2["pass"].sum() == len(e2) - 2 and not e2.loc[["x39", "y39"], "pass"].any()
    assert not e2.loc[[f"y{i}" for i in range(39)], "pass_strict"].any()  # strict fails them


def test_single_true_value_leaves_margins_unchanged():
    scored = exp2_rows(np.random.default_rng(2))
    one = scored[scored.true == "x"]
    assert np.allclose(debias(one).margin_cal, one.margin)
