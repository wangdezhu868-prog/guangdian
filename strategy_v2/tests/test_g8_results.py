"""Frozen outcomes and secondary estimates. These checks do not deploy or update a controller."""
import numpy as np
from strategy_v2.g8_data import OUT,read,digest
from strategy_v2.g8_gru import Recurrent
from strategy_v2.g8_confirm_report import CONF


def test_frozen_hypotheses():
    spec=read(OUT/"selection_v2.json")
    attempt=read(OUT/"selection.json")
    for name in ("thresholds","methods","selection","primary","reaction","control"):
        assert spec[name]==attempt[name]
    assert digest(OUT/"selection_v2.json")==read(OUT/"fit.json")["spec"]
    assert read(CONF/"plan.json")["training"]==digest(OUT/"fit.json")


def test_pooled_accounting():
    r=read(OUT/"report.json")["comparison"]
    f=read(CONF/"report.json")
    pooled=read(OUT/"transfer.json")
    assert "full" not in pooled
    for name in ("ppo","replay","selected","reference_replay"):
        for key in ("n","requests","wins","risk","pending"):
            assert pooled[name][key]==r[name][key]+f[name][key]
    assert f["first_cmd_change_50mmps"]<=f["selected"]["requests"]
    assert pooled["verification"]["own_touch"]["triggered"]<=pooled["verification"]["plate_touch"]["triggered"]


def test_heldout_touch_tables():
    s=read(OUT/"sensor.json")
    r=read(OUT/"report.json")
    for name,item in r["diagnostic"].items():
        truth=item["own_touch"]
        assert truth["n"]==s[name]["n"]
        for key in ("tp","fp","tn","fn"):
            assert truth["threshold_0_5"][key]==s[name]["model"][key]
        assert item["advanced_same_own"]["positives"]<=item["same_own_two_samples"]["positives"]<=truth["positives"]
    web=read(OUT/"webtest.json")
    assert web["counts"]["contact"]==read(OUT/"transfer.json")["verification"]["own_touch"]["positives"]


def test_gru_probabilities():
    model=Recurrent()
    samples=read(OUT/"fixture.json")
    assert read(OUT/"gru_fit.json")["gru"]["hash"]==digest(OUT/"gru.npz")
    for item in samples:
        r=model.predict(item["frames"][:3],item["state"])
        for key in ("original_3_60","race_3_60","influence_3_60"):
            np.testing.assert_allclose(sum(r[key].values()),1.,atol=1.e-6)
        np.testing.assert_allclose(np.asarray(r["skill_distribution_3_60"]).sum(1),1.,atol=1.e-6)
        assert -1.<=r["expected_gain"]<=1.
