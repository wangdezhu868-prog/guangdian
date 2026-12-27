"""Evidence can be recounted without the optional Ruckig wheel."""
from hashlib import sha256
import json

import pytest

from hardware_v3.coast import return_study as study


def test_grid_and_claims():
    old=(study.ROOT/"release_window.json").read_bytes()
    d=json.loads((study.ROOT/"return_study.json").read_text("utf8"))
    assert d["old_sha256"]==sha256(old).hexdigest()
    assert set(d["cases"])=={name+suffix for name in study.ARMS for suffix in ("","_delay40")}
    study.validate(json.loads(old),d["cases"])
    for k,rows in d["cases"].items():
        s=study.aggregate(rows)
        assert d["summary"][k]==s
        assert len({(r["mu"],r["offset_mm"],r["deg"],r["scale"]) for r in rows})==81
        for arm in ("fixed","release"):
            stat=s[arm]
            assert stat["plate_recontacts"]==sum(r[arm]["recontact"] for r in rows)
        print(k,s["fixed"]["clean_gain"],s["release"]["clean_gain"],
              s["fixed"]["completed"],s["release"]["completed"])
    assert d["summary"]["skill40"]["fixed"]["median_ms"]==1630
    assert d["summary"]["skill40"]["median_saved_ms_at_150"]==1035


@pytest.mark.parametrize("name",study.ARMS)
def test_trace_reproduction(name):
    if not name.startswith("skill"):
        pytest.importorskip("ruckig")
    archive=json.loads((study.ROOT/"return_study.json").read_text("utf8"))
    m=study.sim.field()
    for delay in (0,40):
        k=name+("_delay40" if delay else "")
        assert next(study.cases(m,name,.65,delay))==archive["cases"][k][0]


def test_foreign_controller():
    with pytest.raises(ValueError):
        study.ReturnLoop("servo")
    with pytest.raises(ValueError):
        study.ReturnLoop("skill40",150)
