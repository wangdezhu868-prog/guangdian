"""The in-repository viewer must be reproducible and work with no network."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from . import clock_view as view


def test_view_matches_data():
    html=(view.ROOT/"clock_view.html").read_text(encoding="utf8")
    assert html==view.page()
    assert "/*payload*/" not in html
    data=json.loads(html.split("const data=",1)[1].split(";\n",1)[0])
    for case,arms in data.items():
        for arm in ("push","twice"):
            assert len(arms[arm]["frames"])==22
            assert len(arms[arm]["history"])==330
            assert arms[arm]["history"][0][:2]==[1500.,1000.]
    assert data["ready"]["push"]["history"][45][3]>0
    assert data["pair"]["push"]["history"][45][3]==0
    assert data["pair"]["push"]["history"][45][5]==0


@pytest.mark.skipif(shutil.which("node") is None,reason="requires node for JS smoke test")
def test_interactive_controls(tmp_path):
    html=(view.ROOT/"clock_view.html").read_text(encoding="utf8")
    code=html.split("<script>",1)[1].split("</script>",1)[0]
    script=tmp_path/"interactions.js"
    script.write_text("""
const assert=require("node:assert/strict"), elements={};
const document={getElementById:id=>elements[id]??={value:id==="mode"?"ready":"150",click(){this.onclick()}}};
"""+code+"""
for(const key of ["periodic","pair","ready","single"]){
 mode.value=key; mode.onchange();
 assert.equal(slider.max,329);
 for(const i of [0,44,45,75,136,150,151,329]){
   seek(i);assert.equal($("when").textContent,i*10+" ms");
   assert.equal(($("panels").innerHTML.match(/<svg/g)||[]).length,2);
   assert(!/undefined|NaN/.test($("panels").innerHTML));
 }
 $("back").click();assert.equal(+$("slider").value,328);
 $("next").click();assert.equal(+$("slider").value,329);
 $("jump").onclick({target:{dataset:{t:"750"}}});assert.equal(+slider.value,75);
 $("play").click();assert(timer);$("play").click();assert(!timer);
}
""",encoding="utf8")
    subprocess.run([shutil.which("node"),"--single-threaded",str(script)],timeout=15,check=True)
