"""Offline browser smoke check. Uses Edge without GPU acceleration."""
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def run(root):
    report=root/"report.json"
    official=report.exists()
    if official:
        groups=json.loads(report.read_text("utf8"))["groups"]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        for width in (390,1300):
            p=browser.new_page(viewport=dict(width=width,height=1000))
            p.set_default_timeout(10000)
            errors=[]
            p.on("pageerror",lambda e:errors.append(str(e)))
            p.route("http*://**",lambda q:q.abort())
            p.goto((root/"review.html").as_uri())
            val=lambda k:p.locator("#"+k).inner_text()
            select=lambda k,v:p.select_option("#"+k,v)
            def ready():
                p.wait_for_selector('#view[data-ready="1"]')
                assert p.locator('#view circle').count()==64 and not val("error")
            ready()
            assert bool(val("test"))!=official
            assert p.evaluate("document.body.scrollWidth<=innerWidth")
            if official:
                for key in ("whole","safe_net","gold"):
                    select("mode",key)
                    for field,filter_,label in (("op","","all"),("domain","fixed","fixed"),("domain","noise","noise"),
                                ("domain","","all"),("side","1","white"),("side","0","red"),("side","","all"),
                                ("op","br2","br2"),("op","","all")):
                        select(field,filter_)
                        q=groups[key][label]
                        assert list(map(int,val("n").split(" / ")))==[q["n"],q["total"]]
                        assert list(map(int,val("wins").split(" → ")))==q["wins"]
                    for effect,total in (("gain","plus"),("loss","minus")):
                        select("effect",effect)
                        assert p.locator("#which option").count()==max(q[total],1)
                    select("effect","")
            select("mode","gold")
            select("effect","24")
            if p.locator("#which").is_enabled():
                ready()
                assert val("time")=="3.60 秒"
            select("effect","20")
            ready()
            assert val("time")=="3.00 秒"
            p.locator("#next").click()
            ready()
            assert val("time")=="3.15 秒"
            p.locator("#jump").click()
            ready()
            assert val("time")=="3.00 秒"
            select("effect","")
            p.select_option("#which",index=p.locator("#which option").count()-1)
            ready()
            p.locator("#end").click()
            ready()
            assert "终局位置" in val("left") and "终局位置" in val("right")
            p.locator("#reset").click()
            ready()
            p.locator("summary").click()
            assert p.evaluate("document.body.scrollWidth<=innerWidth")
            assert not errors,errors
            print("Edge replay",width,"official",official)
            p.close()
        browser.close()


if __name__=="__main__":
    run(Path(sys.argv[1]))
