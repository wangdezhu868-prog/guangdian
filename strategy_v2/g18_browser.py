"""Headless software rendering only, network blocked."""
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

root=Path(sys.argv[1])
test=not (root/"report.json").exists()
if not test:
    groups=json.loads((root/"report.json").read_text("utf8"))["groups"]
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
    for width in (390,1300):
        p=browser.new_page(viewport=dict(width=width,height=980))
        p.set_default_timeout(8000)
        errors=[]
        p.on("pageerror",lambda e:errors.append(str(e)))
        p.route("http*://**",lambda q:q.abort())
        p.goto((root/"review.html").as_uri())
        p.wait_for_selector('#a[data-ready="1"]')
        get=lambda k:p.locator("#"+k).inner_text()
        sel=lambda k,v:p.select_option("#"+k,v)
        assert not get("error") and bool(get("test"))==test
        assert p.locator("circle").count()==64
        if not test:
            for k,v,g in (("domain","fixed","fixed"),("domain","noise","noise"),("domain","","all"),
                     ("role","br2","br2"),("role","","all"),("side","1","white"),("side","","all")):
                sel(k,v)
                q=groups[g]
                assert list(map(int,get("wins").split(" → ")))==q["wins"]["totals"]
                assert list(map(int,get("used").split(" / ")))==[q["offers"],q["early"]+q["late"]]
        for x in ("plus","minus","reject","none","24","20"):
            sel("effect",x)
            if p.locator("#row").is_enabled():
                if x=="reject":assert "未实际换线" in get("prob")
                if x=="none":assert "不外推" in get("prob")
                if x in ("20","24"):
                    assert p.locator(".axis i").count()==12
                    for h,dt in enumerate((.6,1.2,2.4)):
                        p.locator("[data-h]").nth(h).click()
                        assert get("time")==f"{int(x)*.15+dt:.2f} 秒"
                    p.locator("#point").click()
                    assert get("time")==f"{int(x)*.15:.2f} 秒"
                    p.locator("#next").click()
                    assert get("time")==f"{int(x)*.15+.15:.2f} 秒"
        p.locator("#reset").click()
        p.select_option("#row",index=p.locator("#row option").count()-1)
        p.locator("#end").click()
        assert "终局位置" in get("a") and "终局位置" in get("b")
        p.locator("summary").click()
        assert p.evaluate("document.body.scrollWidth<=innerWidth") and not errors,errors
        print("G18 Edge offline",width,"fixture",test)
        p.close()
    browser.close()
