"""CPU-only offline draw replay check under two viewport sizes."""
from pathlib import Path
import json
import sys
from playwright.sync_api import sync_playwright

root=Path(sys.argv[1])
preview=not (root/"report.json").exists()
if not preview:
    groups=json.loads((root/"report.json").read_text("utf8"))["comparisons"]

with sync_playwright() as pw:
    browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
    for width in (390,1300):
        p=browser.new_page(viewport=dict(width=width,height=980))
        p.set_default_timeout(9000)
        errors=[]
        p.on("pageerror",lambda e:errors.append(str(e)))
        p.route("http*://**",lambda q:q.abort())
        p.goto((root/"review.html").as_uri())
        p.wait_for_selector('#a[data-ready="1"]')
        get=lambda k:p.locator("#"+k).inner_text()
        sel=lambda k,v:p.select_option("#"+k,v)
        assert p.locator("circle").count()==64 and not get("error") and bool(get("test"))==preview
        for mode in ("whole","mean_gate","fused","gold"):
            sel("mode",mode)
            assert mode=="gold" or "打平" in get("reg")
            if mode in ("mean_gate","fused"):assert "组合对照" in get("cross")
            for key,opt,label in (("domain","fixed","fixed"),("domain","noise","noise"),("domain","","all"),
                 ("role","mirror","mirror"),("role","shadow","shadow"),("role","","all"),("side","1","white"),("side","","all")):
                sel(key,opt)
                if not preview:
                    q=groups[mode if mode=="gold" else mode+"_gold_substitution"][label]
                    assert list(map(int,get("n").split(" / ")))==[q["n"],q["total"]]
                    assert list(map(int,get("wins").split(" → ")))==q["win"]["totals"]
                    ties=q if mode=="gold" else groups[mode+"_draw"][label]
                    assert int(get("used").split(" / ")[0])==ties["n"]
                    if opt=="":assert p.locator("#row option").count()==ties["n"]
        for key in ("plus","minus","reject","none","24","20"):
            sel("effect",key)
            if p.locator("#row").is_enabled():
                if key=="reject":assert "未实际换线" in get("prob")
                if key=="none":assert "不外推" in get("prob")
                if key in ("20","24"):
                    assert p.locator(".axis i").count()==12
                    for h,dt in enumerate((.6,1.2,2.4)):
                        p.locator("[data-h]").nth(h).click()
                        assert get("time")==f"{int(key)*.15+dt:.2f} 秒"
                    p.locator("#point").click()
                    assert get("time")==f"{int(key)*.15:.2f} 秒"
        p.locator("#reset").click()
        p.select_option("#row",index=p.locator("#row option").count()-1)
        p.locator("#end").click()
        assert "终局位置" in get("a") and "终局位置" in get("b")
        p.locator("summary").click()
        assert p.evaluate("document.body.scrollWidth<=innerWidth") and not errors,errors
        print("Joint transfer replay width",width,"fixture",preview)
        p.close()
    browser.close()
