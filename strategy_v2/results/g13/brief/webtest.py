"""CPU-only browser acceptance of the self-contained G13 replay."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json
import sys

root=Path(sys.argv[1]).resolve()
report=json.loads((root/"summary.json").read_text("utf8"))


def exercise(p):
    text=lambda k:p.locator("#"+k).inner_text()
    assert bool(text("banner"))==report["test"]
    for base in ("ppo","vision"):
        p.select_option("#base",base)
        rec=report["cohorts"][base]
        for label,key in (("main","0"),("random","1"),("all","")):
            p.select_option("#domain",key)
            stats=rec["comparisons"]["vs_first"][label]
            f=rec["funnel"][label]
            assert int(text("n"))==stats["n"]
            for name,field in (("wins","wins"),("flags","risk")):
                assert list(map(int,text(name).split(" → ")))==stats[field]
            assert p.locator("#case option").count()==f["request"]
            cols=[row.locator("td").all_text_contents() for row in p.locator("#strata tr").all()]
            assert sum(int(r[4]) for r in cols)==rec["comparisons"]["vs_repeat_requested"][label]["wins"][0]
            if not f["request"]:
                assert not p.locator("#view").is_visible()
                continue
            assert p.locator(".duel circle").count()==64
            assert text("time")=="4.20 秒"
            assert "mm/s" in text("left") and "mm/s" in text("right")
            p.locator("#next").click()
            assert text("time")=="4.35 秒"
            p.locator("#prev").click()
            p.select_option("#reference","1")
            assert "原样重放" in text("left")
            p.locator("#end").click()
            assert text("time")=="终局"
            assert "显示终局" in text("right") and "显示终局" in text("left")
            p.select_option("#reference","0")
            for sub,name in (("rescue","gain"),("loss","loss")):
                p.select_option("#subset",sub)
                assert p.locator("#case option").count()==stats[name]
                assert p.locator("#view").is_visible()==bool(stats[name])
            p.select_option("#subset","all")
        p.select_option("#domain","1")
        p.select_option("#role","1")
        p.select_option("#rival","2")
        assert int(text("n"))==2*stats["estimate"]["layouts"]
        assert p.evaluate("document.body.scrollWidth<=innerWidth")
        p.locator("#clear").click()
    p.locator("summary").click()
    assert p.evaluate("document.body.scrollWidth<=innerWidth")


if __name__=="__main__":
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        for width in (390,1300):
            page=b.new_page(viewport=dict(width=width,height=950))
            page.set_default_timeout(3500)
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.route("http*://**",lambda r:r.abort())
            page.goto((root/"replay.html").as_uri())
            exercise(page)
            assert not errors,errors
            print("Edge offline replay verified",width)
            page.close()
        b.close()
