"""Visual replay smoke checks on installed Edge. No network, no CUDA."""
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

root=Path(sys.argv[1]).resolve()
report=json.loads((root/"report.json").read_text("utf8"))


def validate(page):
    text=lambda k:page.locator("#"+k).inner_text()
    assert bool(text("test"))==report["fixture"]
    for name in ("keep","extra"):
        page.select_option("#candidate",name)
        choices=report["comparisons"][name+"_vs_vision"]
        for tag,k,value in (("main","domain","main"),("random","domain","random"),("all","domain",""),
                ("strong","opponent","strong"),("all","opponent",""),("white","side","white"),("all","side","")):
            page.select_option("#"+k,value)
            q=choices[tag]
            assert list(map(int,text("n").split(" / ")))==[q["n"],q["changed"]]
            assert list(map(int,text("wins").split(" → ")))==q["wins"]
            assert list(map(int,text("risk").split(" → ")))==q["risk"]
            assert page.locator("#sample option").count()==q["changed"]
        for group,key in (("loss","loss"),("gain","gain"),("all","changed")):
            page.select_option("#effect",group)
            assert page.locator("#sample option").count()==q[key]
            assert page.locator("#view").is_visible()==bool(q[key])
        if q["changed"]:
            assert page.locator(".duel circle").count()==64
            assert text("time")=="3.00 秒"
            assert "mm/s" in text("left") and "mm/s" in text("right")
            page.locator("#next").click()
            assert text("time")=="3.15 秒"
            page.locator("#prev").click()
            page.select_option("#leftarm","repeat")
            assert "重放 PPO" in text("left")
            page.locator("#end").click()
            assert text("time")=="终局"
            assert "终局位置" in text("left") and "终局位置" in text("right")
            page.select_option("#leftarm","vision")
        page.select_option("#variant","B")
        page.select_option("#side","red")
        page.select_option("#opponent","raid")
        assert int(text("n").split(" / ")[0])==2*choices["all"]["estimate"]["layouts"]
        page.locator("#clear").click()
    page.select_option("#effect","added")
    assert not page.locator("#view").is_visible()
    page.locator("#clear").click()
    page.locator("summary").click()
    assert page.evaluate("document.body.scrollWidth<=innerWidth")


with sync_playwright() as p:
    browser=p.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
    for w in (390,1300):
        tab=browser.new_page(viewport=dict(width=w,height=980))
        tab.set_default_timeout(4000)
        errors=[]
        tab.on("pageerror",lambda e:errors.append(str(e)))
        tab.route("http*://**",lambda r:r.abort())
        tab.goto((root/"review.html").as_uri())
        validate(tab)
        assert not errors,errors
        print("G15 replay OK",w)
        tab.close()
    browser.close()
