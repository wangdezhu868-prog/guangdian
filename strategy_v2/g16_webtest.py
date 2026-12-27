"""Offline browser acceptance on Edge with hardware acceleration disabled."""
from pathlib import Path
import sys
import json
from playwright.sync_api import sync_playwright

root=Path(sys.argv[1]).resolve()
stats=json.loads((root/"stability.json").read_text("utf8"))
report=json.loads((root/"report.json").read_text("utf8"))


def run(tab):
    text=lambda k:tab.locator("#"+k).inner_text()
    def ready():
        tab.wait_for_selector('#view[data-ready="1"]')
        assert tab.locator(".duel circle").count()==64
    assert bool(text("test"))==report["fixture"]
    for q in tab.locator("#drift td[data-key]").all():
        key=q.get_attribute("data-key")
        assert int(q.inner_text())==stats["replay"]["all"][key]
    assert tab.locator("#table tr").count()==9
    for policy in ("robust","mean","no_path","vision"):
        tab.select_option("#candidate",policy)
        for tag,field,value in (("random","domain","random"),("main","domain","main"),("all","domain",""),
               ("strong","opponent","strong"),("all","opponent","")):
            tab.select_option("#"+field,value)
            q=report["comparisons"][policy][tag]
            assert list(map(int,text("n").split(" / ")))==[q["n"],q["requests"]]
            assert list(map(int,text("gain").split(" / ")))==q["net"]
            assert int(text("lower"))==q["lower"]["delta"]
            assert int(text("risk"))==q["upper_risk"]
            assert tab.locator("#sample option").count()==q["requests"]
        for effect,key in (("gain","gain_both"),("loss","loss_either"),("request","requests")):
            tab.select_option("#effect",effect)
            assert tab.locator("#sample option").count()==q[key]
            assert tab.locator("#view").is_visible()==bool(q[key])
    tab.locator("#clear").click()
    tab.select_option("#effect","flip")
    assert tab.locator("#sample option").count()==stats["replay"]["all"]["flip"]
    tab.locator("#check").click()
    ready()
    assert "重放 PPO" in text("right")
    tab.select_option("#effect","all")
    tab.select_option("#sample",index=tab.locator("#sample option").count()-1)
    ready()
    assert text("time")=="3.00 秒" and "mm/s" in text("left")
    tab.locator("#next").click()
    ready()
    assert text("time")=="3.15 秒"
    tab.locator("#prev").click()
    tab.locator("#end").click()
    ready()
    assert "终局位置" in text("left") and "终局位置" in text("right")
    tab.select_option("#mirror","B")
    tab.select_option("#side","0")
    tab.select_option("#opponent","raid")
    assert int(text("n").split(" / ")[0])==2*stats["layouts"]
    tab.locator('tr[data-policy="mean"]').click()
    assert tab.input_value("#candidate")=="mean"
    tab.locator("summary").click()
    assert tab.evaluate("document.body.scrollWidth<=innerWidth")


with sync_playwright() as pw:
    browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
    for w in (390,1300):
        page=browser.new_page(viewport=dict(width=w,height=920))
        page.set_default_timeout(7500)
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.route("http*://**",lambda r:r.abort())
        page.goto((root/"review.html").as_uri())
        run(page)
        assert not errors,errors
        print("Offline G16 replay passed",w)
        page.close()
    browser.close()
