"""Offline smoke check using an installed Edge browser in software mode."""
import sys
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

root=Path(sys.argv[1]).resolve()
r=json.loads((root/"report.json").read_text("utf8"))
times=json.loads((root/"reactions.json").read_text("utf8"))


def exercise(p):
    text=lambda k:p.locator("#"+k).inner_text()
    def ready():
        p.wait_for_selector('#view[data-ready="1"]')
        assert p.locator(".duel circle").count()==64
    assert bool(text("test"))==r["fixture"]
    for trial,name in (("1","repeat"),("0","primary")):
        p.select_option("#round",trial)
        for group,target,key in (("main","domain","main"),("random","domain","random"),("all","domain",""),
                   ("strong","opponent","strong"),("all","opponent",""),("white","side","white"),("all","side","")):
            p.select_option("#"+target,key)
            q=r[name][group]
            assert list(map(int,text("n").split(" / ")))==[q["n"],q["requests"]]
            assert list(map(int,text("wins").split(" → ")))==q["wins"]
            assert list(map(int,text("flags").split(" → ")))==q["risk"]
    for j,k in enumerate(("0","1","2","4","6","8","12","16")):
        row=p.locator("#reaction tr").nth(j).locator("td").all_text_contents()
        t=times["0"]["all"][k]
        assert list(map(int,row[1:]))==[t["active"],t["own_axis"],t["rival_axis"],t["rival_skill"]]
    for effect,key in (("early","early"),("gain","gain"),("lost","loss"),("late","late")):
        p.select_option("#effect",effect)
        assert p.locator("#sample option").count()==q[key]
    if q["late"]:
        p.locator("#point").click()
        ready()
        assert text("time")=="3.60 秒"
    p.select_option("#effect","all")
    p.select_option("#sample",index=q["n"]-1)
    ready()
    for pair,key in (("23","重放视觉"),("01","重放 PPO"),("02","首次视觉")):
        p.select_option("#pair",pair)
        ready()
        assert key in text("right")
    p.locator("#next").click()
    ready()
    assert text("time")=="3.15 秒"
    p.locator("#prev").click()
    p.locator("#end").click()
    ready()
    assert "终局位置" in text("left") and "终局位置" in text("right")
    p.select_option("#mirror","A")
    p.select_option("#side","white")
    p.select_option("#opponent","buzzer")
    assert int(text("n").split(" / ")[0])==2*q["estimate"]["layouts"]
    p.locator("#clear").click()
    p.locator("summary").click()
    assert p.evaluate("document.body.scrollWidth<=innerWidth")


with sync_playwright() as pw:
    browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
    for width in (390,1300):
        page=browser.new_page(viewport=dict(width=width,height=960))
        page.set_default_timeout(9000)
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.route("http*://**",lambda q:q.abort())
        page.goto((root/"review.html").as_uri())
        exercise(page)
        assert not errors,errors
        print("Edge G17 offline replay passed",width)
        page.close()
    browser.close()
