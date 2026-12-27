"""Verify the packaged training replay against the archived CPU arrays in isolated Edge."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/g19"
SITE=Path(sys.argv[1]) if len(sys.argv)>1 else OUT
proof=json.loads((SITE/"view.json").read_text("utf8"))
assert proof["file"]==sha256((SITE/"review.html").read_bytes()).hexdigest()
assert proof["paired"]==sha256((OUT/"paired.json").read_bytes()).hexdigest()
with np.load(OUT/"paired.npz",allow_pickle=False) as z:
    data=dict(z)


def positions(q):
    xy=q[4:].reshape(32,3)[:,:2].reshape(-1)
    return np.rint(np.concatenate((q[:4],xy))*1000).astype(int).tolist()


def raw(case,j,tick):
    i=case-1
    noise=int(data["noise"][i])
    tag=("fixed","noise")[noise]
    w=int((data["noise"][:i]==noise).sum())
    side=int(data["side"][i])
    path=OUT/"fit"/tag/(str(j//3)+str(j%3)+".npz")
    with np.load(path,allow_pickle=False) as z:
        assert z["board"][w]==data["board"][i] and z["side"][w]==side
        live=tick<400 and z["active"][w,tick]
        pos=positions(z["qpos"][w,tick] if live else z["settled_q"][w])
        score=z["score"][w,[side,1-side]]
        alerts=z["alerts"][w,:,side].any(1)
        first=int(alerts.argmax()) if alerts.any() else -1
    return pos,score,first,bool(live)


def check_field(page,case,k,t):
    for name,j in (("a",0),("b",k)):
        pos,score,first,active=raw(case,j,t)
        loc=page.locator("#"+name)
        assert int(loc.get_attribute("data-branch"))==j and int(loc.get_attribute("data-tick"))==t
        assert loc.get_attribute("data-state")==("live" if active else "end")
        drawn=loc.locator("svg").evaluate("""e=>[...Array.from(e.querySelectorAll('.robot'),r=>
           [+r.getAttribute('x')+147,+r.getAttribute('y')+147]).flat(),
           ...Array.from(e.querySelectorAll('.disc'),d=>[+d.getAttribute('cx'),+d.getAttribute('cy')]).flat()]""")
        assert drawn==pos,(case,j,t)
        assert f"{score[0]} 比 {score[1]}" in loc.locator(".chip").text_content()
        if first<0:
            assert not loc.locator("[data-flag]").count()
        else:
            assert int(loc.locator("[data-flag]").get_attribute("data-flag"))==first


with sync_playwright() as pw:
    browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
    for width in (390,1366):
        p=browser.new_page(viewport=dict(width=width,height=940),is_mobile=width<600,has_touch=width<600)
        p.set_default_timeout(8000)
        errors=[]
        blocked=[]
        p.on("pageerror",lambda e:errors.append(str(e)))
        p.route("http*://**",lambda x:(blocked.append(x.request.url),x.abort()))
        p.goto((SITE/"review.html").as_uri())
        p.wait_for_function("document.querySelector('#app').dataset.ready==='1'||document.querySelector('#loading').innerText.includes('无法')")
        assert p.locator("#app").is_visible(),p.locator("#loading").inner_text()
        click=lambda s:p.locator(s).click()
        text=lambda s:p.locator("#"+s).inner_text()
        select=lambda k,v:p.select_option("#"+k,str(v))
        assert "185 → 188" in text("wins") and "44 → 44" in text("flags") and "16 / 13" in text("flips")
        assert p.locator("#row option").count()==401 and p.locator("#matrix button").count()==9
        assert p.locator("#row").input_value()=="203"
        check_field(p,203,6,32)
        if width<600:
            click("#toggleRoutes")
        for j in range(9):
            click(f'[data-path="{j}"]')
            assert int(p.locator("#b").get_attribute("data-branch"))==j and "185 → 188" in text("wins")
        click("#follow")
        click('[data-t="24"]')
        check_field(p,203,6,24)
        click("#a .flagLink")
        assert text("time")=="4.80 秒"
        click("#prev")
        assert text("time")=="4.65 秒"
        click("#next")
        click('[data-t="401"]')
        check_field(p,203,6,401)
        click('[data-case="20"]')
        click("#b .flagLink")
        check_field(p,20,6,33)
        click('[data-case="147"]')
        assert "改为减速" in text("planNote")
        click("#a .flagLink")
        check_field(p,147,1,112)
        click("#ahead")
        assert p.locator("#row").input_value()=="148"
        click("#back")
        assert p.locator("#row").input_value()=="147"
        if width<600:
            click("#toggle")
        for control,field in (("source","src"),("domain","noise"),("side","side"),("role","role")):
            for choice in np.unique(data[field]):
                entry=("ppo","br2","br3","raid")[choice] if field=="role" else choice
                select(control,entry)
                assert p.locator("#row option").count()==int((data[field]==choice).sum())
            select(control,"")
        for cat,n in (("plus",16),("minus",13),("off",6),("on",6),("recheck",None),("all9",None)):
            select("effect",cat)
            actual=p.locator("#row option").count()
            assert actual and (n is None or n==actual),(cat,n,actual)
        select("effect","")
        p.fill("#find","#384")
        click("#a .flagLink")
        assert text("time")=="38.40 秒"
        check_field(p,384,6,256)
        p.fill("#find","38900052")
        assert p.locator("#row option").count()==int((data["board"]==38900052).sum())
        p.fill("#find","99999999")
        assert p.locator("#empty").is_visible() and p.locator("#duel").is_hidden()
        click("#clear")
        click('[data-t="20"]')
        click("#play")
        p.wait_for_function("Number(document.querySelector('#seek').value)>=2")
        click("#play")
        assert text("play")=="播放"
        click("summary")
        assert not blocked and not errors,(blocked,errors)
        assert p.evaluate("document.body.scrollWidth<=window.innerWidth")
        p.close()
        print("OK",width,"px, local controls, matched alerts, positions and scores",flush=True)
    p=browser.new_page(viewport=dict(width=360,height=800),is_mobile=True,has_touch=True)
    p.goto((SITE/"review.html").as_uri()+"#case=384&plan=10&tick=256")
    p.wait_for_selector('#app[data-ready="1"]')
    check_field(p,384,3,256)
    assert p.evaluate("document.body.scrollWidth<=window.innerWidth")
    p.close()
    print("OK direct-link replay at 360 px",flush=True)
    browser.close()
