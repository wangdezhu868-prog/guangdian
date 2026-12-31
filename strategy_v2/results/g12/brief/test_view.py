"""Offline UI check in installed Edge, with external requests blocked."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json

root=Path(__file__).resolve().parents[1]
report=json.loads((root/"report.json").read_text("utf8"))["comparisons"]


def check(p):
    nums=lambda k:[[c.strip() for c in row.locator("td").all_text_contents()] for row in p.locator(k+" tr").all()]
    for label,code in (("vision","1"),("fused","3")):
        p.select_option("#model",code)
        for scope,key in (("all",""),("random","1"),("main","0")):
            p.select_option("#domain",key)
            assert [int(v[1]) for v in nums("#results")]==[report[k][scope]["wins"][1] for k in ("ppo",label,label+"100","repeat")]
            for t in (6,8,12,60):
                p.locator(f'button[data-t="{t}"]').click()
                for j,k in enumerate(["ppo",label,label+"100"]):
                    if scope=="all":
                        assert [int(v) for v in nums("#events")[j][1:]]==report[k]["all"]["at"][str(t)]
            assert sum(int(r[2]) for r in nums("#roles"))==report[label+"100"][scope]["requests"]
        p.select_option("#domain","")
    p.select_option("#model","1")
    p.select_option("#domain","1")
    p.select_option("#opp","2")
    p.select_option("#seed","28710047")
    p.select_option("#side","1")
    assert p.locator("#courts circle").count()==64
    assert "A 白" in p.locator("#courts").inner_text() and "B 红" in p.locator("#courts").inner_text()
    assert p.locator("#courts").inner_text().count("mm")==2
    p.locator("summary").click()
    assert p.evaluate("document.body.scrollWidth<=innerWidth")


if __name__=="__main__":
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        for width in (390,1300):
            page=b.new_page(viewport=dict(width=width,height=950))
            page.set_default_timeout(3000)
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.route("http*://**",lambda r:r.abort())
            page.goto((root/"review.html").as_uri())
            check(page)
            assert not errors,errors
            print("Verified",width)
            page.close()
        b.close()
