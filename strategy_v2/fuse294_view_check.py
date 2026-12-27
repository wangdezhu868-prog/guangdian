"""Offline-only interaction and evidence consistency checks."""
from pathlib import Path
import json,sys,hashlib
def verify(page):
    raw=page.read_text("utf8")
    data=json.loads(raw.split('<script id="data" type="application/json">')[1].split('</script>')[0])
    n=len(data["examples"])
    assert n and "__DATA__" not in raw
    for item in data["examples"]:
        for arm,leaf in enumerate(item["feedback"]):
            assert 0<=leaf<=2
            assert len(item["branches"][arm])==10
            for j,k in enumerate((1,4,9)):
                m=item["branches"][arm][k]
                p=item["gates"][arm][j]
                assert min(p)>=0 and abs(sum(p)-1)<1.e-5
                assert len(m)==68
                if arm==0:assert p[1]==p[2]==item["turns"][arm][j]==0
            for key in ("leaves","score","alarm","win"):assert len(item[key])==9
        assert len(item["initial"])==68
    return n
def run(dev=False):
    from playwright.sync_api import sync_playwright
    path=Path(__file__).resolve().parent/"results/fuse294"
    file=path/("preview.html" if dev else "review.html")
    n=verify(file)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        for width in (1280,390):
            page=browser.new_page(viewport=dict(width=width,height=968),locale="zh-CN")
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.route("https://**",lambda r:r.abort())
            page.goto(file.as_uri())
            assert page.locator("#cases option").count()==n
            for i in range(n):
                page.select_option("#cases",str(i))
                assert page.locator("#clock").inner_text()=="111.0 s"
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.select_option("#cases","0")
            if dev:page.screenshot(path=str(path/("screen"+str(width)+".png")))
            page.click("#next")
            page.select_option("#follow","2")
            page.click("#a1")
            assert "送己方棋" in page.locator("#end0").inner_text()
            page.click("#a2")
            page.select_option("#horizon","0")
            assert page.locator("#clock").inner_text()=="106.2 s"
            page.click("#key")
            page.click("#play")
            page.wait_for_function("Number(document.querySelector('#time').value)>10")
            page.click("#play")
            assert not errors,errors
            page.close()
        browser.close()
    print(n,hashlib.sha256(file.read_bytes()).hexdigest())
if __name__=="__main__":run("--development" in sys.argv)
