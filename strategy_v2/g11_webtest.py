"""Optional, local-page verification using installed Microsoft Edge and Playwright."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from strategy_v2.g11_design import OUT,read,digest,checked

if __name__=="__main__":
    report=read(OUT/"time.json")
    path=OUT/"review.html"
    checked(digest(path)==report["html"],"Unverified replay")
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        for width in [390,1300]:
            page=browser.new_page(viewport=dict(width=width,height=950))
            page.set_default_timeout(3000)
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.route("http*://**",lambda route:route.abort())
            page.goto(path.resolve().as_uri())
            for t in (8,60,6,12):
                page.locator(f'button[data-time="{t}"]').click()
                for j,name in enumerate(("ppo","fused","repeat")):
                    vs=page.locator("#numbers tr").nth(j).locator("td").all_text_contents()[1:]
                    checked(list(map(int,vs))==report["counts"][str(t)][name],"Wrong counts")
            checked(page.locator("#detail tr").count()==960,"Row count")
            page.select_option("#domain","0")
            checked(page.locator("#detail tr").count()==480,"Missing domain")
            page.select_option("#op","2")
            checked(page.locator("#detail tr").count()==96,"Missing opponent")
            page.select_option("#action","3")
            page.locator("summary").click()
            checked(not errors and page.evaluate("document.body.scrollWidth<=innerWidth"),str(errors))
            print("Verified",width)
            page.close()
        browser.close()
