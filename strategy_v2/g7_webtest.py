"""Optional offline browser smoke test. Requires local Playwright and Microsoft Edge."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from strategy_v2.g7_data import OUT,read,digest,save,checked


def test_page():
    path=OUT/"review.html"
    report=read(OUT/"report.json")
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        page=browser.new_page(viewport={"width":1350,"height":900},offline=True)
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(path.resolve().as_uri(),wait_until="load")
        page.set_default_timeout(3000)
        checked(page.locator("#case option").count()==report["policy"]["counts"]["eligible"],"Wrong row count")
        checked(page.locator("#review tr").count()==5,"Timeline missing")
        checked(page.locator("#summary tr").count()==5,"Outcome missing")
        page.locator("#filter").select_option("yes")
        expected=report["policy"]["selected"]["requests"]
        if expected:
            checked(page.locator("#case option").count()==expected,"Requests")
        for i in range(4):
            page.locator("#arms button").nth(i).click()
            for j in range(4):
                page.locator("#times button").nth(j).click()
                checked(page.locator("#map circle").count()>0,"Track missing")
                checked(page.locator("#status").inner_text().startswith(f"{5.4+.3*j:.2f}"),"Clock")
        page.locator("#filter").select_option("all")
        page.locator("#next").click()
        page.locator("#case").select_option(index=page.locator("#case option").count()-1)
        page.set_viewport_size({"width":390,"height":830})
        checked(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"),"Horizontal overflow")
        checked(not errors,str(errors))
        browser.close()
    result=dict(view_hash=digest(path),report=digest(OUT/"report.json"),browser="Edge headless offline",
                cases=report["policy"]["counts"]["eligible"],requested=expected,branches_and_clocks=16,
                viewports=[[1350,900],[390,830]],errors=errors)
    save(OUT/"webtest.json",result)
    print(result)


if __name__=="__main__":
    test_page()
