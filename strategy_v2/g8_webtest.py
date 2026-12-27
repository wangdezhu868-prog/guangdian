"""Optional local browser audit; no network access or GPU required."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from strategy_v2.g8_design import OUT,read,digest,save,checked


def run():
    path=OUT/"review.html"
    trial=read(OUT/"confirm"/"report.json")
    transfer=read(OUT/"transfer.json")
    stats=trial["selected"]
    expected=dict(all=stats["n"],asked=stats["requests"],won=stats["primary"]["better"],
        lost=stats["primary"]["worse"],contact=transfer["verification"]["own_touch"]["positives"])
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        page=browser.new_page(viewport={"width":1390,"height":910},offline=True)
        page.on("pageerror",lambda exc:errors.append(str(exc)))
        page.goto(path.resolve().as_uri())
        page.set_default_timeout(4000)
        page.wait_for_selector("#map circle")
        for mode,n in expected.items():
            page.locator("#filter").select_option(mode)
            checked(page.locator("#cases option").count()==n,"Count "+mode)
            page.locator("#next").click()
            checked(page.locator("#map rect").count()==4 and page.locator("#map text").count()==2,"Cars")
            checked(page.locator("#finish tr").count()==4,"Branches")
        page.locator("#filter").select_option("drift")
        page.locator("#cases").select_option(index=page.locator("#cases option").count()-1)
        for i in range(3):
            page.locator("#arms button").nth(i).click()
            page.locator("#start").click()
            checked(page.locator("#clock").inner_text().startswith("3.00"),"Start")
            page.locator("#camera").check()
            page.locator("#after").click()
            checked(page.locator("#clock").inner_text().startswith("3.60") and page.locator("#camera").is_disabled(),"Checkpoint")
            page.locator("#later").click()
            checked(page.locator("#clock").inner_text().startswith("3.75"),"Step")
            page.locator("#prev").click()
        page.set_viewport_size({"width":390,"height":820})
        checked(page.evaluate("document.documentElement.scrollWidth<=window.innerWidth"),"Mobile overflow")
        checked(not errors,str(errors))
        browser.close()
    result=dict(sha256=digest(path),browser="offline Edge, headless",viewports=[[1390,910],[390,820]],counts=expected,errors=errors)
    save(OUT/"webtest.json",result)
    print(result)


if __name__=="__main__":
    run()
