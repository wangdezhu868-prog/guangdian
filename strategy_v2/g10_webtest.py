"""Offline UI audit in headless Edge."""
from playwright.sync_api import sync_playwright
from strategy_v2.g10_data import OUT,read,save,checked,digest


def run():
    file=OUT/"review.html"
    report=read(OUT/"report.json")
    r=report["bench"]["28"]
    slow=r["same_but_slow"]["window_fused"]
    counts=dict(hit=slow["tp"],fp=slow["fp"],fn=slow["fn"],steady=r["continuous"]["window_fused"]["positives"],
                silent=report["results"]["28"]["raw"]["silent_own"]["n"])
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        page=browser.new_page(viewport=dict(width=1366,height=830),offline=True)
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.set_default_timeout(5000)
        page.goto(file.resolve().as_uri())
        page.wait_for_selector("#map circle")
        for key,n in counts.items():
            page.locator("#mode").select_option(key)
            checked(page.locator("#sel option").count()==n,"Count "+key)
            page.locator("#next").click()
        page.locator("#mode").select_option("all")
        for t,v in report["bench"].items():
            page.locator("#t").select_option(t)
            checked(page.locator("#sel option").count()==v["own_now"]["fused"]["n"],"Survival "+t)
            page.locator("#sel").select_option(index=page.locator("#sel option").count()-1)
            checked(page.locator("#bits span").count()==4 and page.locator("#metrics tr").count()==7,"Panel")
        page.locator("#t").select_option("20")
        page.locator("#mode").select_option("steady")
        checked(page.locator("#next").is_disabled() and page.locator("main").is_hidden(),"Empty state")
        page.locator("#mode").select_option("wrong")
        page.set_viewport_size(dict(width=390,height=810))
        checked(page.evaluate("document.documentElement.scrollWidth<=window.innerWidth"),"Overflow")
        checked(not errors,str(errors))
        browser.close()
    result=dict(sha256=digest(file),browser="Offline Edge, headless, desktop and mobile",errors=errors,counts=counts)
    save(OUT/"webtest.json",result)
    print(result)


if __name__=="__main__":
    run()
