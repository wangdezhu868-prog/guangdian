"""Offline verification for every eligible trajectory and both layouts of the trajectory browser."""
from pathlib import Path
import base64,json,hashlib,sys,struct
OUT=Path(__file__).resolve().parent/"results/fuse294"
def read(path):return json.loads(path.read_text("utf8"))
def verify(dev=False):
    page=OUT/("path_preview.html" if dev else "paths.html")
    raw=page.read_text("utf8")
    a=json.loads(raw.split('<script id="data" type="application/json">')[1].split('</script>')[0])
    result={}
    if not dev:
        data=read(OUT/"paths.json")
        assert len(a)==data["count"]
        assert hashlib.sha256(page.read_bytes()).hexdigest()==data["hash"]
    for key,part in ((2,"shift294"),(1,"duel294/deployment")):
        if dev and key==1:continue
        items=[r for r in a if r["net"]==key]
        p=OUT.parent/part
        summary=read(p/"summary.json")["primary"]
        assert summary["n"]==len(items)>0
        assert len(set((x["board"],x["role"],x["side"],x["noise"]) for x in items))==len(items)
        wins=[sum(x["win"][j] for x in items) for j in range(3)]
        assert wins==[x["win"] for x in summary["arms"].values()],(wins,summary["arms"].keys())
        assert [sum(x["alarm"][j]>0 for x in items) for j in range(3)]==[x["alerts"] for x in summary["arms"].values()]
        for x in items:
            values=struct.unpack("<2961h",base64.b64decode(x["tape"],validate=True))
            assert values[:7]==values[987:994]==values[1974:1981]
            assert min(x["win"])>=0 and max(x["win"])<=1
            assert all(0<=v<=9 for arm in x["phases"] for row in arm for v in row)
            if x["resp"]:
                e=x["resp"]
                i=(16,56,106)[e["slot"]]*7+4
                assert e["short"]==values[key*987+i]-values[key*987+i+1]-values[i]+values[i+1]
                assert x["act"][key][e["slot"]]==e["action"]>0
                assert not any(x["act"][key][:e["slot"]])
                assert all(0<=v<=1000 for k in ("back","leave","p") for v in e[k])
                assert all(0<=v<=4 for k in ("real","pred") for arm in e[k] for v in arm)
            else:assert not any(x["act"][key][:3])
        result[key]=len(items)
    assert sum(result.values())==len(a)
    return page,result
def run(dev=False):
    from playwright.sync_api import sync_playwright
    file,groups=verify(dev)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu"])
        for width in (1250,390):
            page=browser.new_page(viewport=dict(width=width,height=925),locale="zh-CN",offline=True)
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto(file.as_uri())
            def fit():assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            for k,n in groups.items():
                page.select_option("#model",str(k))
                page.click("#reset")
                assert page.locator("#cases option").count()==n
                fit()
                page.click("#jump")
                page.locator("#compare [data-s]").nth(3).click()
                assert page.locator("#clock").inner_text() in ("45.6 s","69.6 s","99.6 s")
                name=page.locator("#cases option:checked").inner_text()
                link=page.locator("#here").get_attribute("href")
                page.select_option("#event","trap")
                assert 0<page.locator("#cases option").count()<n
                page.click("#reset")
                page.goto(file.as_uri()+link)
                page.wait_for_function("location.hash==document.querySelector('#here').hash")
                assert name==page.locator("#cases option:checked").inner_text()
                page.click("#next")
                assert page.locator("#cases").input_value()=="1"
                page.click("#prev")
                for i,t in enumerate((36,60,90,102,105,111)):
                    page.click(f'#buttons [data-i="{i}"]')
                    assert page.locator("#clock").inner_text()==f"{t}.0 s"
                page.click("#play")
                page.wait_for_function("Number(document.querySelector('#t').value)>125")
                page.click("#play")
                page.select_option("#domain","1")
                page.select_option("#result","-1")
                assert 0<page.locator("#cases option").count()<n
                page.select_option("#action","0")
                assert page.locator("#details").is_hidden()
                page.click("#reset")
                assert page.locator("#details").is_visible()
                page.select_option("#cases",str(n-1))
                fit()
                page.click("#next")
                assert page.locator("#cases").input_value()=="0"
                fit()
                if dev:page.screenshot(path=str(OUT/("screen_paths_"+str(width)+".png")))
            assert not errors,errors
            page.close()
        browser.close()
    print(groups,hashlib.sha256(file.read_bytes()).hexdigest())
if __name__=="__main__":
    dev="--development" in sys.argv
    if "--data" in sys.argv:print(verify(dev)[1])
    else:run(dev)
