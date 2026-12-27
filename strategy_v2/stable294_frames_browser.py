"""Offline Edge acceptance. Browser hardware acceleration and network are disabled."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def verify(page):
    def ready():
        page.wait_for_selector('#view[data-ready="1"]')

    def move(index):
        page.locator(f'[data-step="{index}"]').click()
        assert int(page.locator("#seek").input_value()) == index
        for side in ("left", "right"):
            c = page.locator(f"#{side} canvas")
            assert c.get_attribute("data-pieces") == "32"
            assert c.get_attribute("data-frame") == str(index)

    def select(key, value):
        page.select_option("#"+key, value)

    def text(key):
        return page.locator("#"+key).inner_text()

    ready()
    meta = json.loads(page.locator("#meta").text_content())
    total = page.locator("#match option")
    for mode in (1, 2, 3):
        page.locator(f'[data-model="{mode}"]').click()
        stat = meta["stats"][mode-1]
        for kind, count in (("plus", stat["plus"]), ("minus", stat["minus"]), ("all", stat["n"])):
            select("effect", kind)
            if count:
                ready()
            else:
                assert page.locator("#empty").is_visible()
            assert total.count() == count
        assert text("total") == f"{stat['n']:,} 局"
    page.locator('[data-model="1"]').click()
    ready()
    move(0)
    assert page.locator("#metrics").is_hidden()
    move(5)
    assert page.locator("#analysis").get_attribute("data-stage") == "105"
    assert page.locator("#path option").count() == 9
    assert page.locator(".memory").count() == 2
    assert "待核" in text("direction")
    assert page.locator("#left .scoreline").inner_text() == page.locator("#right .scoreline").inner_text()
    select("horizon", "2")
    page.locator("#reveal").click()
    assert page.locator("#seek").input_value() == "15"
    assert page.locator("#analysis").get_attribute("data-stage") == "105"
    assert "待核" not in text("direction")
    move(15)
    assert page.locator("#analysis").get_attribute("data-stage") == "111"
    assert page.locator("#path option").count() == 3
    select("horizon", "1")
    move(20)
    assert "待核" not in text("direction")
    assert "待核" in text("scoreFlows") or "无效" in text("scoreFlows")
    move(30)
    assert "停止" in text("status")
    move(31)
    assert "待核" not in text("scoreFlows")
    assert "终盘" in text("tag")
    assert page.locator("#left .note").inner_text()
    select("side", "1")
    ready()
    assert page.locator("#left canvas").get_attribute("data-mirror") == "1"
    select("flip", "red")
    assert page.locator("#left canvas").get_attribute("data-mirror") == "0"
    select("side", "0")
    ready()
    select("flip", "white")
    assert page.locator("#left canvas").get_attribute("data-mirror") == "1"
    page.locator("#search").fill("999999999")
    assert page.locator("#empty").is_visible()
    page.locator("#reset").click()
    ready()
    # Verify that 111 s network predictions cannot be assigned to a different parent.
    mode, idx = page.evaluate("""() => {
      const data=JSON.parse(document.getElementById('rows').textContent);
      for(const k of [3,2]){
        const i=data.filter(d=>d.paths[k]>=0).findIndex(d=>
          d.paths[1]>=0 && Math.floor(d.paths[k]/3)!==Math.floor(d.paths[1]/3));
        if(i>=0)return [k,i];
      }
      return [-1,-1];
    }""")
    assert idx >= 0, "No mismatched parent among all historical branches"
    page.locator(f'[data-model="{mode}"]').click()
    select("match", str(idx))
    ready()
    move(15)
    assert page.locator("#analysis").get_attribute("data-blocked") == "other"
    assert page.locator("#metrics").is_hidden()
    page.locator("#align").click()
    ready()
    assert page.locator("#analysis").get_attribute("data-blocked") != "other"
    select("role", "family")
    ready()
    move(0)
    select("speed", "4")
    page.locator("#play").click()
    page.wait_for_selector('#left canvas:not([data-frame="0"])')
    page.locator("#play").click()
    page.locator("#nextGame").click()
    ready()
    page.locator("summary").click()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")


def test_page(file):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
        try:
            for width in (1360, 390):
                page = browser.new_page(viewport=dict(width=width, height=960), locale="zh-CN")
                page.set_default_timeout(7000)
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.route("http*://**", lambda route: route.abort())
                page.goto(Path(file).resolve().as_uri())
                verify(page)
                assert not errors, errors
                print("Stable294 offline replay verified", width, flush=True)
                page.close()
        finally:
            browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    test_page(p.parse_args().file)
