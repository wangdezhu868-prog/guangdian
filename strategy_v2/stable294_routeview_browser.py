"""Verify all 16 bundled examples and exercise the self-contained HTML offline."""
from hashlib import sha256
import json
import math
from pathlib import Path


def audit(path):
    markup = path.read_text("utf8")
    data = json.loads(markup.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert data["source"] == sha256(path.with_name("report.json").read_bytes()).hexdigest()
    assert len(data["roles"]) == 8
    assert len(data["tapes"]) == 2
    assert data["streamingError"] < .00005
    count = 0
    for group in data["tapes"]:
        assert len(group) == 8
        for example in group:
            assert len(example["own"]) == len(example["frames"]) == 161
            assert len(example["rival"]) == 171
            for i, frame in enumerate(example["frames"]):
                assert (frame is None) == (example["rival"][i] is None)
                if not frame:
                    continue
                count += 1
                assert len(set(frame["ids"])) == 3
                assert frame["mass"] == sorted(frame["mass"], reverse=True)
                assert all(0 <= m <= 1 for m in frame["mass"]) and sum(frame["mass"]) <= 1.00001
                assert len(frame["paths"]) == 6
                for j, offset in enumerate((2, 5, 10)):
                    target = example["rival"][i+offset]
                    assert all(0 <= p <= 1 for p in frame["zone"][j])
                    assert frame["paths"][4][j] == example["rival"][i]
                    for k, curve in enumerate(frame["paths"]):
                        error = frame["error"][k][j]
                        if target is None:
                            assert frame["targets"][j] is None and error is None
                        else:
                            assert abs(math.dist(target, curve[j])-error) < .08
                    if target:
                        x, y0 = target
                        y = abs(y0-1000)
                        if min(abs(x-2080), abs(x-920), abs(y-580), abs(y-540)) > .02:
                            assert frame["targets"][j] == [x>=2080 and y<580, x<920 and y<540]
    print("Verified visible forecast origins", count, flush=True)


def controls(page):
    def text(key):
        return page.locator("#"+key).inner_text()

    def check(key, value):
        page.locator("#"+key).set_checked(value)

    page.wait_for_selector('body[data-ready="1"]')
    assert page.locator("#role option").count() == 8
    assert page.locator("#routes tbody tr").count() == 6
    assert page.locator("#results tbody tr").count() == 3
    for domain in range(2):
        page.select_option("#domain", str(domain))
        for role in range(8):
            page.select_option("#role", str(role))
            assert page.locator("#field").get_attribute("data-time") == "5"
    page.select_option("#domain", "0")
    page.locator("#next").click()
    assert page.input_value("#role") == "0"
    for h in range(3):
        page.locator(f'[data-h="{h}"]').click()
        assert page.locator("#field").get_attribute("data-horizon") == str(h)
        assert "%" in text("home") and "%" in text("danger")
    check("truth", False)
    assert all(t == "—" for t in page.locator("#routes .err").all_text_contents())
    check("truth", True)
    assert any(t != "—" for t in page.locator("#routes .err").all_text_contents())
    check("tracks", False)
    assert not page.is_checked("#a") and not page.is_checked("#b") and not page.is_checked("#c")
    check("a", True)
    assert page.locator("#tracks").evaluate("node=>node.indeterminate")
    check("tracks", True)
    for key in ("average", "still", "speedline"):
        was = page.is_checked("#"+key)
        check(key, not was)
        check(key, was)
    page.locator("#seek").press("End")
    assert text("clock") == "96.0 s" and "102.0 s" in text("ahead")
    assert "96" in text("notice")
    page.locator("#seek").press("Home")
    assert text("clock") == "0.0 s"
    page.locator("#plus").click()
    assert text("clock") == "0.6 s"
    for key in ("return", "threat", "uncertain"):
        page.locator("#"+key).click()
        assert 0 <= int(page.input_value("#seek")) <= 160
    page.locator("#seek").press("Home")
    page.select_option("#rate", "8")
    page.locator("#play").click()
    page.wait_for_selector('#field:not([data-time="0"])')
    page.locator("#play").click()
    for key in ("opening", "mid", "late", "fixed", "noise", "all"):
        page.select_option("#subset", key)
        assert "个可核对起点" in text("frames")
    page.locator("summary").click()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")


def verify(file):
    from playwright.sync_api import sync_playwright
    path = Path(file).resolve()
    audit(path)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
        try:
            for width in (1360, 390):
                page = browser.new_page(viewport=dict(width=width, height=960), locale="zh-CN")
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.route("http*://**", lambda route: route.abort())
                page.goto(path.as_uri())
                controls(page)
                assert not errors, errors
                print("Offline controls verified", width, flush=True)
                page.close()
        finally:
            browser.close()
