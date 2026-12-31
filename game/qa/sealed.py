from screen import *
with sync_playwright() as p:
    browser=launch(p)
    page=page_for(browser,1600,900)
    errors=[]
    page.on('pageerror',lambda e: errors.append(e))
    page.locator(".mode").click()
    page.locator('button[data-do=mode2]').click()
    assert page.is_checked("#sealed")
    assert not page.is_visible("#seed")
    page.locator('button[data-do=apply]').click()
    assert page.locator(".shuffle").is_disabled()
    snap(page,'closed')
    page.keyboard.press('Enter')
    page.wait_for_timeout(4020)
    snap(page,'opened')
    assert page.locator('#clock').text_content()!='02:00'
    page.keyboard.press('Escape')
    page.wait_for_selector('#panelTitle')
    time=page.locator('#clock').text_content()
    page.wait_for_timeout(1300)
    assert time==page.locator('#clock').text_content()
    page.keyboard.press('Escape')
    page.wait_for_timeout(1300)
    assert time!=page.locator('#clock').text_content()
    print('Sealed + pause/resume validated', errors)
    assert not errors
    browser.close()
