"""Playwright capture of the real match service. Run with python game/qa/screen.py."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import sys
root = Path(__file__).resolve().parent
def launch(p):
    return p.chromium.launch(channel='msedge', headless=True, args=['--enable-webgl', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', '--disable-background-timer-throttling', '--disable-renderer-backgrounding'])
def page_for(browser,w=1440,h=900):
    page=browser.new_page(viewport=dict(width=w,height=h))
    page.on("pageerror",lambda e: print('ERROR',str(e),e.stack,flush=True))
    page.on("console",lambda m: print(m.type,m.text[:240],flush=True) if m.type in ('warning','error') else None)
    page.goto('http://127.0.0.1:8766')
    try: page.wait_for_selector('#load',state='hidden',timeout=12000)
    except Exception:
        print(page.locator('#load').text_content(),flush=True)
        page.screenshot(path=root/'failed.png')
        raise
    return page
def snap(page,name):
    page.wait_for_timeout(520)
    page.screenshot(path=root/(name+'.png'),timeout=15000)
if __name__=='__main__':
 with sync_playwright() as p:
    browser=launch(p)
    page=page_for(browser,*(map(int,sys.argv[1:3])))
    snap(page,'lobby')
    print(page.evaluate("""() => {let g=document.querySelector('canvas').getContext('webgl2');return g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)}"""))
    browser.close()
