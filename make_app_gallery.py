"""Screenshots of the running Streamlit app (headless browser) and the demo GIF. Usage: python make_app_gallery.py [url]"""
import sys
import time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "images"
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"


def settle(page, text="Output checks"):
    time.sleep(2.5)
    page.wait_for_selector(f"text={text}", timeout=90000)
    time.sleep(1.5)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1280, "height": 1250})
    page.goto(URL)
    settle(page)
    page.screenshot(path=OUT / "app_1_low_risk_applicant.png")
    page.get_by_label("Annual income ($)").fill("22000"); page.get_by_label("Annual income ($)").press("Enter"); time.sleep(2)
    page.get_by_label("Loan amount ($)").fill("15000"); page.get_by_label("Loan amount ($)").press("Enter"); time.sleep(2)
    page.get_by_label("Previous default on file").click()
    page.get_by_role("option", name="Y", exact=True).click()
    settle(page)
    page.screenshot(path=OUT / "app_2_high_risk_applicant.png")
    page.get_by_role("tab", name="Portfolio Q&A").click()
    settle(page, "Default rate for")
    page.screenshot(path=OUT / "app_3_portfolio_qa.png")
    browser.close()

frames = [Image.open(OUT / n).convert("RGB") for n in ("app_1_low_risk_applicant.png", "app_2_high_risk_applicant.png", "app_3_portfolio_qa.png")]
frames = [f.resize((900, round(f.height * 900 / f.width))) for f in frames]
h = max(f.height for f in frames)
frames = [f.crop((0, 0, 900, h)) if f.height >= h else Image.new("RGB", (900, h), "white") for f in frames]
frames[0].save(OUT / "demo.gif", save_all=True, append_images=frames[1:], duration=2600, loop=0)
print("saved gallery and demo.gif")
