from playwright.sync_api import sync_playwright

def run_cuj(page):
    print("Navigating to frontend...")
    page.goto("http://localhost:3000")
    page.wait_for_timeout(2000)

    # Click the input and type the query
    print("Typing query...")
    page.fill("#queryInput", "什么情况下合同会被判定无效？")
    page.wait_for_timeout(500)

    print("Clicking send...")
    page.click("#sendBtn")

    # Wait for the system response to appear (we wait for the citation marker)
    print("Waiting for response...")
    page.wait_for_selector(".citation-marker", timeout=15000)
    page.wait_for_timeout(1000)

    print("Clicking citation marker...")
    # Click the first citation marker [1]
    page.click(".citation-marker")
    page.wait_for_timeout(1500)

    # Ensure the drawer opens and the text renders
    print("Taking screenshot...")
    page.screenshot(path="/home/jules/verification/screenshots/verification.png")
    page.wait_for_timeout(1500)

if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            record_video_dir="/home/jules/verification/videos"
        )
        page = context.new_page()
        try:
            run_cuj(page)
        except Exception as e:
            print(f"Error: {e}")
        finally:
            context.close()  # MUST close context to save the video
            browser.close()
