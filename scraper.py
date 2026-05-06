#Scraper for Capitol Trades data - uses Playwright to handle dynamic content and pagination
from playwright.sync_api import sync_playwright
import pandas as pd


def _extract_table(pg):
    return pg.evaluate("""() => {
        const table = document.querySelector('table');
        const headers = [...table.querySelectorAll('thead th')].map(th => th.innerText.trim());
        const rows = [...table.querySelectorAll('tbody tr')].map(tr =>
            [...tr.querySelectorAll('td')].map(td => td.innerText.trim())
        );
        return { headers, rows };
    }""")


def scrape_latest_trades():
    return scrape_pages(n_pages=1)


def scrape_pages(n_pages=5):
    all_rows = []
    headers = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        pg = browser.new_page()
        for page_num in range(1, n_pages + 1):
            url = f"https://www.capitoltrades.com/trades?page={page_num}"
            pg.goto(url)
            pg.wait_for_selector("table")
            data = _extract_table(pg)
            if not headers:
                headers = data["headers"]
            all_rows.extend(data["rows"])
            print(f"  Page {page_num}: {len(data['rows'])} rows")
        browser.close()
    return pd.DataFrame(all_rows, columns=headers)


if __name__ == "__main__":
    trades = scrape_latest_trades()
    print(trades.head())
    print(trades.columns.tolist())