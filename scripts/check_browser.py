"""Manual offline browser QA; requires playwright and a compatible local Chromium."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path, help="Optional Chromium/headless-shell executable")
    parser.add_argument(
        "--page",
        type=Path,
        default=Path("research/experience_reliability/controlled_results/evidence.html"),
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/browser-qa"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    with sync_playwright() as pw:
        options = {"headless": True}
        if args.browser:
            options["executable_path"] = str(args.browser)
        browser = pw.chromium.launch(**options)
        for name, width, height in [("desktop", 1440, 1050), ("mobile", 390, 844)]:
            page = browser.new_page(
                viewport={"width": width, "height": height}, device_scale_factor=1
            )
            errors, requests = [], []
            page.on("pageerror", lambda error, bucket=errors: bucket.append(str(error)))
            page.on("request", lambda request, bucket=requests: bucket.append(request.url))
            page.goto(args.page.resolve().as_uri(), wait_until="load")
            assert page.locator("#coverage").inner_text() == "Not selected"
            page.select_option("#arm", "tabm_augmented")
            page.select_option("#scenario", "digital_ratings_outage")
            page.select_option("#policy", "quality_and_confidence")
            assert "NA" in page.locator("#detail").inner_text()
            assert "100% review" in page.locator("#notice").inner_text()
            assert page.locator("#reviews").inner_text() == "1,000.0"
            page.select_option("#scenario", "missing_30pct")
            page.select_option("#policy", "confidence_only")
            assert page.locator("#coverage").inner_text() == "85.8%"
            assert page.locator("#costvalue").inner_text() == "0.0261"
            dimensions = page.evaluate(
                "({ viewport:innerWidth, content:document.documentElement.scrollWidth, images:[...document.images].every(i=>i.complete&&i.naturalWidth>0) })"
            )
            assert dimensions["content"] <= dimensions["viewport"] + 1, dimensions
            assert dimensions["images"]
            assert not errors, errors
            assert not [url for url in requests if url.startswith(("http:", "https:"))], requests
            page.screenshot(path=str(args.out / f"{name}.png"), full_page=True)
            records.append(
                {
                    "viewport": name,
                    "width": width,
                    "passed": True,
                    "dimensions": dimensions,
                    "javascript_errors": errors,
                    "external_requests": 0,
                }
            )
            page.close()
        browser.close()
    (args.out / "result.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
