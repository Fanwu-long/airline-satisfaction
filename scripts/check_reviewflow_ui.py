"""Browser acceptance check for the local ReviewFlow workbench.

Runs the real server URL in headless Chromium and exercises import, review, capacity,
export links and the trusted local model path. Screenshots and a JSON report are written
to the chosen output directory (ignored local artifacts).

Usage:
    python scripts/check_reviewflow_ui.py --base-url http://127.0.0.1:8765 \
        --out artifacts/reviewflow/ui --figures reports/figures/reviewflow

Requires the optional Playwright dependency and a local server started with:
    reviewflow serve --db artifacts/reviewflow/ui-check.sqlite3 --model <model-dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

DESKTOP = {"width": 1440, "height": 1000}
MOBILE = {"width": 390, "height": 844}


class Checker:
    def __init__(self, page, report: dict):
        self.page = page
        self.report = report

    def note(self, name: str, value) -> None:
        self.report[name] = value

    def assert_no_overflow(self, label: str) -> None:
        metrics = self.page.evaluate(
            """() => ({
                scroll: document.scrollingElement.scrollWidth,
                client: document.scrollingElement.clientWidth,
                body: document.body.scrollWidth,
            })"""
        )
        self.report[f"overflow_{label}"] = metrics
        assert metrics["scroll"] <= metrics["client"] + 1, f"{label}: horizontal overflow {metrics}"
        assert metrics["body"] <= metrics["client"] + 1, f"{label}: body overflow {metrics}"

    def stylesheet_ok(self) -> None:
        count = self.page.evaluate("() => document.styleSheets.length")
        background = self.page.evaluate("() => getComputedStyle(document.body).backgroundColor")
        self.note("stylesheet_count", count)
        self.note("body_background", background)
        assert count >= 1, "stylesheet did not load"
        assert background not in ("rgba(0, 0, 0, 0)", "transparent"), background

    def create_demo(self) -> None:
        self.page.click("#load-demo")
        self.page.wait_for_selector("#batch-workspace:not([hidden])", timeout=15000)
        self.page.wait_for_selector(".queue-row", timeout=15000)
        self.page.wait_for_timeout(400)

    def review_first_item(self) -> None:
        self.page.fill("#reviewer", "QA reviewer")
        self.page.fill("#review-notes", "checked in the browser acceptance run")
        self.page.click("#submit-review")
        self.page.wait_for_selector("#notice.success", timeout=15000)
        self.page.wait_for_timeout(600)
        notice = self.page.inner_text("#notice")
        self.note("review_notice", notice)
        assert "复核已保存" in notice, notice

    def add_capacity(self) -> None:
        report_before = self.page.inner_text("#capacity-revision")
        self.page.fill("#additional-capacity", "2")
        self.page.fill("#capacity-actor", "QA supervisor")
        self.page.click("#submit-capacity")
        self.page.wait_for_selector("#notice.success", timeout=15000)
        self.page.wait_for_timeout(600)
        self.note("capacity_before", report_before)

    def model_batch(self) -> None:
        self.page.click("#tab-text")
        self.page.fill("#text-name", "Real local model check")
        self.page.fill("#text-id", "model-check-1")
        self.page.fill(
            "#text-content",
            "I have not received my new card yet and I need to know when it arrives.",
        )
        self.page.click("#submit-text")
        self.page.wait_for_function(
            """() => {
                const name = document.getElementById('batch-name').textContent || '';
                return name.includes('Real local model check');
            }""",
            timeout=20000,
        )
        self.page.wait_for_function(
            "() => (document.getElementById('batch-model').textContent || '').length > 20",
            timeout=15000,
        )
        self.page.wait_for_timeout(400)
        meta = json.loads(self.page.text_content("#batch-model"))
        assert "tfidf" in json.dumps(meta).lower() or meta.get("id"), (
            f"unexpected model metadata: {meta}"
        )
        labels = self.page.locator("#batch-labels .label-chip").count()
        self.note("model_batch_labels", labels)
        assert labels >= 2, "model vocabulary did not render"


def run(base_url: str, out: Path, figures: Path, chromium: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "base_url": base_url,
        "console_errors": [],
        "page_errors": [],
        "failed_requests": [],
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, executable_path=str(chromium) if chromium else None
        )
        context = browser.new_context(
            viewport=DESKTOP, device_scale_factor=2, locale="zh-CN", timezone_id="Asia/Shanghai"
        )
        page = context.new_page()
        page.on(
            "console",
            lambda message: (
                message.type == "error" and report["console_errors"].append(message.text)
            ),
        )
        page.on("pageerror", lambda error: report["page_errors"].append(str(error)))
        page.on(
            "requestfailed",
            lambda request: report["failed_requests"].append(f"{request.method} {request.url}"),
        )
        page.goto(base_url, wait_until="networkidle")
        page.wait_for_selector("#health-badge.online", timeout=15000)
        checker = Checker(page, report)
        checker.stylesheet_ok()
        checker.assert_no_overflow("desktop_home")
        page.screenshot(path=str(out / "desktop-home.png"), full_page=True)
        page.screenshot(path=str(figures / "workbench-home.png"), full_page=False)

        checker.create_demo()
        checker.assert_no_overflow("desktop_workspace")
        page.screenshot(path=str(out / "desktop-workspace.png"), full_page=True)
        page.screenshot(path=str(figures / "workbench.png"), full_page=False)

        checker.review_first_item()
        page.screenshot(path=str(out / "desktop-review.png"), full_page=True)

        checker.add_capacity()
        report["capacity_after"] = page.inner_text("#capacity-summary")
        page.screenshot(path=str(out / "desktop-capacity.png"), full_page=True)

        report["export_csv_href"] = page.get_attribute("#export-csv", "href")
        report["export_json_href"] = page.get_attribute("#export-json", "href")

        checker.model_batch()
        checker.assert_no_overflow("desktop_model")
        page.screenshot(path=str(out / "desktop-model.png"), full_page=True)
        page.screenshot(path=str(figures / "workbench-model.png"), full_page=False)
        context.close()

        mobile = browser.new_context(
            viewport=MOBILE, device_scale_factor=2, locale="zh-CN", timezone_id="Asia/Shanghai"
        )
        mobile_page = mobile.new_page()
        mobile_page.on(
            "console",
            lambda message: (
                message.type == "error" and report["console_errors"].append(message.text)
            ),
        )
        mobile_page.on("pageerror", lambda error: report["page_errors"].append(str(error)))
        mobile_page.goto(base_url, wait_until="networkidle")
        mobile_page.wait_for_selector("#batch-workspace:not([hidden])", timeout=15000)
        mobile_checker = Checker(mobile_page, report)
        mobile_checker.assert_no_overflow("mobile_workspace")
        mobile_page.screenshot(path=str(out / "mobile-workspace.png"), full_page=True)
        mobile_page.screenshot(path=str(figures / "workbench-mobile.png"), full_page=False)
        mobile.close()
        browser.close()
    assert not report["page_errors"], report["page_errors"]
    assert not report["console_errors"], report["console_errors"]
    assert not report["failed_requests"], report["failed_requests"]
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--out", type=Path, default=Path("artifacts/reviewflow/ui"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures/reviewflow"))
    parser.add_argument(
        "--chromium",
        type=Path,
        help="Explicit Chromium/headless-shell binary if the Playwright default is missing",
    )
    args = parser.parse_args(argv)
    report = run(args.base_url, args.out, args.figures, args.chromium)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
