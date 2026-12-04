"""Render local README Markdown in Chromium; check loading and overflow, not subjective aesthetics.

Requires mistune and playwright only for this optional manual documentation check.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    import mistune
    from bs4 import BeautifulSoup
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts/readme-browser-qa"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    markdown = mistune.create_markdown(plugins=["table"])
    results = []
    css = """*{box-sizing:border-box}body{font-family:Arial,'Microsoft YaHei',sans-serif;color:#243746;line-height:1.6;margin:0;background:#f5f6f5}article{max-width:1012px;padding:38px 42px;margin:auto;background:white}img{max-width:100%;height:auto}h1,h2,h3{line-height:1.3;color:#17354d}h2{border-bottom:1px solid #d9e1e5;padding-bottom:8px;margin-top:32px}a{color:#007c72}pre{background:#f4f7f8;padding:16px;border-radius:6px;overflow:auto}code{font-family:Consolas,monospace}table{border-collapse:collapse;display:block;overflow:auto;max-width:100%;font-size:14px}th,td{border:1px solid #d9e1e5;padding:8px 12px}th{background:#f1f5f5}blockquote{margin:20px 0;padding:8px 18px;border-left:4px solid #c6d9d7;color:#546672}@media(max-width:600px){article{padding:20px 16px}h1{font-size:27px}body{font-size:15px}}"""
    with sync_playwright() as pw:
        options = {"headless": True}
        if args.browser:
            options["executable_path"] = str(args.browser)
        browser = pw.chromium.launch(**options)
        for filename in [
            "README.md",
            "README.zh-CN.md",
            "docs/REVIEWFLOW.md",
            "docs/REVIEWFLOW.zh-CN.md",
            "docs/RESEARCH.md",
            "docs/RESEARCH.zh-CN.md",
        ]:
            soup = BeautifulSoup(
                markdown((ROOT / filename).read_text(encoding="utf-8")), "html.parser"
            )
            local_images = []
            for image in soup.find_all("img"):
                path = image.get("src", "")
                if path.startswith("http"):
                    image.decompose()  # Remote badges are not needed to check local evidence figures.
                    continue
                source = ROOT / path
                if not source.is_file() or not image.get("alt"):
                    raise AssertionError(f"Invalid image in {filename}: {path}")
                mime = "image/svg+xml" if source.suffix == ".svg" else "image/png"
                image["src"] = (
                    f"data:{mime};base64," + base64.b64encode(source.read_bytes()).decode()
                )
                local_images.append(path)
            assert len(local_images) == 6, local_images
            html = (
                '<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>'
                + css
                + "</style><article>"
                + str(soup)
                + "</article></html>"
            )
            (args.out / (filename + ".html")).write_text(html, encoding="utf-8")
            for size, width, height in [("desktop", 1440, 1000), ("mobile", 390, 844)]:
                page = browser.new_page(viewport={"width": width, "height": height})
                page.set_content(html, wait_until="load")
                dimensions = page.evaluate(
                    '({width:innerWidth,content:document.documentElement.scrollWidth,images:[...document.images].every(i=>i.complete&&i.naturalWidth>0),headings:[...document.querySelectorAll("h2")].map(x=>x.textContent)})'
                )
                assert dimensions["content"] <= dimensions["width"] + 1, dimensions
                assert dimensions["images"], filename
                assert len(page.locator("img").all()) == len(local_images)
                page.screenshot(path=str(args.out / f"{filename}-{size}.png"), full_page=True)
                results.append(
                    {
                        "readme": filename,
                        "viewport": size,
                        "passed": True,
                        "local_images": local_images,
                        "dimensions": dimensions,
                    }
                )
                page.close()
        browser.close()
    (args.out / "result.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
