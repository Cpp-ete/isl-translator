"""Render a saved terminal log as a terminal-style PNG (for the Lab 10 record).

    python tests/lab10_textshot.py docs/lab10/logs/pytest.txt docs/lab10/screenshots/a_pytest.png "pytest" [--tail 25]

The text is the unmodified command output saved by the test run; only the last --tail lines are shown.
"""
import argparse
import html
from pathlib import Path

from playwright.sync_api import sync_playwright


def render(text: str, png: Path, title: str, width: int = 1100) -> None:
    page_html = f"""<!doctype html><meta charset="utf-8"><style>
      body{{margin:0;background:#1e1e1e;font:13px/1.45 Consolas,'Cascadia Mono',monospace;color:#d4d4d4}}
      .bar{{background:#2d2d2d;color:#bbb;padding:6px 12px;font:12px system-ui}}
      pre{{margin:0;padding:12px 14px;white-space:pre-wrap;word-break:break-all}}
      .ok{{color:#6ad36a}} .bad{{color:#f26d6d}}</style>
      <div class="bar">{html.escape(title)}</div><pre>{colour(html.escape(text))}</pre>"""
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": width, "height": 200})
        page.set_content(page_html)
        page.screenshot(path=str(png), full_page=True)
        b.close()


def colour(t: str) -> str:
    out = []
    for line in t.splitlines():
        low = line.lower()
        if "fail" in low and not any(z in low for z in ("0 failed", "fail 0", "failed: 0")):
            line = f'<span class="bad">{line}</span>'
        elif any(k in low for k in ("passed", "pass ", "✔", "ℹ pass", "checks passed", "no known vulnerabilities", "all checks passed")):
            line = f'<span class="ok">{line}</span>'
        out.append(line)
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("png", type=Path)
    ap.add_argument("title")
    ap.add_argument("--tail", type=int, default=25)
    a = ap.parse_args()
    lines = a.log.read_text(encoding="utf-8", errors="replace").splitlines()
    a.png.parent.mkdir(parents=True, exist_ok=True)
    render("\n".join(lines[-a.tail:]), a.png, a.title)
