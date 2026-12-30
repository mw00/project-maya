"""Optional GPU-free browser check for local Mermaid integration.

Run: python -m pip install playwright && python -m playwright install chromium
     python -m unittest serve.test_mermaid_browser
Set MAYA_TEST_CHROMIUM to an existing Chromium executable instead if desired.
"""
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import threading
import unittest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

WEB = Path(__file__).resolve().parent / "web"
HARNESS = """<!doctype html><html data-theme="dark"><meta charset="utf-8">
<link rel="stylesheet" href="web/tokens.css"><link rel="stylesheet" href="web/components.css">
<main id="answer" class="prose"></main><script type="module">
import {markdown, patchHtml, onCodeClick} from "./web/md.js";
const el = document.querySelector("#answer");
window.paint = text => patchHtml(el, markdown(text));
el.addEventListener("click", onCodeClick);
</script></html>"""

DIAGRAMS = {
    "flowchart": "flowchart TD\nA[Talos2] --> B[Maya]\nB --> C[Local model]",
    "sequence": "sequenceDiagram\nparticipant Kai\nparticipant Maya\nKai->>Maya: Prompt\nMaya-->>Kai: Answer",
    "architecture": "architecture-beta\n group api(cloud)[API]\n service server(server)[Model] in api\n"
                    " service db(database)[Storage] in api\n server:R -- L:db",
    "sankey": "sankey-beta\nRAM,GPU,10\nSSD,RAM,5\nGPU,Output,10",
}


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body = HARNESS.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def log_message(self, *args):
        pass


@unittest.skipUnless(sync_playwright, "optional browser test requires Playwright")
class MermaidBrowser(unittest.TestCase):
    def test_local_diagrams_and_exports(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(WEB.parent)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/"
        with sync_playwright() as pw:
            executable = os.environ.get("MAYA_TEST_CHROMIUM")
            browser = pw.chromium.launch(**({"executable_path": executable} if executable else {}))
            try:
                page = browser.new_page(accept_downloads=True)
                external = []
                def reject_external(route):
                    if route.request.url.startswith(url):
                        route.continue_()
                    else:
                        external.append(route.request.url)
                        route.abort()
                page.route("**/*", reject_external)
                page.goto(url)
                page.wait_for_function("typeof window.paint === 'function'")
                def paint(text):
                    page.evaluate("text => window.paint(text)", text)
                def fence(source):
                    return "```mermaid\n" + source + "\n```"
                # No rendering before the closing fence. Ordinary code choices unchanged.
                paint("```mermaid\n" + DIAGRAMS["flowchart"])
                self.assertEqual(page.locator("[data-mermaid-action]").count(), 0)
                self.assertEqual(page.locator("iframe").count(), 0)
                paint("```python\nprint(1)\n```")
                self.assertEqual(page.locator("[data-code-copy]").count(), 1)
                self.assertEqual(page.locator("[data-mermaid-action]").count(), 0)
                for name, source in DIAGRAMS.items():
                    with self.subTest(name=name):
                        paint(fence(source))
                        page.locator(".mermaid__image").wait_for(state="visible")
                        self.assertGreater(page.locator(".mermaid__image").evaluate("(img) => img.naturalWidth"), 0)
                        self.assertEqual(page.locator("pre").is_visible(), False)
                        page.get_by_role("button", name="Show Mermaid source").click()
                        self.assertEqual(page.locator("pre code").inner_text(), source)
                        paint(fence(source) + "\nMore streamed text.")
                        self.assertTrue(page.locator("pre").is_visible())  # keep the reader's choice
                        page.get_by_role("button", name="Show Mermaid diagram").click()
                        for fmt in ("SVG", "PNG"):
                            with page.expect_download() as downloaded:
                                page.get_by_role("button", name=f"Export {fmt}").click()
                            path = downloaded.value.path()
                            data = path.read_bytes()
                            self.assertEqual(downloaded.value.suggested_filename, "maya-diagram." + fmt.lower())
                            if fmt == "SVG":
                                self.assertIn(b"<svg", data[:200])
                            else:
                                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
                # Several diagrams in one streamed answer, and the light theme.
                page.evaluate("document.documentElement.dataset.theme = 'light'")
                paint(fence(DIAGRAMS["flowchart"]) + "\n\n" + fence(DIAGRAMS["sequence"]))
                page.wait_for_function("document.querySelectorAll('.mermaid__image:not([hidden])').length === 2")
                self.assertEqual(page.locator(".mermaid__image[data-diagram-theme=light]").count(), 2)
                # Malformed and potentially unsafe configuration falls back to escaped source.
                for source in ("not a Mermaid diagram", '%%{init: {"securityLevel":"loose"}}%%\nflowchart TD\nA-->B',
                               "---\nconfig:\n  securityLevel: loose\n---\nflowchart TD\nA-->B"):
                    paint(fence(source))
                    page.wait_for_function("document.querySelector('.mermaid__status').textContent.includes('unavailable')")
                    self.assertTrue(page.locator("pre").is_visible())
                    self.assertTrue(page.get_by_role("button", name="Export SVG").is_disabled())
                    self.assertEqual(page.locator("pre code").inner_text(), source)
                self.assertEqual(external, [])
            finally:
                browser.close()
