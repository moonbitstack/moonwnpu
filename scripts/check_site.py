#!/usr/bin/env python3
# Copyright 2026 Leo Cheng
# SPDX-License-Identifier: Apache-2.0
"""Check the site as a set of rules rather than by eye.

The pages are hand-written art direction, so the things that keep them honest
are mechanical: the language and theme hooks every page must carry, the rules
that keep the surface from decaying into ordinary boxes (no rounded corners, no
browser scrollbars, no stray colour bars), the absence of emoji where a word
belongs, the live bench hooks, and a reference page that really lists every
public declaration.
"""

from __future__ import annotations

import html
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = ["index.html", "guide.html", "lab.html", "api.html"]
STYLES = ["silicon.css", "wafer.css", "pages.css"]
BENCH_PAGES = ["index.html", "lab.html"]

EMOJI = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff\u2b00-\u2bff\ufe0f]"
)
RADIUS = re.compile(r"border-radius\s*:\s*([^;}]+)")
SCROLLBAR = re.compile(r"scrollbar-(?:width|color)\s*:")

failures: list[str] = []


def fail(message: str) -> None:
    failures.append(message)


def read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def supports_block(text: str, marker: str) -> tuple[int, int]:
    start = text.find(marker)
    if start < 0:
        return (-1, -1)
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return (start, index + 1)
    return (start, len(text))


def check_pages() -> None:
    for name in PAGES:
        path = DOCS / name
        if not path.is_file():
            fail(f"docs/{name} is missing")
            continue
        text = read(path)
        if "<!doctype html>" not in text:
            fail(f"docs/{name}: no doctype")
        if '<html lang="en">' not in text:
            fail(f"docs/{name}: the document language must start as English")
        if 'name="viewport"' not in text:
            fail(f"docs/{name}: no viewport meta")
        if 'rel="icon"' not in text or "./assets/logo.svg" not in text:
            fail(f"docs/{name}: the mark is not used as the favicon")
        for style in STYLES:
            if f"./styles/{style}" not in text:
                fail(f"docs/{name}: stylesheet {style} is not linked")
        if "./scripts/wafer.js" not in text:
            fail(f"docs/{name}: the site script is not loaded")
        if name in BENCH_PAGES and "./scripts/lab.js" not in text:
            fail(f"docs/{name}: the bench script is not loaded")
        if 'id="lang-toggle"' not in text or 'id="q-theme-trigger"' not in text:
            fail(f"docs/{name}: the language or material control is missing")
        if 'id="quarry-menu"' not in text or 'id="q-tz"' not in text:
            fail(f"docs/{name}: the theme drawer or the timezone selector is missing")
        for target in ("./", "./guide.html", "./lab.html", "./api.html"):
            if f'href="{target}"' not in text:
                fail(f"docs/{name}: navigation is missing {target}")
        if "github.com/moonbitstack/moonwnpu" not in text:
            fail(f"docs/{name}: no way back to the repository")
        if "style=" in text:
            fail(f"docs/{name}: inline styles belong in the stylesheets")
        if EMOJI.search(text):
            fail(f"docs/{name}: emoji are not part of this type system")
        if name in BENCH_PAGES:
            if "lab-root" not in text:
                fail(f"docs/{name}: the live bench root is missing")
            for role in ("descriptor", "binding", "trace"):
                if f'data-role="{role}"' not in text:
                    fail(f"docs/{name}: the bench is missing the {role} readout")
        if name == "guide.html" and "./engine/moonwnpu.js" in text:
            fail("docs/guide.html: the guide does not run the browser engine")


def check_styles() -> None:
    for name in STYLES:
        path = DOCS / "styles" / name
        if not path.is_file():
            fail(f"docs/styles/{name} is missing")
            continue
        text = read(path)
        if EMOJI.search(text):
            fail(f"docs/styles/{name}: emoji in a stylesheet")
        for value in RADIUS.findall(text):
            if value.strip() not in ("0", "0 !important"):
                fail(f"docs/styles/{name}: rounded corners are not part of the material ({value.strip()})")
        span = supports_block(text, "@supports not selector(::-webkit-scrollbar)")
        for match in SCROLLBAR.finditer(text):
            if not (span[0] <= match.start() < span[1]):
                fail(f"docs/styles/{name}: standard scrollbar properties outside the fallback block")
                break
        if "border-left:" in text or "border-top:" in text:
            fail(f"docs/styles/{name}: a single-sided colour bar is not how this site divides space")

    joined = "\n".join(read(DOCS / "styles" / name) for name in STYLES)
    if "@media (width <= 390px)" not in joined:
        fail("docs/styles: the narrow-phone breakpoint is missing")
    if "@media (width <= 860px)" not in joined:
        fail("docs/styles: the single-column breakpoint is missing")

    silicon = read(DOCS / "styles" / "silicon.css")
    if "font-variant-ligatures: no-contextual" not in silicon:
        fail("docs/styles/silicon.css: code ligatures are not disabled")
    if "user-select: none" not in silicon:
        fail("docs/styles/silicon.css: the page is still selectable")
    if not re.search(r"pre,\s*code[^{]*\{[^}]*user-select:\s*text", silicon):
        fail("docs/styles/silicon.css: code cannot be selected even where it should be")
    if "prefers-reduced-motion" not in read(DOCS / "styles" / "pages.css"):
        fail("docs/styles/pages.css: motion is not reduced politely")


def check_mark() -> None:
    """Both marks obey the same rules: no plate, real curves, several silicon values."""
    texts = {}
    for name in ("logo.svg", "logo-etched.svg"):
        path = DOCS / "assets" / name
        if not path.is_file():
            fail(f"docs/assets/{name} is missing")
            return
        text = read(path)
        texts[name] = text
        try:
            ET.fromstring(text)
        except ET.ParseError as error:
            fail(f"docs/assets/{name} is not well-formed: {error}")
            return
        if 'xmlns="http://www.w3.org/2000/svg"' not in text:
            fail(f"docs/assets/{name}: no xmlns, so it will not render as an image")
        if 'viewBox="5 21 120 100"' not in text:
            fail(f"docs/assets/{name}: the mark no longer shares the twin plate box")
        if not re.search(r'<path[^>]*d="[^"]*C[^"]*"', text):
            fail(f"docs/assets/{name}: the mark is not drawn with smooth cubic curves")
        if text.count(" C") < 6:
            fail(f"docs/assets/{name}: the ribbon needs more continuous curve segments")
        for tag in re.findall(r"<rect[^>]*>", text):
            if 'mask="url(#' not in tag:
                fail(f"docs/assets/{name}: a plate behind the mark is not this mark")
        planes = {colour.lower() for colour in re.findall(r'(?:stroke|fill|stop-color)="(#[0-9a-fA-F]{6})"', text)}
        if len(planes) < 4:
            fail(f"docs/assets/{name}: {len(planes)} silicon value(s); a cast ribbon needs outline, lip, face and glow")

    if texts["logo.svg"] == texts["logo-etched.svg"]:
        fail("docs/assets/logo-etched.svg: the etched variant is a copy of the plain mark, so one in five is a lie")
    if "logo-etched.svg" not in read(DOCS / "scripts" / "wafer.js"):
        fail("docs/scripts/wafer.js: the etched variant exists but nothing ever shows it")
    if "Math.random() < 0.2" not in read(DOCS / "scripts" / "wafer.js"):
        fail("docs/scripts/wafer.js: the etched variant is not rolled one visit in five")
    readme = read(ROOT / "README.md")
    if "docs/assets/logo.svg" not in readme:
        fail("README.md: the mark is not shown")
    for target in (
        "https://moonbitstack.github.io/moonwnpu/",
        "https://moonbitstack.github.io/moonwnpu/guide.html",
        "https://moonbitstack.github.io/moonwnpu/api.html",
        "https://mooncakes.io/docs/moonbitstack/moonwnpu",
    ):
        if target not in readme:
            fail(f"README.md: missing entry link {target}")
    lab_js = read(DOCS / "scripts" / "lab.js")
    if "../engine/moonwnpu.js" not in lab_js or "run_lab" not in lab_js:
        fail("docs/scripts/lab.js: the bench does not import the compiled library")


def check_reference() -> None:
    """Every public declaration of every package has to be on the reference page."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_api  # noqa: E402  (the generator owns the parsing rules)

    page = read(DOCS / "api.html")
    packages = 0
    declarations = 0
    for mbti in sorted((ROOT / "src").rglob("pkg.generated.mbti")):
        rel = mbti.parent.relative_to(ROOT / "src").as_posix()
        if "examples" in rel.split("/") or "internal" in rel.split("/"):
            continue
        packages += 1
        for entry in gen_api.parse_mbti(mbti):
            declarations += 1
            first = html.escape(entry["lines"][0], quote=False)
            if first not in page:
                fail(f"docs/api.html: {rel} declares `{entry['lines'][0][:60]}` but the page omits it")
    if f"{declarations} declarations" not in page:
        fail(f"docs/api.html: the header does not report the {declarations} declarations it lists")
    if f"{packages} packages" not in page:
        fail(f"docs/api.html: the header does not report the {packages} packages it lists")
    print(f"reference: {packages} packages, {declarations} declarations")


def check_workflows() -> None:
    docs = read(ROOT / ".github" / "workflows" / "docs.yml")
    for needle in ("scripts/gen_api.py", "scripts/check_snippets.py", "scripts/check_site.py", "docs/engine/moonwnpu.js"):
        if needle not in docs:
            fail(f".github/workflows/docs.yml: missing {needle}")
    ci = read(ROOT / ".github" / "workflows" / "ci.yml")
    if "scripts/check_site.py" not in ci:
        fail(".github/workflows/ci.yml: the site rules are not checked")
    if "scripts/gen_api.py" not in ci:
        fail(".github/workflows/ci.yml: the generated reference is not checked")


def main() -> int:
    check_pages()
    check_styles()
    check_mark()
    check_reference()
    check_workflows()
    if failures:
        for message in failures:
            print(f"site: {message}", file=sys.stderr)
        return 1
    print("site: pages, material, mark and reference all hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
