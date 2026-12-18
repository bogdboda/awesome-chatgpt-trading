#!/usr/bin/env python3
"""
Repo hygiene check for awesome-chatgpt-trading (python3 standard library only).

Fails (exit 1) and lists every problem when it finds:
  * a mention of another AI vendor or its models outside the allowed places
    (NOTICE.md, LICENSE and the single Terminal-Bench comparison line in
    README.md), in file contents or file names
  * the name of an older course repo (an old credit line), anywhere
  * a relative link in a .md file whose target does not exist
  * a link to a dropped translation (ja/, zh-CN/, README.ja*, README.zh*)
  * a link to the original vendor's chat site

Usage, from anywhere:  python3 scripts/check_repo.py [repo_root]
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote

# Words are split so this file does not flag itself.
VENDOR = "clau" + "de"
COMPANY = "anthro" + "pic"
CREDIT_MARKER = "awesome-" + VENDOR + "-trading"          # an older course repo name
BENCH_LINE = VENDOR.capitalize() + " Fable 5.2"           # allowed once, README.md only
CHAT_SITE = VENDOR + ".ai"

EXEMPT_FILES = {"NOTICE.md", "LICENSE"}                   # repo-root attribution files
SKIP_DIRS = {".git", ".tools", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache",
             ".pytest_cache", ".ruff_cache"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz",
              ".woff", ".woff2", ".ttf", ".otf", ".mp4", ".mov", ".parquet", ".pkl"}

VENDOR_RE = re.compile(f"{VENDOR}|{COMPANY}", re.I)
CREDIT_RE = re.compile(re.escape(CREDIT_MARKER), re.I)
CHAT_RE = re.compile(re.escape(CHAT_SITE), re.I)
TRANSLATION_RE = re.compile(r"(?:^|/)(?:ja|zh-CN|zh-cn|zh)(?:/|$)|README\.(?:ja|zh)", re.I)

MD_INLINE_RE = re.compile(r"\]\(\s*<?([^)\s>]+)>?")                     # [text](target) and ![alt](src)
MD_REF_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s|$)")     # [label]: target
HTML_RE = re.compile(r"""\b(?:href|src)\s*=\s*["']([^"']+)["']""", re.I)
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
INLINE_CODE_RE = re.compile(r"`[^`]*`")


def iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for name in sorted(filenames):
            yield Path(dirpath) / name


def read_text(path: Path) -> str | None:
    if path.suffix.lower() in BINARY_EXT:
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def link_targets(text: str):
    """Yield (line_no, target) for every link in a markdown file, skipping code."""
    in_fence = None
    for no, line in enumerate(text.splitlines(), 1):
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(1)[0]
            if in_fence is None:
                in_fence = marker
            elif in_fence == marker:
                in_fence = None
            continue
        if in_fence:
            continue
        clean = INLINE_CODE_RE.sub("", line)
        for rx in (MD_INLINE_RE, HTML_RE):
            for t in rx.findall(clean):
                yield no, t.strip()
        m = MD_REF_RE.match(clean)
        if m:
            yield no, m.group(1).strip()


def snippet(rel: str, no: int, line: str, m: re.Match, width: int = 120) -> str:
    """'file:line: text' with the match kept in view on long lines."""
    line = line.strip()
    start = max(0, line.find(m.group(0)) - width // 3)
    text = line[start:start + width]
    return f"{rel}:{no}: {'...' if start else ''}{text}{'...' if start + width < len(line) else ''}"


def is_external(target: str) -> bool:
    low = target.lower()
    return ("://" in low or low.startswith(("mailto:", "tel:", "data:", "#", "javascript:"))
            or low.startswith("//"))


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]).resolve()
    problems: dict[str, list[str]] = {
        "vendor mention": [],
        "old credit": [],
        "broken relative link": [],
        "translation link": [],
        "vendor chat URL": [],
    }
    scanned = md_files = links_checked = 0
    bench_lines: list[str] = []

    for path in iter_files(root):
        rel = path.relative_to(root).as_posix()
        if VENDOR_RE.search(rel):
            problems["vendor mention"].append(f"{rel}: [file name]")
        text = read_text(path)
        if text is None:
            continue
        scanned += 1
        exempt = rel in EXEMPT_FILES

        for no, line in enumerate(text.splitlines(), 1):
            if m := CHAT_RE.search(line):
                problems["vendor chat URL"].append(snippet(rel, no, line, m))
            if m := CREDIT_RE.search(line):
                problems["old credit"].append(snippet(rel, no, line, m))
            if exempt:
                continue
            if m := VENDOR_RE.search(line):
                # Exact transitive package pins required by aihf.
                if rel == "scripts/cloud/aihf.txt" and re.fullmatch(r"(langchain-)?" + COMPANY + r"==[0-9.]+", line):
                    continue
                if rel == "README.md" and BENCH_LINE in line:
                    bench_lines.append(snippet(rel, no, line, m))
                else:
                    problems["vendor mention"].append(snippet(rel, no, line, m))

        if path.suffix.lower() != ".md":
            continue
        md_files += 1
        for no, target in link_targets(text):
            where = f"{rel}:{no}: {target}"
            if is_external(target):
                low = target.lower()
                if ("github.com/" in low or "githubusercontent.com/" in low) and \
                        TRANSLATION_RE.search(target.split("?")[0].split("#")[0]):
                    problems["translation link"].append(where)
                continue
            links_checked += 1
            clean = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not clean:
                continue
            if TRANSLATION_RE.search(clean):
                problems["translation link"].append(where)
            base = root if clean.startswith("/") else path.parent
            dest = (base / clean.lstrip("/")).resolve()
            try:
                dest.relative_to(root)
            except ValueError:
                problems["broken relative link"].append(where + "  (outside the repo)")
                continue
            if not dest.exists():
                problems["broken relative link"].append(where)

    if len(bench_lines) > 1:
        problems["vendor mention"].extend(
            f"{w}  (Terminal-Bench line allowed once)" for w in bench_lines[1:])

    total = sum(len(v) for v in problems.values())
    for name, items in problems.items():
        if items:
            print(f"\n## {name} ({len(items)})")
            for item in items:
                print(f"  {item}")
    print("\n" + "=" * 60)
    print(f"Scanned {scanned} text files ({md_files} markdown), checked {links_checked} relative links.")
    for name, items in problems.items():
        print(f"  {'FAIL' if items else 'ok  '}  {name}: {len(items)}")
    print(f"Result: {'FAIL' if total else 'PASS'} ({total} problem{'s' if total != 1 else ''})")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
