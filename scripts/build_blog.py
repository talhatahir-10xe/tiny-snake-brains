"""Turn blog/post.md into site/blog.html and copy the figures it uses into site/assets/fig/.

    python3 scripts/build_blog.py
"""
import re
import shutil
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
POST = ROOT / "blog" / "post.md"
OUT = ROOT / "site" / "blog.html"
FIG_OUT = ROOT / "site" / "assets" / "fig"

TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<link rel="stylesheet" href="assets/style.css">
<link rel="stylesheet" href="assets/blog.css">
</head>
<body>
<header class="top"><div class="wrap">
  <div class="brand"><h1><a href="index.html" class="home">Tiny Snake Brains</a></h1></div>
  <nav><a href="index.html">Play against the AI</a> <a href="https://medium.com/@talhatahir_77835/124-bytes-that-win-at-snake-e7ddf54fee7c">Read on Medium</a> <a href="https://github.com/talhatahir-10xe/tiny-snake-brains">Code on GitHub</a></nav>
</div></header>
<main class="wrap post">
{body}
</main>
<footer class="wrap foot">Made by Talha Tahir · <a href="https://github.com/talhatahir-10xe/tiny-snake-brains">source</a> · MIT license</footer>
</body>
</html>
"""


def main():
    md = re.sub(r"<!--.*?-->\n?", "", POST.read_text(), flags=re.S)   # authoring notes stay out of the page
    title = re.search(r"^# (.+)$", md, re.M).group(1)
    first_para = next(p for p in md.split("\n\n") if p and not p.startswith(("#", "!", ">", "<")))
    desc = re.sub(r"[*_`\[\]]|\(http[^)]*\)", "", first_para)[:200].replace('"', "'")
    # Figures: ../figures/X.svg -> assets/fig/X.svg (copied)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ref in set(re.findall(r"\(\.\./figures/([^)]+)\)", md)):
        src = ROOT / "figures" / ref
        if src.exists():
            shutil.copy(src, FIG_OUT / ref)
        else:
            print("missing figure:", ref)
    md = md.replace("](../figures/", "](assets/fig/")
    md = md.replace("](../site/", "](")
    md = md.replace("](../results/", "](https://github.com/talhatahir-10xe/tiny-snake-brains/blob/main/results/")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "attr_list"])
    # a paragraph that is *only* italics is a figure caption (CSS :only-child ignores text, so mark it here)
    body = re.sub(r"<p><em>(.*?)</em></p>", r'<p class="caption">\1</p>', body, flags=re.S)
    html = TEMPLATE.format(title=title, desc=desc, body=body)
    # cache-bust the stylesheets so a republished post never shows with old CSS
    import hashlib
    for css in ("style.css", "blog.css"):
        v = hashlib.md5((ROOT / "site" / "assets" / css).read_bytes()).hexdigest()[:8]
        html = html.replace(f'href="assets/{css}"', f'href="assets/{css}?v={v}"')
    OUT.write_text(html)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
