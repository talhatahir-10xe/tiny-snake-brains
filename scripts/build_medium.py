"""Build a Medium-ready copy of blog/post.md.

Medium can't show SVG images or tables, so this version uses PNG figures and turns each
table into an image. All links and images point at the live site, so the page can be
imported into Medium (medium.com/p/import) or opened in a browser and copied into the editor.

    python3 scripts/build_medium.py      # needs google-chrome for the table images

Writes site/medium.html, blog/medium.md and site/assets/medium/*.
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
POST = ROOT / "blog" / "post.md"
OUT_DIR = ROOT / "site" / "assets" / "medium"
SITE = "https://talhatahir-10xe.github.io/tiny-snake-brains/"
REPO = "https://github.com/talhatahir-10xe/tiny-snake-brains"

TABLE_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="file://{root}/site/assets/style.css">
<link rel="stylesheet" href="file://{root}/site/assets/blog.css">
<style>body{{background:#fff;margin:0}} .post{{padding:12px 16px;max-width:none;width:max-content}}
.post table{{margin:0;font-size:15px}}</style></head>
<body><div class="post">{table}</div></body></html>"""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="canonical" href="{site}blog.html">
<style>body{{font-family:Georgia,serif;max-width:720px;margin:40px auto;padding:0 16px;line-height:1.6;color:#222}}
img{{max-width:100%}} figcaption{{color:#666;font-size:14px;text-align:center}}
pre{{background:#f4f4f4;padding:12px;overflow-x:auto}}</style>
</head><body>
<p style="color:#888;font-size:14px">Medium version. Import it at medium.com/p/import, or select all on this page and paste it into a new Medium story.</p>
{body}
</body></html>
"""


def render_table(table_md, path, tmp):
    html = markdown.markdown(table_md, extensions=["tables"])
    page = Path(tmp) / "t.html"
    page.write_text(TABLE_PAGE.format(root=ROOT, table=html))
    shot = Path(tmp) / "t.png"
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-first-run",
                    f"--user-data-dir={tmp}/prof", "--force-device-scale-factor=2", "--window-size=1100,900",
                    "--hide-scrollbars", "--allow-file-access-from-files", f"--screenshot={shot}",
                    f"file://{page}"], check=True, capture_output=True, timeout=90)
    im = Image.open(shot).convert("RGB")
    a = np.asarray(im).astype(int)
    ink = np.where((255 - a).sum(2) > 12)
    y0, y1, x0, x1 = ink[0].min(), ink[0].max(), ink[1].min(), ink[1].max()
    pad = 20
    im.crop((max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, im.width), min(y1 + pad, im.height))).save(path)


def main():
    md = re.sub(r"<!--.*?-->\n?", "", POST.read_text(), flags=re.S)
    title = re.search(r"^# (.+)$", md, re.M).group(1)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    # figures: SVG -> the PNG next to it; GIFs as they are
    def fig(m):
        alt, name = m.group(1), m.group(2)
        src = ROOT / "figures" / (name[:-4] + ".png" if name.endswith(".svg") else name)
        shutil.copy(src, OUT_DIR / src.name)
        return f"![{alt}]({SITE}assets/medium/{src.name})"
    md = re.sub(r"!\[([^\]]*)\]\(\.\./figures/([^)]+)\)", fig, md)

    # tables -> images (Medium has no tables)
    lines, out, k = md.split("\n"), [], 0
    with tempfile.TemporaryDirectory() as tmp:
        i = 0
        while i < len(lines):
            if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-| :]+\|$", lines[i + 1]):
                j = i
                while j < len(lines) and lines[j].startswith("|"):
                    j += 1
                k += 1
                name = f"table_{k}.png"
                render_table("\n".join(lines[i:j]), OUT_DIR / name, tmp)
                header = ", ".join(c.strip() for c in lines[i].strip("|").split("|") if c.strip())
                out.append(f"![Table: {header}]({SITE}assets/medium/{name})")
                i = j
            else:
                out.append(lines[i])
                i += 1
    md = "\n".join(out)

    md = md.replace("](index.html)", f"]({SITE})")
    md = md.replace("](../results/", f"]({REPO}/blob/main/results/")
    md += (f"\n\n---\n\n*Play against the models at [{SITE.rstrip('/')}]({SITE}). "
           f"Code, data and every figure: [{REPO.replace('https://', '')}]({REPO}).*\n")
    (ROOT / "blog" / "medium.md").write_text(md)

    body = markdown.markdown(md, extensions=["fenced_code"])
    # image followed by an italic caption paragraph -> <figure> with <figcaption> (Medium keeps these)
    body = re.sub(r"<p>(<img [^>]+>)</p>\s*<p><em>(.*?)</em></p>",
                  r"<figure>\1<figcaption>\2</figcaption></figure>", body, flags=re.S)
    body = re.sub(r"<p>(<img [^>]+>)</p>", r"<figure>\1</figure>", body)
    (ROOT / "site" / "medium.html").write_text(PAGE.format(title=title, site=SITE, body=body))
    print(f"wrote site/medium.html and blog/medium.md ({k} tables as images)")


if __name__ == "__main__":
    main()
