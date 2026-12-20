"""Builds the SVG cards and README.md for the AmbarGogia05 profile repo.

Run from the repo root:  python3 tools/build.py
Edit the CONTENT section, rerun, commit assets/ and README.md.
The look matches ambargogia.me: paper, serif titles, mono labels, one blue.
"""
import html, math, os, random, textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
W, HALF = 840, 412

# ---------------- CONTENT ----------------
# Same words and order as ambargogia.me.
NAME = "Ambar Gogia"
INTRO = ("I work on machine learning for **speech**, **retrieval** and **vision**, "
         "and I care about making models run fast on small hardware.")
NOW = "Researching query-adaptive sparse neural retrieval."
LINKS = [("ambargogia.me", "https://ambargogia.me"),
         ("LinkedIn", "https://www.linkedin.com/in/ambargogia/")]
GH = "https://github.com/AmbarGogia05/"

# (title, label, text, link or None)
WORK = [
    ("Streaming Hindi-to-English speech translation", "Team project · 2026",
     "Real-time speech-to-speech translation. I built the synthetic disfluent Hindi training data, with fillers, "
     "repetitions and self-corrections, so the model handles speech the way people actually talk.", None),
    ("Real-time detection on edge hardware", "SBILab, IIIT Delhi",
     "A CenterNet-style detector for blood-cell microscopy, taken from training to on-device inference through "
     "graph surgery, batch-norm fusion and INT8 quantization in TensorRT.", None),
]
PROJECTS = [
    ("provgraph", "pre-release",
     "Keeps the reasoning behind research done with an AI agent, so you can later ask why a choice was made or what is still open.", None),
    ("Out-of-core query engine", "Rust",
     "TPC-H on a 64 MB memory budget with external sort and a buffer pool. 2nd in class on disk and CPU.", GH + "Query-Execution-Engine"),
    ("Thermal IR colorization", "PyTorch",
     "2× super-resolution and thermal-to-RGB colorization of satellite imagery, tuned against hallucinated detail.", GH + "IR_Colorization_BAH2026"),
    ("Sparse retrieval engine", "Python",
     "BM25 and custom scorers from scratch, tuned on an nDCG@10 leaderboard.", GH + "Sparse-Retrieval-Engine"),
    ("Out-of-order CPU simulator", "C++",
     "Tomasulo pipeline with register renaming, a reorder buffer and precise exceptions.", GH + "Out-Of-Order-Processor-Simulator"),
]
# -----------------------------------------

SERIF = "'Source Serif 4','Source Serif Pro',Charter,Georgia,'Times New Roman',serif"
SANS = "'IBM Plex Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "'IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"

STYLE = f"""<style>
  .cut{{fill:#ffffff}} .ink{{fill:#171a1d}} .ink2{{fill:#565b60}} .ink3{{fill:#8b8f92}}
  .rule{{stroke:#d8d4c9}} .soft{{stroke:#c9c5ba}} .blue{{fill:#315ddb}} .sblue{{stroke:#315ddb}} .wash{{fill:#e4eafc}}
  .g1{{fill:#e9e6dc}} .g2{{fill:#d3cfc2}} .g3{{fill:#b2ada0}} .g4{{fill:#8b8f92}}
  .serif{{font-family:{SERIF}}} .sans{{font-family:{SANS}}} .mono{{font-family:{MONO}}}
  @media (prefers-color-scheme: dark){{
    .cut{{fill:#0d1117}} .ink{{fill:#ece9e1}} .ink2{{fill:#b0b4b7}} .ink3{{fill:#858b90}}
    .rule{{stroke:#30363d}} .soft{{stroke:#3a4046}} .blue{{fill:#83a6ff}} .sblue{{stroke:#83a6ff}} .wash{{fill:#202b49}}
    .g1{{fill:#1e2226}} .g2{{fill:#2b3035}} .g3{{fill:#444b52}} .g4{{fill:#69717a}}
  }}
</style>"""

def esc(s): return html.escape(s, quote=True)

def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-label="{esc(title)}"><title>{esc(title)}</title>{STYLE}'
            f'{body}</svg>')

def text(x, y, s, cls, font, size, weight=400, anchor="start", ls=0):
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    l = f' letter-spacing="{ls}"' if ls else ""
    return f'<text x="{x}" y="{y}" class="{cls} {font}" font-size="{size}" font-weight="{weight}"{a}{l}>{esc(s)}</text>'

def para(x, y, s, width, lh, cls, font, size, weight=400):
    ls = textwrap.wrap(s, width)
    return "".join(text(x, y + i * lh, ln, cls, font, size, weight) for i, ln in enumerate(ls)), len(ls)

def label(x, y, s):
    return text(x, y, s.upper(), "ink3", "mono", 11, 500, ls=1.2)

def write(name, content):
    with open(os.path.join(ASSETS, name), "w") as f:
        f.write(content)

# ---------- the loss surface, shared with the website ----------
def f(u, v):
    return (0.9 * (u * u + v * v * 0.6)
            - 1.1 * math.exp(-((u - 0.45) ** 2 + (v + 0.2) ** 2) / 0.08)
            - 0.8 * math.exp(-((u + 0.5) ** 2 + (v - 0.35) ** 2) / 0.06)
            + 0.12 * math.sin(3 * u + 1) * math.cos(4 * v))

def contour_fig(x0, y0, w, h):
    st = 5
    cols, rows = int(w / st) + 1, int(h / st) + 1
    U = lambda px: px / w * 2 - 1
    V = lambda py: (py / h * 2 - 1) * (h / w)
    F = [[f(U(i * st), V(j * st)) for i in range(cols)] for j in range(rows)]
    out = []
    L = -1.1
    while L < 1.2:
        segs = []
        for j in range(rows - 1):
            for i in range(cols - 1):
                a, b, c, d = F[j][i], F[j][i + 1], F[j + 1][i + 1], F[j + 1][i]
                X, Y = i * st, j * st
                pts = []
                for p, q, x1, y1, x2, y2 in ((a, b, X, Y, X + st, Y), (b, c, X + st, Y, X + st, Y + st),
                                             (c, d, X + st, Y + st, X, Y + st), (d, a, X, Y + st, X, Y)):
                    if (p < L) != (q < L):
                        t = (L - p) / (q - p)
                        pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
                for k in range(0, len(pts) - 1, 2):
                    segs.append(f"M{x0+pts[k][0]:.1f} {y0+pts[k][1]:.1f}L{x0+pts[k+1][0]:.1f} {y0+pts[k+1][1]:.1f}")
        if segs:
            op = 0.9 if L < -0.3 else 0.55
            out.append(f'<path class="soft" fill="none" stroke-width="0.9" opacity="{op}" d="{"".join(segs)}"/>')
        L += 0.11
    # two descent paths with momentum
    for su, sv in ((-0.85, -0.28), (0.88, 0.22)):
        u, v, vu, vv = su, sv, 0.0, 0.0
        pts = []
        for _ in range(420):
            h_ = 1e-3
            gu = (f(u + h_, v) - f(u - h_, v)) / (2 * h_)
            gv = (f(u, v + h_) - f(u, v - h_)) / (2 * h_)
            vu = 0.9 * vu - 0.004 * gu; vv = 0.9 * vv - 0.004 * gv
            u += vu; v += vv
            pts.append((x0 + (u + 1) / 2 * w, y0 + (v / (h / w) + 1) / 2 * h))
        d = "M" + "L".join(f"{p[0]:.1f} {p[1]:.1f}" for p in pts)
        out.append(f'<path class="sblue" fill="none" stroke-width="1.6" d="{d}"/>')
        out.append(f'<circle class="blue" cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3.6"/>')
        out.append(f'<circle class="sblue" fill="none" cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="8" stroke-width="1.2"/>')
        out.append(f'<circle class="blue" cx="{pts[0][0]:.1f}" cy="{pts[0][1]:.1f}" r="2.4" opacity="0.6"/>')
    mask = (f'<linearGradient id="fx" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stop-color="#fff" stop-opacity="0"/>'
            f'<stop offset="0.22" stop-color="#fff"/><stop offset="0.85" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>'
            f'<linearGradient id="fy" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/>'
            f'<stop offset="0.15" stop-color="#fff"/><stop offset="0.85" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>'
            f'<mask id="my"><rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="url(#fy)"/></mask>'
            f'<mask id="mx"><rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="url(#fx)"/></mask>')
    return f'<defs>{mask}</defs><g mask="url(#mx)"><g mask="url(#my)">' + "".join(out) + "</g></g>"

def hero():
    # Only the name and the plot live in the image, so the text below stays readable on phones.
    h = 200
    body = contour_fig(380, 0, 460, h)
    body += '<path class="blue" d="M8 62h30l-15 29z"/><path class="cut" d="M15.5 68h15l-7.5 14.6z"/>'
    body += text(4, 160, NAME, "ink", "serif", 64, 600, ls=-1)
    write("hero.svg", svg(W, h, body, NAME))

def entry(title, tag, body, link):
    # Labels are code spans: <sub> text hangs below the line on GitHub.
    head = f"**[{title}]({link})**" if link else f"**{title}**"
    tag = tag.replace(" ", "\u00a0")  # keep a label on one line on phones
    return [f"{head} &nbsp;`{tag}`<br>{body}", ""]

def readme():
    md = [f'<a href="https://ambargogia.me"><img src="assets/hero.svg" width="100%" alt="{esc(NAME)}"></a>', "",
          INTRO, "", " &nbsp;·&nbsp; ".join(f"[{l}]({u})" for l, u in LINKS), "",
          "### Now", "", NOW, "", "### Selected work", ""]
    for e in WORK:
        md += entry(*e)
    md += ["### Projects", ""]
    for e in PROJECTS:
        md += entry(*e)
    with open(os.path.join(ROOT, "README.md"), "w") as fh:
        fh.write("\n".join(md))

if __name__ == "__main__":
    os.makedirs(ASSETS, exist_ok=True)
    for old in os.listdir(ASSETS):
        if old.endswith(".svg"):
            os.remove(os.path.join(ASSETS, old))
    hero(); readme()
    print("built", sorted(os.listdir(ASSETS)))
