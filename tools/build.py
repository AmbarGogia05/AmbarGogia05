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
NAME = "Ambar Gogia"
TAGLINE = "Machine learning for speech, retrieval and vision, with a bias toward models that run fast on small hardware."
WHERE = "COMPUTER SCIENCE · IIT DELHI"
NOW = "Researching query-adaptive sparse neural retrieval."
LINKS = [("ambargogia.me", "https://ambargogia.me"),
         ("LinkedIn", "https://www.linkedin.com/in/ambargogia/")]

# (file, title, meta, abstract, figure, link or None)
ML_WORK = [
    ("s2st", "Streaming Hindi-to-English speech translation", "Team project · 2026",
     "Real-time speech-to-speech translation. I built the synthetic disfluent Hindi training data: fillers, repetitions and self-corrections.",
     "wave", None),
    ("edge", "Real-time detection on edge hardware", "SBILab, IIIT Delhi",
     "A CenterNet-style detector for blood-cell microscopy, taken to on-device inference with graph surgery, batch-norm fusion and INT8 TensorRT.",
     "boxes", None),
    ("irc", "Thermal IR colorization", "Bharatiya Antariksh Hackathon",
     "2x super-resolution and thermal-to-RGB colorization of satellite imagery, tuned against hallucinated detail.",
     "superres", "https://github.com/AmbarGogia05/IR_Colorization_BAH2026"),
    ("sre", "Sparse retrieval engine", "Information retrieval",
     "BM25 and custom scorers from scratch, tuned on an nDCG@10 leaderboard.",
     "sparse", "https://github.com/AmbarGogia05/Sparse-Retrieval-Engine"),
]

SYSTEMS = [
    ("pg", "provgraph", "pre-release",
     "Keeps the reasoning behind research done with an AI agent, so you can later ask why a choice was made or what is still open.",
     None, None),
    ("qe", "Out-of-core query engine", "Rust · databases",
     "TPC-H on a 64 MB memory budget with external sort and a buffer pool. 2nd in class on disk and CPU.",
     "frames", "https://github.com/AmbarGogia05/Query-Execution-Engine"),
    ("ooo", "Out-of-order CPU simulator", "C++ · architecture",
     "Tomasulo pipeline with register renaming, a reorder buffer and precise exceptions.",
     "pipeline", "https://github.com/AmbarGogia05/Out-Of-Order-Processor-Simulator"),
]

HACKATHONS = [
    ("Anthropic Hackathon", "track winner"),
    ("DevClub DSoC", "best backend"),
    ("Bharatiya Antariksh Hackathon", "2026"),
    ("Flipkart Gridlock", "traffic"),
]
HONORS = [
    ("JEE Advanced", "AIR 82"),
    ("INChO 2024", "gold, top 35"),
]

STACK = [("Languages", "Python · C++ · Rust · C · SQL · TypeScript · Verilog"),
         ("ML", "PyTorch · TensorRT"),
         ("Tools", "Linux · Git")]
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

# ---------- small figures for each card ----------
def fig(kind, x, y, w, h):
    rnd = random.Random(kind)
    o = []
    if kind == "wave":
        n = 64; bw = w / n
        for i in range(n):
            amp = (0.25 + 0.75 * abs(math.sin(i * 0.23) * math.cos(i * 0.07))) * (0.6 + 0.4 * rnd.random())
            bh = max(2, amp * h)
            hot = 18 <= i <= 23 or 41 <= i <= 44
            o.append(f'<rect class="{"blue" if hot else "g3"}" x="{x+i*bw:.1f}" y="{y+(h-bh)/2:.1f}" width="{bw*0.55:.1f}" height="{bh:.1f}"/>')
    elif kind == "boxes":
        for cx, cy, r in ((0.12, 0.5, 13), (0.3, 0.38, 9), (0.47, 0.6, 15), (0.66, 0.42, 11), (0.84, 0.55, 14)):
            X, Y = x + cx * w, y + cy * h
            o.append(f'<circle class="g2" cx="{X:.1f}" cy="{Y:.1f}" r="{r}"/>')
            s = r * 1.25; l = 5
            p = (f"M{X-s} {Y-s+l}V{Y-s}H{X-s+l}M{X+s-l} {Y-s}H{X+s}V{Y-s+l}"
                 f"M{X+s} {Y+s-l}V{Y+s}H{X+s-l}M{X-s+l} {Y+s}H{X-s}V{Y+s-l}")
            o.append(f'<path class="sblue" fill="none" stroke-width="1.3" d="{p}"/>')
    elif kind == "superres":
        g = ["g1", "g2", "g3", "g4"]
        half = w / 2 - 6
        c = 12
        for i in range(int(half // c)):
            for j in range(int(h // c)):
                v = (math.sin(i * 0.5) + math.cos(j * 0.7 + i * 0.2) + 2) / 4
                o.append(f'<rect class="{g[min(3,int(v*4))]}" x="{x+i*c}" y="{y+j*c}" width="{c}" height="{c}"/>')
        c2 = 6; x2 = x + half + 12
        for i in range(int(half // c2)):
            for j in range(int(h // c2)):
                I, J = i * c2 / c, j * c2 / c
                v = (math.sin(I * 0.5) + math.cos(J * 0.7 + I * 0.2) + 2) / 4
                cls = "blue" if v > 0.82 else ("wash" if v > 0.62 else g[min(3, int(v * 4))])
                o.append(f'<rect class="{cls}" x="{x2+i*c2}" y="{y+j*c2}" width="{c2}" height="{c2}"/>')
        o.append(f'<path class="sblue" fill="none" stroke-width="1.2" d="M{x+half+1} {y+h/2}h9m-3 -3l3 3l-3 3"/>')
    elif kind == "sparse":
        n = 72; bw = w / n
        o.append(f'<path class="rule" d="M{x} {y+h-0.5}H{x+w}" stroke-width="1"/>')
        for i in range(n):
            if rnd.random() < 0.12:
                bh = h * (0.3 + 0.7 * rnd.random())
                o.append(f'<rect class="blue" x="{x+i*bw:.1f}" y="{y+h-bh:.1f}" width="{bw*0.6:.1f}" height="{bh:.1f}"/>')
            else:
                o.append(f'<rect class="g2" x="{x+i*bw:.1f}" y="{y+h-2:.1f}" width="{bw*0.6:.1f}" height="2"/>')
    elif kind == "frames":
        n = 16; c = (w - (n - 1) * 4) / n
        for i in range(n):
            cls = "blue" if i in (3, 4, 9) else ("g3" if rnd.random() < 0.55 else "g1")
            o.append(f'<rect class="{cls}" x="{x+i*(c+4):.1f}" y="{y+8}" width="{c:.1f}" height="{h-16}"/>')
    elif kind == "pipeline":
        stages = ["IF", "ID", "IS", "EX", "WB"]
        cw = w / 9; rh = h / 4
        for r in range(4):
            for s, name in enumerate(stages):
                X = x + (r + s) * cw if r < 2 else x + (r + s + (1 if s > 2 and r == 2 else 0)) * cw
                cls = "blue" if name == "EX" else "g2"
                o.append(f'<rect class="{cls}" x="{X+1:.1f}" y="{y+r*rh+1:.1f}" width="{cw-2:.1f}" height="{rh-3:.1f}"/>')
    return "".join(o)

# ---------- cards ----------
def hero():
    # Only the name and the plot live in the image, so the text below stays readable on phones.
    h = 200
    body = contour_fig(380, 0, 460, h)
    body += '<path class="blue" d="M8 62h30l-15 29z"/><path class="cut" d="M15.5 68h15l-7.5 14.6z"/>'
    body += text(4, 160, NAME, "ink", "serif", 64, 600, ls=-1)
    write("hero.svg", svg(W, h, body, NAME))

def section(fname, s):
    write(fname, svg(W, 52, f'<path class="blue" d="M28 22h6v6h-6z"/>' + text(44, 30, s, "ink", "serif", 19, 600), s))

def card(fname, title, meta, abstract, kind, link):
    w, h = HALF, 250
    body = fig(kind, 22, 22, w - 44, 46)
    body += f'<path class="rule" d="M22 84H{w-22}" stroke-width="1"/>'
    t, n = para(22, 112, title, 36, 24, "ink", "serif", 19, 600)
    body += t
    y = 112 + (n - 1) * 24 + 22
    body += text(22, y, meta, "ink3", "mono", 11.5)
    t, _ = para(22, y + 24, abstract, 54, 19, "ink2", "sans", 13)
    body += t
    if link:
        body += text(w - 22, h - 18, "code ↗", "blue", "mono", 11.5, anchor="end")
    write(fname + ".svg", svg(w, h, body, f"{title}. {meta}. {abstract}"))

def listcard(fname, heading, items):
    rh = 32
    h = 64 + len(items) * rh + 8
    w = HALF
    body = text(22, 38, heading, "ink", "serif", 19, 600)
    for i, (t, r) in enumerate(items):
        y = 64 + i * rh
        body += f'<path class="rule" d="M22 {y-0.5}H{w-22}" stroke-width="1"/>'
        body += text(22, y + 21, t, "ink", "sans", 14, 500)
        body += text(w - 22, y + 21, r, "ink3", "mono", 11.5, anchor="end")
    return body, h

def recognition():
    b1, h1 = listcard("", "Hackathons", HACKATHONS)
    b2, h2 = listcard("", "Honors", HONORS)
    h = max(h1, h2)
    write("hackathons.svg", svg(HALF, h, b1, "Hackathons: " + "; ".join(f"{t}, {r}" for t, r in HACKATHONS)))
    write("honors.svg", svg(HALF, h, b2, "Honors: " + "; ".join(f"{t}, {r}" for t, r in HONORS)))

def stack():
    h = 40 + len(STACK) * 28 + 10
    body = ""
    for i, (k, v) in enumerate(STACK):
        y = 44 + i * 28
        body += label(28, y, k)
        body += text(150, y + 1, v, "ink", "sans", 14)
    write("stack.svg", svg(W, h, body, "Stack: " + "; ".join(f"{k}: {v}" for k, v in STACK)))

def readme():
    md = [f'<a href="https://ambargogia.me"><img src="assets/hero.svg" width="100%" alt="{esc(NAME)}"></a>', ""]
    md += [TAGLINE, "", f"**Now** · {NOW}", ""]
    md += ["### Selected ML work", ""]
    for _, t, m, a, _, l in ML_WORK:
        head = f"[**{t}**]({l})" if l else f"**{t}**"
        md += [f"{head} · <sub>{m}</sub>  ", a, ""]
    md += ["### Built from scratch", ""]
    for _, t, m, a, _, l in SYSTEMS:
        head = f"[**{t}**]({l})" if l else f"**{t}**"
        md += [f"{head} · <sub>{m}</sub>  ", a, ""]
    md += ["### Hackathons", "", " · ".join(f"**{t}** {r}" for t, r in HACKATHONS), ""]
    md += ["### Honors", "", " · ".join(f"**{t}** {r}" for t, r in HONORS), ""]
    md += ["### Stack", ""] + [f"<sub>{k.upper()}</sub> {v}  " for k, v in STACK] + [""]
    md += ["---", "", " · ".join(f"[{l}]({u})" for l, u in LINKS), ""]
    with open(os.path.join(ROOT, "README.md"), "w") as fh:
        fh.write("\n".join(md))

if __name__ == "__main__":
    os.makedirs(ASSETS, exist_ok=True)
    for old in os.listdir(ASSETS):
        if old.endswith(".svg"):
            os.remove(os.path.join(ASSETS, old))
    hero(); readme()
    print("built", sorted(os.listdir(ASSETS)))
