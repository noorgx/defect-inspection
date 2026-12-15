"""Writes docs/diagrams/architecture.drawio (9 pages). Run: python scripts/generate_diagrams.py
Export: draw.io -x -f png -p <page, from 1> -o docs/diagrams/<n>.png docs/diagrams/architecture.drawio
"""

import pathlib
from xml.sax.saxutils import escape

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "diagrams" / "architecture.drawio"

# One color meaning on every page
OURS = "#1971C2"  # built in this repo
EXT = "#E8590C"  # outside systems and people's tools
DATA = "#2B8A3E"  # data stores, queues, caches
INFRA = "#495057"  # hosting, CI, network
RED = "#C92A2A"  # failure path
GREY = "#868E96"
FILL = {OURS: "#E7F5FF", EXT: "#FFF4E6", DATA: "#EBFBEE", INFRA: "#F1F3F5", RED: "#FFF5F5"}

# AWS architecture icon colors (official categories)
AWS_COMPUTE = "#ED7100"
AWS_DB = "#C925D1"
AWS_STORAGE = "#7AA116"
AWS_NET = "#8C4FFF"
AWS_SEC = "#DD344C"
AWS_MGMT = "#E7157B"
AWS_APP = "#E7157B"


class Page:
    def __init__(self, key, name, w=1500, h=900):
        self.key, self.name, self.w, self.h = key, name, w, h
        self.cells, self.n = [], 1

    def id(self):
        self.n += 1
        return f"{self.key}{self.n}"

    def add(self, style, value="", x=0, y=0, w=120, h=60, parent="1", edge=False, src=None, tgt=None, points=None):
        cid = self.id()
        a = f'id="{cid}" value="{escape(value, {chr(34): "&quot;"})}" style="{style}" parent="{parent}"'
        if edge:
            a += ' edge="1"' + (f' source="{src}"' if src else "") + (f' target="{tgt}"' if tgt else "")
            pts = ""
            if points:
                pts = '<Array as="points">' + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points) + "</Array>"
            geo = f'<mxGeometry relative="1" as="geometry">{pts}</mxGeometry>'
        else:
            a += ' vertex="1"'
            geo = f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/>'
        self.cells.append(f"<mxCell {a}>{geo}</mxCell>")
        return cid

    def title(self, text, sub=""):
        self.add("text;html=1;fontSize=20;fontStyle=1;align=left;verticalAlign=middle;", text, 40, 16, 1000, 32)
        if sub:
            self.add("text;html=1;fontSize=12;fontColor=#495057;align=left;verticalAlign=middle;", sub, 40, 46, 1300, 22)

    def box(self, label, x, y, w, h, color, bold=False, size=12):
        return self.add(
            f"rounded=1;arcSize=8;html=1;whiteSpace=wrap;fillColor={FILL.get(color, '#FFFFFF')};strokeColor={color};"
            f"strokeWidth=1.5;fontSize={size};{'fontStyle=1;' if bold else ''}",
            label, x, y, w, h,
        )

    def db(self, label, x, y, w=120, h=74, color=DATA):
        return self.add(
            f"shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=10;html=1;whiteSpace=wrap;fillColor={FILL[color]};"
            f"strokeColor={color};strokeWidth=1.5;fontSize=11;",
            label, x, y, w, h,
        )

    def queue(self, label, x, y, w=150, h=48):
        return self.add(
            f"shape=mxgraph.basic.layered_rect;dx=8;html=1;whiteSpace=wrap;fillColor={FILL[DATA]};strokeColor={DATA};"
            "strokeWidth=1.5;fontSize=11;",
            label, x, y, w, h,
        )

    def redis(self, label, x, y, size=54):
        # Official Redis logo shape from the draw.io "mscae" / "cisco" set is not stable; use the AWS ElastiCache icon.
        return self.aws("elasticache_for_redis", label, x, y, AWS_DB, size)

    def group(self, label, x, y, w, h, color, dashed=True):
        return self.add(
            f"rounded=1;arcSize=3;html=1;fillColor=none;{'dashed=1;' if dashed else ''}strokeColor={color};strokeWidth=2;"
            f"verticalAlign=top;align=left;spacingLeft=10;spacingTop=4;fontStyle=1;fontColor={color};fontSize=12;",
            label, x, y, w, h,
        )

    def aws_group(self, kind, label, x, y, w, h, stroke, dashed=False):
        icons = {"cloud": "group_aws_cloud_alt", "region": "group_region", "vpc": "group_vpc2",
                 "public": "group_security_group", "private": "group_security_group", "az": None}
        icon = icons.get(kind)
        style = (
            f"points=[];outlineConnect=0;html=1;whiteSpace=wrap;fontSize=12;fontStyle=1;container=1;collapsible=0;"
            f"recursiveResize=0;shape=mxgraph.aws4.group;grIcon=mxgraph.aws4.{icon};strokeColor={stroke};fillColor=none;"
            f"verticalAlign=top;align=left;spacingLeft=30;fontColor={stroke};{'dashed=1;' if dashed else 'dashed=0;'}"
            if icon else
            f"rounded=0;html=1;fillColor=none;dashed=1;strokeColor={stroke};verticalAlign=top;align=center;fontColor={stroke};fontSize=12;fontStyle=1;"
        )
        return self.add(style, label, x, y, w, h)

    def aws(self, res, label, x, y, color, size=54):
        return self.add(
            f"sketch=0;outlineConnect=0;fontColor=#232F3E;gradientColor=none;fillColor={color};strokeColor=#ffffff;dashed=0;"
            f"verticalLabelPosition=bottom;verticalAlign=top;align=center;html=1;fontSize=11;fontStyle=0;aspect=fixed;"
            f"shape=mxgraph.aws4.resourceIcon;resIcon=mxgraph.aws4.{res};labelBackgroundColor=#FFFFFF;",
            label, x, y, size, size,
        )

    def person(self, label, x, y):
        return self.add(
            "shape=umlActor;verticalLabelPosition=bottom;verticalAlign=top;html=1;outlineConnect=0;fontSize=12;"
            "strokeColor=#343A40;fillColor=#FFFFFF;",
            label, x, y, 30, 56,
        )

    def arrow(self, s, t, label="", color=GREY, dashed=False, points=None, both=False):
        return self.add(
            f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeColor={color};strokeWidth=1.5;"
            f"fontSize=10;labelBackgroundColor=#FFFFFF;{'dashed=1;' if dashed else ''}{'startArrow=block;startFill=1;' if both else ''}",
            label, edge=True, src=s, tgt=t, points=points,
        )

    def line(self, s, t, label=""):
        return self.add(f"endArrow=none;html=1;strokeColor={GREY};fontSize=10;labelBackgroundColor=#FFFFFF;", label, edge=True, src=s, tgt=t)

    def text(self, label, x, y, w=300, h=24, size=11, bold=False, color="#212529", align="left"):
        return self.add(
            f"text;html=1;whiteSpace=wrap;align={align};verticalAlign=middle;fontSize={size};fontColor={color};"
            f"{'fontStyle=1;' if bold else ''}",
            label, x, y, w, h,
        )

    def legend(self, x, y):
        self.text("Legend", x, y, 120, 20, 12, True)
        for i, (c, t) in enumerate([(OURS, "Built in this repo"), (EXT, "Outside system / user tool"),
                                    (DATA, "Data store / queue / cache"), (INFRA, "Hosting / CI / network"),
                                    (RED, "Failure path")]):
            self.add(f"rounded=1;html=1;fillColor={FILL[c]};strokeColor={c};strokeWidth=1.5;", "", x, y + 26 + i * 22, 16, 14)
            self.text(t, x + 24, y + 21 + i * 22, 190, 22, 11)

    def table(self, title, fields, x, y, color=DATA, w=240):
        h = 26 + 16 * len(fields)
        cid = self.add(
            f"swimlane;fontStyle=1;startSize=26;fillColor={FILL.get(color, '#fff')};strokeColor={color};html=1;fontSize=12;",
            title, x, y, w, h,
        )
        self.add("text;html=1;align=left;verticalAlign=top;spacingLeft=6;fontSize=10;whiteSpace=wrap;",
                 "<br>".join(fields), 0, 26, w, h - 26, parent=cid)
        return cid

    def az(self, path, label, x, y, size=50):
        return self.add(
            f"image;aspect=fixed;html=1;points=[];align=center;fontSize=11;image=img/lib/azure2/{path}.svg;"
            "verticalLabelPosition=bottom;verticalAlign=top;labelBackgroundColor=#FFFFFF;",
            label, x, y, size, size,
        )

    def phone(self, label, x, y, color=OURS):
        return self.add(
            f"shape=mxgraph.android.phone2;strokeWidth=2;html=1;fillColor={FILL[color]};strokeColor={color};"
            "verticalLabelPosition=bottom;verticalAlign=top;fontSize=11;whiteSpace=wrap;",
            label, x, y, 50, 90,
        )

    def state(self, label, x, y, color=OURS, w=150, h=50):
        return self.add(
            f"rounded=1;arcSize=30;html=1;whiteSpace=wrap;fillColor={FILL[color]};strokeColor={color};fontSize=11;",
            label, x, y, w, h,
        )

    def dot(self, x, y):
        return self.add("ellipse;html=1;fillColor=#212529;strokeColor=none;", "", x, y, 20, 20)

    def xml(self):
        edges = [c for c in self.cells if 'edge="1"' in c]
        others = [c for c in self.cells if 'edge="1"' not in c]
        body = '<mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(edges + others)
        return (
            f'<diagram id="{self.key}" name="{escape(self.name)}"><mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" '
            f'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.w}" '
            f'pageHeight="{self.h}" math="0" shadow="0"><root>{body}</root></mxGraphModel></diagram>'
        )


pages = []


def msg(p, xs, a, b, label, y, color="#212529"):
    p.add(f"endArrow=block;endFill=1;html=1;strokeColor={color};fontSize=10;labelBackgroundColor=#FFFFFF;fontColor={color};", label, edge=True)
    p.cells[-1] = p.cells[-1].replace('<mxGeometry relative="1" as="geometry"></mxGeometry>',
        f'<mxGeometry relative="1" as="geometry"><mxPoint x="{xs[a]}" y="{y}" as="sourcePoint"/><mxPoint x="{xs[b]}" y="{y}" as="targetPoint"/></mxGeometry>')


def lifelines(p, cols, top=90, gap=270, x0=60, height=780):
    xs = []
    for i, (n, c) in enumerate(cols):
        x = x0 + i * gap
        xs.append(x + 90)
        p.box(f"<b>{n}</b>", x, top, 180, 40, c)
        p.add(f"line;strokeWidth=1;direction=south;html=1;dashed=1;strokeColor={GREY};", "", x + 89, top + 40, 2, height)
    return xs


# ---------- 1. Context ----------
p = Page("ctx", "1 System context", 1400, 700)
p.title("System context (C4 level 1)", "Visual inspection that learns from good parts and from the defects people label")
op = p.person("Line operator", 60, 180)
qe = p.person("Quality engineer", 60, 430)
sysb = p.box("<b>Defect inspection</b><br>PatchCore detection, Keras segmentation,<br>review loop", 330, 290, 300, 100, OURS)
cam = p.box("<b>Station camera</b><br>part photos", 760, 140, 260, 60, EXT)
ls = p.box("<b>Label Studio</b><br>brush masks for borderline parts", 760, 290, 260, 60, EXT)
gpu = p.box("<b>GPU training box</b><br>RTX 5060 Ti / 4060", 760, 440, 260, 60, INFRA)
p.arrow(cam, sysb, "images")
p.arrow(op, sysb, "PASS / REVIEW / REJECT")
p.arrow(sysb, ls, "REVIEW parts")
p.arrow(qe, ls, "labels", dashed=True, points=[(75, 400), (890, 400)])
p.arrow(ls, sysb, "masks", dashed=True, points=[(890, 370), (480, 370)])
p.arrow(gpu, sysb, "ONNX model", dashed=True)
p.legend(1110, 420)
pages.append(p)

# ---------- 2. Containers ----------
p = Page("cnt", "2 Containers", 1600, 760)
p.title("Containers (C4 level 2)")
tr = p.box("<b>train image</b> (GPU)<br>PyTorch 2.11 cu128, Anomalib 2.9, Keras 3<br>run_experiments.py", 60, 120, 420, 80, OURS)
data = p.db("MVTec AD (local)<br>bottle, metal nut, screw", 120, 280, 300, 90)
res = p.db("results/*.json<br>few-shot, active learning, export", 120, 430, 300, 90)
onnx = p.db("ONNX model<br>(PatchCore memory bank)", 560, 280, 260, 90)
app = p.box("<b>serving image</b> (CPU)<br>ONNX Runtime + Gradio + Label Studio SDK<br>verdict, heatmap, mask", 560, 120, 460, 80, OURS)
ls = p.box("<b>Label Studio 1.23</b><br>project: brush labels + verdict", 1100, 120, 400, 70, EXT)
seg = p.box("<b>segmentation</b> Keras 3 U-Net<br>MobileNetV2 encoder, MC dropout", 560, 430, 460, 70, OURS)
p.arrow(data, tr, "", points=[(270, 240)])
p.arrow(tr, res, "", points=[(60, 160), (40, 160), (40, 475), (120, 475)])
p.arrow(tr, onnx, "export", points=[(690, 240)])
p.arrow(onnx, app, "")
p.arrow(app, ls, "REVIEW images")
p.arrow(ls, seg, "masks (RLE decoded)", dashed=True, points=[(1300, 465)])
p.legend(1100, 450)
pages.append(p)

# ---------- 3. Deployment ----------
p = Page("dep", "3 Deployment", 1500, 680)
p.title("Deployment: train on a GPU box, serve on the station PC (CPU), review in Label Studio")
p.group("Training (on demand)", 40, 90, 440, 300, INFRA)
p.box("GPU box: docker --gpus all", 70, 130, 380, 50, INFRA)
p.box("fit 5-9 s at k <= 10; 56-127 s on all normals", 70, 200, 380, 50, OURS)
p.box("anomalib export -> ONNX (+ .data)", 70, 270, 380, 50, OURS)
p.group("Line station", 540, 90, 440, 300, INFRA)
p.box("serving image (no PyTorch)", 570, 130, 380, 50, OURS)
p.box("CPU p50 598 ms (k=10) / 900 ms (all)", 570, 200, 380, 50, OURS)
p.box("Gradio UI on the line", 570, 270, 380, 50, OURS)
p.group("GitHub Actions", 1040, 90, 420, 520, INFRA)
for i, t in enumerate(["unit: Keras on TensorFlow + PyTorch", "pipeline: PatchCore on generated parts (CPU)", "review-loop: Label Studio round trip"]):
    p.box(t, 1060, 130 + i * 90, 380, 60, INFRA)
pages.append(p)

# ---------- 4. Data flow ----------
p = Page("df", "4 Data flow", 1650, 600)
p.title("Data flow: image to verdict to label to better model")
a = p.box("part photo", 40, 150, 140, 60, EXT)
b = p.box("PatchCore ONNX<br>score + anomaly map", 230, 140, 200, 80, OURS)
c = p.box("score < 0.35: PASS", 480, 100, 200, 50, DATA)
d = p.box("0.35..0.65: REVIEW", 480, 170, 200, 50, EXT)
e = p.box("> 0.65: REJECT", 480, 240, 200, 50, RED)
f = p.box("Label Studio<br>brush mask", 740, 160, 180, 70, EXT)
g = p.box("decode RLE -> mask<br>add to labelled set", 970, 160, 200, 70, OURS)
h = p.box("retrain U-Net<br>pick next by MC-dropout<br>uncertainty", 1220, 150, 200, 90, OURS)
for x, y in [(a, b), (b, c), (b, d), (b, e), (d, f), (f, g), (g, h)]:
    p.arrow(x, y, "")
p.arrow(h, f, "next batch to label", dashed=True, points=[(1320, 300), (830, 300)])
p.legend(60, 360)
pages.append(p)

# ---------- 5. Sequence ----------
p = Page("seq", "5 Sequence", 1600, 900)
p.title("Sequence: inspect, review, retrain", "Normal path in black, failure paths in red")
xs = lifelines(p, [("Operator", EXT), ("Gradio app", OURS), ("ONNX Runtime", OURS), ("Label Studio", EXT), ("Trainer (GPU)", OURS)], gap=300, height=760)
msg(p, xs, 0, 1, "upload / capture part photo", 160)
msg(p, xs, 1, 2, "run: 1x3x256x256", 200)
msg(p, xs, 2, 1, "pred_score, anomaly_map, pred_mask", 240)
msg(p, xs, 1, 0, "REVIEW (score 0.48), heatmap, outline", 280)
msg(p, xs, 0, 1, "Send to review", 330)
msg(p, xs, 1, 3, "POST /api/projects/{id}/import (data URL)", 370)
msg(p, xs, 4, 3, "GET /api/projects/{id}/export", 430)
msg(p, xs, 3, 4, "brush RLE -> masks", 470)
p.add(f"rounded=1;arcSize=4;html=1;whiteSpace=wrap;fillColor=none;strokeColor={RED};strokeWidth=1.5;fontSize=12;align=left;verticalAlign=top;spacingLeft=12;spacingTop=6;",
      "<b>alt: failure paths</b>", 40, 520, 1540, 350)
msg(p, xs, 1, 0, "Label Studio not configured -> message, inspection still works", 570, RED)
msg(p, xs, 3, 1, "401: legacy tokens off (LS 1.19+) -> setup script enables them", 620, RED)
msg(p, xs, 3, 4, "cancelled annotation -> skipped", 670, RED)
msg(p, xs, 2, 1, "rotation-variant parts (screw) at k <= 10 -> weak scores: collect more normals", 720, RED)
pages.append(p)

# ---------- 6. Use cases ----------
p = Page("uc", "6 Use cases", 1400, 640)
p.title("Use cases")
op = p.person("Operator", 80, 220)
qe = p.person("Quality engineer", 1250, 260)
p.group("Defect inspection", 260, 90, 900, 500, OURS)
items = [("Inspect a part, get a verdict", 290, 140), ("See where the defect is", 290, 230), ("Send a borderline part to review", 290, 320),
         ("Label defect masks", 740, 140), ("Train a new product from 10 good parts", 740, 230), ("Check the few-shot curve before go-live", 740, 320),
         ("Retrain segmentation from new labels", 740, 410)]
els = [p.add(f"ellipse;html=1;whiteSpace=wrap;fillColor={FILL[OURS]};strokeColor={OURS};fontSize=11;", t, x, y, 380, 56) for t, x, y in items]
for k in range(3):
    p.line(op, els[k])
for k in range(3, 7):
    p.line(qe, els[k])
pages.append(p)

# ---------- 7. Modules ----------
p = Page("mod", "7 Modules", 1400, 640)
p.title("Modules")
for k, (t, f) in enumerate([("src/inspect_ml/data.py", ["MVTec layout, k-shot folders"]), ("src/inspect_ml/anomaly.py", ["Anomalib Folder + PatchCore + Engine"]),
                            ("src/inspect_ml/seg.py", ["U-Net (MobileNetV2), dice+BCE, MC dropout"]), ("src/inspect_ml/active.py", ["random vs uncertainty loop"])]):
    p.table(t, f, 60, 110 + k * 110, OURS, 380)
for k, (t, f) in enumerate([("src/inspect_ml/labelstudio.py", ["project, push, pull (RLE)"]), ("app/app.py", ["Gradio station, two thresholds"]),
                            ("scripts/run_experiments.py", ["anomaly, active, export, latency"]), ("tests/", ["core, pipeline smoke, Label Studio"])]):
    p.table(t, f, 520, 110 + k * 110, OURS if k < 3 else INFRA, 380)
pages.append(p)

# ---------- 8. ERD ----------
p = Page("erd", "8 ERD", 1400, 600)
p.title("Data: files and Label Studio entities (no database of our own)")
p.table("MVTec AD category", ["train/good/*.png", "test/<defect>/*.png", "ground_truth/<defect>/*_mask.png"], 60, 110, DATA, 320)
p.table("results/*.json", ["anomaly_fewshot: category, k, seed, AUROC, F1", "active_learning: strategy, labels, IoU", "export: latency, size"], 440, 110, DATA, 340)
p.table("Label Studio project", ["task: data.image (data URL), name, score", "annotation: brushlabels (RLE), verdict"], 840, 110, EXT, 340)
p.table("ONNX model", ["inputs: input [b, 3, h, w]", "outputs: pred_score, pred_label,", "anomaly_map, pred_mask"], 440, 330, OURS, 340)
pages.append(p)

# ---------- 9. States ----------
p = Page("st", "9 State machine", 1500, 560)
p.title("State machine: a part image")
d = p.dot(40, 135)
s = p.state("captured", 100, 120, EXT)
ok = p.state("PASS", 400, 40, DATA)
rv = p.state("REVIEW", 400, 120, EXT)
rj = p.state("REJECT", 400, 200, RED)
lb = p.state("labelled in Label Studio", 680, 120, OURS, 200)
tr = p.state("in training set", 960, 120, DATA, 180)
p.arrow(d, s, "")
p.arrow(s, ok, "score < 0.35", points=[(250, 65)])
p.arrow(s, rv, "0.35 to 0.65")
p.arrow(s, rj, "> 0.65", points=[(250, 225)])
p.arrow(rv, lb, "sent to review")
p.arrow(lb, tr, "exported, decoded")
p.legend(1250, 300)
pages.append(p)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text('<mxfile host="generate_diagrams.py">' + "".join(pg.xml() for pg in pages) + "</mxfile>\n", encoding="utf-8")
print(f"wrote {OUT} ({len(pages)} pages)")
