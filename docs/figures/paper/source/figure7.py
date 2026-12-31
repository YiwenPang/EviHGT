"""Reconstruct Figure 7 from its plotted ranks. No database or third-party packages required."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def average_precision(flags, ties):
    """Evaluate one precision value at the end of each complete tie block."""
    result = found = start = 0
    ends = dict(ties)
    while start < len(flags):
        end = ends.get(start + 1, start + 1)
        hits = sum(flags[start:end])
        found += hits
        result += hits / sum(flags) * found / end
        start = end
    return result


def render(lang):
    cases = json.loads(
        Path(__file__).with_name("ranks.json").read_text(encoding="utf-8")
    )
    W, H = 157 / 25.4 * 72, 71.5 / 25.4 * 72
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1780.1576",
        height="810.7088",
        viewBox=f"0 0 {W:.4f} {H:.4f}",
        version="1.1",
    )

    def el(tag, **kwargs):
        return ET.SubElement(
            root,
            tag,
            {
                k.replace("_", "-"): f"{v:.4f}".rstrip("0").rstrip(".")
                if isinstance(v, float)
                else str(v)
                for k, v in kwargs.items()
            },
        )

    def rect(x, y, w, h, ink="none", edge="none", lw=0.55):
        el("rect", x=x, y=y, width=w, height=h, fill=ink, stroke=edge, stroke_width=lw)

    def ln(x1, y1, x2, y2, c, lw=0.65):
        el("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=c, stroke_width=lw)

    def curve(x1, y1, x2, y2, c, lw):
        k = (y2 - y1) * 0.48
        el(
            "path",
            d=f"M {x1:.3f} {y1:.3f} C {x1:.3f} {y1 + k:.3f} {x2:.3f} {y2 - k:.3f} {x2:.3f} {y2:.3f}",
            fill="none",
            stroke=c,
            stroke_width=lw,
        )

    E = "#087F80"
    B = "#537293"
    O = "#C56830"
    ink = "#1B3245"
    soft = "#415568"
    g = "#B0C0CD"
    u = "#F4F7FA"

    def words(x, y, msg, size=8.0, anchor="start", color=ink, bold=False):
        s = str(msg)
        cn = any(ord(t) > 127 for t in s)
        ital = s.startswith("AP ") or s in ["a", "b", "c"]
        family = "SimSun" if cn else "Times New Roman"
        elem = el(
            "text",
            x=x,
            y=y,
            font_family=family,
            font_style="italic" if ital else "normal",
            font_size=size,
            font_weight=700 if bold else 400,
            text_anchor=anchor,
            fill=color,
        )
        elem.text = s

    def marks(x, y, h, color=soft):
        for i in range(0, int(h), 4):
            ln(x, y + i, x, y + min(i + 2, h), color, 0.64)

    def arrow(x, y, length=12):
        ln(x, y, x + length, y, O, 1)
        for j in (-1, 1):
            ln(x + length - 3.1, y + 2.3 * j, x + length, y, O, 1)

    rect(0, 0, W, H, "#FFFFFF")
    pitch = 19.25
    x0 = 95

    def xc(k):
        return x0 + pitch * (k - 0.5)

    cw, ch = 16.1, 11.45
    for n, case in enumerate(cases):
        cn = case["disease_" + lang]
        label = case["example"]
        ranks = case["evihgt_ranks_in_hgt_order"]
        assert sorted(ranks) == list(range(1, len(ranks) + 1))
        R = []
        for j, i in enumerate(ranks, 1):
            R.append(
                {
                    "HGT_D1_rank": j,
                    "EviHGT_rank": i,
                    "role": "P" if j in case["positive_hgt_ranks"] else "U",
                    "example": label if j == case["example_hgt_rank"] else "",
                }
            )
        special = next(r for r in R if r["example"])
        audit = {}
        for key, rank, ties in [
            ("HGT_D1", "HGT_D1_rank", "hgt_ties"),
            ("FULL", "EviHGT_rank", "evihgt_ties"),
        ]:
            flags = [r["role"] == "P" for r in sorted(R, key=lambda r: r[rank])]
            audit[key] = {
                "AP": average_precision(flags, case[ties]),
                "ties": case[ties],
            }
        off = 61.8 * n
        yy = off + 9.8
        y1, y2 = off + 23.3, off + 47.7
        if n > 0:
            ln(2, off - 1.7, W - 2, off - 1.7, "#000000", 0.33)
        words(2, yy, "abc"[n], 10.4, bold=True)
        if lang == "zh":
            if n == 2:
                words(15, yy, "成熟", 8.9, bold=True)
                words(33.6, yy, "B", 8.9, bold=True)
                words(40.4, yy, "细胞肿瘤", 8.9, bold=True)
            else:
                words(15, yy, cn, 8.9, bold=True)
            words(x0 + 6, yy, len(R), 8.1, color=soft)
            words(x0 + 14.7, yy, "个候选，", 7.8, color=soft)
            count = sum(r["role"] == "P" for r in R)
            words(x0 + 46.5, yy, count, 8.1, color=soft)
            words(x0 + 47.3 + 4.2 * len(str(count)), yy, "个正例", 7.8, color=soft)
        else:
            words(15, yy, cn, 8.9, bold=True)
            words(
                159,
                yy,
                f"{len(R)} candidates, {sum(r['role'] == 'P' for r in R)} positives",
                7.8,
                color=soft,
            )
        words(W - 50, yy, label, 8.15, "end", ink, True)
        words(W - 34, yy, special["HGT_D1_rank"], 8.6, "end", O, True)
        arrow(W - 30, yy - 3.0, 12)
        words(W - 13, yy, special["EviHGT_rank"], 8.6, "start", O, True)
        for j in (5, 10):
            marks(x0 + pitch * j, y1 - ch / 2 - 2.7, y2 - y1 + ch + 5.4)
        # Draw the highlighted candidate last so crossings do not obscure it.
        for r in sorted(R, key=lambda rr: bool(rr["example"])):
            x1 = xc(int(r["HGT_D1_rank"]))
            x2 = xc(int(r["EviHGT_rank"]))
            curve(
                x1,
                y1 + ch / 2,
                x2,
                y2 - ch / 2,
                O if r["example"] else g,
                1.85 if r["example"] else 0.75,
            )
        for y, key, title, col in (
            (y1, "HGT_D1", "HGT-D1", B),
            (y2, "FULL", "EviHGT", E),
        ):
            words(15, y + 2.78, title, 8.15, "start", col, True)
            words(88.5, y + 2.72, f"AP {audit[key]['AP']:.4f}", 7.85, "end", ink)
            for r in R:
                i = int(r[title.replace("-", "_") + "_rank"])
                x = xc(i)
                pos = r["role"] == "P"
                rect(
                    x - cw / 2,
                    y - ch / 2,
                    cw,
                    ch,
                    col if pos else u,
                    col if pos else "#8B9BAA",
                    0.60,
                )
                words(
                    x,
                    y + 2.72,
                    i,
                    7.78,
                    "middle",
                    "white" if pos else soft,
                    bool(pos),
                )
                if r["example"]:
                    rect(
                        x - cw / 2 - 0.4,
                        y - ch / 2 - 0.4,
                        cw + 0.8,
                        ch + 0.8,
                        edge=O,
                        lw=1.4,
                    )
            for first, last in audit[key]["ties"]:
                rect(
                    xc(first) - cw / 2 - 1.4,
                    y - ch / 2 - 1.45,
                    xc(last) - xc(first) + cw + 2.8,
                    ch + 2.9,
                    edge=ink,
                    lw=0.78,
                )
    yl = 194.9
    rect(12, yl - 5, 12, 8, ink=ink)
    words(28, yl + 1.9, "已记录正例" if lang == "zh" else "Known positive", 7.7)
    rect(83, yl - 5, 12, 8, ink=u, edge="#8B9BAA")
    words(99, yl + 1.9, "未标注候选" if lang == "zh" else "Unlabeled", 7.7)
    rect(155, yl - 5.7, 18, 9.4, edge=ink, lw=0.7)
    rect(156.6, yl - 4.2, 6.6, 6.4, ink=g)
    rect(164.6, yl - 4.2, 6.6, 6.4, ink=g)
    words(177, yl + 1.9, "同分组" if lang == "zh" else "Tied ranks", 7.7)
    marks(221, yl - 6.4, 11)
    if lang == "en":
        words(226, yl + 1.9, "Top 5 and 10 cutoffs", 7.7)
    else:
        for x0a, phrase in [
            (226, "前"),
            (234.5, "5"),
            (239.2, "名与前"),
            (263, "10"),
            (271.8, "名分界"),
        ]:
            words(x0a, yl + 1.9, phrase, 7.7)
    curve(313, yl - 5, 334, yl + 2.4, O, 1.65)
    words(
        339, yl + 1.9, "标注药物的名次变化" if lang == "zh" else "Highlighted drug", 7.7
    )

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs") / "figure7"
    target.mkdir(parents=True, exist_ok=True)
    for language in ("en", "zh"):
        filename = f"Figure7-{language}.svg"
        graphic = render(language)
        if graphic != Path(__file__).resolve().parents[1].joinpath(
            filename
        ).read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"Reconstructed graphic differs from {filename}")
        (target / filename).write_bytes(graphic)
        print(f"Verified {filename}")
