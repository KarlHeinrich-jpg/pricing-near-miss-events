#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
boxflow — a tiny layout engine for academic block diagrams / flowcharts.

Design goals
------------
* Paper-sized output in millimetres, so a figure can be dropped into a
  manuscript at a known scale (the canvas is `PAGE_W` mm wide).
* Text is wrapped by the engine (CJK breaks anywhere, Latin breaks at
  spaces), and every box sizes itself to its wrapped text, so editing the
  wording never requires touching coordinates.
* Fonts are chosen by file path, so a Chinese version (宋体/SimSun) and an
  English version (Times New Roman) can be produced from the same layout
  code by changing one dictionary.
* The same layout can be exported to TikZ (`Canvas.to_tex`), so the
  matplotlib figure and the LaTeX figure are one picture rather than two
  hand-kept copies.

Everything is drawn with plain matplotlib primitives (Rectangle,
FancyArrowPatch, Polygon, text) — no external diagram library.

Two things the engine gets right that are easy to get wrong
-----------------------------------------------------------
* **Wrapping uses real advance widths.** Widths are read from the Agg
  renderer on a high-resolution probe canvas; nothing is estimated from
  "CJK is 1 em, Latin is 0.5 em". The estimate is fine for short lines, but a
  dense Chinese paragraph then runs past its box border.
* **Glyph hinting is off** (`text.hinting = "none"`). Hinting rounds every
  advance to a whole pixel, which fattens a line of text by up to ~2 mm at
  these sizes — again enough to cross a border. Drawing must use the same
  unhinted advances the layout measured.

Typical use
-----------
    from boxflow import Canvas

    class Figure(Canvas):
        def draw(self):
            y = 0.0
            y += self.box(6, y, 120, "1. Title", "Body text …")
            self.arrow([(66, y), (66, y + 6)])
            return y

    c = Figure(lang="en")            # or "zh"
    c.render("my_figure")            # writes my_figure.pdf and .png
    c.to_tex("my_figure.tex")        # optional: the same picture in TikZ

See examples/ for four complete diagrams.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# embed TrueType (Type 42) subsets: the PDF stays selectable/editable and is
# accepted by journals that reject Type 3 fonts.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
# never hint: the layout measures unhinted advances, so the drawing must use
# them too (see the module docstring).
matplotlib.rcParams["text.hinting"] = "none"

import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.backends.backend_agg import RendererAgg            # noqa: E402
from matplotlib.font_manager import FontProperties                 # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle          # noqa: E402

MM = 1 / 25.4          # mm -> inch
PT2MM = 25.4 / 72.0    # pt -> mm (font metrics)

# --------------------------------------------------------------------------
# fonts: edit these two entries for your machine / your journal
# --------------------------------------------------------------------------
FONTS = {
    "en": {  # Times New Roman
        "regular": r"C:\Windows\Fonts\times.ttf",
        "bold": r"C:\Windows\Fonts\timesbd.ttf",
        "italic": r"C:\Windows\Fonts\timesi.ttf",
        "latin": r"C:\Windows\Fonts\times.ttf",
    },
    "zh": {  # 宋体 SimSun (no bold face exists; headings use size + fake bold)
        "regular": r"C:\Windows\Fonts\simsun.ttc",
        "bold": r"C:\Windows\Fonts\simsun.ttc",
        "italic": r"C:\Windows\Fonts\simsun.ttc",
        # Latin letters and digits inside a Chinese figure are set in Times
        # New Roman, as Chinese journals require; only CJK runs use SimSun.
        "latin": r"C:\Windows\Fonts\times.ttf",
    },
}

LINEGAP = 1.38   # line spacing multiplier
PAD = 2.4        # box inner padding, mm

# CJK line-breaking rules (避头尾): a line may not begin with these, and may
# not end with an opening bracket.
NO_START_LINE = "，。、；：？！）〕］｝】》」』”’·…—～"
NO_END_LINE = "（〔［｛【《「『“‘"

# Glyph advances are probed on a bare Agg renderer at this resolution. The
# renderer reports whole pixels, so at 100 dpi every token would be rounded by
# up to 0.25 mm and a 40-token line would drift by millimetres.
MEASURE_DPI = 4000
_RENDERER = None


def _renderer():
    global _RENDERER
    if _RENDERER is None:
        _RENDERER = RendererAgg(64, 64, MEASURE_DPI)
    return _RENDERER


def fp(lang, style, size):
    """FontProperties for (language, style, size-pt)."""
    return FontProperties(fname=FONTS[lang][style], size=size)


def split_runs(s):
    """Split a string into maximal runs of CJK (>= U+2E80) and non-CJK."""
    runs, cur, cur_cjk = [], "", None
    for ch in s:
        is_cjk = ord(ch) >= 0x2E80
        if cur and is_cjk != cur_cjk:
            runs.append(cur)
            cur = ""
        cur += ch
        cur_cjk = is_cjk
    if cur:
        runs.append(cur)
    return runs


def run_font(lang, run, style, size):
    """The font a run is set in: Latin runs of a Chinese figure use Times."""
    if lang == "zh" and run and ord(run[0]) < 0x2E80:
        return FontProperties(fname=FONTS["zh"]["latin"], size=size)
    return fp(lang, style, size)


_WCACHE = {}


def text_w_mm(s, fs, lang="en", style="regular"):
    """Real advance width of s on paper, in mm, summed over its font runs."""
    key = (s, fs, lang, style)
    w = _WCACHE.get(key)
    if w is None:
        w = 0.0
        for run in split_runs(s):
            px = _renderer().get_text_width_height_descent(
                run, run_font(lang, run, style, fs), False)[0]
            w += px * 25.4 / MEASURE_DPI
        _WCACHE[key] = w
    return w


def char_w_mm(ch, fs, lang="en", style="regular"):
    """Advance width of one character; kept for callers that measure by hand."""
    return text_w_mm(ch, fs, lang, style)


def wrap_mixed(text, width_mm, fs, lang="en", style="regular"):
    """Wrap text to width_mm; Latin at spaces, CJK at any character.

    Line widths are the tokens measured by the font engine, the 避头尾 rules
    are applied, and a Latin token stays bound to the CJK punctuation that
    follows it, so "λ/(1+λ)：" is never split down the middle.
    """
    out, line, w, i = [], "", 0.0, 0
    while i < len(text):
        ch = text[i]
        if ord(ch) < 0x2E80 and ch != " ":
            j = i
            while j < len(text) and ord(text[j]) < 0x2E80 and text[j] != " ":
                j += 1
            if j < len(text) and text[j] in NO_START_LINE:
                j += 1
            tok = text[i:j]
        else:
            tok, j = ch, i + 1
        tw = text_w_mm(tok, fs, lang, style)
        if w + tw > width_mm and line.strip():
            carry = ""
            if line[-1] in NO_END_LINE:                 # don't end on "（"
                carry, line = line[-1], line[:-1]
            # pull one CJK character down with the punctuation, never a Latin
            # one: that would tear a word or a formula in half
            if tok[0] in NO_START_LINE and len(line) > 1 \
                    and ord(line[-1]) >= 0x2E80:
                carry, line = line[-1] + carry, line[:-1]
            if line.strip():
                out.append(line.rstrip())
            line = carry
            w = sum(text_w_mm(c, fs, lang, style) for c in carry)
            if tok == " ":
                i = j
                continue
        line += tok
        w += tw
        i = j
    if line.strip():
        out.append(line.rstrip())
    return out


class Canvas:
    """A millimetre canvas with a top-down y axis (y grows downwards).

    Draw into it with the methods below, then call render(); render() runs
    the layout twice — once to measure the total height, once to draw — so
    the figure height always fits the content.

    Every drawing call is also recorded, so `to_tex()` can replay the very
    same layout as TikZ.
    """

    def __init__(self, lang="en", page_w=170.0, pad=PAD, linegap=LINEGAP):
        assert lang in FONTS, f"unknown language {lang!r}"
        self.lang = lang
        self.page_w = page_w
        self.pad = pad
        self.linegap = linegap
        self.ax = None
        self.height = 0.0
        self.ops = []
        self._wcache = {}

    # ---------------------------------------------------------------- text
    def text_w_mm(self, s, fs, style="regular"):
        key = (s, fs, style)
        w = self._wcache.get(key)
        if w is None:
            w = text_w_mm(s, fs, self.lang, style)
            self._wcache[key] = w
        return w

    def wrap(self, text, width_mm, fs, style="regular"):
        return wrap_mixed(text, width_mm, fs, self.lang, style)

    def draw_text(self, x, y, s, fs, style="regular", va="baseline",
                  align="left", mask=False, rotate=0):
        """Draw one line, run by run, so each script gets its own font.

        x is the line's left edge, centre or right edge according to align.
        Returns the line's width in mm.
        """
        w = self.text_w_mm(s, fs, style)
        start = x if align == "left" else (
            x - w / 2 if align == "center" else x - w)
        bbox = (dict(facecolor="white", edgecolor="none", pad=0.6)
                if mask else None)
        cx = start
        for run in split_runs(s):
            self.ax.text(cx, -y, run,
                         fontproperties=run_font(self.lang, run, style, fs),
                         ha="left", va=va, rotation=rotate,
                         bbox=bbox, zorder=5 if mask else 3)
            cx += self.text_w_mm(run, fs, style)
        self.ops.append(("text", dict(x=start, y=y, s=s, fs=fs, style=style,
                                      va=va, rotate=rotate, mask=mask)))
        return w

    # ---------------------------------------------------------------- boxes
    def box(self, x, y_top, w, title, body="", fs=8.4, title_fs=None,
            dashed=False, bold_title=True, lw=0.7, align_title="left",
            fill=None):
        """One bordered text box. Returns its height in mm."""
        title_fs = title_fs or (fs + 0.4 if self.lang == "en" else fs + 1.0)
        inner = w - 2 * self.pad
        t_lines = self.wrap(title, inner, title_fs)
        b_lines = self.wrap(body, inner, fs) if body else []
        lh_t = title_fs * self.linegap * PT2MM
        lh_b = fs * self.linegap * PT2MM
        h = 2 * self.pad + len(t_lines) * lh_t + \
            (1.0 if b_lines else 0.0) + len(b_lines) * lh_b

        self._rect(x, y_top, w, h, dashed=dashed, lw=lw, fill=fill)
        style = "bold" if (self.lang == "en" and bold_title) else "regular"
        y = y_top + self.pad
        for ln in t_lines:
            y += lh_t
            self.draw_text(x + (self.pad if align_title == "left" else w / 2),
                           y, ln, title_fs, style, align=align_title)
        y += 1.0 if b_lines else 0.0
        for ln in b_lines:
            y += lh_b
            self.draw_text(x + self.pad, y, ln, fs, align="left")

        # mechanical check: no line may be wider than the space inside the box
        for ln, f in ([(l, title_fs) for l in t_lines]
                      + [(l, fs) for l in b_lines]):
            over = self.text_w_mm(ln, f) - inner
            if over > 0.01:
                print(f"  !! [{self.lang}] line overruns its box by "
                      f"{over:.2f} mm: {ln}")
        return h

    def note(self, x, y_top, w, text, fs=8.0, italic=True, align="left"):
        """Free-standing (border-less) wrapped text, e.g. a group footnote."""
        lines = self.wrap(text, w, fs)
        lh = fs * self.linegap * PT2MM
        style = "italic" if (italic and self.lang == "en") else "regular"
        y = y_top
        for ln in lines:
            y += lh
            self.draw_text(x, y, ln, fs, style, align=align)
        return y - y_top

    def titled_group(self, draw_children, x, y_top, w, title, fs=9.0, pad=2.6,
                     title_align="left"):
        """Dashed container: bold title above it, children drawn inside."""
        lh = fs * 1.45 * PT2MM
        self.draw_text(x + (0.8 if title_align == "left" else w / 2),
                       y_top + lh * 0.55, title, fs,
                       "bold" if self.lang == "en" else "regular",
                       va="center", align=title_align)
        y_box = y_top + lh
        h = draw_children(x + pad, y_box + pad, w - 2 * pad)
        self._rect(x, y_box, w, h + 2 * pad, dashed=True)
        return lh + h + 2 * pad

    # --------------------------------------------------------------- arrows
    def arrow(self, pts, dashed=False, lw=0.7, head=True, head_scale=8):
        """Polyline arrow through a list of (x, y) points (y downwards)."""
        style = "-|>" if head else "-"
        for a, b in zip(pts[:-1], pts[1:]):
            last = (b == pts[-1])
            self.ax.add_patch(FancyArrowPatch(
                (a[0], -a[1]), (b[0], -b[1]),
                arrowstyle=style if (head and last) else "-",
                mutation_scale=head_scale, linewidth=lw, color="black",
                linestyle=(0, (3, 2)) if dashed else "solid",
                shrinkA=0, shrinkB=0, clip_on=False))
        self.ops.append(("arrow", dict(pts=[(p[0], p[1]) for p in pts],
                                       dashed=dashed)))

    def arrow_label(self, x, y, text, fs=7.6, italic=True, align="left",
                    rotate=0, bold=False, mask=True):
        style = ("bold" if (bold and self.lang == "en")
                 else "italic" if (italic and self.lang == "en")
                 else "regular")
        self.draw_text(x, y, text, fs, style, va="center", align=align,
                       rotate=rotate, mask=mask)

    def text(self, x, y, s, fs=8.4, style="regular", align="left", rotate=0):
        self.draw_text(x, y, s, fs, style, va="center", align=align,
                       rotate=rotate)

    def circle_marker(self, x, y, r=1.1, fc="white"):
        self.ax.add_patch(plt.Circle((x, -y), r, facecolor=fc,
                                     edgecolor="black", linewidth=0.7,
                                     zorder=4))
        self.ops.append(("circle", dict(x=x, y=y, r=r, fill=fc)))

    def frame(self, x, y_top, w, h, dashed=True, lw=0.7, fill=None):
        """A plain (usually dashed) frame around a group of boxes."""
        self._rect(x, y_top, w, h, dashed=dashed, lw=lw, fill=fill)

    def arc(self, p1, p2, rad=-0.6, lw=0.9, head=True):
        """A curved connector between two points (rad<0 bows upwards)."""
        self.ax.add_patch(FancyArrowPatch(
            (p1[0], -p1[1]), (p2[0], -p2[1]),
            arrowstyle="-|>" if head else "-", mutation_scale=8,
            linewidth=lw, color="black", shrinkA=0, shrinkB=0, clip_on=False,
            connectionstyle=f"arc3,rad={rad}"))
        self.ops.append(("arc", dict(p1=p1, p2=p2, rad=rad)))

    # ----------------------------------------------------- subclass helpers
    def record(self, kind, **kw):
        """Record a custom primitive so to_tex() can replay it.

        Kinds to_tex() understands on top of the built-ins:
          frect  x, y, w, h, fill, dashed   filled rectangle
          fpoly  pts, fill                  filled polygon (block arrows)
        Subclasses draw the shape themselves and call record() to register it
        for the TikZ export.
        """
        self.ops.append((kind, kw))

    # ------------------------------------------------------------ internals
    def _rect(self, x, y_top, w, h, dashed=False, lw=0.7, fill=None):
        face = fill if fill else ("none" if dashed else "white")
        self.ax.add_patch(Rectangle(
            (x, -(y_top + h)), w, h, fill=(face != "none"),
            facecolor=face if face != "none" else "none",
            edgecolor="black", linewidth=lw,
            linestyle=(0, (3, 2)) if dashed else "solid", clip_on=False))
        self.ops.append(("rect", dict(x=x, y=y_top, w=w, h=h, dashed=dashed,
                                      fill=fill)))

    # -------------------------------------------------------------- render
    def render(self, out_stem, extra_height=1.5, dpi=400, tikz=None,
               quiet=False):
        """Measure once (pass 1), then draw and save (pass 2) as PDF + PNG.

        Pass 1 uses a throw-away canvas only to learn the total height, so the
        figure is always exactly as tall as its content.
        """
        # pass 1 — measure. draw() may return the height, or set self.height
        fig = plt.figure(figsize=(self.page_w * MM, 10.0))
        self.ax = fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, self.page_w)
        self.ax.set_ylim(-10.0 / MM, 0)
        self.ax.axis("off")
        self.ops = []
        ret = self.draw()
        h = ret if isinstance(ret, (int, float)) else self.height
        plt.close(fig)
        self.height = h + extra_height

        # pass 2 — the real canvas, sized to the measured height
        fig = plt.figure(figsize=(self.page_w * MM, self.height * MM))
        self.ax = fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, self.page_w)
        self.ax.set_ylim(-self.height, 0)
        self.ax.axis("off")
        self.ops = []
        self.draw()
        for ext in ("pdf", "png"):
            fig.savefig(f"{out_stem}.{ext}", dpi=dpi)
        plt.close(fig)
        if not quiet:
            print(f"saved {out_stem}.pdf/.png  ({self.page_w:.0f} x "
                  f"{self.height:.0f} mm)")
        if tikz:
            self.to_tex(tikz)
        return self.height

    def draw(self):
        """Override in a subclass, or monkey-patch.

        Return the total height in mm, or set self.height and return None.
        """
        raise NotImplementedError("subclass Canvas and implement draw()")

    # ---------------------------------------------------------- TikZ export
    def to_tex(self, path):
        """Replay the recorded layout as TikZ with absolute mm coordinates.

        The result is the same picture as the PDF/PNG, not a re-typeset
        approximation: every line is a finished node pinned to the baseline
        the engine measured, because letting TeX re-wrap the paragraph follows
        rules this layout does not model and pushes text out of its boxes.
        """
        zh = self.lang == "zh"
        out = [
            "% Generated by boxflow.Canvas.to_tex() — the same layout as the",
            "% matplotlib PDF/PNG. Regenerate rather than hand-edit: changing a",
            "% string here will not re-wrap or resize its box.",
            r"\documentclass[border=6pt]{standalone}",
            "",
            r"\usepackage{fontspec}",
            r"\setmainfont{Times New Roman}[",
            r"  BoldFont       = Times New Roman Bold,",
            r"  ItalicFont     = Times New Roman Italic,",
            r"  BoldItalicFont = Times New Roman Bold Italic]",
        ]
        if zh:
            out += [
                r"\usepackage{xeCJK}",
                r"\setCJKmainfont{SimSun}[AutoFakeBold=2.5]",
                # no glue between CJK and Latin: the widths the engine
                # measured assume none, and since every line is placed as a
                # finished node, glue could only push text out of its box
                r"\xeCJKsetup{CJKecglue={}}",
            ]
        out += [r"\usepackage{tikz}", r"\usetikzlibrary{arrows.meta}", ""]
        for c in self._tex_colours():
            out.append(r"\definecolor{%s}{HTML}{%s}" % (self._tex_name(c),
                                                        c[1:]))
        out += [
            "",
            r"\begin{document}",
            r"\begin{tikzpicture}[x=1mm, y=-1mm, font=\small,"
            r" line width=0.2mm]",
            r"  \tikzset{arr/.style={-{Latex[length=2.0mm,width=1.4mm]}}}",
            "",
        ]
        for op, a in self._ordered_ops():
            chunk = self._tex_op(op, a)
            if chunk:
                out.append(chunk)
        out += [r"\end{tikzpicture}", r"\end{document}", ""]
        Path(path).write_text("\n".join(out), encoding="utf-8")
        print(f"saved {path}")

    @staticmethod
    def _tex_name(colour):
        return "c" + colour[1:].upper()

    def _tex_colours(self):
        seen = []
        for _op, a in self.ops:
            c = (a.get("fill") or "").upper()
            if c.startswith("#") and c != "#FFFFFF" and c not in seen:
                seen.append(c)
        return seen

    def _ordered_ops(self):
        """Fills first, then frames, wires and circles, then text — so TikZ
        layers the figure the way matplotlib does."""
        order = {"frect": 0, "fpoly": 0, "fbox": 0, "rect": 1, "arrow": 2,
                 "arc": 2, "circle": 2, "text": 3}
        return sorted(self.ops, key=lambda ka: order.get(ka[0], 4))

    def _tex_fill(self, colour):
        """The `fill=…, ` prefix of a TikZ option list ('' when unfilled)."""
        if not colour or colour.upper() == "NONE":
            return ""
        if colour.upper() == "#FFFFFF":
            return "fill=white, "
        return "fill=%s, " % self._tex_name(colour)

    def _tex_fill_only(self, colour):
        prefix = self._tex_fill(colour)
        return prefix.rstrip(", ") if prefix else "fill=white"

    def _tex_op(self, op, a):
        if op in ("rect", "frect", "fbox"):
            style = "dashed, " if a.get("dashed") else ""
            return (r"  \draw[%s%s] (%.2f,%.2f) rectangle (%.2f,%.2f);"
                    % (self._tex_fill(a.get("fill")), style, a["x"], a["y"],
                       a["x"] + a["w"], a["y"] + a["h"]))
        if op == "fpoly":
            pts = " -- ".join("(%.2f,%.2f)" % (p[0], p[1]) for p in a["pts"])
            return (r"  \draw[%s] %s -- cycle;"
                    % (self._tex_fill_only(a.get("fill")), pts))
        if op == "arrow":
            style = "arr" if not a.get("dashed") else "arr, dashed"
            return "\n".join(
                r"  \draw[%s] (%.2f,%.2f) -- (%.2f,%.2f);"
                % (style, p0[0], p0[1], p1[0], p1[1])
                for p0, p1 in zip(a["pts"][:-1], a["pts"][1:]))
        if op == "arc":
            bend = "bend left" if a.get("rad", 0) < 0 else "bend right"
            return (r"  \draw[arr, %s] (%.2f,%.2f) to (%.2f,%.2f);"
                    % (bend, a["p1"][0], a["p1"][1], a["p2"][0], a["p2"][1]))
        if op == "circle":
            return (r"  \draw[%s] (%.2f,%.2f) circle (%.2f);"
                    % (self._tex_fill_only(a.get("fill")), a["x"], a["y"],
                       a["r"]))
        if op == "text":
            if not a.get("s"):
                return ""
            style = (r"\itshape" if a["style"] == "italic" else
                     r"\bfseries" if a["style"] == "bold" else "")
            opts = ["anchor=base west" if a["va"] == "baseline"
                    else "anchor=west", "inner sep=0pt"]
            if style:
                opts.append("font=" + style)
            if a.get("rotate"):
                opts.append("rotate=%g" % a["rotate"])
            if a.get("mask"):
                opts += ["fill=white", "inner sep=0.6pt"]
            return (r"  \node[%s] at (%.2f,%.2f) {%s};"
                    % (", ".join(opts), a["x"], a["y"], tex_escape(a["s"])))
        return ""


def tex_escape(s):
    """Escape the characters that would otherwise be read as LaTeX markup."""
    table = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
             "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
             "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(table.get(c, c) for c in s)
