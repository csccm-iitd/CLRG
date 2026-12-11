"""Explainer video, 3Blue1Brown style (Manim Community). Scenes follow video/narration.txt.
Render: manim -qh explainer.py Puzzle Coupling Law Construction Composition Close
Equations are drawn with matplotlib mathtext (no LaTeX needed) and loaded as SVG."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"            # Computer Modern, as in 3Blue1Brown videos
from manim import *

A = Path(__file__).resolve().parent / "assets"
TMP = Path(__file__).resolve().parent / "media" / "eq"; TMP.mkdir(parents=True, exist_ok=True)
BLUE_ = "#58C4DD"; RED_ = "#FC6255"; GOLD_ = "#F0AC5F"; GREEN_ = "#83C167"; GREY_ = "#888888"
config.background_color = "#0f0f12"


def eq(tex, h=0.8, color=WHITE):
    """matplotlib mathtext -> SVG mobject (scaled to height h)."""
    f = TMP / f"{abs(hash((tex, color)))}.svg"
    if not f.exists():
        c = color if isinstance(color, str) else ManimColor(color).to_hex()
        fig = plt.figure(figsize=(0.01, 0.01)); fig.text(0, 0, f"${tex}$", fontsize=40, color=c)
        fig.savefig(f, transparent=True, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
    return SVGMobject(str(f)).set_height(h)


def grid(arm, which, size=1.25):
    """2x2 grid of cat images: arm in {std, clrg}, which in {m1, m2, avg}."""
    ims = [ImageMobject(str(A / f"{arm}_{which}_{i}.png")).set_height(size) for i in range(4)]
    g = Group(*ims).arrange_in_grid(2, 2, buff=0.06)
    return g


def label(text, mob, color=WHITE, size=30):
    return Text(text, font_size=size, color=color).next_to(mob, UP, buff=0.2)


class Puzzle(Scene):
    def construct(self):
        title = Text("Average two good generators?", font_size=44).to_edge(UP)
        self.play(Write(title))
        g1, g2, ga = grid("std", "m1"), grid("std", "m2"), grid("std", "avg")
        Group(g1, g2, ga).arrange(RIGHT, buff=2.0).move_to(DOWN * 0.3)
        g2.shift(LEFT * 0.4); g1.shift(LEFT * 0.4)
        l1, l2 = label("model 1", g1), label("model 2", g2)
        self.play(FadeIn(g1, shift=UP * 0.2), FadeIn(l1)); self.play(FadeIn(g2, shift=UP * 0.2), FadeIn(l2))
        arrow = Arrow(g2.get_right(), ga.get_left(), color=GOLD_, buff=0.2)
        avg_t = Text("average\nthe weights", font_size=22, color=GOLD_).next_to(arrow, UP, buff=0.15)
        self.play(GrowArrow(arrow), FadeIn(avg_t))
        box = SurroundingRectangle(ga, color=RED_, buff=0.08)
        self.play(FadeIn(ga, scale=0.9)); self.play(Create(box))
        self.play(Write(Text("one blurry mean image", font_size=28, color=RED_).next_to(box, DOWN, buff=0.25)))
        self.wait(1.5)


class Coupling(Scene):
    def construct(self):
        title = Text("What a generator really learns", font_size=42).to_edge(UP)
        self.play(Write(title))
        cols = [BLUE_, GOLD_, GREEN_, RED_]
        for which, x, name in [("m1", -3.4, "model 1"), ("m2", 3.0, "model 2")]:
            dots = VGroup(*[Dot(radius=0.13, color=c) for c in cols]).arrange(DOWN, buff=0.85).move_to([x - 2.0, -0.4, 0])
            ims = Group(*[ImageMobject(str(A / f"std_{which}_{i}.png")).set_height(0.9) for i in range(4)])
            for i, im in enumerate(ims):
                im.move_to([x + 0.6, dots[i].get_center()[1], 0])
            head = Text(name, font_size=28).next_to(ims, UP, buff=0.3)
            nl = Text("noise", font_size=22, color=GREY_).next_to(dots, UP, buff=0.3)
            arrows = [Arrow(dots[i].get_right(), ims[i].get_left(), buff=0.12, color=cols[i], stroke_width=3,
                            max_tip_length_to_length_ratio=0.08) for i in range(4)]
            self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.1), FadeIn(nl), FadeIn(head), run_time=0.8)
            self.play(*[GrowArrow(ar) for ar in arrows], *[FadeIn(im) for im in ims], run_time=1.4)
        note = Text("Same noise, unrelated images: the coupling differs", font_size=28, color=GOLD_).to_edge(DOWN)
        self.play(Write(note)); self.wait(1.5)


class Law(Scene):
    def construct(self):
        title = Text("How much variety survives an average?", font_size=40).to_edge(UP)
        self.play(Write(title))
        formula = eq(r"\frac{\mathrm{Var}(\mathrm{average})}{\mathrm{Var}(\mathrm{member})}=\frac{1+(k-1)\,\bar\rho}{k}", h=1.1)
        formula.next_to(title, DOWN, buff=0.4)
        self.play(FadeIn(formula, shift=UP * 0.2))
        ax = Axes(x_range=[1, 16, 3], y_range=[0, 1.05, 0.25], x_length=7.5, y_length=3.6, tips=False,
                  axis_config={"color": GREY_, "include_numbers": False}).shift(DOWN * 1.0 + LEFT * 0.8)
        ticks = VGroup(*[Text(str(k), font_size=20, color=GREY_).next_to(ax.c2p(k, 0), DOWN, buff=0.12) for k in (1, 4, 7, 10, 13, 16)],
                       *[Text(f"{v:g}", font_size=20, color=GREY_).next_to(ax.c2p(1, v), LEFT, buff=0.12) for v in (0, 0.25, 0.5, 0.75, 1.0)])
        xl = Text("models averaged, k", font_size=22, color=GREY_).next_to(ax, DOWN, buff=0.55)
        self.play(Create(ax), FadeIn(xl), FadeIn(ticks))
        for rho, col, txt in [(0.0, RED_, r"\mathrm{independent}\ \ \bar\rho\approx 0"), (0.9, BLUE_, r"\mathrm{coupled}\ \ \bar\rho=0.9")]:
            c = ax.plot(lambda k, r=rho: (1 + (k - 1) * r) / k, x_range=[1, 16], color=col, stroke_width=5)
            t = eq(txt, h=0.32, color=col).next_to(c.get_end(), RIGHT, buff=0.15)
            self.play(Create(c), FadeIn(t), run_time=1.5)
        self.wait(1.5)


class Construction(Scene):
    def construct(self):
        title = Text("CLRG: fix the coupling by construction", font_size=40).to_edge(UP)
        self.play(Write(title))
        circ = Circle(radius=0.55, color=GREY_, fill_opacity=0.3).move_to(LEFT * 4.6 + UP * 1.0)
        ell = Ellipse(width=1.8, height=0.8, color=BLUE_, fill_opacity=0.3).rotate(0.4).move_to(LEFT * 2.6 + UP * 1.0)
        arr = Arrow(circ.get_right(), ell.get_left(), buff=0.1, color=GREY_)
        rl = Text("R: Gaussian optimal transport\n(public statistics)", font_size=22).next_to(VGroup(circ, ell), DOWN, buff=0.25)
        self.play(FadeIn(circ)); self.play(GrowArrow(arr), TransformFromCopy(circ, ell)); self.play(FadeIn(rl))
        net = VGroup(*[VGroup(*[Dot(radius=0.07, color=GREY_) for _ in range(n)]).arrange(DOWN, buff=0.22) for n in (3, 5, 5, 3)]).arrange(RIGHT, buff=0.45)
        lines = VGroup(*[Line(a.get_center(), b.get_center(), stroke_width=1, color=GREY_) for l1, l2 in zip(net[:-1], net[1:]) for a in l1 for b in l2])
        phi = VGroup(lines, net).move_to(RIGHT * 0.9 + UP * 1.0)
        pl = Text("φ: random features\n(public seed, frozen)", font_size=22).next_to(phi, DOWN, buff=0.25)
        self.play(Create(lines), FadeIn(net), FadeIn(pl))
        import numpy as np
        def heat(seed, color):
            v = np.random.default_rng(seed).normal(size=(5, 5))
            return VGroup(*[Square(0.22, stroke_width=0, fill_opacity=0.9, fill_color=interpolate_color(BLUE_E, RED_E, (x + 2.5) / 5))
                            for x in v.flatten()]).arrange_in_grid(5, 5, buff=0.02)
        w1, w2 = heat(1, BLUE_), heat(2, GOLD_)
        w1.move_to(RIGHT * 4.4 + UP * 1.7); w2.move_to(RIGHT * 4.4 + UP * 0.1)
        wl = Text("W: the only trained part", font_size=22, color=GOLD_).next_to(VGroup(w1, w2), DOWN, buff=0.2)
        self.play(FadeIn(w1), FadeIn(w2), FadeIn(wl))
        formula = eq(r"G_W(\epsilon)=R(\epsilon)+W\,\varphi(\epsilon)\quad\Rightarrow\quad G_{\bar W}=\frac{1}{2}\left(G_{W_1}+G_{W_2}\right)", h=0.75)
        formula.to_edge(DOWN, buff=1.0)
        self.play(Write(formula), run_time=2)
        self.play(Indicate(formula, color=BLUE_)); self.wait(1)
        g1, g2, ga = grid("clrg", "m1", 0.95), grid("clrg", "m2", 0.95), grid("clrg", "avg", 0.95)
        Group(g1, g2, ga).arrange(RIGHT, buff=0.7).to_edge(DOWN, buff=0.3)
        self.play(FadeOut(VGroup(circ, ell, arr, rl, phi, pl, w1, w2, wl)), formula.animate.next_to(title, DOWN, buff=0.3))
        for g, t in zip((g1, g2, ga), ("model 1", "model 2", "weight average")):
            self.play(FadeIn(g), FadeIn(Text(t, font_size=24, color=BLUE_ if t == "weight average" else WHITE).next_to(g, UP, buff=0.15)))
        self.play(Create(SurroundingRectangle(ga, color=BLUE_, buff=0.06))); self.wait(1.5)


class Composition(Scene):
    def construct(self):
        title = Text("One round, many clients", font_size=42).to_edge(UP)
        self.play(Write(title))
        img = ImageMobject(str(A / "fed_dog.png")); img.set_width(12.5).next_to(title, DOWN, buff=0.4)
        self.play(FadeIn(img, shift=UP * 0.2), run_time=1.5)
        cap = Text("each client sees one coat colour; their average covers them all", font_size=26, color=GOLD_).next_to(img, DOWN, buff=0.35)
        self.play(Write(cap)); self.wait(2.5)


class Close(Scene):
    def construct(self):
        a = Text("Collapse is not about quality.", font_size=44)
        b = Text("It is about coupling.", font_size=44, color=GOLD_).next_to(a, DOWN, buff=0.4)
        c = Text("Fix the coupling, and models compose.", font_size=44, color=BLUE_).next_to(b, DOWN, buff=0.4)
        for t in (a, b, c):
            self.play(Write(t), run_time=1.2)
        self.wait(1.5)
        self.play(FadeOut(VGroup(a, b, c)))
        self.play(Write(Text("From Collapse to Composition", font_size=50))); self.wait(1.5)
