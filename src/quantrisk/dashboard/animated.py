"""anime.js-powered hero and KPI widgets rendered via st.components.v1.html.

These widgets run inside Streamlit's sandboxed component iframe, which is the only
place arbitrary JavaScript executes in a Streamlit app. anime.js is loaded from a
CDN; if the CDN is unreachable the markup still renders statically (final KPI values
are baked into the HTML), so the dashboard degrades gracefully.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import streamlit.components.v1 as components

ANIME_CDN = "https://cdnjs.cloudflare.com/ajax/libs/animejs/3.2.1/anime.min.js"


@dataclass(frozen=True)
class KpiCard:
    """A single animated KPI tile.

    When ``display`` is set the tile shows that text verbatim and skips the count-up
    animation (used for non-numeric values such as a regime name or ``n/a``).
    """

    label: str
    value: float
    copy: str
    prefix: str = ""
    suffix: str = ""
    decimals: int = 0
    display: str | None = None

    @property
    def static_text(self) -> str:
        """The text shown before/without animation (CDN-failure fallback)."""
        if self.display is not None:
            return self.display
        return f"{self.prefix}{self.value:.{self.decimals}f}{self.suffix}"


def _theme_palette(light_theme: bool) -> dict[str, str]:
    """Return the color tokens used by both widgets for the active theme."""
    if light_theme:
        return {
            "surface": "#ffffff",
            "surface_strong": "#f8fbff",
            "border": "rgba(15,23,42,0.08)",
            "text": "#0f172a",
            "muted": "rgba(15,23,42,0.72)",
            "eyebrow": "#2563eb",
            "accent": "#7c83ff",
            "accent2": "#2dd4bf",
            "shadow": "0 10px 28px rgba(15,23,42,0.10)",
        }
    return {
        "surface": "rgba(255,255,255,0.04)",
        "surface_strong": "rgba(255,255,255,0.07)",
        "border": "rgba(255,255,255,0.08)",
        "text": "#f8fafc",
        "muted": "rgba(255,255,255,0.72)",
        "eyebrow": "#8fb3d9",
        "accent": "#7c83ff",
        "accent2": "#2dd4bf",
        "shadow": "0 18px 50px rgba(0,0,0,0.28)",
    }


def _fill(template: str, tokens: dict[str, str]) -> str:
    """Replace __TOKEN__ placeholders in a template with palette/data values."""
    filled = template
    for key, value in tokens.items():
        filled = filled.replace(f"__{key.upper()}__", value)
    return filled


_HERO_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; background: transparent; }
  * { box-sizing: border-box; font-family: "Inter", "Segoe UI", system-ui, sans-serif; }
  .hero {
    position: relative; overflow: hidden;
    padding: 1.5rem 1.6rem; border-radius: 20px;
    background: linear-gradient(135deg, __SURFACE_STRONG__, __SURFACE__);
    border: 1px solid __BORDER__; box-shadow: __SHADOW__;
  }
  .orb {
    position: absolute; width: 20rem; height: 20rem; border-radius: 999px;
    filter: blur(70px); opacity: 0.22; pointer-events: none; z-index: 0;
  }
  .orb-a { background: __ACCENT__; top: -9rem; right: -5rem; }
  .orb-b { background: __ACCENT2__; bottom: -11rem; left: -6rem; }
  .hero-inner { position: relative; z-index: 1; }
  .hero-row { display: flex; gap: 1.1rem; align-items: center; }
  .hero-logo-wrap {
    width: 4.6rem; height: 4.6rem; flex: 0 0 4.6rem;
    display: flex; align-items: center; justify-content: center;
    border-radius: 20px; background: __SURFACE__; border: 1px solid __BORDER__;
  }
  .hero-logo { width: 3.4rem; height: 3.4rem; }
  .hero-body { flex: 1; min-width: 0; }
  .hero-eyebrow {
    text-transform: uppercase; letter-spacing: 0.14em; font-size: 0.72rem;
    color: __EYEBROW__; margin-bottom: 0.5rem; font-weight: 600;
  }
  .hero-title { font-size: 2.1rem; font-weight: 800; line-height: 1.1; color: __TEXT__; margin-bottom: 0.5rem; }
  .hero-copy { color: __MUTED__; font-size: 0.97rem; max-width: 46rem; }
  .chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1rem; }
  .chip {
    padding: 0.4rem 0.8rem; border-radius: 999px; font-size: 0.82rem;
    color: __TEXT__; background: __SURFACE__; border: 1px solid __BORDER__;
  }
</style>
</head>
<body>
  <div class="hero">
    <div class="orb orb-a"></div>
    <div class="orb orb-b"></div>
    <div class="hero-inner">
      <div class="hero-row">
        __LOGO__
        <div class="hero-body">
          <div class="hero-eyebrow anim">__EYEBROW_TEXT__</div>
          <div class="hero-title anim">__TITLE__</div>
          <div class="hero-copy anim">__COPY__</div>
        </div>
      </div>
      <div class="chip-row">__CHIPS__</div>
    </div>
  </div>
  <script src="__CDN__"></script>
  <script>
    (function () {
      var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (typeof anime === "undefined" || reduce) { return; }
      document.querySelectorAll(".anim, .chip, .hero-logo-wrap").forEach(function (el) { el.style.opacity = 0; });
      anime({ targets: ".orb-a", translateX: 26, translateY: 20, scale: 1.12,
              direction: "alternate", loop: true, duration: 4200, easing: "easeInOutSine" });
      anime({ targets: ".orb-b", translateX: -22, translateY: -18, scale: 1.1,
              direction: "alternate", loop: true, duration: 4800, easing: "easeInOutSine" });
      var tl = anime.timeline({ easing: "easeOutExpo" });
      tl.add({ targets: ".hero-logo-wrap", opacity: [0, 1], scale: [0.85, 1], duration: 650 })
        .add({ targets: ".hero-eyebrow", opacity: [0, 1], translateY: [12, 0], duration: 650 }, "-=400")
        .add({ targets: ".hero-title", opacity: [0, 1], translateY: [18, 0], duration: 750 }, "-=450")
        .add({ targets: ".hero-copy", opacity: [0, 1], translateY: [12, 0], duration: 700 }, "-=500")
        .add({ targets: ".chip", opacity: [0, 1], translateY: [10, 0], duration: 600,
               delay: anime.stagger(80) }, "-=450");
    })();
  </script>
</body>
</html>
"""


_KPI_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; background: transparent; }
  * { box-sizing: border-box; font-family: "Inter", "Segoe UI", system-ui, sans-serif; }
  .kpi-row { display: grid; grid-template-columns: repeat(__COLUMNS__, minmax(0, 1fr)); gap: 1rem; }
  .kpi-card {
    position: relative; overflow: hidden;
    padding: 1.1rem 1.15rem 1.25rem; border-radius: 16px;
    background: __SURFACE__; border: 1px solid __BORDER__; box-shadow: __SHADOW__;
  }
  .kpi-accent {
    position: absolute; left: 0; top: 0; height: 3px; width: 100%;
    transform: scaleX(0); transform-origin: left center;
    background: linear-gradient(90deg, __ACCENT__, __ACCENT2__);
  }
  .kpi-label {
    text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.74rem;
    color: __EYEBROW__; font-weight: 600; min-height: 2.1em;
  }
  .kpi-value { font-size: 1.75rem; font-weight: 800; color: __TEXT__; margin: 0.3rem 0; }
  .kpi-copy { color: __MUTED__; font-size: 0.86rem; }
</style>
</head>
<body>
  <div class="kpi-row">__CARDS__</div>
  <script src="__CDN__"></script>
  <script>
    (function () {
      var DATA = __DATA__;
      function fmt(d, v) { return d.prefix + v.toFixed(d.decimals) + d.suffix; }
      var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (typeof anime === "undefined" || reduce) { return; }
      document.querySelectorAll(".kpi-card").forEach(function (el) { el.style.opacity = 0; });
      anime({ targets: ".kpi-card", opacity: [0, 1], translateY: [24, 0],
              duration: 850, delay: anime.stagger(110), easing: "easeOutCubic" });
      anime({ targets: ".kpi-accent", scaleX: [0, 1],
              duration: 850, delay: anime.stagger(110, { start: 180 }), easing: "easeOutCubic" });
      DATA.forEach(function (d, i) {
        if (!d.animate) { return; }
        var el = document.getElementById("kpi-val-" + i);
        var proxy = { v: 0 };
        anime({ targets: proxy, v: d.value, duration: 1600, delay: 260 + i * 110,
                easing: "easeOutExpo", update: function () { el.textContent = fmt(d, proxy.v); } });
      });
    })();
  </script>
</body>
</html>
"""


def animated_hero(
    *,
    title: str,
    eyebrow: str,
    copy: str,
    chips: list[str],
    logo_uri: str | None = None,
    light_theme: bool = False,
    height: int = 280,
) -> None:
    """Render an anime.js hero banner with a timeline reveal and drifting orbs."""
    palette = _theme_palette(light_theme)
    chip_html = "".join(f'<div class="chip">{chip}</div>' for chip in chips)
    logo_html = (
        f'<div class="hero-logo-wrap"><img class="hero-logo" src="{logo_uri}" alt="logo" /></div>'
        if logo_uri
        else ""
    )
    tokens = {
        **palette,
        "cdn": ANIME_CDN,
        "title": title,
        "eyebrow_text": eyebrow,
        "copy": copy,
        "chips": chip_html,
        "logo": logo_html,
    }
    components.html(_fill(_HERO_TEMPLATE, tokens), height=height)


def animated_kpi_row(
    cards: list[KpiCard],
    *,
    light_theme: bool = False,
    height: int = 170,
) -> None:
    """Render a row of KPI tiles with staggered entrance and count-up numbers."""
    data = [
        {
            "value": card.value,
            "prefix": card.prefix,
            "suffix": card.suffix,
            "decimals": card.decimals,
            "animate": card.display is None,
        }
        for card in cards
    ]
    card_html = "".join(
        f'<div class="kpi-card">'
        f'<div class="kpi-accent"></div>'
        f'<div class="kpi-label">{card.label}</div>'
        f'<div class="kpi-value" id="kpi-val-{index}">{card.static_text}</div>'
        f'<div class="kpi-copy">{card.copy}</div>'
        f"</div>"
        for index, card in enumerate(cards)
    )
    tokens = {
        **_theme_palette(light_theme),
        "cdn": ANIME_CDN,
        "columns": str(len(cards) or 1),
        "cards": card_html,
        "data": json.dumps(data),
    }
    components.html(_fill(_KPI_TEMPLATE, tokens), height=height)
