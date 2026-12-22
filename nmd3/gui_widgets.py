"""Custom 4x-supersampled PIL anti-aliased aesthetic widgets & themes for NMD3 Daily Assistant.

Themes:
  - 雪月青岚 (Snow-Moonlight Ink-Wash & Azure Porcelain — Default light aesthetic)
  - 绯樱暮雪 (Sakura Twilight & Plum-Ink — Romantic soft rose aesthetic)
  - 幽夜水墨 (Moonlit Midnight Ink — Sleek dark mode)
"""

from __future__ import annotations

import math
import os
import random
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageTk

FONT_FAMILY = "Microsoft YaHei UI"

THEMES: Dict[str, Dict[str, str]] = {
    "雪月青岚": {
        "mode": "light",
        "bg": "#F2F6FC",
        "surface": "#FFFFFF",
        "surface_alt": "#F7FAFF",
        "surface_hover": "#EBF3FF",
        "border": "#DCE7F5",
        "divider": "#6EA8F7",
        "divider_soft": "#C9DEF8",
        "accent": "#2E7CF6",
        "accent_hover": "#1D68DE",
        "accent_soft": "#E7F1FF",
        "seal": "#E04F5F",
        "seal_hover": "#C83B4B",
        "success": "#10B981",
        "success_hover": "#059669",
        "warn": "#D97706",
        "danger": "#E11D48",
        "text": "#17253B",
        "text_sub": "#4C6280",
        "text_muted": "#94A3B8",
        "toggle_off": "#CBD5E1",
        "toggle_ring": "#B8C7DC",
        "header_top": "#121E36",
        "header_mid": "#213860",
        "header_bot": "#385B8E",
        "header_mtn1": "#182A4A",
        "header_mtn2": "#25406B",
        "header_particle": "#E2EEFF",
        "header_title": "#FFFFFF",
        "header_sub": "#BDD5F5",
        "log_bg": "#111827",
        "log_fg": "#E2E8F0",
        "input_bg": "#FFFFFF",
        "input_fg": "#17253B",
        "unimpl_bg": "#FFFBEB",
        "unimpl_border": "#F59E0B",
        "unimpl_bar": "#D97706",
        "unimpl_badge_bg": "#D97706",
        "unimpl_badge_fg": "#FFFFFF",
        "partial_badge_bg": "#E0F2FE",
        "partial_badge_fg": "#0369A1",
    },
    "绯樱暮雪": {
        "mode": "light",
        "bg": "#FCF5F8",
        "surface": "#FFFFFF",
        "surface_alt": "#FFF9FB",
        "surface_hover": "#FDECF2",
        "border": "#F2DAE4",
        "divider": "#DF82A5",
        "divider_soft": "#F3CAD9",
        "accent": "#D4527E",
        "accent_hover": "#BC3D69",
        "accent_soft": "#FCE9F0",
        "seal": "#E04F5F",
        "seal_hover": "#C83B4B",
        "success": "#10B981",
        "success_hover": "#059669",
        "warn": "#D97706",
        "danger": "#E11D48",
        "text": "#2D1C28",
        "text_sub": "#745467",
        "text_muted": "#B096A5",
        "toggle_off": "#E2CED8",
        "toggle_ring": "#D7BAC9",
        "header_top": "#2B192E",
        "header_mid": "#4A2748",
        "header_bot": "#7D4066",
        "header_mtn1": "#361D38",
        "header_mtn2": "#5A2E52",
        "header_particle": "#FFD7E6",
        "header_title": "#FFF7FA",
        "header_sub": "#F7C8DB",
        "log_bg": "#1B141E",
        "log_fg": "#F5E6EE",
        "input_bg": "#FFFFFF",
        "input_fg": "#2D1C28",
        "unimpl_bg": "#FFFBEB",
        "unimpl_border": "#F59E0B",
        "unimpl_bar": "#D97706",
        "unimpl_badge_bg": "#D97706",
        "unimpl_badge_fg": "#FFFFFF",
        "partial_badge_bg": "#FCE7F3",
        "partial_badge_fg": "#9D174D",
    },
    "幽夜水墨": {
        "mode": "dark",
        "bg": "#0D1526",
        "surface": "#152036",
        "surface_alt": "#1A2842",
        "surface_hover": "#223456",
        "border": "#263859",
        "divider": "#3B82F6",
        "divider_soft": "#284066",
        "accent": "#38BDF8",
        "accent_hover": "#0EA5E9",
        "accent_soft": "#17314E",
        "seal": "#F43F5E",
        "seal_hover": "#E11D48",
        "success": "#34D399",
        "success_hover": "#10B981",
        "warn": "#FBBF24",
        "danger": "#FB7185",
        "text": "#E8F0FC",
        "text_sub": "#9BB0CE",
        "text_muted": "#607696",
        "toggle_off": "#324563",
        "toggle_ring": "#4A6185",
        "header_top": "#070D19",
        "header_mid": "#101E38",
        "header_bot": "#1D355C",
        "header_mtn1": "#0B1528",
        "header_mtn2": "#162A4C",
        "header_particle": "#BAE6FD",
        "header_title": "#F8FAFC",
        "header_sub": "#93C5FD",
        "log_bg": "#090F1C",
        "log_fg": "#CBD5E1",
        "input_bg": "#1B2942",
        "input_fg": "#E8F0FC",
        "unimpl_bg": "#241D12",
        "unimpl_border": "#B45309",
        "unimpl_bar": "#F59E0B",
        "unimpl_badge_bg": "#D97706",
        "unimpl_badge_fg": "#FFFBEB",
        "partial_badge_bg": "#164E63",
        "partial_badge_fg": "#7DD3FC",
    },
}


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def _lerp_color(c1: str, c2: str, t: float) -> Tuple[int, int, int]:
    r1, g1, b1, _ = _hex_to_rgba(c1)
    r2, g2, b2, _ = _hex_to_rgba(c2)
    return (
        int(r1 + (r2 - r1) * t),
        int(g1 + (g2 - g1) * t),
        int(b1 + (b2 - b1) * t),
    )


def _composite_bg(img_rgba: Image.Image, bg_hex: str) -> ImageTk.PhotoImage:
    bg = Image.new("RGBA", img_rgba.size, _hex_to_rgba(bg_hex, 255))
    merged = Image.alpha_composite(bg, img_rgba).convert("RGB")
    return ImageTk.PhotoImage(merged)


class IconCache:
    """Generates and caches silky 4x-supersampled anti-aliased UI icons for a given theme."""

    def __init__(self, theme: Dict[str, str]):
        self.theme = theme
        self._cache: Dict[str, ImageTk.PhotoImage] = {}

    def circle_check(self, checked: bool, hover: bool, disabled: bool, bg_hex: str) -> ImageTk.PhotoImage:
        key = f"cc_{int(checked)}_{int(hover)}_{int(disabled)}_{bg_hex}"
        if key in self._cache:
            return self._cache[key]

        size = 18
        s = 4
        W = size * s
        im = Image.new("RGBA", (W, W), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)

        pad = 2 * s
        if checked:
            fill_hex = self.theme["text_muted"] if disabled else (
                self.theme["accent_hover"] if hover else self.theme["accent"]
            )
            draw.ellipse([pad, pad, W - pad, W - pad], fill=_hex_to_rgba(fill_hex))
            # Crisp anti-aliased white checkmark
            pts = [
                (W * 0.29, W * 0.52),
                (W * 0.44, W * 0.67),
                (W * 0.72, W * 0.35),
            ]
            draw.line(pts, fill=(255, 255, 255, 255), width=int(2.1 * s), joint="curve")
            # Round end caps
            r_cap = int(1.0 * s)
            for px, py in pts:
                draw.ellipse([px - r_cap, py - r_cap, px + r_cap, py + r_cap], fill=(255, 255, 255, 255))
        else:
            ring_hex = self.theme["accent"] if (hover and not disabled) else self.theme["toggle_ring"]
            inner_fill = _hex_to_rgba(self.theme["accent_soft"], 160) if (hover and not disabled) else (0, 0, 0, 0)
            draw.ellipse(
                [pad, pad, W - pad, W - pad],
                fill=inner_fill,
                outline=_hex_to_rgba(ring_hex),
                width=int(1.6 * s),
            )

        small = im.resize((size, size), Image.Resampling.LANCZOS)
        photo = _composite_bg(small, bg_hex)
        self._cache[key] = photo
        return photo

    def pill_switch(self, on: bool, hover: bool, bg_hex: str) -> ImageTk.PhotoImage:
        key = f"ps_{int(on)}_{int(hover)}_{bg_hex}"
        if key in self._cache:
            return self._cache[key]

        w, h = 36, 20
        s = 4
        W, H = w * s, h * s
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)

        track_hex = (
            (self.theme["accent_hover"] if hover else self.theme["accent"])
            if on
            else (self.theme["toggle_ring"] if hover else self.theme["toggle_off"])
        )
        draw.rounded_rectangle([0, 0, W - 1, H - 1], radius=H // 2, fill=_hex_to_rgba(track_hex))

        # White gliding thumb with subtle shadow
        margin = 3 * s
        diam = H - 2 * margin
        tx = (W - margin - diam) if on else margin
        draw.ellipse([tx, margin + s, tx + diam, margin + diam + s], fill=(0, 0, 0, 35))
        draw.ellipse([tx, margin, tx + diam, margin + diam], fill=(255, 255, 255, 255))

        small = im.resize((w, h), Image.Resampling.LANCZOS)
        photo = _composite_bg(small, bg_hex)
        self._cache[key] = photo
        return photo

    def info_badge(self, hover: bool, bg_hex: str) -> ImageTk.PhotoImage:
        key = f"info_{int(hover)}_{bg_hex}"
        if key in self._cache:
            return self._cache[key]

        size = 16
        s = 4
        W = size * s
        im = Image.new("RGBA", (W, W), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        color = self.theme["accent"] if hover else self.theme["divider"]
        fill = _hex_to_rgba(self.theme["accent_soft"], 230) if hover else (0, 0, 0, 0)
        pad = 1 * s
        draw.ellipse([pad, pad, W - pad, W - pad], fill=fill, outline=_hex_to_rgba(color), width=int(1.4 * s))
        # Draw 'i' dot & stem
        cx = W // 2
        draw.ellipse([cx - 4, int(W * 0.24), cx + 4, int(W * 0.24) + 8], fill=_hex_to_rgba(color))
        draw.rounded_rectangle(
            [cx - 3, int(W * 0.44), cx + 3, int(W * 0.76)],
            radius=3,
            fill=_hex_to_rgba(color),
        )
        small = im.resize((size, size), Image.Resampling.LANCZOS)
        photo = _composite_bg(small, bg_hex)
        self._cache[key] = photo
        return photo

    def rounded_button(
        self,
        w: int,
        h: int,
        fill_hex: str,
        border_hex: Optional[str],
        bg_hex: str,
        radius: int = 8,
    ) -> ImageTk.PhotoImage:
        key = f"rb_{w}_{h}_{fill_hex}_{border_hex}_{bg_hex}_{radius}"
        if key in self._cache:
            return self._cache[key]
        s = 3
        W, H = w * s, h * s
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        draw.rounded_rectangle(
            [s, s, W - s - 1, H - s - 1],
            radius=radius * s,
            fill=_hex_to_rgba(fill_hex),
            outline=_hex_to_rgba(border_hex) if border_hex else None,
            width=s if border_hex else 0,
        )
        small = im.resize((w, h), Image.Resampling.LANCZOS)
        photo = _composite_bg(small, bg_hex)
        self._cache[key] = photo
        return photo


def build_ink_header_banner(width: int, height: int, theme: Dict[str, str]) -> ImageTk.PhotoImage:
    """Render an atmospheric Ink-Wash Mountain, Crescent Moon, drifting Snow/Sakura Petals,
    and Vermilion Ninja Seal ('忍') banner image."""
    w = max(400, int(width))
    h = max(64, int(height))
    im = Image.new("RGBA", (w, h), _hex_to_rgba(theme["header_top"]))
    draw = ImageDraw.Draw(im)

    # 1. Vertical twilight gradient
    for y in range(h):
        t = y / max(1, h - 1)
        if t < 0.55:
            rgb = _lerp_color(theme["header_top"], theme["header_mid"], t / 0.55)
        else:
            rgb = _lerp_color(theme["header_mid"], theme["header_bot"], (t - 0.55) / 0.45)
        draw.line([(0, y), (w, y)], fill=(rgb[0], rgb[1], rgb[2], 255))

    # 2. Dreamy translucent moonlit halo + delicate crescent moon (properly alpha-composited!)
    moon_x = int(w * 0.46)
    moon_y = int(h * 0.36)
    halo = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    hd = ImageDraw.Draw(halo)
    for r, alpha in ((52, 16), (34, 24), (22, 36)):
        hd.ellipse(
            [moon_x - r, moon_y - r, moon_x + r, moon_y + r],
            fill=_hex_to_rgba(theme["header_particle"], alpha),
        )
    im = Image.alpha_composite(im, halo)

    # Crisp crescent rendered on its own transparent layer so cutout is transparent (reveals night sky!)
    moon_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(moon_layer)
    mr = 14
    md.ellipse([moon_x - mr, moon_y - mr, moon_x + mr, moon_y + mr], fill=(255, 251, 238, 240))
    md.ellipse([moon_x - mr + 7, moon_y - mr - 4, moon_x + mr + 7, moon_y + mr - 4], fill=(0, 0, 0, 0))
    im = Image.alpha_composite(im, moon_layer)

    # 3. Layered translucent ink-wash mountain silhouettes along bottom
    mtns = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    mtnd = ImageDraw.Draw(mtns)
    m1_pts = [(0, h)]
    for x in range(0, w + 40, 40):
        wave = math.sin(x * 0.0085 + 0.6) * 14 + math.cos(x * 0.021) * 7
        m1_pts.append((x, int(h * 0.68 + wave)))
    m1_pts.append((w, h))
    mtnd.polygon(m1_pts, fill=_hex_to_rgba(theme["header_mtn2"], 155))

    m2_pts = [(0, h)]
    for x in range(0, w + 32, 32):
        wave = math.sin(x * 0.011 + 2.2) * 10 + math.cos(x * 0.027) * 5
        m2_pts.append((x, int(h * 0.80 + wave)))
    m2_pts.append((w, h))
    mtnd.polygon(m2_pts, fill=_hex_to_rgba(theme["header_mtn1"], 215))
    im = Image.alpha_composite(im, mtns)

    # 4. Deterministic delicate drifting snow / sakura petals (alpha-composited!)
    petals = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pd = ImageDraw.Draw(petals)
    rng = random.Random(2026)
    for _ in range(38):
        px = rng.randint(20, w - 20)
        py = rng.randint(6, h - 8)
        pr = rng.choice([1, 1, 2, 2, 3])
        alpha = rng.randint(55, 175)
        pd.ellipse([px - pr, py - pr, px + pr, py + pr], fill=_hex_to_rgba(theme["header_particle"], alpha))
    im = Image.alpha_composite(im, petals)

    # 5. Traditional vermilion ninja ink seal stamp on the left
    draw = ImageDraw.Draw(im)
    sx, sy, sz = 18, (h - 36) // 2, 36
    draw.rounded_rectangle(
        [sx, sy, sx + sz, sy + sz],
        radius=7,
        fill=_hex_to_rgba(theme["seal"], 235),
        outline=(255, 220, 220, 180),
        width=1,
    )
    seal_font = None
    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for fname in ("msyhbd.ttc", "msyh.ttc", "simhei.ttf", "simsun.ttc"):
        fpath = fonts_dir / fname
        if fpath.exists():
            try:
                seal_font = ImageFont.truetype(str(fpath), 20)
                break
            except Exception:
                continue
    if seal_font is None:
        seal_font = ImageFont.load_default()
    draw.text((sx + 8, sy + 5), "忍", fill=(255, 250, 245, 255), font=seal_font)

    return ImageTk.PhotoImage(im.convert("RGB"))


class HoverTooltip:
    """Clean borderless floating tooltip card shown on hover over (i) badges."""

    def __init__(self, widget: tk.Widget, text: str, theme: Dict[str, str]):
        self.widget = widget
        self.text = text
        self.theme = theme
        self._tip: Optional[tk.Toplevel] = None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<Button-1>", self._toggle, add="+")

    def _toggle(self, _e=None) -> None:
        if self._tip:
            self._hide()
        else:
            self._show()

    def _show(self, _e=None) -> None:
        if self._tip or not self.text:
            return
        x = self.widget.winfo_rootx() + 18
        y = self.widget.winfo_rooty() + 20
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        tip.attributes("-topmost", True)
        tip.wm_geometry(f"+{x}+{y}")

        frame = tk.Frame(
            tip,
            bg=self.theme["surface"],
            highlightbackground=self.theme["divider"],
            highlightthickness=1,
            padx=10,
            pady=7,
        )
        frame.pack()
        tk.Label(
            frame,
            text=self.text,
            bg=self.theme["surface"],
            fg=self.theme["text"],
            font=(FONT_FAMILY, 9),
            justify="left",
            wraplength=310,
        ).pack()
        self._tip = tip

    def _hide(self, _e=None) -> None:
        if self._tip:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None


class CircleToggle(tk.Frame):
    """Beautiful 4x anti-aliased circular checkbox replacing ugly Win98 ttk.Checkbutton."""

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        variable: tk.BooleanVar,
        icons: IconCache,
        theme: Dict[str, str],
        bg_hex: Optional[str] = None,
        font_size: int = 9,
        command: Optional[Callable[[], None]] = None,
        badge: str = "",
    ):
        if not bg_hex:
            try:
                pbg = str(parent.cget("bg"))
                bg_hex = pbg if pbg.startswith("#") else theme["surface"]
            except Exception:
                bg_hex = theme["surface"]
        self.bg_hex = bg_hex
        super().__init__(parent, bg=self.bg_hex, cursor="hand2")
        self.var = variable
        self.icons = icons
        self.theme = theme
        self.command = command
        self.badge = badge
        self._hover = False
        self._disabled = False

        self._img_lbl = tk.Label(self, bg=self.bg_hex, bd=0, cursor="hand2")
        self._img_lbl.pack(side="left", padx=(0, 6))

        self._txt_lbl = tk.Label(
            self,
            text=text,
            bg=self.bg_hex,
            fg=theme["text_sub"] if badge else theme["text"],
            font=(FONT_FAMILY, font_size),
            cursor="hand2",
            anchor="w",
        )
        self._txt_lbl.pack(side="left")

        bind_widgets = [self, self._img_lbl, self._txt_lbl]
        if badge:
            is_unimpl = ("未实现" in badge)
            b_bg = theme.get("unimpl_badge_bg", "#D97706") if is_unimpl else theme.get("partial_badge_bg", "#E0F2FE")
            b_fg = theme.get("unimpl_badge_fg", "#FFFFFF") if is_unimpl else theme.get("partial_badge_fg", "#0369A1")
            self._badge_lbl = tk.Label(
                self,
                text=badge,
                bg=b_bg,
                fg=b_fg,
                font=(FONT_FAMILY, 7, "bold"),
                padx=4,
                pady=0,
                cursor="hand2",
            )
            self._badge_lbl.pack(side="left", padx=(5, 0))
            bind_widgets.append(self._badge_lbl)

        for w in bind_widgets:
            w.bind("<Button-1>", self._on_click)
            w.bind("<Enter>", self._on_enter)
            w.bind("<Leave>", self._on_leave)

        self._trace_id = self.var.trace_add("write", lambda *_: self._refresh())
        self._refresh()

    def set_dimmed(self, dimmed: bool) -> None:
        self._disabled = bool(dimmed)
        self._refresh()

    def _on_click(self, _e=None) -> None:
        if self._disabled:  # dimmed = master switch off; must not flip hidden sub-options
            return
        self.var.set(not bool(self.var.get()))
        if self.command:
            self.command()

    def _on_enter(self, _e=None) -> None:
        if self._disabled:
            return
        self._hover = True
        self._refresh()

    def _on_leave(self, _e=None) -> None:
        self._hover = False
        self._refresh()

    def _refresh(self) -> None:
        checked = bool(self.var.get())
        photo = self.icons.circle_check(checked, self._hover, self._disabled, self.bg_hex)
        self._img_lbl.configure(image=photo)
        self._img_lbl._photo_ref = photo
        base_fg = self.theme["text_sub"] if self.badge else self.theme["text"]
        fg = self.theme["text_muted"] if self._disabled else (
            self.theme["accent"] if (self._hover and not checked) else base_fg
        )
        self._txt_lbl.configure(fg=fg)


class PillToggle(tk.Label):
    """Sleek 4x anti-aliased pill toggle switch for section master headers."""

    def __init__(
        self,
        parent: tk.Widget,
        variable: tk.BooleanVar,
        icons: IconCache,
        bg_hex: str,
        command: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent, bg=bg_hex, bd=0, cursor="hand2")
        self.var = variable
        self.icons = icons
        self.bg_hex = bg_hex
        self.command = command
        self._hover = False
        self.bind("<Button-1>", self._on_click)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.var.trace_add("write", lambda *_: self._refresh())
        self._refresh()

    def _on_click(self, _e=None) -> None:
        self.var.set(not bool(self.var.get()))
        if self.command:
            self.command()

    def _on_enter(self, _e=None) -> None:
        self._hover = True
        self._refresh()

    def _on_leave(self, _e=None) -> None:
        self._hover = False
        self._refresh()

    def _refresh(self) -> None:
        photo = self.icons.pill_switch(bool(self.var.get()), self._hover, self.bg_hex)
        self.configure(image=photo)
        self._photo_ref = photo


class RoundedButton(tk.Canvas):
    """Anti-aliased rounded pill button with smooth hover highlight and optional icon prefix."""

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        command: Callable[[], None],
        icons: IconCache,
        theme: Dict[str, str],
        style: str = "primary",  # primary | seal | success | ghost | chip
        width: int = 112,
        height: int = 32,
        font_size: int = 9,
        bg_hex: Optional[str] = None,
    ):
        self.bg_hex = bg_hex or theme["surface"]
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=self.bg_hex,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.text = text
        self.command = command
        self.icons = icons
        self.theme = theme
        self.style = style
        self.w = width
        self.h = height
        self.font_size = font_size
        self._hover = False
        self._disabled = False

        self.bind("<Button-1>", self._on_click)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self._redraw()

    def set_text(self, text: str) -> None:
        self.text = text
        self._redraw()

    def set_state(self, state: str) -> None:
        self._disabled = (state == "disabled")
        self.configure(cursor="" if self._disabled else "hand2")
        self._redraw()

    def _colors(self) -> Tuple[str, Optional[str], str]:
        t = self.theme
        if self._disabled:
            return t["toggle_off"], None, t["text_muted"]
        if self.style == "primary":
            return (t["accent_hover"] if self._hover else t["accent"]), None, "#FFFFFF"
        if self.style == "seal":
            return (t["seal_hover"] if self._hover else t["seal"]), None, "#FFFFFF"
        if self.style == "success":
            return (t["success_hover"] if self._hover else t["success"]), None, "#FFFFFF"
        if self.style == "chip":
            return (t["accent_soft"] if self._hover else t["surface_alt"]), t["divider_soft"], t["accent"]
        # ghost
        return (t["surface_hover"] if self._hover else t["surface"]), t["border"], t["text"]

    def _on_click(self, _e=None) -> None:
        if not self._disabled and self.command:
            self.command()

    def _on_enter(self, _e=None) -> None:
        if not self._disabled:
            self._hover = True
            self._redraw()

    def _on_leave(self, _e=None) -> None:
        self._hover = False
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        fill, border, fg = self._colors()
        radius = min(10, self.h // 2)
        photo = self.icons.rounded_button(self.w, self.h, fill, border, self.bg_hex, radius=radius)
        self._photo_ref = photo
        self.create_image(0, 0, anchor="nw", image=photo)
        weight = "bold" if self.style in ("primary", "seal", "success") else "normal"
        self.create_text(
            self.w // 2,
            self.h // 2,
            text=self.text,
            fill=fg,
            font=(FONT_FAMILY, self.font_size, weight),
        )


class SectionCard(tk.Frame):
    """Elevated porcelain card with an original left-aligned vertical accent bar, bold title,
    optional hover (i) tooltip, right-aligned master pill switch, and subtle bottom hairline."""

    def __init__(
        self,
        parent: tk.Widget,
        title: str,
        icons: IconCache,
        theme: Dict[str, str],
        master_var: Optional[tk.BooleanVar] = None,
        tooltip: str = "",
        on_master_toggle: Optional[Callable[[bool], None]] = None,
        status_badge: str = "",
        unimplemented: bool = False,
    ):
        self.unimplemented = bool(unimplemented)
        card_bg = theme.get("unimpl_bg", theme["surface"]) if self.unimplemented else theme["surface"]
        card_border = theme.get("unimpl_border", theme["border"]) if self.unimplemented else theme["border"]
        bar_col = theme.get("unimpl_bar", theme["accent"]) if self.unimplemented else theme["accent"]
        super().__init__(
            parent,
            bg=card_bg,
            highlightbackground=card_border,
            highlightthickness=2 if self.unimplemented else 1,
            padx=14,
            pady=11,
        )
        self.theme = theme
        self.card_bg = card_bg
        self.master_var = master_var
        self._child_toggles: List[CircleToggle] = []

        # Modern Desktop-Studio Header: [▎ Accent Bar] [Title] [Status Pill] [(i)] .... [Right Master PillSwitch]
        hdr = tk.Frame(self, bg=card_bg)
        hdr.pack(fill="x", pady=(0, 8))

        left_grp = tk.Frame(hdr, bg=card_bg)
        left_grp.pack(side="left", fill="x", expand=True)

        self._accent_bar = tk.Frame(left_grp, bg=bar_col, width=4, height=16)
        self._accent_bar.pack(side="left", padx=(0, 8), pady=2)
        self._accent_bar.pack_propagate(False)

        self.title_lbl = tk.Label(
            left_grp,
            text=title,
            bg=card_bg,
            fg=theme["text_sub"] if self.unimplemented else theme["text"],
            font=(FONT_FAMILY, 10, "bold"),
            anchor="w",
        )
        self.title_lbl.pack(side="left", padx=(0, 6))

        badge_txt = status_badge or ("未实现" if self.unimplemented else "")
        if badge_txt:
            is_unimpl_badge = self.unimplemented or ("未实现" in badge_txt)
            b_bg = theme.get("unimpl_badge_bg", "#D97706") if is_unimpl_badge else theme.get("partial_badge_bg", "#E0F2FE")
            b_fg = theme.get("unimpl_badge_fg", "#FFFFFF") if is_unimpl_badge else theme.get("partial_badge_fg", "#0369A1")
            tk.Label(
                left_grp,
                text=f" {badge_txt} ",
                bg=b_bg,
                fg=b_fg,
                font=(FONT_FAMILY, 8, "bold"),
                padx=3,
                pady=1,
            ).pack(side="left", padx=(0, 6))
            if self.unimplemented:
                tk.Label(
                    left_grp,
                    text="仅保存配置 · 暂不执行",
                    bg=card_bg,
                    fg=theme.get("unimpl_bar", theme["warn"]),
                    font=(FONT_FAMILY, 8),
                ).pack(side="left", padx=(0, 6))

        if tooltip:
            info_lbl = tk.Label(left_grp, bg=card_bg, bd=0, cursor="hand2")
            p_norm = icons.info_badge(False, card_bg)
            p_hov = icons.info_badge(True, card_bg)
            info_lbl.configure(image=p_norm)
            info_lbl._refs = (p_norm, p_hov)
            info_lbl.bind("<Enter>", lambda _e: info_lbl.configure(image=p_hov), add="+")
            info_lbl.bind("<Leave>", lambda _e: info_lbl.configure(image=p_norm), add="+")
            info_lbl.pack(side="left", padx=(0, 4))
            HoverTooltip(info_lbl, tooltip, theme)

        if master_var is not None:
            def _handle_master():
                val = bool(master_var.get())
                self._sync_dim(val)
                if on_master_toggle:
                    on_master_toggle(val)

            self.master_switch = PillToggle(hdr, master_var, icons, card_bg, command=_handle_master)
            self.master_switch.pack(side="right", padx=(6, 0))
            self.title_lbl.configure(cursor="hand2")
            self.title_lbl.bind("<Button-1>", lambda _e: self.master_switch._on_click())

        # Crisp 1px bottom hairline separating card header from content
        tk.Frame(self, bg=card_border, height=1).pack(fill="x", pady=(0, 9))

        self.body = tk.Frame(self, bg=card_bg)
        self.body.pack(fill="x", expand=True)

        if master_var is not None:
            master_var.trace_add("write", lambda *_: self._sync_dim(bool(master_var.get())))
            self._sync_dim(bool(master_var.get()))

    def register_toggle(self, toggle: CircleToggle) -> CircleToggle:
        self._child_toggles.append(toggle)
        if self.master_var is not None:
            toggle.set_dimmed(not bool(self.master_var.get()))
        return toggle

    def _sync_dim(self, active: bool) -> None:
        if self.unimplemented:
            self.title_lbl.configure(fg=self.theme["text"] if active else self.theme["text_sub"])
            if hasattr(self, "_accent_bar"):
                self._accent_bar.configure(bg=self.theme.get("unimpl_bar", self.theme["warn"]))
        else:
            self.title_lbl.configure(fg=self.theme["text"] if active else self.theme["text_muted"])
            if hasattr(self, "_accent_bar"):
                self._accent_bar.configure(bg=self.theme["accent"] if active else self.theme["border"])
        for t in self._child_toggles:
            t.set_dimmed(not active)


class DashedDivider(tk.Frame):
    """Soft dashed horizontal divider with optional centered tier caption (like Mystery Shop tiers)."""

    def __init__(self, parent: tk.Widget, theme: Dict[str, str], label: str = "", bg_hex: Optional[str] = None):
        if not bg_hex:
            try:
                pbg = str(parent.cget("bg"))
                bg_hex = pbg if pbg.startswith("#") else theme["surface"]
            except Exception:
                bg_hex = theme["surface"]
        bg = bg_hex
        super().__init__(parent, bg=bg)
        self.pack(fill="x", pady=(8, 7))
        if label:
            c1 = tk.Canvas(self, width=10, height=12, bg=bg, highlightthickness=0)
            c1.pack(side="left", fill="x", expand=True)
            c1.bind("<Configure>", lambda e, cv=c1: self._draw_dash(cv, theme["divider_soft"]))
            tk.Label(
                self,
                text=label,
                bg=bg,
                fg=theme["text_sub"],
                font=(FONT_FAMILY, 8),
                padx=10,
            ).pack(side="left")
            c2 = tk.Canvas(self, width=10, height=12, bg=bg, highlightthickness=0)
            c2.pack(side="left", fill="x", expand=True)
            c2.bind("<Configure>", lambda e, cv=c2: self._draw_dash(cv, theme["divider_soft"]))
        else:
            c = tk.Canvas(self, height=8, bg=bg, highlightthickness=0)
            c.pack(fill="x", expand=True)
            c.bind("<Configure>", lambda e, cv=c: self._draw_dash(cv, theme["divider_soft"]))

    @staticmethod
    def _draw_dash(cv: tk.Canvas, color: str) -> None:
        cv.delete("all")
        w = cv.winfo_width()
        y = cv.winfo_height() // 2
        if w > 4:
            cv.create_line(0, y, w, y, fill=color, dash=(4, 4), width=1)


class SegmentedTabBar(tk.Frame):
    """Clean horizontal underline navigation bar replacing clunky ttk.Notebook tabs."""

    def __init__(
        self,
        parent: tk.Widget,
        tabs: List[Tuple[str, str]],  # (key, label)
        theme: Dict[str, str],
        on_select: Callable[[str], None],
    ):
        super().__init__(parent, bg=theme["surface"], highlightbackground=theme["border"], highlightthickness=1)
        self.theme = theme
        self.on_select = on_select
        self._items: Dict[str, Tuple[tk.Frame, tk.Label, tk.Frame]] = {}
        self._active: str = tabs[0][0] if tabs else ""

        inner = tk.Frame(self, bg=theme["surface"])
        inner.pack(fill="x", padx=6)

        for key, label in tabs:
            cell = tk.Frame(inner, bg=theme["surface"], cursor="hand2")
            cell.pack(side="left", expand=True, fill="x", padx=2)
            lbl = tk.Label(
                cell,
                text=label,
                bg=theme["surface"],
                fg=theme["text_sub"],
                font=(FONT_FAMILY, 10),
                pady=9,
                cursor="hand2",
            )
            lbl.pack(fill="x")
            bar = tk.Frame(cell, bg=theme["surface"], height=3)
            bar.pack(fill="x", padx=12)

            for w in (cell, lbl):
                w.bind("<Button-1>", lambda _e, k=key: self.select(k))
                w.bind("<Enter>", lambda _e, k=key: self._on_hover(k, True))
                w.bind("<Leave>", lambda _e, k=key: self._on_hover(k, False))
            self._items[key] = (cell, lbl, bar)

        if self._active:
            self._apply_styles()

    def _on_hover(self, key: str, entering: bool) -> None:
        if key == self._active:
            return
        _, lbl, _ = self._items[key]
        lbl.configure(fg=self.theme["accent"] if entering else self.theme["text_sub"])

    def select(self, key: str) -> None:
        if key not in self._items:
            return
        self._active = key
        self._apply_styles()
        self.on_select(key)

    def _apply_styles(self) -> None:
        for k, (_, lbl, bar) in self._items.items():
            if k == self._active:
                lbl.configure(fg=self.theme["text"], font=(FONT_FAMILY, 10, "bold"))
                bar.configure(bg=self.theme["seal"])
            else:
                lbl.configure(fg=self.theme["text_sub"], font=(FONT_FAMILY, 10))
                bar.configure(bg=self.theme["surface"])


class SidebarNav(tk.Frame):
    """Original desktop-studio left vertical navigation rail with grouped sections & vermilion active pill."""

    def __init__(
        self,
        parent: tk.Widget,
        groups: List[Tuple[str, List[Tuple[str, str, str]]]],  # [(group_title, [(key, icon, label), ...])]
        theme: Dict[str, str],
        on_select: Callable[[str], None],
        width: int = 148,
    ):
        super().__init__(
            parent,
            bg=theme["surface"],
            highlightbackground=theme["border"],
            highlightthickness=1,
            width=width,
        )
        self.pack_propagate(False)
        self.theme = theme
        self.on_select = on_select
        self._items: Dict[str, Tuple[tk.Frame, tk.Frame, tk.Label, tk.Label]] = {}
        self._active: str = ""

        inner = tk.Frame(self, bg=theme["surface"])
        inner.pack(fill="both", expand=True, padx=6, pady=10)

        for g_idx, (g_title, entries) in enumerate(groups):
            if g_idx > 0:
                tk.Frame(inner, bg=theme["border"], height=1).pack(fill="x", padx=6, pady=(8, 6))
            tk.Label(
                inner,
                text=g_title,
                bg=theme["surface"],
                fg=theme["text_muted"],
                font=(FONT_FAMILY, 8, "bold"),
                anchor="w",
            ).pack(fill="x", padx=8, pady=(0, 4))

            for key, ico, label in entries:
                if not self._active:
                    self._active = key
                row = tk.Frame(inner, bg=theme["surface"], cursor="hand2")
                row.pack(fill="x", pady=2)
                bar = tk.Frame(row, bg=theme["surface"], width=3)
                bar.pack(side="left", fill="y", padx=(0, 6), pady=4)
                i_lbl = tk.Label(row, text=ico, bg=theme["surface"], fg=theme["text_sub"], font=(FONT_FAMILY, 10), width=2, cursor="hand2")
                i_lbl.pack(side="left", pady=6)
                t_lbl = tk.Label(row, text=label, bg=theme["surface"], fg=theme["text_sub"], font=(FONT_FAMILY, 9), anchor="w", cursor="hand2")
                t_lbl.pack(side="left", fill="x", expand=True, pady=6)
                for w in (row, i_lbl, t_lbl):
                    w.bind("<Button-1>", lambda _e, k=key: self.select(k))
                    w.bind("<Enter>", lambda _e, k=key: self._on_hover(k, True))
                    w.bind("<Leave>", lambda _e, k=key: self._on_hover(k, False))
                self._items[key] = (row, bar, i_lbl, t_lbl)

        self._apply_styles()

    def _on_hover(self, key: str, entering: bool) -> None:
        if key == self._active or key not in self._items:
            return
        row, _, i_lbl, t_lbl = self._items[key]
        bg = self.theme["surface_hover"] if entering else self.theme["surface"]
        fg = self.theme["accent"] if entering else self.theme["text_sub"]
        row.configure(bg=bg)
        i_lbl.configure(bg=bg, fg=fg)
        t_lbl.configure(bg=bg, fg=fg)

    def select(self, key: str) -> None:
        if key not in self._items:
            return
        self._active = key
        self._apply_styles()
        self.on_select(key)

    def _apply_styles(self) -> None:
        t = self.theme
        for k, (row, bar, i_lbl, t_lbl) in self._items.items():
            if k == self._active:
                row.configure(bg=t["accent_soft"])
                bar.configure(bg=t["seal"])
                i_lbl.configure(bg=t["accent_soft"], fg=t["seal"])
                t_lbl.configure(bg=t["accent_soft"], fg=t["text"], font=(FONT_FAMILY, 9, "bold"))
            else:
                row.configure(bg=t["surface"])
                bar.configure(bg=t["surface"])
                i_lbl.configure(bg=t["surface"], fg=t["text_sub"])
                t_lbl.configure(bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9))


class ActivityPillBar(tk.Frame):
    """Horizontally scrollable pill switcher for rotating seasonal activities with left/right arrows & ON/OFF dots."""

    def __init__(
        self,
        parent: tk.Widget,
        items: List[Tuple[str, tk.BooleanVar]],
        theme: Dict[str, str],
        on_select: Callable[[str], None],
        bg_hex: Optional[str] = None,
    ):
        self._bg = bg_hex or theme["surface"]
        super().__init__(parent, bg=self._bg)
        self.theme = theme
        self.on_select = on_select
        self._names: List[str] = [name for name, _ in items]
        self._active = self._names[0] if self._names else ""
        self._pills: Dict[str, Tuple[tk.Frame, tk.Label, tk.Label, tk.BooleanVar]] = {}
        self._scroll_x: float = 0.0
        self._hover_left = False
        self._hover_right = False

        # Left navigation arrow
        self._btn_left = tk.Label(
            self,
            text="‹",
            bg=theme["surface_alt"],
            fg=theme["text_sub"],
            font=(FONT_FAMILY, 12, "bold"),
            width=2,
            pady=1,
            highlightbackground=theme["border"],
            highlightthickness=1,
            cursor="hand2",
        )
        self._btn_left.pack(side="left", padx=(0, 5), pady=2)
        self._btn_left.bind("<Button-1>", lambda _e: self.scroll_left())
        self._btn_left.bind("<Enter>", lambda _e: self._set_arrow_hover("left", True))
        self._btn_left.bind("<Leave>", lambda _e: self._set_arrow_hover("left", False))

        # Clipped horizontal viewport (width=1 prevents expanding parent reqwidth beyond 670px even with 20+ activities!)
        self._canvas = tk.Canvas(
            self,
            bg=self._bg,
            height=32,
            width=1,
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(side="left", fill="x", expand=True)

        self._strip = tk.Frame(self._canvas, bg=self._bg)
        self._win_id = self._canvas.create_window((0, 0), window=self._strip, anchor="nw")

        # Right navigation arrow
        self._btn_right = tk.Label(
            self,
            text="›",
            bg=theme["surface_alt"],
            fg=theme["text_sub"],
            font=(FONT_FAMILY, 12, "bold"),
            width=2,
            pady=1,
            highlightbackground=theme["border"],
            highlightthickness=1,
            cursor="hand2",
        )
        self._btn_right.pack(side="right", padx=(5, 0), pady=2)
        self._btn_right.bind("<Button-1>", lambda _e: self.scroll_right())
        self._btn_right.bind("<Enter>", lambda _e: self._set_arrow_hover("right", True))
        self._btn_right.bind("<Leave>", lambda _e: self._set_arrow_hover("right", False))

        for name, en_var in items:
            f = tk.Frame(
                self._strip,
                bg=theme["surface_alt"],
                highlightbackground=theme["border"],
                highlightthickness=1,
                padx=7,
                pady=4,
                cursor="hand2",
            )
            f.pack(side="left", padx=(0, 5), pady=2)
            dot = tk.Label(
                f,
                text="●",
                bg=theme["surface_alt"],
                fg=theme["success"] if en_var.get() else theme["text_muted"],
                font=(FONT_FAMILY, 8),
                cursor="hand2",
            )
            dot.pack(side="left", padx=(0, 3))
            lbl = tk.Label(f, text=name, bg=theme["surface_alt"], fg=theme["text"], font=(FONT_FAMILY, 9), cursor="hand2")
            lbl.pack(side="left")
            for w in (f, dot, lbl):
                w.bind("<Button-1>", lambda _e, n=name: self.select(n))
                w.bind("<Shift-MouseWheel>", self._on_horiz_wheel)
            en_var.trace_add("write", lambda *_a, n=name: self._refresh_one(n))
            self._pills[name] = (f, dot, lbl, en_var)

        self._canvas.bind("<Configure>", lambda _e: self._sync_viewport())
        self._strip.bind("<Configure>", lambda _e: self._sync_viewport())
        self._canvas.bind("<Shift-MouseWheel>", self._on_horiz_wheel)

        self._apply_all()
        self.after_idle(self._sync_viewport)

    def _on_horiz_wheel(self, event):
        delta = getattr(event, "delta", 0)
        if delta > 0:
            self.scroll_left()
            return "break"
        if delta < 0:
            self.scroll_right()
            return "break"
        return None

    def _viewport_metrics(self) -> Tuple[int, int]:
        try:
            view_w = max(1, int(self._canvas.winfo_width()))
            strip_w = max(1, int(self._strip.winfo_reqwidth()))
            # Before first map, winfo_width() is 1; treat as fitting until realized
            if view_w <= 2:
                return strip_w, strip_w
            return view_w, strip_w
        except Exception:
            return 1, 1

    def _max_scroll(self) -> float:
        view_w, strip_w = self._viewport_metrics()
        return float(max(0, strip_w - view_w))

    def _set_scroll_x(self, x: float) -> None:
        max_x = self._max_scroll()
        self._scroll_x = max(0.0, min(max_x, float(x)))
        try:
            view_w, strip_w = self._viewport_metrics()
            self._canvas.configure(scrollregion=(0, 0, max(strip_w, view_w), 32))
            if strip_w > 0:
                self._canvas.xview_moveto(self._scroll_x / float(strip_w))
        except Exception:
            pass
        self._refresh_arrows()

    def _sync_viewport(self) -> None:
        if not self.winfo_exists():
            return
        try:
            h = max(30, int(self._strip.winfo_reqheight()))
            if int(self._canvas.cget("height")) != h:
                self._canvas.configure(height=h)
        except Exception:
            pass
        self._set_scroll_x(self._scroll_x)

    def can_scroll_left(self) -> bool:
        if self._max_scroll() > 2:
            return self._scroll_x > 1.0
        return bool(self._names) and self._active in self._names and self._names.index(self._active) > 0

    def can_scroll_right(self) -> bool:
        max_x = self._max_scroll()
        if max_x > 2:
            return self._scroll_x < max_x - 1.0
        return bool(self._names) and self._active in self._names and self._names.index(self._active) < len(self._names) - 1

    def scroll_left(self) -> None:
        """Scroll pill strip left when overflowing, or step to previous activity when all pills fit."""
        max_x = self._max_scroll()
        if max_x > 2:
            view_w, _ = self._viewport_metrics()
            step = max(120, int(view_w * 0.45))
            self._set_scroll_x(self._scroll_x - step)
        elif self._active in self._names:
            idx = self._names.index(self._active)
            if idx > 0:
                self.select(self._names[idx - 1])

    def scroll_right(self) -> None:
        """Scroll pill strip right when overflowing, or step to next activity when all pills fit."""
        max_x = self._max_scroll()
        if max_x > 2:
            view_w, _ = self._viewport_metrics()
            step = max(120, int(view_w * 0.45))
            self._set_scroll_x(self._scroll_x + step)
        elif self._active in self._names:
            idx = self._names.index(self._active)
            if idx < len(self._names) - 1:
                self.select(self._names[idx + 1])

    def ensure_visible(self, name: str) -> None:
        """Scroll horizontally just enough so the selected pill is completely visible."""
        if name not in self._pills:
            return
        max_x = self._max_scroll()
        if max_x <= 2:
            self._refresh_arrows()
            return
        try:
            view_w, _ = self._viewport_metrics()
            f = self._pills[name][0]
            px = float(f.winfo_x())
            pw = float(f.winfo_width() or f.winfo_reqwidth())
            if px < self._scroll_x:
                self._set_scroll_x(px)
            elif px + pw > self._scroll_x + view_w:
                self._set_scroll_x(px + pw - view_w + 4)
        except Exception:
            pass

    def _set_arrow_hover(self, side: str, hovering: bool) -> None:
        if side == "left":
            self._hover_left = hovering
        else:
            self._hover_right = hovering
        self._refresh_arrows()

    def _refresh_arrows(self) -> None:
        if not self.winfo_exists():
            return
        t = self.theme
        for btn, enabled, hov in (
            (self._btn_left, self.can_scroll_left(), self._hover_left),
            (self._btn_right, self.can_scroll_right(), self._hover_right),
        ):
            if not enabled:
                btn.configure(bg=t["surface_alt"], fg=t["text_muted"], highlightbackground=t["border"], cursor="")
            elif hov:
                btn.configure(bg=t["accent_soft"], fg=t["accent"], highlightbackground=t["accent"], cursor="hand2")
            else:
                btn.configure(bg=t["surface_alt"], fg=t["text"], highlightbackground=t["border"], cursor="hand2")

    def select(self, name: str) -> None:
        if name not in self._pills:
            return
        self._active = name
        self._apply_all()
        self.ensure_visible(name)
        self._refresh_arrows()
        self.on_select(name)

    def _refresh_one(self, name: str) -> None:
        if name not in self._pills:
            return
        t = self.theme
        f, dot, lbl, en_var = self._pills[name]
        is_sel = (name == self._active)
        bg = t["accent_soft"] if is_sel else t["surface_alt"]
        bd = t["accent"] if is_sel else t["border"]
        f.configure(bg=bg, highlightbackground=bd)
        dot.configure(bg=bg, fg=t["success"] if en_var.get() else t["text_muted"])
        lbl.configure(bg=bg, fg=t["accent"] if is_sel else t["text"], font=(FONT_FAMILY, 9, "bold" if is_sel else "normal"))

    def _apply_all(self) -> None:
        for name in self._pills:
            self._refresh_one(name)
        self._refresh_arrows()


class MultiCheckDropdown(tk.Frame):
    """Compact multi-select dropdown whose popover lists each option with a checkable circle on the right."""

    def __init__(
        self,
        parent: tk.Widget,
        options: List[Tuple[str, str]],  # [(value_key, display_label), ...]
        vars_map: Dict[str, tk.BooleanVar],
        icons: IconCache,
        theme: Dict[str, str],
        empty_text: str = "未选难度",
        all_text: str = "全难度 (D~SS+)",
        width_chars: int = 14,
        quick_presets: Optional[List[Tuple[str, List[str]]]] = None,
        on_change: Optional[Callable[[], None]] = None,
    ):
        super().__init__(
            parent,
            bg=theme["surface"],
            highlightbackground=theme["border"],
            highlightthickness=1,
            cursor="hand2",
        )
        self.options = options
        self.vars_map = vars_map
        self.icons = icons
        self.theme = theme
        self.empty_text = empty_text
        self.all_text = all_text
        self.quick_presets = quick_presets or []
        self.on_change = on_change
        self._dimmed = False
        self._hovered = False
        self._popup: Optional[tk.Toplevel] = None
        self._row_widgets: Dict[str, Tuple[tk.Frame, tk.Label, tk.Label]] = {}
        self._root_click_id: Optional[str] = None
        self._root_wheel_id: Optional[str] = None
        self._root_cfg_id: Optional[str] = None

        self._val_lbl = tk.Label(
            self,
            text="",
            bg=theme["surface"],
            fg=theme["text"],
            font=(FONT_FAMILY, 9),
            width=width_chars,
            anchor="w",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self._val_lbl.pack(side="left", fill="y")

        self._arrow_lbl = tk.Label(
            self,
            text="▾",
            bg=theme["surface"],
            fg=theme["text_sub"],
            font=(FONT_FAMILY, 9),
            padx=5,
            pady=2,
            cursor="hand2",
        )
        self._arrow_lbl.pack(side="right", fill="y")

        for w in (self, self._val_lbl, self._arrow_lbl):
            w.bind("<Button-1>", self._toggle_popup)
            w.bind("<Enter>", self._on_enter)
            w.bind("<Leave>", self._on_leave)

        self.bind("<Destroy>", self._on_destroy, add="+")
        for key, _lbl in self.options:
            if key in self.vars_map:
                self.vars_map[key].trace_add("write", self._on_var_changed)
        self._refresh_summary()

    def set_dimmed(self, dimmed: bool) -> None:
        self._dimmed = bool(dimmed)
        if self._dimmed:
            self._hovered = False
            self.close_popup()
        cur = "" if self._dimmed else "hand2"
        if self.winfo_exists():
            for w in (self, self._val_lbl, self._arrow_lbl):
                try:
                    w.configure(cursor=cur)
                except Exception:
                    pass
        self._refresh_summary()

    def selected_keys(self) -> List[str]:
        return [k for k, _lbl in self.options if k in self.vars_map and bool(self.vars_map[k].get())]

    def _format_summary(self) -> str:
        picked = self.selected_keys()
        if not picked:
            return self.empty_text
        if len(picked) == len(self.options):
            return self.all_text
        return "/".join(picked)

    def _refresh_summary(self) -> None:
        if not self.winfo_exists():
            return
        t = self.theme
        summary = self._format_summary()
        has_sel = bool(self.selected_keys())
        bg = t["surface_hover"] if (self._hovered or self._popup is not None) else t["surface"]
        bd = t["accent"] if (self._hovered or self._popup is not None) else t["border"]
        fg = t["text_muted"] if (self._dimmed or not has_sel) else t["text"]
        self.configure(bg=bg, highlightbackground=bd)
        self._val_lbl.configure(text=summary, bg=bg, fg=fg)
        self._arrow_lbl.configure(
            text="▴" if self._popup is not None else "▾",
            bg=bg,
            fg=t["accent"] if self._popup is not None else t["text_sub"],
        )

    def _on_var_changed(self, *_args) -> None:
        self._refresh_summary()
        self._refresh_popup_rows()
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                pass

    def _on_enter(self, _e=None) -> None:
        if self._dimmed:
            return
        self._hovered = True
        self._refresh_summary()

    def _on_leave(self, _e=None) -> None:
        self._hovered = False
        self._refresh_summary()

    def _toggle_popup(self, _e=None):
        if self._dimmed:
            return "break"
        if self._popup is not None and self._popup.winfo_exists():
            self.close_popup()
        else:
            self.open_popup()
        return "break"

    def open_popup(self) -> None:
        if self._dimmed:
            return
        if self._popup is not None and self._popup.winfo_exists():
            return
        t = self.theme
        pop = tk.Toplevel(self)
        pop.wm_overrideredirect(True)
        pop.attributes("-topmost", True)
        self._popup = pop
        self._row_widgets.clear()

        box = tk.Frame(
            pop,
            bg=t["surface"],
            highlightbackground=t["accent"],
            highlightthickness=1,
            padx=4,
            pady=4,
        )
        box.pack(fill="both", expand=True)

        for key, disp in self.options:
            row = tk.Frame(box, bg=t["surface"], padx=8, pady=5, cursor="hand2")
            row.pack(fill="x")
            lbl = tk.Label(
                row,
                text=disp,
                bg=t["surface"],
                fg=t["text"],
                font=(FONT_FAMILY, 9),
                anchor="w",
                width=11,
                cursor="hand2",
            )
            lbl.pack(side="left", fill="x", expand=True)
            checked = bool(self.vars_map[key].get()) if key in self.vars_map else False
            ico = tk.Label(
                row,
                image=self.icons.circle_check(checked, False, False, t["surface"]),
                bg=t["surface"],
                bd=0,
                cursor="hand2",
            )
            ico.pack(side="right", padx=(10, 0))
            self._row_widgets[key] = (row, lbl, ico)

            def _bind_row(k: str, r: tk.Frame, l: tk.Label, ic: tk.Label) -> None:
                def _click(_ev=None):
                    if k in self.vars_map:
                        self.vars_map[k].set(not bool(self.vars_map[k].get()))
                    return "break"

                def _ent(_ev=None):
                    c = bool(self.vars_map[k].get()) if k in self.vars_map else False
                    r.configure(bg=t["surface_hover"])
                    l.configure(bg=t["surface_hover"], fg=t["accent"])
                    ic.configure(bg=t["surface_hover"], image=self.icons.circle_check(c, True, False, t["surface_hover"]))

                def _lve(_ev=None):
                    c = bool(self.vars_map[k].get()) if k in self.vars_map else False
                    r.configure(bg=t["surface"])
                    l.configure(bg=t["surface"], fg=t["text"])
                    ic.configure(bg=t["surface"], image=self.icons.circle_check(c, False, False, t["surface"]))

                for w in (r, l, ic):
                    w.bind("<Button-1>", _click)
                    w.bind("<Enter>", _ent)
                    w.bind("<Leave>", _lve)

            _bind_row(key, row, lbl, ico)

        # Compact bottom bar with quick presets & Done button
        tk.Frame(box, bg=t["border"], height=1).pack(fill="x", padx=4, pady=(4, 4))
        foot = tk.Frame(box, bg=t["surface"], padx=4, pady=1)
        foot.pack(fill="x")

        presets = self.quick_presets or [("全选", [k for k, _ in self.options]), ("清空", [])]
        for p_lbl, p_vals in presets:
            pb = tk.Label(
                foot,
                text=p_lbl,
                bg=t["surface"],
                fg=t["accent"],
                font=(FONT_FAMILY, 8),
                padx=4,
                pady=2,
                cursor="hand2",
            )
            pb.pack(side="left")

            def _apply_preset(_ev=None, vals=set(p_vals)):
                for k, _ in self.options:
                    if k in self.vars_map:
                        self.vars_map[k].set(k in vals)
                return "break"

            pb.bind("<Button-1>", _apply_preset)

        done_btn = tk.Label(
            foot,
            text="确定",
            bg=t["accent"],
            fg="#FFFFFF",
            font=(FONT_FAMILY, 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        )
        done_btn.pack(side="right")
        done_btn.bind("<Button-1>", lambda _e: (self.close_popup(), "break")[1])

        pop.update_idletasks()
        pop_w = max(self.winfo_width(), pop.winfo_reqwidth())
        pop_h = pop.winfo_reqheight()
        x = self.winfo_rootx()
        y = self.winfo_rooty() + self.winfo_height() + 2
        scr_h = self.winfo_screenheight()
        if y + pop_h > scr_h - 36:
            y = max(10, self.winfo_rooty() - pop_h - 2)
        pop.wm_geometry(f"{pop_w}x{pop_h}+{x}+{y}")
        pop.bind("<Escape>", lambda _e: self.close_popup())

        root = self.winfo_toplevel()
        self._root_click_id = root.bind("<Button-1>", self._on_outside_click, add="+")
        self._root_wheel_id = root.bind("<MouseWheel>", self._on_root_wheel, add="+")
        self._root_cfg_id = root.bind("<Configure>", self._on_root_configure, add="+")
        self._refresh_summary()

    def _refresh_popup_rows(self) -> None:
        if self._popup is None or not self._popup.winfo_exists():
            return
        t = self.theme
        for key, (row, _lbl, ico) in self._row_widgets.items():
            if not row.winfo_exists():
                continue
            bg = row.cget("bg")
            checked = bool(self.vars_map[key].get()) if key in self.vars_map else False
            ico.configure(image=self.icons.circle_check(checked, bg == t["surface_hover"], False, bg))

    def _is_inside_self_or_popup(self, widget) -> bool:
        cur = widget
        while cur is not None:
            if cur is self or cur is self._popup:
                return True
            cur = getattr(cur, "master", None)
        return False

    def _on_outside_click(self, event) -> None:
        if self._popup is None or not self._popup.winfo_exists():
            self.close_popup()
            return
        if not self._is_inside_self_or_popup(getattr(event, "widget", None)):
            self.close_popup()

    def _on_root_wheel(self, event) -> None:
        if self._popup is not None and self._popup.winfo_exists():
            if not self._is_inside_self_or_popup(getattr(event, "widget", None)):
                self.close_popup()

    def _on_root_configure(self, event) -> None:
        if self._popup is not None and self._popup.winfo_exists():
            if getattr(event, "widget", None) is self.winfo_toplevel():
                self.close_popup()

    @staticmethod
    def _safe_unbind(widget: tk.Misc, sequence: str, funcid: Optional[str]) -> None:
        if not funcid:
            return
        try:
            cur = widget.bind(sequence) or ""
            lines = [ln for ln in cur.splitlines() if funcid not in ln]
            widget.bind(sequence, "\n".join(lines))
            widget.deletecommand(funcid)
        except Exception:
            pass

    def close_popup(self) -> None:
        try:
            root = self.winfo_toplevel()
            self._safe_unbind(root, "<Button-1>", self._root_click_id)
            self._safe_unbind(root, "<MouseWheel>", self._root_wheel_id)
            self._safe_unbind(root, "<Configure>", self._root_cfg_id)
        except Exception:
            pass
        self._root_click_id = None
        self._root_wheel_id = None
        self._root_cfg_id = None
        if self._popup is not None:
            try:
                if self._popup.winfo_exists():
                    self._popup.destroy()
            except Exception:
                pass
            self._popup = None
        self._row_widgets.clear()
        self._refresh_summary()

    def _on_destroy(self, _e=None) -> None:
        self.close_popup()


class ScrollablePage(tk.Frame):
    """Smooth mousewheel-scrollable vertical page canvas."""

    def __init__(self, parent: tk.Widget, bg_hex: str):
        super().__init__(parent, bg=bg_hex)
        self.canvas = tk.Canvas(self, bg=bg_hex, highlightthickness=0, bd=0)
        self.vscroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg_hex)

        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vscroll.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.vscroll.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._on_inner_cfg)
        self.canvas.bind("<Configure>", self._on_canvas_cfg)

    def _on_inner_cfg(self, _e=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_cfg(self, event) -> None:
        self.canvas.itemconfigure(self._win_id, width=event.width)

    def _on_mousewheel(self, event) -> None:
        if not self.canvas.winfo_exists() or not self.winfo_ismapped():
            return
        w = getattr(event, "widget", None)
        if w is not None:
            try:
                w_str = str(w).lower()
                w_cls = w.winfo_class()
                # Never scroll the background page when an open Combobox dropdown (popdown/Listbox),
                # right-side console/history Text, or Treeview is handling the wheel!
                if "popdown" in w_str or w_cls in ("Listbox", "Text", "Treeview"):
                    return
                # Only scroll when the hovered widget actually belongs to this ScrollablePage
                cur = w
                inside = False
                while cur is not None:
                    if cur is self:
                        inside = True
                        break
                    cur = getattr(cur, "master", None)
                if not inside:
                    return
            except Exception:
                pass
        # Only scroll if content exceeds visible height
        bbox = self.canvas.bbox("all")
        if bbox and (bbox[3] - bbox[1]) > self.canvas.winfo_height():
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
