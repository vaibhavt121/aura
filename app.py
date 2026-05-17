"""
Aura Design Studio — Single-file Streamlit MVP

Run:
    streamlit run aura_design_studio.py

Install:
    pip install streamlit openai pillow

Environment option:
    export OPENAI_API_KEY="your-key"

Notes:
- Uses GPT models for prompt refinement: gpt-5.4 default, gpt-5.5 selectable.
- Uses GPT Image models for rendering, not DALL·E models.
- Demo mode is included so the app can be tested without an API key.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="Aura Design Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# CONSTANTS
# =============================================================================

APP_NAME = "Aura Design Studio"
APP_TAGLINE = "AI Interior Concept Studio"

GPT_PROMPT_MODELS: Dict[str, str] = {
    "GPT-5.4 — Default": "gpt-5.4",
    "GPT-5.5 — Advanced": "gpt-5.5",
}

GPT_IMAGE_MODELS: Dict[str, str] = {
    "GPT Image 2 — Best quality": "gpt-image-2",
    "GPT Image 1.5 — Balanced": "gpt-image-1.5",
    "GPT Image 1 — Compatible": "gpt-image-1",
}

ROOMS = [
    "Living Room",
    "Kitchen",
    "Master Bedroom",
    "Workstation Room",
    "Bathroom",
    "Balcony",
]

ROOM_ICONS = {
    "Living Room": "🛋️",
    "Kitchen": "🍳",
    "Master Bedroom": "🛏️",
    "Workstation Room": "💻",
    "Bathroom": "🚿",
    "Balcony": "🌿",
}

DESIGN_THEMES = [
    "Modern Minimal",
    "Japandi",
    "Luxury Beige",
    "Scandinavian",
    "Contemporary",
    "Dark Modern",
    "Indian Luxury",
    "Biophilic",
]

THEME_DNA = {
    "Modern Minimal": {
        "palette": "warm white, stone grey, ash wood, soft black accents",
        "materials": "microcement, pale oak, matte ceramic, brushed stainless steel",
        "lighting": "soft daylight, hidden cove lighting, 3000K warm LEDs",
        "avoid": "ornate decoration, clutter, busy patterns, heavy traditional furniture",
    },
    "Japandi": {
        "palette": "warm ivory, charcoal, muted sage, clay, natural wood",
        "materials": "oak, linen, rattan, handmade ceramics, washi paper texture",
        "lighting": "paper-lantern diffusion, calm daylight, warm low-glare lighting",
        "avoid": "chrome shine, neon colors, cold clinical finishes, visual clutter",
    },
    "Luxury Beige": {
        "palette": "ivory, champagne, caramel, taupe, antique gold",
        "materials": "travertine, bouclé, brass, marble, velvet, onyx accents",
        "lighting": "statement chandelier, brass sconces, warm ambient glow",
        "avoid": "cheap plastic, flat-pack look, fluorescent lighting, dull surfaces",
    },
    "Scandinavian": {
        "palette": "bright white, birch, dusty blue, soft terracotta, wool grey",
        "materials": "birch wood, wool, rattan, cotton, light painted brick",
        "lighting": "large windows, natural daylight, candle-like warm accents",
        "avoid": "heavy dark furniture, over-decoration, glossy gold luxury styling",
    },
    "Contemporary": {
        "palette": "warm neutrals, graphite, forest green, rust, muted brass",
        "materials": "textured panels, smoked glass, mixed metals, bold upholstery",
        "lighting": "designer pendants, architectural spotlights, linear LED details",
        "avoid": "dated traditional look, rustic farmhouse, random mismatched furniture",
    },
    "Dark Modern": {
        "palette": "charcoal, matte black, midnight navy, smoked oak, deep jewel tones",
        "materials": "black steel, smoked glass, dark oak, leather, velvet",
        "lighting": "dramatic warm spotlights, backlit shelves, low-key ambience",
        "avoid": "pastel colors, bright white walls, airy Scandinavian styling",
    },
    "Indian Luxury": {
        "palette": "warm ivory, sandstone, antique brass, teak, deep emerald accents",
        "materials": "teak wood, fluted stone, brass inlay, cane, marble, handwoven textiles",
        "lighting": "warm decorative sconces, soft chandelier glow, layered evening lighting",
        "avoid": "overcrowded decor, loud colors, plastic finishes, flat lighting",
    },
    "Biophilic": {
        "palette": "warm white, moss green, clay, walnut, natural stone",
        "materials": "wood, stone, linen, clay, indoor plants, textured plaster",
        "lighting": "natural daylight, dappled shadows, warm evening floor lamps",
        "avoid": "synthetic look, harsh lighting, empty sterile rooms, fake plants",
    },
}

ROOM_CONTEXT = {
    "Living Room": "conversation seating, layered rug, coffee table, art wall, balanced furniture layout",
    "Kitchen": "functional kitchen island, integrated appliances, clean countertop styling, pendant lights",
    "Master Bedroom": "calm bedroom sanctuary, upholstered bed, bedside lighting, soft curtains, premium bedding",
    "Workstation Room": "productive home office, ergonomic chair, floating desk, shelves, cable management",
    "Bathroom": "spa-inspired bathroom, floating vanity, walk-in shower, premium fixtures, large-format tiles",
    "Balcony": "outdoor retreat, weather-safe seating, planters, privacy screen, soft evening lights",
}

NEGATIVE_BASE = (
    "people, human faces, watermark, text, logo, blurry, low quality, cartoon, illustration, "
    "distorted perspective, fisheye, impossible geometry, messy clutter, poor lighting"
)

IMAGE_SIZE_OPTIONS = {
    "Landscape 1536×1024": "1536x1024",
    "Square 1024×1024": "1024x1024",
    "Portrait 1024×1536": "1024x1536",
}


# =============================================================================
# STATE
# =============================================================================

DEFAULT_STATE = {
    "api_key": os.getenv("OPENAI_API_KEY", ""),
    "ui_theme": "Light",
    "engine_mode": "Demo Mode",
    "prompt_model": "gpt-5.4",
    "image_model": "gpt-image-2",
    "image_size": "1536x1024",
    "image_quality": "high",
    "room": "Living Room",
    "design_theme": "Modern Minimal",
    "variations": 2,
    "floor_plan_bytes": None,
    "ref_images": [],
    "ref_names": [],
    "user_prompt": "",
    "enhanced_prompt": "",
    "negative_prompt": "",
    "generated_images": [],
    "history": [],
}

for key, value in DEFAULT_STATE.items():
    st.session_state.setdefault(key, value)


# =============================================================================
# CSS / THEME
# =============================================================================

def inject_css(mode: str) -> None:
    is_dark = mode == "Dark"
    if is_dark:
        bg = "#101114"
        card = "#17191f"
        card_2 = "#20232b"
        text = "#f4efe8"
        muted = "#b8aea2"
        border = "rgba(255,255,255,0.10)"
        accent = "#d8b36a"
        sidebar = "#0c0d10"
        header = "linear-gradient(135deg,#14161b,#272018)"
    else:
        bg = "#f8f5ef"
        card = "#ffffff"
        card_2 = "#f0e9dc"
        text = "#2f271e"
        muted = "#7c6b5a"
        border = "rgba(114,82,42,0.16)"
        accent = "#b8863c"
        sidebar = "#2d241a"
        header = "linear-gradient(135deg,#2d241a,#7a5525)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');

        :root {{
            --aura-bg: {bg};
            --aura-card: {card};
            --aura-card-2: {card_2};
            --aura-text: {text};
            --aura-muted: {muted};
            --aura-border: {border};
            --aura-accent: {accent};
            --aura-sidebar: {sidebar};
            --aura-header: {header};
        }}

        .stApp {{
            background: var(--aura-bg) !important;
            color: var(--aura-text) !important;
            font-family: Inter, sans-serif !important;
        }}
        .main .block-container {{ padding: 1rem 2rem 3rem !important; max-width: 1320px; }}
        [data-testid="stSidebar"] {{ background: var(--aura-sidebar) !important; }}
        [data-testid="stSidebar"] * {{ color: #f5ecdf !important; }}
        [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div,
        [data-testid="stSidebar"] .stTextInput input,
        [data-testid="stSidebar"] .stTextArea textarea {{
            background: rgba(255,255,255,0.07) !important;
            border: 1px solid rgba(255,255,255,0.12) !important;
            border-radius: 12px !important;
            color: #fff !important;
        }}

        .aura-hero {{
            background: var(--aura-header);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 28px;
            padding: 2rem 2.2rem;
            margin: 0.4rem 0 1.4rem 0;
            box-shadow: 0 24px 80px rgba(0,0,0,0.16);
        }}
        .aura-logo {{ font-family: 'Playfair Display', serif; font-size: 2.4rem; line-height: 1; color: #fff; letter-spacing: -0.02em; }}
        .aura-tagline {{ color: rgba(255,255,255,0.76); margin-top: .45rem; font-size: .95rem; }}
        .aura-pill {{
            display: inline-flex; align-items: center; gap: .4rem;
            padding: .42rem .85rem; border-radius: 999px;
            background: rgba(255,255,255,0.10); color: #fff;
            border: 1px solid rgba(255,255,255,0.16);
            font-size: .75rem; letter-spacing: .08em; text-transform: uppercase;
        }}
        .aura-card {{
            background: var(--aura-card);
            border: 1px solid var(--aura-border);
            border-radius: 22px;
            padding: 1.25rem;
            box-shadow: 0 16px 50px rgba(0,0,0,0.06);
        }}
        .aura-card-soft {{
            background: var(--aura-card-2);
            border: 1px solid var(--aura-border);
            border-radius: 18px;
            padding: 1rem;
        }}
        .aura-section {{
            font-size: .72rem; font-weight: 700; letter-spacing: .16em;
            text-transform: uppercase; color: var(--aura-accent); margin-bottom: .45rem;
        }}
        .aura-title {{ font-family: 'Playfair Display', serif; font-size: 1.5rem; color: var(--aura-text); margin-bottom: .25rem; }}
        .aura-muted {{ color: var(--aura-muted); font-size: .88rem; line-height: 1.6; }}
        .aura-chip {{
            display: inline-block; padding: .3rem .7rem; margin: .15rem .2rem .15rem 0;
            border-radius: 999px; border: 1px solid var(--aura-border);
            color: var(--aura-muted); background: var(--aura-card-2); font-size: .76rem;
        }}
        .prompt-box {{
            background: var(--aura-card-2); border: 1px solid var(--aura-border);
            border-left: 4px solid var(--aura-accent); border-radius: 16px;
            padding: 1rem; color: var(--aura-text); font-size: .88rem; line-height: 1.65;
            white-space: pre-wrap;
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 12px !important; border: 1px solid var(--aura-border) !important;
            background: var(--aura-card) !important; color: var(--aura-text) !important;
            font-weight: 600 !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: var(--aura-accent) !important; color: var(--aura-accent) !important;
        }}
        div[data-testid="stMetric"] {{
            background: var(--aura-card); border: 1px solid var(--aura-border);
            border-radius: 18px; padding: .8rem 1rem;
        }}
        textarea, input {{ border-radius: 12px !important; }}
        .stTabs [data-baseweb="tab-list"] {{ gap: .4rem; }}
        .stTabs [data-baseweb="tab"] {{
            background: var(--aura-card) !important; border-radius: 999px !important;
            border: 1px solid var(--aura-border) !important; padding: .5rem 1rem !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css(st.session_state.ui_theme)


# =============================================================================
# DATA HELPERS
# =============================================================================

@dataclass
class RenderResult:
    image: Image.Image
    prompt: str
    model: str
    created_at: float


def image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def safe_open_image(raw: bytes) -> Optional[Image.Image]:
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def detect_style_keywords(ref_images: List[bytes], selected_theme: str) -> List[str]:
    keywords = set()
    theme_map = {
        "Modern Minimal": ["minimal", "clean lines", "neutral palette"],
        "Japandi": ["japandi", "natural texture", "calm"],
        "Luxury Beige": ["luxury", "warm beige", "premium materials"],
        "Scandinavian": ["bright", "cosy", "light wood"],
        "Contemporary": ["contemporary", "bold accents", "layered lighting"],
        "Dark Modern": ["moody", "dark palette", "dramatic lighting"],
        "Indian Luxury": ["brass accents", "teak wood", "warm luxury"],
        "Biophilic": ["greenery", "natural stone", "organic warmth"],
    }
    keywords.update(theme_map.get(selected_theme, []))

    for raw in ref_images[:5]:
        img = safe_open_image(raw)
        if img is None:
            continue
        img.thumbnail((80, 80))
        pixels = list(img.getdata())
        if not pixels:
            continue
        avg_r = sum(p[0] for p in pixels) / len(pixels)
        avg_g = sum(p[1] for p in pixels) / len(pixels)
        avg_b = sum(p[2] for p in pixels) / len(pixels)
        brightness = (avg_r + avg_g + avg_b) / 3
        saturation = (max(avg_r, avg_g, avg_b) - min(avg_r, avg_g, avg_b)) / max(max(avg_r, avg_g, avg_b), 1)

        if brightness > 205:
            keywords.add("bright and airy")
        elif brightness < 85:
            keywords.add("low-light ambience")
        else:
            keywords.add("balanced lighting")

        if avg_r > avg_b + 18:
            keywords.add("warm tones")
        elif avg_b > avg_r + 18:
            keywords.add("cool undertone")

        if saturation < 0.08:
            keywords.add("monochrome harmony")
        elif saturation > 0.24:
            keywords.add("rich color accents")

    return sorted(keywords)[:10]


def build_base_prompt(user_prompt: str, room: str, theme: str, ref_keywords: List[str], has_floor_plan: bool) -> str:
    dna = THEME_DNA[theme]
    floor_text = "respecting the uploaded floor plan proportions and circulation" if has_floor_plan else "well-proportioned realistic room layout"
    ref_text = f"style influenced by references: {', '.join(ref_keywords)}" if ref_keywords else ""

    return (
        f"Create a photorealistic interior design concept for a {room}.\n"
        f"User brief: {user_prompt.strip()}\n"
        f"Room context: {ROOM_CONTEXT[room]}.\n"
        f"Design theme: {theme}.\n"
        f"Color palette: {dna['palette']}.\n"
        f"Materials: {dna['materials']}.\n"
        f"Lighting: {dna['lighting']}.\n"
        f"Layout instruction: {floor_text}.\n"
        f"Reference style: {ref_text}.\n"
        "Output should look like a premium architectural visualization: realistic scale, clean composition, "
        "professional camera angle, global illumination, natural shadows, refined styling, high-end finish."
    )


def build_negative_prompt(room: str, theme: str) -> str:
    return f"{NEGATIVE_BASE}, avoid {THEME_DNA[theme]['avoid']}, avoid elements not suitable for {room}"


def polish_prompt_with_gpt(api_key: str, model: str, base_prompt: str, negative_prompt: str) -> str:
    if not api_key:
        return base_prompt
    if OpenAI is None:
        st.warning("OpenAI package not installed. Run: pip install openai")
        return base_prompt

    try:
        client = OpenAI(api_key=api_key)
        response = client.responses.create(
            model=model,
            instructions=(
                "You are a senior interior design art director and architectural visualization prompt expert. "
                "Rewrite the user's interior design prompt into a concise but highly visual prompt for a GPT image model. "
                "Preserve all constraints. Add camera angle, materials, lighting, color harmony, and realistic spatial details. "
                "Do not mention policies. Return only the improved image prompt."
            ),
            input=f"Base prompt:\n{base_prompt}\n\nNegative constraints to respect:\n{negative_prompt}",
        )
        text = (response.output_text or "").strip()
        return text or base_prompt
    except Exception as exc:
        st.warning(f"Prompt enhancement skipped: {exc}")
        return base_prompt


def generate_with_gpt_image(api_key: str, image_model: str, prompt: str, size: str, quality: str, n: int) -> List[Image.Image]:
    if not api_key:
        raise ValueError("OpenAI API key is required for GPT Image generation.")
    if OpenAI is None:
        raise ImportError("OpenAI package not installed. Run: pip install openai")

    client = OpenAI(api_key=api_key)
    images: List[Image.Image] = []

    for idx in range(n):
        variant_prompt = f"{prompt}\n\nVariation {idx + 1}: keep the same design direction but change styling details subtly."
        result = client.images.generate(
            model=image_model,
            prompt=variant_prompt,
            size=size,
            quality=quality,
            n=1,
        )
        item = result.data[0]
        b64_img = getattr(item, "b64_json", None)
        if not b64_img:
            raise RuntimeError("Image response did not include base64 image data.")
        images.append(Image.open(io.BytesIO(base64.b64decode(b64_img))).convert("RGB"))
        time.sleep(0.2)

    return images


def demo_render(room: str, theme: str, prompt: str, variant: int, mode: str) -> Image.Image:
    seed_raw = f"{room}-{theme}-{prompt}-{variant}"
    seed = int(hashlib.md5(seed_raw.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)

    width, height = 1536, 1024
    is_dark_theme = mode == "Dark" or theme == "Dark Modern"
    palette = {
        "wall": (242, 237, 228) if not is_dark_theme else (38, 37, 40),
        "floor": (205, 187, 162) if not is_dark_theme else (58, 51, 45),
        "furniture": (220, 209, 194) if not is_dark_theme else (85, 78, 70),
        "accent": (184, 134, 60) if not is_dark_theme else (216, 179, 106),
        "text": (70, 55, 40) if not is_dark_theme else (230, 220, 205),
    }

    img = Image.new("RGB", (width, height), palette["wall"])
    draw = ImageDraw.Draw(img)

    # Back wall and floor perspective
    horizon = int(height * 0.62)
    draw.rectangle((0, horizon, width, height), fill=palette["floor"])
    for y in range(horizon, height, 42):
        draw.line((0, y, width, min(height, y + 20)), fill=tuple(max(c - 18, 0) for c in palette["floor"]), width=1)
    for x in range(-width, width * 2, 170):
        draw.line((x, horizon, int(width / 2 + (x - width / 2) * 1.7), height), fill=tuple(max(c - 16, 0) for c in palette["floor"]), width=1)

    # Large window
    win_x, win_y = int(width * 0.62), int(height * 0.12)
    win_w, win_h = int(width * 0.25), int(height * 0.38)
    glow = (246, 228, 190) if not is_dark_theme else (110, 86, 52)
    draw.rectangle((win_x, win_y, win_x + win_w, win_y + win_h), fill=glow, outline=palette["accent"], width=5)
    draw.line((win_x + win_w // 2, win_y, win_x + win_w // 2, win_y + win_h), fill=palette["accent"], width=3)
    draw.line((win_x, win_y + win_h // 2, win_x + win_w, win_y + win_h // 2), fill=palette["accent"], width=3)

    # Room furniture primitives
    f = palette["furniture"]
    a = palette["accent"]
    if room == "Living Room":
        draw.rounded_rectangle((160, 530, 780, 760), radius=35, fill=f, outline=a, width=3)
        draw.rounded_rectangle((190, 440, 750, 575), radius=28, fill=tuple(min(c + 18, 255) for c in f))
        draw.rounded_rectangle((290, 725, 690, 820), radius=20, fill=tuple(max(c - 22, 0) for c in f), outline=a, width=2)
        draw.rectangle((210, 160, 520, 390), fill=tuple(min(c + 8, 255) for c in f), outline=a, width=4)
    elif room == "Kitchen":
        draw.rectangle((90, 470, 760, 780), fill=f, outline=a, width=3)
        draw.rectangle((70, 450, 800, 485), fill=tuple(min(c + 35, 255) for c in f), outline=a, width=2)
        draw.rectangle((310, 630, 760, 865), fill=tuple(max(c - 12, 0) for c in f), outline=a, width=3)
        for x in [390, 560, 720]:
            draw.line((x, 85, x, 235), fill=a, width=3)
            draw.ellipse((x - 28, 220, x + 28, 280), fill=(250, 218, 148), outline=a)
    elif room == "Master Bedroom":
        draw.rounded_rectangle((260, 500, 860, 820), radius=28, fill=f, outline=a, width=3)
        draw.rectangle((260, 300, 860, 540), fill=tuple(max(c - 10, 0) for c in f), outline=a, width=3)
        draw.rounded_rectangle((300, 470, 820, 640), radius=20, fill=tuple(min(c + 35, 255) for c in f))
        draw.rectangle((180, 650, 245, 790), fill=tuple(max(c - 20, 0) for c in f), outline=a)
        draw.rectangle((875, 650, 940, 790), fill=tuple(max(c - 20, 0) for c in f), outline=a)
    elif room == "Workstation Room":
        draw.rectangle((170, 585, 850, 645), fill=f, outline=a, width=3)
        draw.rectangle((390, 330, 650, 520), fill=(30, 36, 48), outline=a, width=4)
        draw.rectangle((480, 520, 560, 585), fill=a)
        draw.rounded_rectangle((410, 650, 650, 850), radius=26, fill=tuple(max(c - 25, 0) for c in f), outline=a, width=3)
        for y in [180, 270, 360]:
            draw.rectangle((150, y, 600, y + 18), fill=a)
    elif room == "Bathroom":
        draw.ellipse((190, 620, 650, 820), fill=tuple(min(c + 38, 255) for c in f), outline=a, width=4)
        draw.rectangle((820, 560, 1260, 800), fill=f, outline=a, width=3)
        draw.rectangle((850, 230, 1230, 520), fill=tuple(min(c + 30, 255) for c in f), outline=a, width=4)
    else:  # Balcony
        draw.rectangle((0, 620, width, 648), fill=a)
        for x in range(60, width, 90):
            draw.rectangle((x, 520, x + 12, 760), fill=a)
        draw.rounded_rectangle((220, 610, 620, 790), radius=30, fill=f, outline=a, width=3)
        for i in range(8):
            px = 850 + i * 60
            draw.line((px, 730, px + rng.randint(-30, 30), 510 + rng.randint(-60, 60)), fill=(72, 128, 74), width=5)
            draw.ellipse((px - 25, 485, px + 25, 535), fill=(72, 128, 74))

    # Atmospheric overlay
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for r in range(420, 20, -30):
        alpha = int(22 * (r / 420))
        od.ellipse((win_x - r, win_y - r // 2, win_x + win_w + r, win_y + win_h + r), fill=(255, 220, 150, alpha))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    img = img.filter(ImageFilter.GaussianBlur(radius=0.55))

    draw = ImageDraw.Draw(img)
    draw.text((width // 2, height - 34), f"{APP_NAME} · Demo Preview", fill=palette["text"], anchor="mm")
    return img


# =============================================================================
# UI HELPERS
# =============================================================================

def section(label: str) -> None:
    st.markdown(f'<div class="aura-section">{label}</div>', unsafe_allow_html=True)


def show_prompt_box(text: str) -> None:
    st.markdown(f'<div class="prompt-box">{text}</div>', unsafe_allow_html=True)


def add_reference_files(files) -> None:
    if not files:
        return
    existing = set(st.session_state.ref_names)
    for file in files:
        if file.name in existing:
            continue
        st.session_state.ref_images.append(file.read())
        st.session_state.ref_names.append(file.name)
        existing.add(file.name)


# =============================================================================
# HEADER
# =============================================================================

st.markdown(
    f"""
    <div class="aura-hero">
        <div style="display:flex;justify-content:space-between;gap:1rem;align-items:flex-start;flex-wrap:wrap;">
            <div>
                <div class="aura-logo">✨ {APP_NAME}</div>
                <div class="aura-tagline">{APP_TAGLINE} · GPT-powered prompt refinement and GPT Image rendering</div>
            </div>
            <div class="aura-pill">MVP · GPT Native</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown(
        f"""
        <div style="text-align:center;padding:1rem 0 1.2rem;border-bottom:1px solid rgba(255,255,255,.10);margin-bottom:1rem;">
            <div style="font-size:2rem;">✨</div>
            <div style="font-family:Playfair Display,serif;font-size:1.4rem;color:white;">Aura</div>
            <div style="font-size:.68rem;letter-spacing:.18em;text-transform:uppercase;color:#d8b36a;">Design Studio</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section("Appearance")
    ui_theme = st.radio("Theme", ["Light", "Dark"], horizontal=True, index=["Light", "Dark"].index(st.session_state.ui_theme))
    if ui_theme != st.session_state.ui_theme:
        st.session_state.ui_theme = ui_theme
        st.rerun()

    section("Model Configuration")
    st.session_state.engine_mode = st.selectbox(
        "Render mode",
        ["Demo Mode", "OpenAI GPT Image"],
        index=["Demo Mode", "OpenAI GPT Image"].index(st.session_state.engine_mode),
        help="Demo Mode creates local preview renders. OpenAI GPT Image calls the OpenAI API.",
    )

    st.session_state.api_key = st.text_input(
        "OpenAI API Key",
        value=st.session_state.api_key,
        type="password",
        placeholder="sk-...",
        help="Also supported through OPENAI_API_KEY environment variable.",
    )

    prompt_label = st.selectbox(
        "GPT prompt model",
        list(GPT_PROMPT_MODELS.keys()),
        index=list(GPT_PROMPT_MODELS.values()).index(st.session_state.prompt_model)
        if st.session_state.prompt_model in GPT_PROMPT_MODELS.values()
        else 0,
    )
    st.session_state.prompt_model = GPT_PROMPT_MODELS[prompt_label]

    image_label = st.selectbox(
        "GPT image model",
        list(GPT_IMAGE_MODELS.keys()),
        index=list(GPT_IMAGE_MODELS.values()).index(st.session_state.image_model)
        if st.session_state.image_model in GPT_IMAGE_MODELS.values()
        else 0,
    )
    st.session_state.image_model = GPT_IMAGE_MODELS[image_label]

    size_label = st.selectbox("Image size", list(IMAGE_SIZE_OPTIONS.keys()), index=0)
    st.session_state.image_size = IMAGE_SIZE_OPTIONS[size_label]

    st.session_state.image_quality = st.selectbox("Image quality", ["high", "medium", "low", "auto"], index=0)
    st.caption(f"Default GPT model: `{st.session_state.prompt_model}`")

    section("Design Inputs")
    st.session_state.design_theme = st.selectbox(
        "Design theme",
        DESIGN_THEMES,
        index=DESIGN_THEMES.index(st.session_state.design_theme),
    )
    st.session_state.room = st.selectbox(
        "Room type",
        ROOMS,
        index=ROOMS.index(st.session_state.room),
        format_func=lambda r: f"{ROOM_ICONS[r]}  {r}",
    )
    st.session_state.variations = st.slider("Variations", min_value=1, max_value=4, value=st.session_state.variations)

    section("Floor Plan")
    floor_file = st.file_uploader("Upload floor plan", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
    if floor_file:
        st.session_state.floor_plan_bytes = floor_file.read()
        st.success(f"Loaded {floor_file.name}")

    section("Style References")
    ref_files = st.file_uploader(
        "Upload reference images",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    add_reference_files(ref_files)

    if st.session_state.ref_images:
        st.caption(f"{len(st.session_state.ref_images)} reference image(s) loaded")
        cols = st.columns(2)
        for i, raw in enumerate(st.session_state.ref_images[:6]):
            img = safe_open_image(raw)
            if img:
                with cols[i % 2]:
                    st.image(img, use_container_width=True)
        if st.button("Clear references", use_container_width=True):
            st.session_state.ref_images = []
            st.session_state.ref_names = []
            st.rerun()

    st.divider()
    if st.button("Reset Studio", use_container_width=True):
        keep_api = st.session_state.api_key
        keep_theme = st.session_state.ui_theme
        for key, value in DEFAULT_STATE.items():
            st.session_state[key] = value
        st.session_state.api_key = keep_api
        st.session_state.ui_theme = keep_theme
        st.rerun()


# =============================================================================
# MAIN APP
# =============================================================================

tab_studio, tab_outputs, tab_history = st.tabs(["Design Studio", "Generated Renders", "History"])

with tab_studio:
    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown('<div class="aura-card">', unsafe_allow_html=True)
        section("Creative Brief")
        st.session_state.user_prompt = st.text_area(
            "Describe what you want",
            value=st.session_state.user_prompt,
            height=180,
            placeholder=(
                "Example: Create a premium living room for a compact apartment. I want warm lighting, "
                "hidden storage, beige sofa, textured wall, plants, and a luxury but practical feel."
            ),
        )

        quick_cols = st.columns(3)
        quick_prompts = [
            "Premium beige living room with soft lighting and hidden storage",
            "Japandi bedroom with low bed, warm wood, linen curtains",
            "Modern compact workstation with shelves and perfect cable management",
        ]
        for idx, qp in enumerate(quick_prompts):
            if quick_cols[idx].button(qp[:28] + "…", use_container_width=True):
                st.session_state.user_prompt = qp
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="aura-card">', unsafe_allow_html=True)
        section("Prompt Preview")
        ref_keywords = detect_style_keywords(st.session_state.ref_images, st.session_state.design_theme)
        base_prompt = build_base_prompt(
            st.session_state.user_prompt or "Create a beautiful, practical, premium interior design concept.",
            st.session_state.room,
            st.session_state.design_theme,
            ref_keywords,
            bool(st.session_state.floor_plan_bytes),
        )
        negative_prompt = build_negative_prompt(st.session_state.room, st.session_state.design_theme)

        show_prompt_box(base_prompt)
        with st.expander("Negative constraints"):
            st.write(negative_prompt)

        if ref_keywords:
            st.markdown(" ".join(f'<span class="aura-chip">{kw}</span>' for kw in ref_keywords), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Room", st.session_state.room)
        m2.metric("Theme", st.session_state.design_theme)
        m3.metric("Mode", st.session_state.engine_mode)

        st.markdown('<div class="aura-card">', unsafe_allow_html=True)
        section("Input Preview")
        if st.session_state.floor_plan_bytes:
            img = safe_open_image(st.session_state.floor_plan_bytes)
            if img:
                st.image(img, caption="Floor plan", use_container_width=True)
        else:
            st.info("Upload a floor plan if you want the concept to consider layout proportions.")

        if st.session_state.ref_images:
            st.caption("Reference images")
            cols = st.columns(3)
            for i, raw in enumerate(st.session_state.ref_images[:6]):
                img = safe_open_image(raw)
                if img:
                    with cols[i % 3]:
                        st.image(img, use_container_width=True)
        else:
            st.info("Upload reference images to guide visual style.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        generate_clicked = st.button("✨ Generate Design Concept", use_container_width=True, type="primary")

        if generate_clicked:
            if not st.session_state.user_prompt.strip():
                st.warning("Please add a short design brief first.")
            else:
                with st.spinner("Creating Aura design concept..."):
                    enhanced = polish_prompt_with_gpt(
                        api_key=st.session_state.api_key,
                        model=st.session_state.prompt_model,
                        base_prompt=base_prompt,
                        negative_prompt=negative_prompt,
                    )
                    st.session_state.enhanced_prompt = enhanced
                    st.session_state.negative_prompt = negative_prompt

                    try:
                        if st.session_state.engine_mode == "OpenAI GPT Image":
                            images = generate_with_gpt_image(
                                api_key=st.session_state.api_key,
                                image_model=st.session_state.image_model,
                                prompt=f"{enhanced}\n\nAvoid: {negative_prompt}",
                                size=st.session_state.image_size,
                                quality=st.session_state.image_quality,
                                n=st.session_state.variations,
                            )
                        else:
                            images = [
                                demo_render(
                                    st.session_state.room,
                                    st.session_state.design_theme,
                                    enhanced,
                                    i,
                                    st.session_state.ui_theme,
                                )
                                for i in range(st.session_state.variations)
                            ]

                        st.session_state.generated_images = images
                        st.session_state.history.insert(
                            0,
                            {
                                "room": st.session_state.room,
                                "theme": st.session_state.design_theme,
                                "prompt_model": st.session_state.prompt_model,
                                "image_model": st.session_state.image_model if st.session_state.engine_mode == "OpenAI GPT Image" else "demo-renderer",
                                "prompt": enhanced,
                                "count": len(images),
                                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                            },
                        )
                        st.success("Design concept generated.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Generation failed: {exc}")
                        st.info("Switch to Demo Mode to test the MVP without API calls.")

with tab_outputs:
    if not st.session_state.generated_images:
        st.info("No renders yet. Create a concept from the Design Studio tab.")
    else:
        st.markdown('<div class="aura-card">', unsafe_allow_html=True)
        section("Generated Renders")
        st.markdown(
            f'<div class="aura-muted">Generated with <b>{st.session_state.engine_mode}</b> · prompt model <b>{st.session_state.prompt_model}</b></div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div><br>", unsafe_allow_html=True)

        cols = st.columns(2)
        for idx, img in enumerate(st.session_state.generated_images):
            with cols[idx % 2]:
                st.image(img, caption=f"Concept {idx + 1}", use_container_width=True)
                st.download_button(
                    label=f"Download Concept {idx + 1}",
                    data=image_to_png_bytes(img),
                    file_name=f"aura_design_concept_{idx + 1}.png",
                    mime="image/png",
                    use_container_width=True,
                )

        with st.expander("Enhanced prompt used"):
            st.write(st.session_state.enhanced_prompt)
        with st.expander("Negative prompt used"):
            st.write(st.session_state.negative_prompt)

with tab_history:
    if not st.session_state.history:
        st.info("History will appear after you generate designs.")
    else:
        for i, item in enumerate(st.session_state.history[:20], start=1):
            st.markdown('<div class="aura-card">', unsafe_allow_html=True)
            st.markdown(f"**{i}. {item['room']} · {item['theme']}**")
            st.caption(f"{item['time']} · {item['count']} render(s) · {item['prompt_model']} · {item['image_model']}")
            st.write(item["prompt"][:900] + ("..." if len(item["prompt"]) > 900 else ""))
            st.markdown("</div><br>", unsafe_allow_html=True)
