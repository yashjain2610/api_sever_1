"""
Amazon A+ Banner Prompts for Earrings Catalog
===============================================
This module contains all A+ banner-specific prompts and helper functions
for generating themed, high-quality promotional content.
"""

# ============================================================================
# THEME GENERATION PROMPT
# ============================================================================
APLUS_THEME_GENERATION_PROMPT = """
You are a luxury product designer and color theorist specialized in jewelry.
Analyze the uploaded earring image carefully and generate a UNIVERSAL THEME 
that will be used consistently across 4 different A+ banners (Hero, Model Wearing, 
Front & Back, Care Tips).

ANALYSIS STEPS:
1. Identify earring style (ethnic traditional vs modern western)
2. Determine metal tone: gold/rose gold/silver/oxidised/antique
3. Identify dominant colors, stones, and materials
4. Assess overall mood: royal & festive / romantic & soft / bold & glamorous / clean & minimal
5. Determine color temperature warmth for background selection

TEMPERATURE RULES (CRITICAL):
- Silver/oxidised/platinum → COOL tones: charcoal, deep slate, teal, navy, gunmetal, moonstone, indigo, forest green
- Gold/antique gold/brass → WARM tones: burgundy, deep ivory, amber, rust, chocolate, midnight blue, champagne
- Rose gold → SOFT ROMANTIC: dusty rose, mauve, blush, sage, plum, soft taupe

RETURN ONLY THIS JSON (no preambles):
{
  "earring_style": "ethnic jhumka|modern stud|etc",
  "metal_tone": "gold|silver|rose gold|oxidised|antique",
  "primary_colors": ["color1", "color2"],
  "mood": "royal festive|romantic soft|bold glamorous|clean minimal",
  "background_color": "#HEX_CODE",
  "background_description": "one line describing the background color suggestion",
  "texture_pattern": "subtle texture description (damask, filigree, brushed metal, etc)",
  "border_style": "border description (ornate gold, simple line, double border, etc)",
  "typography_color": "ivory|gold|rose|charcoal|white",
  "typography_style": "serif|sans-serif",
  "lighting_mood": "warm amber spotlight|cool moonlight|soft diffused|dramatic side-lighting",
  "theme_line": "EXACT format: [color_name] #[HEX] | [texture] | [border] | [typography_color] [typography_style] | [lighting]"
}
"""

# ============================================================================
# APLUS BANNER SPECIFIC PROMPTS
# ============================================================================

APLUS_HERO_BANNER_PROMPT = """
Generate ONE single high-quality A+ HERO BANNER image (970×600 px).

CONTEXT FROM THEME:
{theme_line}

OBJECTIVE:
Create a luxury magazine-quality hero banner showcasing these exact earrings with the theme above.

LAYOUT (970x600):
- LEFT (55%): The EXACT uploaded earrings displayed large, prominently floating above a matching surface. Dramatic lighting complementing theme. Subtle reflection below.
- RIGHT (45%): 
  * Line 1: Earring style name (e.g., "Traditional Pearl Jhumka" - ACCURATE name, not generic)
  * Line 2: Short elegant tagline (1 line, max 60 chars)
  * Decorative divider matching border style
  * 3 checkmark bullets: Specific visible features ONLY (mention CZ, pearls, meenakari ONLY if actually present)

CRITICAL REQUIREMENTS:
✓ Size: 970×600 landscape
✓ NO text boxes, background panels, or containers - text sits directly on background
✓ NO watermarks, logos, brand names, or extra text
✓ NO "Shop Now" buttons, CTAs, or sale language
✓ Earring sizing: Use scale from reference image to render at correct real-world size
✓ Background color: Exactly {background_color}
✓ Border/frame: {border_style_description}
✓ Typography: {typography_color} {typography_style}
✓ Lighting: {lighting_mood}

Generate ONLY the final polished hero banner image. No text, no explanations.
"""

APLUS_MODEL_WEARING_PROMPT = """
Generate ONE single A+ MODEL WEARING BANNER image (970×600 px).

CONTEXT FROM THEME:
{theme_line}

OBJECTIVE:
Create an editorial portrait of a beautiful young Indian woman wearing these exact earrings.

LAYOUT (970x600):
- LEFT (50%): 
  * Portrait of a beautiful young Indian woman (age 25-30)
  * Hair styled to fully display BOTH earrings (pulled back or swept)
  * FULL HEAD and FACE completely visible with generous margin above
  * These EXACT earrings ON HER LEFT EAR, clearly visible and prominent
  * Outfit matches earring aesthetic (saree/lehenga for ethnic, contemporary for modern)
  * Styling includes bindi if ethnic
  * Background blends into theme color
  
- RIGHT (50%):
  * Heading (2 lines): Mood-appropriate wording for THIS specific earring style
  * Italic tagline (1 line): Occasions/styling this earring suits
  * Decorative divider: {border_style_description}
  * 3 checkmark bullets (2-3 lines each): When/how to wear these earrings

CRITICAL REQUIREMENTS:
✓ Size: 970×600 landscape
✓ Model is OPTIONAL but recommended - if no model, feature the earring as prominent centerpiece
✓ Earring on model: EXACT same design/size as reference (use scale from original image)
✓ NO text boxes or background panels - text direct on background
✓ NO "Shop Now" buttons, sale language, watermarks, logos
✓ Background color: Exactly {background_color}
✓ Typography: {typography_color} {typography_style}
✓ Lighting: {lighting_mood} with skin tones warm and natural
✓ Professional editorial fashion photography quality

Generate ONLY the final banner image. No explanations.
"""

APLUS_FRONT_BACK_BANNER_PROMPT = """
Generate ONE single A+ FRONT & BACK VIEW BANNER image (970×600 px).

CONTEXT FROM THEME:
{theme_line}

OBJECTIVE:
Create a detailed specification banner showing front and back views of the earring side-by-side.

LAYOUT (970x600):
- LEFT (45%):
  * Heading (2 lines, uppercase): Accurate earring style name
  * Subtitle (italic, 1 line): Short elegant descriptive phrase
  * Decorative divider: {border_style_description}
  
- RIGHT (55%):
  * Two earring images displayed side-by-side:
    - LEFT image: FRONT VIEW label above in small uppercase
    - RIGHT image: BACK VIEW label above in small uppercase
  * Both rendered LARGE, ultra-sharp, ultra-detailed
  * Dramatic professional product lighting showing every facet, texture, stone
  * Lighting temperature: {lighting_mood}
  * Subtle reflection below each earring

CRITICAL REQUIREMENTS:
✓ Size: 970×600 landscape
✓ Front & back: EXACT same design as reference image
✓ DO NOT show actual dimension numbers (no labels like "2.5cm")
✓ Both views must be equally prominent and clearly labeled
✓ NO text boxes, background panels, or containers
✓ NO watermarks, logos, or extra text
✓ Background color: Exactly {background_color}
✓ Typography: {typography_color} {typography_style}
✓ Ultra-sharp detail - every facet, every stone, every texture visible
✓ Professional product photography quality

Generate ONLY the final banner image. No text, no explanations.
"""

APLUS_CARE_TIPS_BANNER_PROMPT = """
Generate ONE single A+ CARE & STYLING TIPS BANNER image (970×600 px).

CONTEXT FROM THEME:
{theme_line}

OBJECTIVE:
Create a premium lifestyle flat-lay featuring these earrings with care & styling information.

LAYOUT (970x600):
- LEFT (50%):
  * Heading: "Care & Storage Tips" (matching typography style from theme)
  * Decorative divider: {border_style_description}
  * 4 checkmark bullets (pre-defined):
    ✔ Store in a safe dry place when not in use
    ✔ Avoid contact with water & perfume
    ✔ Wipe gently with a soft dry cloth
    ✔ Keep away from direct sunlight
  * Elegant italic tagline at bottom: "Crafted with Love for Every Occasion"

- RIGHT (50%):
  * FLAT-LAY scene with:
    - These EXACT earrings as the CENTERPIECE
    - ONLY natural decorative elements: flower petals, dried flowers, small leaves, soft foliage
    - Elements chosen to complement {background_color}
  * NO jewelry boxes, pouches, gift boxes, bags, packaging, or containers of ANY kind
  * Overhead diffused lighting, premium editorial mood
  * Golden hour or soft studio lighting

CRITICAL REQUIREMENTS:
✓ Size: 970×600 landscape
✓ Earrings: EXACT same design, positioned as main focus
✓ Props: ONLY natural elements (flowers, leaves) - customer will NOT receive these
✓ NO packaging, boxes, pouches, or gift items
✓ NO text boxes or background panels
✓ NO watermarks, logos, or extra text
✓ Background color: Exactly {background_color}
✓ Typography: {typography_color} {typography_style}
✓ Lighting: Soft, diffused, premium lifestyle aesthetic
✓ Props color palette: Complements {background_color}

Generate ONLY the final banner image. No text, no explanations.
"""

# ============================================================================
# APLUS TEXT GENERATION PROMPT
# ============================================================================

APLUS_TEXT_GENERATION_PROMPT = """
You are an Amazon A+ content specialist and jewelry expert.

Analyze the earring image and generate text content for an A+ banner.

EARRING DETAILS FROM IMAGE:
{earring_details}

BANNER TYPE: {banner_type}
THEME: {theme_line}

Generate heading, subheading, and 2-3 bullet points specifically for this banner type:

- HERO: Focus on product appeal, style uniqueness, and quality
- MODEL WEARING: Focus on occasions, styling versatility, confidence
- FRONT & BACK: Not applicable - visual-only banner
- CARE TIPS: Not applicable - pre-defined care instructions only

Output ONLY this JSON (no preambles):
{
  "prompt_index": {prompt_index},
  "image_type_name": "{image_type_name}",
  "heading": "2-line heading max 80 chars total",
  "subheading": "Elegant subheading/tagline max 60 chars",
  "bullets": ["Bullet 1: Specific feature or benefit", "Bullet 2", "Bullet 3"],
  "theme_line": "{theme_line}"
}
"""

# ============================================================================
# APLUS BANNER TYPES MAPPING
# ============================================================================

APLUS_BANNER_TYPES = {
    0: {
        "name": "Hero (White Background)",
        "real_name": "Hero Banner",
        "description": "Main product showcase banner with luxury theme"
    },
    1: {
        "name": "Model Wearing",
        "real_name": "Model Wearing Banner",
        "description": "Editorial portrait with model wearing earrings"
    },
    2: {
        "name": "Front & Back (Dimension/Lifestyle)",
        "real_name": "Front & Back View Banner",
        "description": "Detailed front and back view comparison"
    },
    3: {
        "name": "Care Tips (Lifestyle Nature)",
        "real_name": "Care & Styling Tips Banner",
        "description": "Lifestyle flat-lay with care instructions"
    }
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def format_theme_for_prompt(theme_dict):
    """Format theme dict into readable strings for prompts."""
    return {
        "background_color": theme_dict.get("background_color", "#1a1a1a"),
        "background_description": theme_dict.get("background_description", "dark background"),
        "texture_pattern": theme_dict.get("texture_pattern", "subtle texture"),
        "border_style_description": theme_dict.get("border_style", "elegant border"),
        "typography_color": theme_dict.get("typography_color", "ivory"),
        "typography_style": theme_dict.get("typography_style", "serif"),
        "lighting_mood": theme_dict.get("lighting_mood", "warm spotlight"),
        "theme_line": theme_dict.get("theme_line", "Theme not generated")
    }

def get_aplus_banner_prompt(banner_type_index, theme_dict, earring_details=""):
    """Get formatted A+ banner prompt based on type and theme."""
    
    theme_formatted = format_theme_for_prompt(theme_dict)
    
    prompts = {
        0: APLUS_HERO_BANNER_PROMPT.format(**theme_formatted),
        1: APLUS_MODEL_WEARING_PROMPT.format(**theme_formatted),
        2: APLUS_FRONT_BACK_BANNER_PROMPT.format(**theme_formatted),
        3: APLUS_CARE_TIPS_BANNER_PROMPT.format(**theme_formatted)
    }
    
    return prompts.get(banner_type_index, "")

def get_aplus_text_prompt(banner_type_index, theme_dict, earring_details):
    """Get formatted A+ text generation prompt."""
    theme_formatted = format_theme_for_prompt(theme_dict)
    
    prompt = APLUS_TEXT_GENERATION_PROMPT.format(
        earring_details=earring_details,
        banner_type=APLUS_BANNER_TYPES[banner_type_index]["real_name"],
        theme_line=theme_formatted["theme_line"],
        prompt_index=banner_type_index,
        image_type_name=APLUS_BANNER_TYPES[banner_type_index]["name"]
    )
    
    return prompt
