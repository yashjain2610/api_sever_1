"""
Amazon A+ Banner Generation Utilities
======================================
Helper functions for theme generation, text generation, and banner processing
for A+ content creation.
"""

import json
import re
from typing import Dict, Any, List, Optional
from openai import OpenAI

from aplus_prompts import (
    APLUS_THEME_GENERATION_PROMPT,
    APLUS_TEXT_GENERATION_PROMPT,
    APLUS_BANNER_TYPES,
    get_aplus_banner_prompt,
    get_aplus_text_prompt
)

# ============================================================================
# THEME GENERATION
# ============================================================================

def generate_aplus_theme(image_bytes: bytes) -> Dict[str, Any]:
    """
    Generate a universal theme for earring images across all 4 A+ banners.
    
    Uses vision analysis to determine:
    - Metal tone (gold, silver, rose gold, oxidised, antique)
    - Primary colors and mood
    - Background color that complements the earring
    - Typography color and style
    - Lighting mood
    
    Args:
        image_bytes: Raw image bytes of earring image
        
    Returns:
        Dict containing:
        {
            "earring_style": str,
            "metal_tone": str,
            "primary_colors": List[str],
            "mood": str,
            "background_color": str (#HEX format),
            "background_description": str,
            "texture_pattern": str,
            "border_style": str,
            "typography_color": str,
            "typography_style": str,
            "lighting_mood": str,
            "theme_line": "Formatted string for use in prompts"
        }
    """
    
    import base64
    from openai import OpenAI
    
    try:
        # Use OpenAI GPT-4o mini for vision analysis (free tier available)
        client = OpenAI()
        
        # Encode image to base64
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Call GPT-4o mini with vision
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": APLUS_THEME_GENERATION_PROMPT
                        }
                    ]
                }
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        # Extract JSON from response
        response_text = response.choices[0].message.content
        
        # Try to parse JSON
        try:
            theme_dict = json.loads(response_text)
            return theme_dict
        except json.JSONDecodeError:
            # Try to extract JSON from response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                theme_dict = json.loads(json_match.group())
                return theme_dict
            else:
                # Return default theme if parsing fails
                return get_default_theme()
                
    except Exception as e:
        print(f"Error generating theme: {str(e)}")
        return get_default_theme()


def get_default_theme() -> Dict[str, Any]:
    """Return a default luxurious theme for fallback."""
    return {
        "earring_style": "elegant jhumka",
        "metal_tone": "gold",
        "primary_colors": ["deep maroon", "gold"],
        "mood": "royal festive",
        "background_color": "#1a1a1a",
        "background_description": "deep charcoal with subtle gold texture",
        "texture_pattern": "subtle damask pattern",
        "border_style": "ornate gold border",
        "typography_color": "ivory",
        "typography_style": "serif",
        "lighting_mood": "warm amber spotlight",
        "theme_line": "Deep maroon #1a1a1a | subtle damask | ornate gold | ivory serif | warm spotlight"
    }


# ============================================================================
# TEXT GENERATION FOR A+ BANNERS
# ============================================================================

def generate_aplus_banner_text(
    image_bytes: bytes,
    banner_type_index: int,
    theme_dict: Dict[str, Any],
    earring_description: str = ""
) -> Dict[str, Any]:
    """
    Generate dynamic text content for a specific A+ banner type.
    
    Uses GPT-4o mini vision to analyze earring and create contextual text
    that matches the banner type and universal theme.
    
    Args:
        image_bytes: Raw image bytes of earring
        banner_type_index: 0=Hero, 1=Model Wearing, 2=Front & Back, 3=Care Tips
        theme_dict: Theme dictionary from generate_aplus_theme()
        earring_description: Optional pre-analyzed earring description
        
    Returns:
        Dict containing:
        {
            "prompt_index": int,
            "image_type_name": str,
            "heading": str,
            "subheading": str,
            "bullets": List[str],
            "theme_line": str
        }
    """
    
    import base64
    from openai import OpenAI
    
    # Care Tips banner has pre-defined text
    if banner_type_index == 3:
        return {
            "prompt_index": 3,
            "image_type_name": APLUS_BANNER_TYPES[3]["name"],
            "heading": "Care & Storage Tips",
            "subheading": "Maintain Your Treasure",
            "bullets": [
                "Store in a safe dry place when not in use",
                "Avoid contact with water, perfume & chemicals",
                "Wipe gently with a soft dry cloth",
                "Keep away from direct sunlight & heat"
            ],
            "theme_line": theme_dict.get("theme_line", "")
        }
    
    # Front & Back banner is visual-only, minimal text
    if banner_type_index == 2:
        banner_name = APLUS_BANNER_TYPES[2]["name"]
        metal_tone = theme_dict.get("metal_tone", "gold")
        
        return {
            "prompt_index": 2,
            "image_type_name": banner_name,
            "heading": f"Front & Back\nDesign Detail",
            "subheading": "Exquisite Craftsmanship",
            "bullets": [
                "Stunning front view with intricate details",
                "Beautiful back design for complete beauty"
            ],
            "theme_line": theme_dict.get("theme_line", "")
        }
    
    try:
        client = OpenAI()
        
        # Encode image
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Build earring details context
        if not earring_description:
            earring_details = "Analyze the earring style, materials, and aesthetic from the image."
        else:
            earring_details = earring_description
        
        # Get appropriate prompt
        text_prompt = get_aplus_text_prompt(banner_type_index, theme_dict, earring_details)
        
        # Call GPT-4o mini
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": text_prompt
                        }
                    ]
                }
            ],
            temperature=0.7,
            max_tokens=300
        )
        
        # Parse response
        response_text = response.choices[0].message.content
        
        try:
            text_dict = json.loads(response_text)
            return text_dict
        except json.JSONDecodeError:
            # Try to extract JSON
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                text_dict = json.loads(json_match.group())
                return text_dict
            else:
                return get_default_banner_text(banner_type_index, theme_dict)
                
    except Exception as e:
        print(f"Error generating banner text: {str(e)}")
        return get_default_banner_text(banner_type_index, theme_dict)


def get_default_banner_text(banner_type_index: int, theme_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Return default text for a banner type."""
    
    defaults = {
        0: {  # Hero
            "prompt_index": 0,
            "image_type_name": APLUS_BANNER_TYPES[0]["name"],
            "heading": "Timeless Elegance\nRedefined",
            "subheading": "Heirloom Quality Jewelry",
            "bullets": [
                "Intricate traditional craftsmanship",
                "Premium quality materials",
                "Perfect for every occasion"
            ]
        },
        1: {  # Model Wearing
            "prompt_index": 1,
            "image_type_name": APLUS_BANNER_TYPES[1]["name"],
            "heading": "Grace & Glamour\nIn Every Wear",
            "subheading": "Occasions Made Special",
            "bullets": [
                "Wedding ceremonies & celebrations",
                "Daily elegance & confidence",
                "Anniversary & special moments"
            ]
        },
        2: {  # Front & Back
            "prompt_index": 2,
            "image_type_name": APLUS_BANNER_TYPES[2]["name"],
            "heading": "Front & Back\nDesign Detail",
            "subheading": "Exquisite Craftsmanship",
            "bullets": [
                "Stunning front view with intricate details",
                "Beautiful back design for complete beauty"
            ]
        },
        3: {  # Care Tips
            "prompt_index": 3,
            "image_type_name": APLUS_BANNER_TYPES[3]["name"],
            "heading": "Care & Storage Tips",
            "subheading": "Maintain Your Treasure",
            "bullets": [
                "Store in a safe dry place when not in use",
                "Avoid contact with water, perfume & chemicals",
                "Wipe gently with a soft dry cloth",
                "Keep away from direct sunlight & heat"
            ]
        }
    }
    
    text_dict = defaults[banner_type_index]
    text_dict["theme_line"] = theme_dict.get("theme_line", "")
    return text_dict


# ============================================================================
# IMAGE GENERATION HELPERS
# ============================================================================

def create_aplus_generation_prompts(theme_dict: Dict[str, Any], earring_description: str = "") -> List[str]:
    """
    Create 4 optimized image generation prompts (one for each A+ banner type)
    using the universal theme.
    
    Args:
        theme_dict: Theme dictionary from generate_aplus_theme()
        earring_description: Pre-analyzed earring description
        
    Returns:
        List of 4 prompts (one per banner type)
    """
    
    prompts = []
    for i in range(4):
        prompt = get_aplus_banner_prompt(i, theme_dict, earring_description)
        prompts.append(prompt)
    
    return prompts


# ============================================================================
# VALIDATION & FORMATTING
# ============================================================================

def validate_theme_dict(theme_dict: Dict[str, Any]) -> bool:
    """Validate that theme dict has all required keys."""
    required_keys = [
        "earring_style",
        "metal_tone",
        "primary_colors",
        "mood",
        "background_color",
        "typography_color",
        "typography_style",
        "lighting_mood",
        "theme_line"
    ]
    
    for key in required_keys:
        if key not in theme_dict:
            return False
    
    return True


def validate_banner_text(text_dict: Dict[str, Any]) -> bool:
    """Validate that banner text dict has required keys."""
    required_keys = ["prompt_index", "image_type_name", "heading", "subheading", "bullets"]
    
    for key in required_keys:
        if key not in text_dict:
            return False
    
    if not isinstance(text_dict.get("bullets"), list) or len(text_dict["bullets"]) < 2:
        return False
    
    return True
