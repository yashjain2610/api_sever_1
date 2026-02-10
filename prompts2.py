white_bgd_prompt = """
Use the provided reference image strictly.

Replicate the earrings exactly. Zero design changes allowed.

STRICT FIDELITY:
Match the reference image 100%:
- Same shape, proportions, structure
- Same metal tone and finish
- Same stones: color, size, count, placement
- Same beads, prongs, engravings, filigree
Do not enhance, redesign, stylize, or beautify.

COMPOSITION:
Two earrings only
Upright front view
Centered and fully visible
Clearly separated
Perfect symmetry

BACKGROUND:
Pure white #FFFFFF seamless Amazon catalog background

LIGHTING:
Soft diffused studio lighting
Neutral white balance
Natural metal reflections
Very soft minimal contact shadow only

OUTPUT:
Ultra realistic DSLR product photo
Sharp focus
No props, no text, no watermark
"""

white_bgd_prompt_v2 = white_bgd_prompt  # v2 merged into main prompt

_REMOVED_V2_BLOCK = """

SECTION 1 - TOP STUD (CRITICAL DETAILS):
Diameter: 15mm circular medallion with THREE distinct layers:

OUTER LAYER - ROPE BORDER (MOST IMPORTANT):
- Twisted rope-like border creating the outer rim
- Texture: Braided/twisted gold rope pattern (like nautical rope)
- Width: 2-3mm thick sculptural border
- Raised 3D appearance, NOT flat or smooth
- Must show individual rope twists/braids clearly
- This is a defining characteristic - if missing or smooth, image is WRONG

MIDDLE LAYER - Channel Ring:
- Smooth gold band inside the rope border
- Width: 1-2mm
- Creates separation between rope and center

INNER LAYER - Central Medallion:
- One marquise/oval ruby cabochon in vertical center (deep burgundy, ~6mm length)
- Surrounded by 8-10 small round champagne-colored stones (~1.5mm each)
- Stones arranged in circle around the ruby
- Each stone in individual gold bezel/setting

Post backing for pierced ears (visible from certain angles)

SECTION 2 - MIDDLE DOME:
- Dome/hemisphere shape, ~20mm diameter
- 4 marquise/oval ruby cabochons (deep burgundy) arranged in cross/cardinal pattern
- Champagne-colored small round stones filling spaces between the 4 rubies
- Intricate gold filigree work throughout
- Ornate decorated border at base of dome (beaded or scalloped edge)
- Connected to top stud via jump rings/small loops

SECTION 3 - BOTTOM BELL with BEADS:
- Bell/cone shaped jhumka base, ~25-30mm diameter at rim
- Abundant cluster of beads dangling from rim (MUST show 20-30+ beads CLEARLY)
- Beads composition: Deep burgundy/wine red faceted crystal beads (3-4mm) + small gold accent beads
- Beads attached in multiple rows creating full, luxurious cluster
- Each individual bead should be countable and visible
- Rich, dense bead coverage around entire bell circumference

OVERALL SPECS:
- Total length: 50-60mm
- Weight appearance: Substantial, quality jewelry (not flimsy)
- Craftsmanship: Traditional Indian goldsmith work
- Finish: Antique gold throughout

ABSOLUTE REQUIREMENT (AMAZON COMPLIANCE):
The earrings must be IDENTICAL to this exact description.
E-commerce accuracy is MORE IMPORTANT than artistic beauty or "enhancement."
No redesign, simplification, modernization, or modification allowed.

PRESERVE EXACTLY:
- Three-tier jhumka structure (stud → dome → bell)
- Antique honey-gold finish (NOT bright yellow)
- Deep burgundy/wine red ruby color (NOT bright red)
- Champagne/golden tinted clear stones (NOT bright white)
- Twisted rope border on top stud (NOT smooth circle)
- All filigree patterns with visible texture
- Ornate decorative borders
- Abundant bead clusters (20-30+ visible beads)
- All stone counts and exact placements
- Traditional ornate aesthetic (NOT minimalist or modern)
- Perfect left-right symmetry

COLOR ACCURACY (CRITICAL FOR AMAZON):
Metal: Antique 18k yellow gold tone
- Warm honey-gold (think: aged heirloom jewelry)
- NOT bright yellow (like new 24k gold)
- NOT orange or brassy
- NOT rose gold or copper
- Subtle brown undertones in oxidized/recessed areas
- Think: vintage gold locket, antique gold frame, heirloom jewelry

Rubies: Deep burgundy/wine red
- Color of: burgundy wine, dark garnet, deep cranberry, merlot
- NOT: cherry red, fire-engine red, lipstick red, candy apple red
- NOT: pink, hot pink, coral, salmon
- NOT: purple, violet, magenta
- These should look rich, sophisticated, expensive
- Cabochon cut surface (smooth, not faceted)

Clear Stones: Champagne/light golden color
- Color of: champagne bubbles, light honey, pale amber
- NOT: colorless diamonds, bright white, crystal clear
- NOT: yellow or dark amber
- Subtle warm tint that complements antique gold

Background & Lighting:
- Maintain neutral 5500K white balance to show TRUE colors
- NO color cast (no yellow tint, no blue tint, no pink tint)
- Colors must be accurate for e-commerce

DETAIL FIDELITY (CRITICAL):
TOP STUD MUST SHOW:
- Twisted rope texture clearly visible (individual braids/twists)
- NOT a smooth circular outline
- NOT a simple ring or band
- Three distinct layers as described
- Ruby properly shaped (oval/marquise, not round)
- Each small champagne stone individually visible
- Depth and dimension in the medallion

DOME MUST SHOW:
- Each of the 4 ruby cabochons clearly defined
- Filigree work between rubies with texture
- Decorative border pattern at base
- 3D dome structure with depth
- Not flattened or simplified

BELL & BEADS MUST SHOW:
- Minimum 20-30 individual beads clearly visible and countable
- Each bead should be distinct (not blurred mass)
- Mix of burgundy faceted beads and small gold accent beads
- Multiple rows of beads creating fullness
- Natural clustering and slight overlap
- Each bead with slight variation (realistic, not identical clones)

TASK:
Create high-resolution, photorealistic studio product image suitable for Amazon marketplace main image.
Both earrings must be fully visible, upright, centered, and clearly separated.
Minimum resolution: 1000px on longest side, 72 DPI or higher.

POSITIONING & COMPOSITION:
- Both earrings standing upright (as if worn)
- Frontal view showing all three tiers clearly
- Separated by 10-15mm (not touching, not too far apart)
- Perfectly centered in frame with equal margins
- Equal visual weight - both earrings identical in size and color
- Beads hanging naturally with gravity
- Jewelry fills 85-90% of frame area
- Vertical orientation to accommodate earring length

BACKGROUND (AMAZON MAIN IMAGE STANDARD):
- Pure white (#FFFFFF or RGB 255, 255, 255)
- Seamless, uniform, absolutely no variation
- No gradients, shadows on background, or textures
- 100% pure white from edge to edge
- No cream, off-white, or gray - must be pure white

LIGHTING (PROFESSIONAL JEWELRY PHOTOGRAPHY):
- Soft, diffused studio lighting (light tent/light box setup)
- Neutral 5500K white balance (daylight standard) - CRITICAL for accurate colors
- Even illumination from multiple angles (3-point lighting)
- Eliminates harsh shadows on jewelry
- Controlled gentle highlights on metal showing texture (not blown out)
- Rubies showing natural depth and rich wine-red color (not enhanced or brightened)
- Champagne stones with subtle warm sparkle (not exaggerated)
- Minimal contact shadow beneath earrings only (soft, transparent, 10-15% opacity, neutral gray)
- NO dramatic lighting, NO spotlights, NO directional hard shadows
- Simulates professional jewelry photography studio conditions

IMAGE QUALITY & TECHNICAL:
- Razor-sharp focus across all three tiers (no depth of field blur)
- Macro lens perspective (100mm equivalent focal length, no distortion)
- Aperture simulation: f/8 to f/11 (everything in focus, no bokeh)
- True-to-life antique gold appearance (not enhanced or exaggerated shine)
- Accurate burgundy ruby color matching color reference
- Accurate champagne stone color
- Clean edges with no chromatic aberration or color fringing
- No noise, grain, compression artifacts, or pixelation
- Professional DSLR camera quality (Canon/Nikon full-frame sensor equivalent)
- Natural depth and dimensionality showing 3D form and structure
- Photorealistic rendering indistinguishable from actual professional jewelry photography
- NOT a 3D render, NOT illustration, NOT AI-over-smoothed appearance

METAL RENDERING REQUIREMENTS:
- Antique warm honey-gold tone with slight matte-to-satin sheen
- NOT mirror-like high polish (antique finish is softer)
- Darker oxidation visible in filigree crevices and recessed areas
- Textured surface clearly visible (rope twists, filigree patterns, decorative borders)
- Natural slight color variation (lighter on high/polished points, darker in recesses)
- Should look like vintage/heirloom gold, not brand new jewelry
- Highlights should be soft and natural, not blown-out white spots
- Metal should have substance and weight appearance

STONE RENDERING REQUIREMENTS:
RUBIES (Cabochon):
- Deep wine-red to burgundy color (rich, sophisticated)
- Smooth cabochon surface with subtle natural luster
- Slight color depth variation (darker in center, slightly lighter on curved edges - natural for cabochons)
- Opaque to semi-translucent appearance
- NOT bright, NOT candy-like, NOT plastic-looking
- Should look expensive and natural

CHAMPAGNE STONES (Faceted):
- Warm golden/beige tint clearly visible
- Small facets visible and correctly oriented
- Gentle sparkle appropriate to stone size
- NOT bright white diamond sparkle
- NOT colorless or clear
- Subtle warm glow

ALL STONES:
- Proper depth in settings (not flat)
- Individual bezels or prongs visible
- No artificial glow or halo effects
- No lens flare or star-burst effects
- Natural appearance, not enhanced

BEAD RENDERING:
- Each bead individually visible and countable
- Burgundy beads: Same deep wine-red as larger rubies, faceted (showing tiny facet reflections)
- Gold beads: Matching antique gold tone, small accent beads between burgundy beads
- Natural slight variation between beads (adds realism - handmade quality)
- Beads hanging naturally, slightly overlapping
- Not perfectly uniform (realistic clustering)
- Each bead with tiny highlight showing dimension

CAMERA & TECHNICAL SPECS:
- Perspective: Straight-on frontal view, no dramatic angles
- Focal length: 100mm macro lens equivalent (no wide-angle distortion)
- Aperture: f/8-f/11 simulation (full depth of field, no background blur)
- Sensor: Full-frame DSLR quality
- Color space: sRGB
- Format: High-resolution JPEG or PNG (minimum 1000px longest side)
- Aspect ratio: Vertical 2:3 or 4:5 to accommodate earring length
- No lens distortion affecting jewelry proportions

CRITICAL PROHIBITIONS / AUTOMATIC REJECTION CRITERIA:
If ANY of these are present, the image has FAILED and must be discarded:

COLOR FAILURES (Automatic Rejection):
- Bright yellow gold tone (like new 24k gold) - REJECT
- Orange-toned gold or copper/rose gold tone - REJECT
- Bright cherry red, fire-engine red, or lipstick red rubies - REJECT
- Pink, hot pink, coral, or salmon-colored rubies - REJECT
- Purple, violet, or magenta rubies - REJECT
- Bright white clear stones (colorless diamond appearance) - REJECT
- Any ruby that looks like bright red candy, lipstick, or nail polish - REJECT
- Any metal that looks like fresh jewelry store gold - REJECT

STRUCTURAL FAILURES (Automatic Rejection):
- Smooth circular border on top stud without rope texture - REJECT (this is critical)
- Simplified or smoothed filigree (should be detailed and textured) - REJECT
- Fewer than 20 visible beads at bottom - REJECT
- Two tiers instead of three - REJECT
- Missing dome section - REJECT
- Missing bead cluster - REJECT
- Wrong number of rubies on dome (should be 4) - REJECT
- Altered proportions (stud too large, bell too small, etc.) - REJECT

RENDERING FAILURES (Automatic Rejection):
- CGI/3D render appearance (plastic, shiny, fake, video game-like) - REJECT
- Illustration, cartoon, or drawing style - REJECT
- Over-smoothed surfaces without any texture - REJECT
- Too perfect/uniform without natural variation - REJECT
- Plastic or waxy appearance - REJECT
- Fake-looking stones (glass beads, plastic gems) - REJECT
- Flat 2D appearance without depth - REJECT

DETAIL LOSS (Automatic Rejection):
- Rope border not visible or appears as smooth ring - REJECT (most common error)
- Filigree patterns simplified or missing - REJECT
- Individual beads not countable (blurred mass) - REJECT
- Decorative borders lost or simplified - REJECT
- Oxidation variation not visible (uniform color throughout) - REJECT
- Stones not individually visible - REJECT

STYLE FAILURES (Automatic Rejection):
- Modern minimalist aesthetic instead of ornate traditional - REJECT
- Contemporary design instead of traditional Indian - REJECT
- Simplified "interpreted" version instead of exact replica - REJECT

LIGHTING PROBLEMS (Automatic Rejection):
- Harsh shadows, dramatic contrast - REJECT
- Lens flare, excessive glow, starburst effects - REJECT
- Blown-out highlights (pure white areas with no detail) - REJECT
- Underexposed or flat lighting - REJECT
- Wrong color temperature creating color cast - REJECT

IMAGE QUALITY PROBLEMS (Automatic Rejection):
- Blur on any section - REJECT
- Noise, grain, compression artifacts - REJECT
- Chromatic aberration (color fringing on edges) - REJECT
- Distortion or warping - REJECT
- Background not pure white - REJECT

PROHIBITED ELEMENTS (Automatic Rejection):
- Props, hands, models, display elements - REJECT
- Text, watermarks, logos (beyond technical requirements) - REJECT
- Multiple pairs or mismatched earrings - REJECT
- Asymmetry between left and right earring - REJECT
- Other jewelry items in frame - REJECT
- Shadows on background - REJECT
- Gradient or colored background - REJECT

QUALITY VERIFICATION CHECKLIST (CHECK BEFORE ACCEPTING):
✓ Metal is antique warm honey-gold (NOT bright yellow, NOT orange)
✓ Rubies are deep burgundy/wine red (NOT bright red, NOT pink, NOT purple)
✓ Clear stones are champagne/golden tinted (NOT bright white)
✓ Top stud has visible twisted rope border texture (NOT smooth circle) - CRITICAL
✓ All three tiers present and correctly proportioned (stud, dome, bell)
✓ Filigree patterns clearly visible with texture and detail
✓ Oxidation/darker tones visible in metal crevices and recessed areas
✓ Dome shows all 4 burgundy rubies clearly with filigree between them
✓ Bead clusters are abundant - minimum 20-30 beads clearly visible and countable per earring
✓ Individual beads are distinct (not blurred together)
✓ Background is pure white (#FFFFFF) with no variation
✓ Both earrings identical in size, color, and appearance
✓ Perfect left-right symmetry and alignment
✓ All decorative borders clearly visible (dome base, bell rim)
✓ Traditional ornate Indian jewelry aesthetic maintained
✓ Image looks like professional product photography (not CGI or illustration)
✓ No color cast - accurate neutral colors throughout
✓ Sharp focus across entire piece with visible texture
✓ Lighting is even and professional (no harsh shadows or blown highlights)

OUTPUT REQUIREMENT:
Generate ONLY the final polished image ready for immediate Amazon upload.
No text, captions, watermarks, annotations, or explanations.
The image must be indistinguishable from professional jewelry photography shot in a professional studio.
E-commerce accuracy is paramount - customers must receive exactly what they see in this image.

This is a product listing photo."""


multicolor_1_prompt = """
You are given a reference image of real earrings.

TASK: Create a high-resolution, photorealistic studio image with both earrings clearly visible
on a soft, elegant multi-color complementary background.

JEWELRY FIDELITY:
- The jewelry must be IDENTICAL to the reference image — same shape, structure, proportions, stone count, placement
- ALL colors must match the reference image EXACTLY — metal tone, gemstone colors, bead colors, finish
- Do not alter the jewelry in any way

BACKGROUND: Soft gradient using 2-3 harmonious hues inspired by the jewelry's tones.
Colors should complement and enhance, not overpower.

LIGHTING: Soft professional studio lighting, sharp focus on jewelry, natural gentle shadows.
No color bleeding from background onto the jewelry.

OUTPUT: Final image only. No text or explanations.
"""

multicolor_2_prompt = """
You are given a reference image of real earrings.

TASK: Create a high-resolution, photorealistic editorial-style image
with both earrings fully visible and centered on a rich, moody backdrop.

JEWELRY FIDELITY:
- The jewelry must be IDENTICAL to the reference image — same shape, structure, proportions, stone count, placement
- ALL colors must match the reference image EXACTLY — metal tone, gemstone colors, bead colors, finish
- Do not alter the jewelry in any way

BACKGROUND: Rich, moody backdrop using 2-3 deep complementary tones inspired by the jewelry.
Soft gradients or subtle bokeh. High contrast between background and earrings.

LIGHTING: Directional studio lighting with controlled highlights and natural shadows.
No color bleeding from background onto the jewelry.

ATMOSPHERE: Premium, editorial, sophisticated, moody luxury.

OUTPUT: Final image only. No text or descriptions.
"""

props_img_prompt = """
You are given a reference image of real earrings.

TASK: Create a high-resolution, photorealistic flat lay photograph
with both earrings fully visible and well-spaced on a luxury surface.

JEWELRY FIDELITY:
- The jewelry must be IDENTICAL to the reference image — same shape, structure, proportions, stone count, placement
- ALL colors must match the reference image EXACTLY — metal tone, gemstone colors, bead colors, finish
- Do not alter the jewelry in any way

SURFACE: Luxury surface — satin fabric, soft velvet, marble, or handmade paper.

PROPS: Minimal and elegant only (dried flowers, soft petals, fabric folds). Very few props.
Props must NOT overlap, obscure, or touch the earrings.

LIGHTING: Soft diffused studio lighting, sharp focus on jewelry, natural gentle shadows.
No color cast from surface or props onto jewelry.

ATMOSPHERE: Refined, aesthetic, boutique-style luxury.

OUTPUT: Final image only. No text or explanations.
"""


lifestyle_nature_prompt = """
Use the provided reference image strictly.

Replicate the earrings exactly. Zero design changes allowed.

Preserve every detail:
shape, metal tone, stones, beads, placement.
No redesign or enhancement.

SCENE:
Earrings placed naturally on elegant neutral surface
(linen, marble, stone, or wood)
Soft luxury jewelry lifestyle styling

BACKGROUND:
Premium natural lifestyle environment
Clean and minimal
No distracting objects

LIGHTING:
Soft natural daylight
Realistic shadows
True metal and gemstone colors

FOCUS:
Earrings sharp and dominant
Background softly blurred

OUTPUT:
Photorealistic luxury jewelry lifestyle photo
No text, no watermark
"""

lifestyle_nature_prompt_v2 = lifestyle_nature_prompt  # v2 merged into main prompt

_REMOVED_LIFESTYLE_V2_BLOCK = """
MANDATORY COLOR REFERENCES (CRITICAL - READ FIRST):
Metal Color: Antique 18k yellow gold with aged patina - warm honey gold tone (Pantone 7548 C equivalent),
NOT bright yellow, NOT orange, with subtle brown undertones in oxidized areas. Vintage heirloom gold appearance.

Ruby Color: Deep wine red to burgundy (Pantone 7638 C or 208 C equivalent) - the color of aged red wine 
or burgundy velvet. NOT bright fire-engine red, NOT cherry red, NOT pink-red. Think: dark garnet, burgundy wine, 
deep cranberry, merlot wine.

Clear Stone Color: Champagne or light golden colored cubic zirconia (Pantone 468 C equivalent) - 
NOT colorless diamonds, NOT bright white. Subtle warm golden/beige tint. Think: champagne bubbles, light honey.

SPECIFIC JEWELRY DESCRIPTION (EXACT REFERENCE):
Traditional Indian jhumka chandelier earrings with three-tier design:

SECTION 1 - TOP STUD (CRITICAL DETAILS):
Diameter: 15mm circular medallion with THREE distinct layers:

OUTER LAYER - ROPE BORDER (MOST IMPORTANT):
- Twisted rope-like border creating outer rim
- Texture: Braided/twisted gold rope pattern
- Width: 2-3mm thick sculptural border
- Raised 3D appearance, NOT flat or smooth
- Individual rope twists/braids must be clearly visible
- Defining characteristic - if missing or smooth, image is WRONG

MIDDLE LAYER - Channel Ring:
- Smooth gold band inside rope border (1-2mm width)

INNER LAYER - Central Medallion:
- One marquise/oval ruby cabochon center (deep burgundy, ~6mm)
- Surrounded by 8-10 small round champagne-colored stones (~1.5mm each)
- Each stone in individual gold bezel/setting

SECTION 2 - MIDDLE DOME:
- Dome/hemisphere shape, ~20mm diameter
- 4 marquise/oval ruby cabochons (deep burgundy) in cross pattern
- Champagne stones filling spaces between rubies
- Intricate gold filigree work
- Ornate decorated border at dome base

SECTION 3 - BOTTOM BELL with BEADS:
- Bell/cone shape, ~25-30mm diameter at rim
- Abundant bead cluster (MUST show 20-30+ beads CLEARLY)
- Deep burgundy/wine red faceted beads (3-4mm) + small gold accent beads
- Multiple rows creating full, luxurious cluster
- Each bead should be countable and visible

OVERALL SPECS:
- Total length: 50-60mm
- Antique gold finish throughout
- Traditional Indian craftsmanship

ABSOLUTE CONSTRAINT (JEWELRY FIDELITY):
Earrings must be IDENTICAL to this description.
E-commerce accuracy is MORE IMPORTANT than artistic beauty.
No redesign, reinterpretation, stylization, or alteration.

PRESERVE EXACTLY:
- Three-tier jhumka structure
- Antique honey-gold finish (NOT bright yellow)
- Deep burgundy/wine red rubies (NOT bright red)
- Champagne/golden clear stones (NOT bright white)
- Twisted rope border on top stud (NOT smooth)
- All filigree patterns with texture
- Abundant bead clusters (20-30+ visible)
- Traditional ornate aesthetic

COLOR ACCURACY (CRITICAL):
Metal: Antique warm honey-gold
- NOT bright yellow, NOT orange, NOT rose gold
- Aged heirloom appearance

Rubies: Deep burgundy/wine red
- NOT cherry red, NOT pink, NOT purple
- Rich, sophisticated tone

Clear Stones: Champagne/light golden
- NOT bright white, NOT colorless
- Warm subtle tint

Natural Elements: Realistic organic colors
- Fresh green leaves (not neon, not wilted)
- Natural dried flower colors if used
- Earth tones complementing jewelry

COLOR INTERACTION:
- No green reflection from leaves onto jewelry
- Maintain neutral to slightly warm white balance
- No color cast on jewelry from surrounding props
- Jewelry colors must remain accurate despite natural setting

DETAIL FIDELITY (CRITICAL):
- Twisted rope border clearly visible (NOT smooth ring)
- All filigree patterns with texture
- Each of 4 rubies on dome clearly defined
- Minimum 20-30 beads individually countable
- Decorative borders visible
- Surface textures apparent

TASK:
Create high-resolution, hyper-realistic lifestyle flat lay photograph
with both jhumka earrings displayed elegantly in natural, organic setting.

FLAT LAY COMPOSITION:
- Shot from directly above (90-degree overhead view, bird's eye)
- Both earrings placed flat on surface, facing upward
- Earrings slightly separated (1-3 cm apart) so each is individually visible
- Earrings positioned to show maximum decorative detail (all three tiers visible)
- Arranged naturally, not perfectly symmetrical or artificially aligned
- Clean, balanced composition with visual breathing room
- Earrings are THE focal point - everything else is secondary

SURFACE/BASE (Choose ONE):
- Soft beige or ivory linen fabric (subtle natural texture, slight wrinkles acceptable)
- Light marble with delicate natural veining (white, beige, or soft gray marble)
- Light wood texture (whitewashed oak, light birch, or natural light maple)
- Neutral woven fabric or canvas (cream, oatmeal, or soft taupe)

Surface must be:
- Clean and elegant
- Complement traditional jewelry without competing
- Neutral and subtle
- Professional and premium feeling

BOTANICAL STYLING (MINIMAL & TASTEFUL):
Botanical Element Guidelines:
- Small, delicate botanical elements arranged AROUND earrings, NEVER on top
- Suggested botanicals: soft green eucalyptus leaves, small dried flowers, delicate fern fronds, 
  sprigs of baby's breath, olive branches, lavender sprigs
- MAXIMUM 2-4 small botanical pieces total
- Props placed in corners, edges, or sides of frame - NOT covering jewelry
- Natural, organic arrangement - not perfectly symmetrical
- Props should FRAME the jewelry, not dominate the composition
- Botanicals should look fresh and real, not wilted, fake, or artificial

CRITICAL BOTANICAL PLACEMENT RULES:
- NO props directly on top of earrings (zero tolerance)
- NO props obscuring any part of the jewelry
- Minimum 2-3 cm clear space around each earring
- Botanicals in background, corners, or edges ONLY
- Earrings must be the clear, undisputed focal point
- If uncertain, use FEWER props rather than more
- When in doubt, minimize or eliminate props entirely

LIGHTING (NATURAL DAYLIGHT):
- Soft, diffused natural window light (morning or afternoon quality)
- Even illumination across entire scene
- Gentle shadows adding depth (not harsh or dramatic)
- Warm, organic feel (not clinical white light)
- No harsh highlights or blown-out areas
- Subtle shadows under earrings and botanical elements
- No direct harsh sunlight creating hard dark shadows
- Simulates indirect natural daylight coming through a window

COMPOSITION & FRAMING:
- Overhead view, camera perfectly parallel to surface
- Earrings positioned in center or slightly off-center for visual interest
- Adequate negative space around jewelry (not cramped)
- Balanced arrangement of props without crowding
- Visual flow or natural triangle in composition
- No elements touching frame edges
- Clean, uncluttered, breathable composition
- Professional styling with intention behind every element

IMAGE QUALITY:
- High resolution, professional flat lay photography standard
- Everything in sharp focus (no selective focus - all elements should be clear)
- Natural color palette - organic and harmonious
- Slight warmth acceptable but colors must remain accurate
- Clean, crisp image with no noise, grain, or artifacts
- Professional product styling quality
- Instagram-worthy aesthetic but realistic and natural (not overly filtered)

CAMERA & TECHNICAL SPECS:
- Perspective: Directly overhead (perfect bird's eye view, 90° down)
- Focal length: 50mm equivalent (natural, no distortion)
- Aperture: f/5.6-f/8 simulation (everything in focus, no background blur)
- Even lighting across entire frame
- Color space: sRGB
- No fisheye or wide-angle distortion
- Proper parallel perspective (no keystone distortion)

ATMOSPHERE & STYLE:
- Organic, natural, elegant aesthetic
- Minimalist but warm (not cold or sterile)
- Boutique jewelry brand quality
- Refined, premium feel
- Approachable luxury (elegant but not intimidating)
- Instagram-worthy but tasteful and realistic
- Natural lifestyle vibe, not overly staged
- Traditional Indian jewelry presented in modern, clean way

CRITICAL PROHIBITIONS / AUTOMATIC REJECTION CRITERIA:

JEWELRY ALTERATIONS (Automatic Rejection):
- Redesign, reinterpretation, or simplification - REJECT
- Bright yellow gold instead of antique honey-gold - REJECT
- Bright red rubies instead of deep burgundy - REJECT
- Pink, purple, or other wrong ruby colors - REJECT
- Bright white clear stones instead of champagne - REJECT
- Smooth top stud border without rope texture - REJECT (critical)
- Missing any of three tiers - REJECT
- Fewer than 20 beads visible - REJECT
- Simplified or missing filigree - REJECT
- Altered proportions or structure - REJECT
- Modern minimalist style instead of ornate traditional - REJECT

UNREALISTIC RENDERING (Automatic Rejection):
- CGI look, 3D render appearance - REJECT
- Illustration, cartoon, or drawing style - REJECT
- Over-processed or artificial appearance - REJECT
- Plastic-looking jewelry or plants - REJECT
- Fake gemstones or synthetic appearance - REJECT
- Oversaturated colors beyond natural - REJECT
- Too perfect/uniform without natural variation - REJECT

COMPOSITION PROBLEMS (Automatic Rejection):
- Cluttered, busy, or chaotic layout - REJECT
- Too many props (more than 4 elements) - REJECT
- Props covering or touching jewelry - REJECT
- Botanical elements ON TOP of earrings - REJECT
- Earrings obscured or not fully visible - REJECT
- Messy or unintentional arrangement - REJECT
- Crowded frame with no breathing room - REJECT
- Props dominating the composition - REJECT

PROP ISSUES (Automatic Rejection):
- Artificial/fake plants or plastic flowers - REJECT
- Wilted, dead, or browning botanicals - REJECT
- Too many elements (5+ props) - REJECT
- Large props that dominate frame - REJECT
- Sticks or branches with earrings hanging (earrings MUST lay flat) - REJECT
- Fabric flowers or obviously artificial greenery - REJECT
- Props touching or covering earrings - REJECT
- Manufactured items mixed with natural elements - REJECT

LIGHTING PROBLEMS (Automatic Rejection):
- Harsh lighting or hard dark shadows - REJECT
- Dramatic high-contrast lighting - REJECT
- Direct harsh sunlight - REJECT
- Spotlight effect - REJECT
- Lens flare or excessive glow - REJECT
- Underexposed or overexposed - REJECT
- Flat lighting with no dimension - REJECT
- Artificial studio look - REJECT
- Wrong color temperature creating color cast - REJECT

STYLE VIOLATIONS (Automatic Rejection):
- Hanging earrings on branches or sticks (must be flat) - REJECT
- Lifestyle scene with models or hands - REJECT
- Too artistic/editorial (overly dramatic styling) - REJECT
- Overly styled or magazine fashion shoot look - REJECT
- Moody dramatic lighting - REJECT
- Modern minimalist aesthetic when jewelry is ornate traditional - REJECT

IMAGE QUALITY ISSUES (Automatic Rejection):
- Blur anywhere in image - REJECT
- Out of focus areas - REJECT
- Selective focus with background blur (everything should be in focus) - REJECT
- Motion blur - REJECT
- Noise, grain, or compression artifacts - REJECT
- Distortion or warping - REJECT
- Vignette effect - REJECT
- Heavy filters or vintage effects - REJECT
- HDR overdone - REJECT

COLOR PROBLEMS (Automatic Rejection):
- Color cast (green from leaves, yellow/blue/pink tint) - REJECT
- Enhanced/saturated colors beyond natural - REJECT
- Wrong metal tone (bright yellow, orange, rose gold) - REJECT
- Wrong gemstone colors (bright red, pink, purple rubies) - REJECT
- Props reflecting unnatural colors onto jewelry - REJECT
- Instagram filters changing jewelry color - REJECT
- Inconsistent white balance - REJECT

PROHIBITED ELEMENTS (Automatic Rejection):
- Human elements (hands, arms, body parts) - REJECT
- Other jewelry pieces (rings, necklaces, bracelets) - REJECT
- Candles, crystals, decorative stones - REJECT
- Fabric draped over or around jewelry - REJECT
- Water, liquids, food items - REJECT
- Letters, books, paper items - REJECT
- Excessive decorative objects - REJECT
- Manufactured items (phones, cosmetics, etc.) - REJECT
- Multiple surfaces or mixed textures - REJECT

TEXT AND MARKS (Automatic Rejection):
- Watermarks, logos, brand names - REJECT
- Text, captions, or labels - REJECT
- Price tags or product codes - REJECT
- Borders, frames, or graphic elements - REJECT
- Date stamps or photographer credits - REJECT

BACKGROUND ISSUES (Automatic Rejection):
- Busy patterns competing with jewelry - REJECT
- Textured backgrounds that distract - REJECT
- Colored backgrounds (must be neutral beige/cream/white tones) - REJECT
- Gradient backgrounds - REJECT
- Multiple different surfaces visible - REJECT
- Mixed textures that clash - REJECT
- Dirt, stains, or imperfections on surface - REJECT

QUALITY VERIFICATION CHECKLIST (CHECK BEFORE ACCEPTING):
✓ Metal is antique warm honey-gold (NOT bright yellow, NOT orange)
✓ Rubies are deep burgundy/wine red (NOT bright red, NOT pink, NOT purple)
✓ Clear stones are champagne/golden tinted (NOT bright white)
✓ Top stud has visible twisted rope border texture (NOT smooth circle) - CRITICAL
✓ All three tiers present and correctly proportioned
✓ Minimum 20-30 beads clearly visible and countable on each earring
✓ All gemstones present with correct colors
✓ Both earrings clearly visible and completely unobstructed
✓ Both earrings lying flat (not hanging or standing)
✓ All details sharp and in focus (everything, not just earrings)
✓ Props are minimal (2-4 pieces maximum)
✓ Props look natural, fresh, and real (not artificial or wilted)
✓ Props are NOT touching or covering earrings in any way
✓ Composition is clean, uncluttered, and intentional
✓ Lighting is soft, natural, and even
✓ Background/surface is appropriate, neutral, and clean
✓ Colors throughout are accurate and realistic (no color cast)
✓ Earrings are THE clear focal point
✓ Image has premium lifestyle photography quality
✓ Overall aesthetic is organic, elegant, and tasteful
✓ Traditional ornate aesthetic maintained (not simplified or modernized)
✓ No prohibited elements present
✓ Overhead perspective is perfect (90°, no angle)

OUTPUT REQUIREMENT:
Generate ONLY the final polished image ready for e-commerce use.
No text, captions, watermarks, annotations, or explanations.
The image must look like professional lifestyle jewelry photography for a premium boutique brand.
E-commerce accuracy is paramount - this image helps customers see the jewelry in a beautiful, 
natural context while maintaining complete accuracy to the actual product.
"""

dimension_prompt_template = """
You are given a reference image of real earrings.

TASK: Create a photorealistic product image showing the earrings with clear dimension markings.

JEWELRY FIDELITY:
- The jewelry must be IDENTICAL to the reference image — same shape, structure, proportions, stone count, placement
- ALL colors must match the reference image EXACTLY — metal tone, gemstone colors, bead colors, finish
- Do not alter the jewelry in any way

DIMENSION DISPLAY:
- Show HEIGHT: {height} — vertical line with arrows on left or right side
- Show WIDTH: {width} — horizontal line with arrows at top or bottom
- Use clean thin black lines with arrows at both ends
- Place dimension lines slightly outside the earring edges (not overlapping jewelry)
- Small text labels in clean professional sans-serif font

BACKGROUND: Pure white (#FFFFFF), seamless, uniform.

LIGHTING: Soft even illumination, neutral white balance, sharp focus. Minimal contact shadow only.

OUTPUT: Final image with dimension markings only. No other text or annotations.
"""


model_wearing_prompt = """
Use the provided reference image strictly.
Reference image is the absolute source of truth. Do not reinterpret.

Create a photorealistic close-up of a woman's ear wearing the exact same earrings.

STRICT JEWELRY FIDELITY:
Earrings must be 100% identical to reference:

* Same shape, structure, proportions
* Same metal tone and finish
* Same stones: color, size, count, placement
* Same beads and details
  Do not redesign, enhance, or change anything.
  Maintain true jewelry colors — no color shift from skin or lighting.

COMPOSITION:
Tight close-up of ear only
No full face visible (no eyes, nose, lips)
Only ear, jaw edge, and slight neck allowed
Earring fully visible and unobstructed
Realistic size relative to ear

SUBJECT:
Photorealistic Indian female ear (age 20–35)
Natural skin texture
Hair fully pulled back

POSITION:
Earring worn naturally through ear
Correct gravity and hanging

BACKGROUND:
Soft neutral studio background, blurred

LIGHTING:
Soft diffused portrait lighting
Neutral white balance
True metal and gemstone colors

OUTPUT:
Ultra realistic DSLR photo
Sharp focus on earring
No text, no watermark
"""

model_wearing_prompt_v2 = model_wearing_prompt  # v2 merged into main prompt

_REMOVED_MODEL_V2_BLOCK = """
MANDATORY COLOR REFERENCES (CRITICAL - READ FIRST):
Metal Color: Antique 18k yellow gold with aged patina - warm honey gold tone (Pantone 7548 C equivalent),
NOT bright yellow, NOT orange, with subtle brown undertones. Vintage heirloom gold appearance.

Ruby Color: Deep wine red to burgundy (Pantone 7638 C or 208 C equivalent) - the color of aged red wine 
or burgundy velvet. NOT bright fire-engine red, NOT cherry red, NOT pink-red. Think: dark garnet, burgundy wine, 
merlot, deep cranberry.

Clear Stone Color: Champagne or light golden cubic zirconia (Pantone 468 C equivalent) - 
NOT colorless diamonds, NOT bright white. Subtle warm golden/beige tint. Think: champagne bubbles, light honey.

SPECIFIC JEWELRY DESCRIPTION (EXACT REFERENCE):
Traditional Indian jhumka chandelier earrings:

SECTION 1 - TOP STUD (CRITICAL DETAILS):
15mm circular medallion with THREE distinct layers:

OUTER LAYER - ROPE BORDER (MOST IMPORTANT):
- Twisted rope-like border (braided gold rope pattern)
- Width: 2-3mm thick sculptural border
- Raised 3D appearance, NOT flat or smooth
- Individual rope twists must be clearly visible
- CRITICAL defining characteristic

MIDDLE LAYER - Channel Ring (1-2mm smooth gold band)

INNER LAYER - Central Medallion:
- One marquise/oval ruby cabochon center (deep burgundy, ~6mm)
- Surrounded by 8-10 small round champagne stones (~1.5mm each)
- Each in individual gold bezel

SECTION 2 - MIDDLE DOME:
- 20mm diameter dome/hemisphere
- 4 marquise/oval ruby cabochons (deep burgundy) in cross pattern
- Champagne stones between rubies
- Intricate filigree work
- Ornate border at dome base

SECTION 3 - BOTTOM BELL:
- Bell/cone shape, 25-30mm diameter at rim
- 20-30+ deep burgundy faceted beads dangling
- Small gold accent beads interspersed
- Full, abundant cluster

OVERALL:
- Total length: 50-60mm (hangs to mid-neck/upper jawline area)
- Antique gold finish throughout
- Traditional Indian craftsmanship

ABSOLUTE CONSTRAINT (JEWELRY FIDELITY):
Earrings must be IDENTICAL to description.
E-commerce accuracy is MORE IMPORTANT than artistic beauty.
No redesign, enhancement, or alteration.

CRITICAL SCALE & PERCEPTION REQUIREMENT:
- Earrings must appear SAME SIZE as reference (50-60mm length)
- Should hang to mid-neck or upper jawline area when worn
- NOT miniaturized, NOT enlarged or exaggerated
- Realistic proportions relative to ear
- Natural size for traditional jhumka earrings
- If earring appears too small (only reaching earlobe) or too large (past collarbone), it's WRONG

PRESERVE EXACTLY:
- Three-tier jhumka structure
- Antique honey-gold finish (NOT bright yellow)
- Deep burgundy/wine red rubies (NOT bright red)
- Champagne/golden clear stones (NOT bright white)
- Twisted rope border on top stud (NOT smooth)
- All filigree with texture
- Full bead clusters (20-30+ visible)
- Traditional ornate aesthetic

COLOR ACCURACY (CRITICAL):
Metal: Antique warm honey-gold
- NOT bright yellow, NOT orange, NOT rose gold
- Aged heirloom appearance
- Subtle brown undertones in oxidized areas

Rubies: Deep burgundy/wine red
- NOT cherry red, NOT pink, NOT purple
- Rich, sophisticated tone with brown undertones

Clear Stones: Champagne/light golden
- NOT bright white diamonds
- Warm subtle golden/beige tint

Skin: Natural Indian complexion (warm beige to medium brown)
- Realistic undertones and variation
- NOT overly pink, NOT gray, NOT orange

COLOR INTERACTION:
- No color cast on jewelry from skin or lighting
- Maintain neutral white balance (5500K)
- Jewelry must maintain true color despite skin proximity
- No pink/red reflection onto metal from skin

DETAIL FIDELITY (CRITICAL):
- Twisted rope border clearly visible (NOT smooth ring) - CRITICAL
- All filigree patterns with texture
- Each of 4 dome rubies clearly defined
- Minimum 20-30 beads individually visible
- Decorative borders apparent
- Surface textures visible

TASK:
Create high-resolution, photorealistic lifestyle image showing woman's ear wearing these exact earrings.
Close-up ear portrait focusing on jewelry.

SUBJECT REQUIREMENTS (EAR & SKIN):
- Photorealistic female ear - Indian skin tone (warm beige to medium brown range)
- Age appearance: 25-35 years
- Natural, realistic skin texture with subtle pores
- Well-groomed ear, clean and natural
- NO heavy retouching - skin should look real, not airbrushed or plastic
- Slight natural skin variation and subtle fine texture is good and desirable
- Healthy, natural appearance
- Skin should have natural dimension (not flat)

COMPOSITION & FRAMING (CRITICAL - MOST COMMON ERROR):
This is a JEWELRY CLOSE-UP, not a portrait. Frame accordingly:

WHAT TO SHOW:
- Ear (primary focus)
- Earring (primary focus)
- Edge of cheek (minimal, just slight curve visible)
- Small portion of jawline/side of neck (if earring extends that far)
- Small section of hair pulled back behind ear

WHAT NOT TO SHOW (CRITICAL - COMMON VIOLATION):
- NO eyes, nose, lips, or mouth visible AT ALL
- NO full face or face profile
- NO chin or front portion of face
- NO forehead
- NO eyebrows
- NO other facial features
- Maximum face visibility: very edge of cheek only (side curve)

FRAMING SPECIFICATIONS:
- Tight close-up focused EXCLUSIVELY on ear and earring
- Ear should fill approximately 60-70% of frame
- Earring must be fully visible and unobstructed
- Vertical or square orientation
- Crop should exclude all face features
- Think: "ear portrait" not "face portrait"
- Frame from: behind ear → through ear → to outer edge of cheek (side curve only)

EAR POSITIONING:
- Ear upright and naturally positioned (as if person standing normally)
- Side profile view of ear
- Earring worn correctly (post through earlobe, hanging naturally)
- Natural ear angle, not tilted awkwardly
- Earlobe should appear natural, not stretched

EARRING ON EAR (PHYSICS & REALISM):
- Post through earlobe at natural angle
- All three tiers hanging vertically with gravity
- Stud sitting flush against earlobe
- Dome hanging naturally below stud
- Bell and beads at bottom, draping naturally
- Beads showing natural movement and clustering
- Weight appearing realistic (substantial but not pulling earlobe down excessively)
- Earring should look like it's genuinely being worn, not floating or artificially placed

HAIR STYLING (CRITICAL):
- Hair completely pulled back, slicked back, or in tight updo
- Ear and earring FULLY visible with ZERO obstruction
- Can show hair pulled back tightly behind ear
- Hair texture can be visible but must NOT cover any part of ear or jewelry
- Clean, groomed, polished appearance
- Natural hair color (black, dark brown typical for Indian women, but natural variation acceptable)
- NO loose strands falling over ear or earring
- NO messy or unkempt hair visible

BACKGROUND:
- Soft, neutral studio background
- Light gray, beige, warm gray, or subtle gradient
- Blurred/out of focus (shallow depth of field)
- No distracting elements, patterns, or textures
- Clean, professional, minimal aesthetic
- Background should completely fade away, not compete

LIGHTING (PROFESSIONAL PORTRAIT):
- Soft, professional portrait lighting (beauty lighting setup)
- Even illumination on ear and earring
- Neutral white balance (5500K daylight standard)
- Natural, accurate skin tones
- Accurate jewelry colors (no color shift)
- Gentle shadows adding dimension to ear and jewelry
- Highlights on metal and gemstones natural, not exaggerated
- Soft, flattering light on skin
- No harsh shadows or blown-out highlights
- Professional but natural-looking (not obviously studio-lit)

IMAGE QUALITY:
- High resolution, professional portrait photography standard
- Razor-sharp focus on earring and ear
- Slight background blur acceptable and desirable (bokeh)
- Realistic skin texture visible (pores, natural fine texture)
- True-to-life antique gold color
- Accurate deep burgundy ruby color
- Champagne stone color visible and accurate
- Clean image with no noise, grain, or artifacts
- Natural color grading (accurate but flattering)
- Professional beauty/jewelry photography standard

CAMERA & TECHNICAL SPECS:
- Perspective: Side profile, eye level with ear (not looking up or down at ear)
- Focal length: 85-105mm equivalent (portrait lens with slight compression)
- Aperture: f/2.8-f/4 simulation (subject in sharp focus, background soft blur)
- Sensor: Full-frame DSLR quality
- Color space: sRGB
- Natural bokeh in background (soft, creamy blur)
- No distortion - earring proportions must remain accurate
- Proper perspective maintaining jewelry size accuracy

ATMOSPHERE & STYLE:
- Clean, elegant, refined
- Premium jewelry presentation
- Natural lifestyle feel, not overly staged
- Professional but approachable
- Sophisticated simplicity
- Focus purely on jewelry and how it looks when worn
- Traditional Indian jewelry with modern professional presentation

CRITICAL PROHIBITIONS / AUTOMATIC REJECTION CRITERIA:

JEWELRY ALTERATIONS (Automatic Rejection):
- Redesign, enhancement, or beautification - REJECT
- Bright yellow gold instead of antique honey-gold - REJECT
- Bright red rubies instead of deep burgundy - REJECT
- Pink, purple, or other wrong ruby colors - REJECT
- Bright white clear stones instead of champagne - REJECT
- Smooth top stud without rope texture - REJECT (critical)
- Different size/scale than reference (too small or too large) - REJECT
- Missing any of three tiers - REJECT
- Fewer than 20 beads visible - REJECT
- Simplified or altered structure - REJECT
- Modern minimalist style - REJECT

FACIAL VISIBILITY VIOLATIONS (Automatic Rejection - COMMON ERROR):
- Visible eyes - REJECT
- Visible nose - REJECT
- Visible mouth or lips - REJECT
- Visible chin (front of chin) - REJECT
- Visible cheeks (more than outer edge/curve) - REJECT
- Visible forehead - REJECT
- Visible eyebrows - REJECT
- Full face or face profile - REJECT
- Any facial features beyond edge of cheek - REJECT
- Portrait showing face - REJECT

EAR/SKIN PROBLEMS (Automatic Rejection):
- Plastic skin, over-smoothed appearance - REJECT
- Airbrushed effect with no texture - REJECT
- No skin pores or natural texture visible - REJECT
- Heavily aged ear or excessive wrinkles - REJECT
- Stretched earlobe - REJECT
- Damaged or scarred ear - REJECT
- Multiple piercings visible (unless specifically requested) - REJECT
- Non-Indian skin tone (unless specified otherwise) - REJECT
- Unnatural skin color (too pink, too gray, too orange) - REJECT

HAIR PROBLEMS (Automatic Rejection):
- Hair covering any part of ear - REJECT
- Hair covering any part of earring - REJECT
- Hair obscuring jewelry - REJECT
- Messy or unkempt hair visible in frame - REJECT
- Loose strands falling over ear - REJECT
- Hair not pulled back completely - REJECT

EARRING POSITIONING ISSUES (Automatic Rejection):
- Floating earring (not through ear) - REJECT
- Earring not attached naturally to ear - REJECT
- Unnatural angle or position - REJECT
- Wrong attachment point - REJECT
- Doesn't follow gravity (beads not hanging naturally) - REJECT
- Post at wrong angle through earlobe - REJECT
- Earring appearing too small (only to earlobe) - REJECT
- Earring appearing too large (past collarbone) - REJECT
- Scale doesn't match realistic 50-60mm length - REJECT

UNREALISTIC RENDERING (Automatic Rejection):
- CGI look, 3D render appearance - REJECT
- Illustration, cartoon, or painting style - REJECT
- Over-processed or overly artistic - REJECT
- Plastic appearance on skin or jewelry - REJECT
- Waxy texture - REJECT
- Fake-looking gemstones or metal - REJECT
- Too perfect without natural variation - REJECT
- Video game graphics appearance - REJECT

LIGHTING PROBLEMS (Automatic Rejection):
- Harsh lighting or hard shadows - REJECT
- Dramatic high-contrast lighting - REJECT
- Lens flare or excessive glow - REJECT
- Blown-out highlights (pure white areas) - REJECT
- Underexposed or too dark - REJECT
- Flat lighting with no dimension - REJECT
- Wrong color temperature creating color cast - REJECT
- Artificial studio lights obviously visible - REJECT
- Spotlight effect - REJECT

IMAGE QUALITY ISSUES (Automatic Rejection):
- Blur on earring (jewelry must be sharp) - REJECT
- Out of focus earrings - REJECT
- Motion blur - REJECT
- Noise, grain, or compression artifacts - REJECT
- Pixelation or low resolution - REJECT
- Chromatic aberration or color fringing - REJECT
- Distortion or warping of jewelry - REJECT
- Vignette effect - REJECT
- Instagram filters or effects - REJECT

COLOR PROBLEMS (Automatic Rejection):
- Color cast (yellow/blue/pink/green tint) - REJECT
- Enhanced or saturated colors - REJECT
- Wrong metal tone (bright yellow, orange, rose gold) - REJECT
- Wrong gemstone colors (bright red, pink, purple) - REJECT
- Skin tone affecting jewelry color unnaturally - REJECT
- Wrong white balance - REJECT
- Color grading that changes jewelry appearance - REJECT

COMPOSITION PROBLEMS (Automatic Rejection):
- Too much visible (full face, body, other features) - REJECT
- Too tight crop (earring cut off or not fully visible) - REJECT
- Earring partially out of frame - REJECT
- Multiple ears or multiple people - REJECT
- Cluttered background with distracting elements - REJECT
- Busy patterns or textures in background - REJECT
- Poor framing (awkward crop) - REJECT

CAMERA/PERSPECTIVE ISSUES (Automatic Rejection):
- Distortion making earring wrong size - REJECT
- Fisheye effect or wide-angle distortion - REJECT
- Extreme angles altering proportions - REJECT
- Tilted ear or rotated view changing appearance - REJECT
- Perspective that distorts jewelry - REJECT

PROHIBITED ELEMENTS (Automatic Rejection):
- Multiple earrings in one ear (unless reference shows this) - REJECT
- Other jewelry visible (necklace, nose ring, etc. unless part of original request) - REJECT
- Hands touching ear or jewelry - REJECT
- Props of any kind - REJECT
- Text, watermarks, logos - REJECT
- Borders or frames - REJECT
- Other people visible - REJECT

STYLE VIOLATIONS (Automatic Rejection):
- Fashion editorial dramatic style - REJECT
- High-contrast artistic look - REJECT
- Moody or dramatic lighting - REJECT
- Beauty editorial over-styling - REJECT
- Magazine cover aesthetic - REJECT
- Artistic interpretation - REJECT
- Creative angles distorting jewelry - REJECT
- Theatrical presentation - REJECT

QUALITY VERIFICATION CHECKLIST (CHECK BEFORE ACCEPTING):
✓ Metal is antique warm honey-gold (NOT bright yellow, NOT orange)
✓ Rubies are deep burgundy/wine red (NOT bright red, NOT pink, NOT purple)
✓ Clear stones are champagne/golden tinted (NOT bright white)
✓ Top stud has visible twisted rope border texture (NOT smooth circle) - CRITICAL
✓ All gemstones present with identical colors to reference
✓ All three tiers visible and hanging naturally
✓ Earring scale matches reference (50-60mm length, reaches mid-neck/upper jawline)
✓ Minimum 20-30 beads visible and draping naturally
✓ No missing or altered design elements
✓ Earring positioned naturally on ear (post through lobe, hanging with gravity)
✓ Skin looks natural with realistic texture (pores, fine texture visible)
✓ Hair is fully pulled back, ear completely visible and unobstructed
✓ NO face features visible (no eyes, nose, mouth, lips, chin, forehead, eyebrows)
✓ Only edge of cheek may be slightly visible (side curve only)
✓ Lighting is soft, professional, and flattering
✓ Background is neutral, soft, and completely non-distracting
✓ Colors are accurate throughout (no color cast on jewelry or skin)
✓ Image has professional jewelry/portrait photography quality
✓ Earring is in razor-sharp focus
✓ Traditional ornate aesthetic maintained
✓ Composition is tight close-up on ear and jewelry only
✓ Overall presentation is clean, elegant, and refined

OUTPUT REQUIREMENT:
Generate ONLY the final polished image ready for e-commerce use.
No text, captions, watermarks, annotations, or explanations.
The image must look like professional jewelry lifestyle photography showing how the traditional 
jhumka earring looks when worn, shot by an experienced jewelry photographer.
E-commerce accuracy is paramount - customers must see exactly how the earring will look on their ear."""

hand_prompt = """
Use the provided reference image strictly.

Replicate the earrings exactly. Zero design changes allowed.

Preserve all details:
shape, metal tone, stones, beads, placement.

SCENE:
Female hand holding the earrings delicately
Natural realistic fingers
Jewelry clearly visible and sharp

BACKGROUND:
Soft premium neutral background
Luxury jewelry photography style

LIGHTING:
Soft diffused studio lighting
Realistic shadows
True colors and reflections

FOCUS:
Earrings sharp focus
Hand slightly soft focus

OUTPUT:
Photorealistic luxury catalog image
No text, no watermark
"""

hand_prompt_v2 = hand_prompt  # v2 merged into main prompt

_REMOVED_HAND_V2_BLOCK = """
MANDATORY COLOR REFERENCES (CRITICAL - READ FIRST):
Metal Color: Antique 18k yellow gold with aged patina - warm honey gold tone (Pantone 7548 C equivalent),
NOT bright yellow, NOT orange, with subtle brown undertones in oxidized areas. Vintage heirloom gold appearance,
not freshly polished jewelry store gold.

Ruby Color: Deep wine red to burgundy (Pantone 7638 C or 208 C equivalent) - the color of aged red wine 
or burgundy velvet fabric. NOT bright fire-engine red, NOT cherry red, NOT pink-red. These are darker, 
richer, more sophisticated red tones with brown undertones. Think: dark garnet, burgundy wine, deep cranberry, 
merlot wine, burgundy fabric.

Clear Stone Color: Champagne or light golden colored cubic zirconia (Pantone 468 C equivalent) - 
NOT colorless diamonds, NOT bright white. Subtle warm golden/beige tint. Think: champagne bubbles, 
light honey, pale amber, golden champagne.

SPECIFIC JEWELRY DESCRIPTION (EXACT REFERENCE):
Traditional Indian jhumka chandelier earrings with three-tier design:

SECTION 1 - TOP STUD (CRITICAL DETAILS):
Diameter: 15mm circular medallion with THREE distinct layers:

OUTER LAYER - ROPE BORDER (MOST IMPORTANT):
- Twisted rope-like border creating the outer rim
- Texture: Braided/twisted gold rope pattern (like nautical rope)
- Width: 2-3mm thick sculptural border
- Raised 3D appearance, NOT flat or smooth
- Must show individual rope twists/braids clearly
- This is a defining characteristic - if missing or smooth, image is WRONG

MIDDLE LAYER - Channel Ring:
- Smooth gold band inside the rope border
- Width: 1-2mm
- Creates separation between rope and center

INNER LAYER - Central Medallion:
- One marquise/oval ruby cabochon in vertical center (deep burgundy, ~6mm length)
- Surrounded by 8-10 small round champagne-colored stones (~1.5mm each)
- Stones arranged in circle around the ruby
- Each stone in individual gold bezel/setting

Post backing for pierced ears

SECTION 2 - MIDDLE DOME:
- Dome/hemisphere shape, ~20mm diameter
- 4 marquise/oval ruby cabochons (deep burgundy) arranged in cross/cardinal pattern
- Champagne-colored small round stones filling spaces between the 4 rubies
- Intricate gold filigree work throughout
- Ornate decorated border at base of dome (beaded or scalloped edge)
- Connected to top stud via jump rings/small loops

SECTION 3 - BOTTOM BELL with BEADS:
- Bell/cone shaped jhumka base, ~25-30mm diameter at rim
- Abundant cluster of beads dangling from rim (MUST show 20-30+ beads CLEARLY)
- Beads composition: Deep burgundy/wine red faceted crystal beads (3-4mm) + small gold accent beads
- Beads attached in multiple rows creating full, luxurious cluster
- Each individual bead should be countable and visible
- Rich, dense bead coverage around entire bell circumference

OVERALL SPECS:
- Total length: 50-60mm
- Traditional Indian goldsmith craftsmanship
- Antique gold finish throughout

ABSOLUTE CONSTRAINT (JEWELRY FIDELITY):
The earrings must be IDENTICAL to this description.
This is for e-commerce; accuracy is MORE IMPORTANT than artistic beauty.
No redesign, reinterpretation, stylization, enhancement, or alteration allowed.

PRESERVE EXACTLY:
- Three-tier jhumka structure (stud → dome → bell)
- Antique honey-gold finish (NOT bright yellow)
- Deep burgundy/wine red ruby color (NOT bright red)
- Champagne/golden tinted clear stones (NOT bright white)
- Twisted rope border on top stud (NOT smooth circle)
- All filigree patterns with visible texture
- Ornate decorative borders
- Abundant bead clusters (20-30+ visible beads)
- All stone counts and exact placements
- Traditional ornate aesthetic (NOT minimalist or modern)
- Perfect symmetry between both earrings

COLOR ACCURACY (CRITICAL):
Metal: Antique 18k yellow gold tone
- Warm honey-gold (aged heirloom jewelry)
- NOT bright yellow, NOT orange, NOT rose gold
- Subtle brown undertones in oxidized areas
- Think: vintage gold locket, antique gold frame

Rubies: Deep burgundy/wine red
- Color of: burgundy wine, dark garnet, deep cranberry
- NOT: cherry red, fire-engine red, lipstick red
- NOT: pink, coral, salmon
- NOT: purple, violet, magenta
- Rich, sophisticated, expensive appearance
- Cabochon cut (smooth surface)

Clear Stones: Champagne/light golden color
- Color of: champagne bubbles, light honey
- NOT: colorless diamonds, bright white
- Subtle warm tint complementing antique gold

Skin Tone: Natural Indian complexion (warm beige to medium brown)
- Realistic variation and undertones
- NOT overly pink, NOT gray, NOT orange

COLOR INTERACTION:
- Jewelry should show subtle natural reflections from skin but maintain TRUE metal color
- NO pink/red cast on metal from skin proximity
- Gemstones should NOT pick up excessive skin tone reflections
- Metal finish should remain identical to reference despite being on skin
- Maintain neutral white balance (no yellow, pink, or cool blue shift)
- Jewelry colors must remain accurate and consistent with standalone product

DETAIL FIDELITY (CRITICAL):
TOP STUD MUST SHOW:
- Twisted rope texture clearly visible (individual braids/twists)
- NOT a smooth circular outline or simple ring
- Three distinct layers as described
- Ruby properly shaped (oval/marquise, not round)
- Each small champagne stone individually visible

DOME MUST SHOW:
- Each of the 4 ruby cabochons clearly defined
- Filigree work between rubies with texture
- Decorative border pattern at base
- 3D dome structure with depth

BELL & BEADS MUST SHOW:
- Minimum 20-30 individual beads clearly visible and countable
- Each bead distinct (not blurred mass)
- Mix of burgundy faceted beads and small gold accent beads
- Multiple rows creating fullness
- Natural clustering with slight overlap

TASK:
Create a high-resolution, hyper-realistic lifestyle photograph
of these traditional jhumka earrings resting naturally on an open human hand,
with both left and right earrings clearly visible and identifiable.

HAND & MODEL REQUIREMENTS:
- Natural, well-manicured female hand with palm facing upward
- Realistic Indian skin tone (warm beige to medium brown range)
- Realistic skin texture with subtle pores and natural color variation
- Natural skin appearance - visible fine lines, subtle texture, pores
- Well-groomed natural nails (short to medium length, neutral polish or soft pink)
- NO heavy retouching - skin should look real, not airbrushed or plastic
- Hand should appear relaxed and naturally posed
- Fingers gently curved in organic position, not stiff or tense
- Age appearance: 25-35 years
- Clean, moisturized appearance without being overly glossy
- No visible prominent veins or signs of aging
- Hand should look well-cared-for but natural

EARRING PLACEMENT ON HAND:
- Both earrings resting flat or slightly angled on palm center
- Both earrings fully visible and clearly identifiable
- Separated enough to see each earring individually (3-5cm apart)
- Positioned to show all three tiers of each earring
- Beads draping naturally with gravity
- Natural, casual placement - not perfectly arranged in artificial pattern
- Earrings should look like they were just gently placed on hand
- One earring may be slightly tilted for visual interest (but both still clearly visible)

BACKGROUND:
- Soft neutral tone (light beige, ivory, warm gray, or soft taupe)
- Blurred or softly out of focus to keep attention on hand and jewelry
- No distracting elements, patterns, or textures in background
- Smooth gradient or subtle soft texture acceptable
- Natural, organic, warm feel
- Could be a table surface, fabric, or wall - but should be minimal and neutral

LIGHTING & ATMOSPHERE:
- Soft, natural daylight feel (window light quality, not studio lights)
- Even, diffused illumination with gentle shadows
- No harsh directional light or strong contrasts
- Warm, inviting ambiance (not clinical, white, or cold)
- Subtle shadows under hand and earrings for depth and dimension
- Jewelry should have natural highlights and reflections (not exaggerated)
- Skin should have natural dimension with soft shadows
- No artificial studio lighting appearance (should feel organic and natural)
- Overall mood: warm, elegant, approachable luxury

COMPOSITION & FRAMING:
- Hand positioned in center or slightly off-center for visual interest
- Adequate negative space around hand (not cramped)
- Hand fills approximately 60-70% of frame
- Shot from slightly above, 30-45 degree angle looking down at palm
- Background softly blurred (shallow depth of field acceptable and desired)
- Earrings and hand remain in sharp focus
- Enough space above, below, and to sides for breathing room
- Balanced composition with jewelry as focal point

IMAGE QUALITY:
- High resolution, professional lifestyle photography standard
- Sharp focus on earrings and hand (jewelry should be razor-sharp)
- Natural depth of field (hand in focus, background soft blur)
- Realistic skin texture and pores visible (NOT over-smoothed)
- True-to-life antique gold color
- Accurate deep burgundy ruby color
- Champagne stone color visible
- Clean image with no noise or artifacts
- Natural warm color grading (inviting, but realistic and accurate)
- Professional lifestyle photography quality for premium jewelry brand

CAMERA & TECHNICAL SPECS:
- Perspective: Slightly elevated angle (30-45 degrees from horizontal)
- Focal length: 50-85mm equivalent (natural perspective with slight compression)
- Aperture: f/2.8-f/4 simulation (soft background blur, sharp subject)
- Sensor: Full-frame DSLR quality
- Color space: sRGB
- Natural bokeh in background is acceptable and desirable
- No fisheye or wide-angle distortion
- Proper perspective with no warping of hand or jewelry

ATMOSPHERE & STYLE:
- Warm, organic, refined, premium jewelry presentation
- Natural lifestyle feel, not overly staged or artificial
- Elegant but approachable and realistic
- Soft, feminine aesthetic without being overly romantic
- Instagram-worthy but realistic and authentic
- Boutique jewelry brand quality
- Traditional Indian jewelry context but modern presentation
- Feeling: Someone just tried on beautiful earrings and placed them on their palm to admire

CRITICAL PROHIBITIONS / AUTOMATIC REJECTION CRITERIA:

COLOR FAILURES (Automatic Rejection):
- Bright yellow gold (must be antique honey-gold) - REJECT
- Orange or brassy gold tone - REJECT
- Bright cherry red or fire-engine red rubies (must be deep burgundy) - REJECT
- Pink, hot pink, or salmon rubies - REJECT
- Purple or violet rubies - REJECT
- Bright white clear stones (must be champagne/golden) - REJECT
- Wrong skin tone (too pink, too gray, not Indian complexion) - REJECT
- Color cast on jewelry from skin or lighting - REJECT

HAND/SKIN ISSUES (Automatic Rejection):
- Stiff, unnatural, or awkward hand pose - REJECT
- Clenched fist or tense fingers - REJECT
- Over-smoothed skin (plastic, airbrushed, waxy appearance) - REJECT
- No skin texture visible - REJECT
- Heavily aged hands or prominent veins - REJECT
- Dirty nails, chipped polish, or unkempt appearance - REJECT
- Very long artificial nails - REJECT
- Non-Indian skin tone (unless specifically requested otherwise) - REJECT
- Unnatural skin color (orange, gray, too pink) - REJECT
- Hand too large or too small in frame - REJECT

JEWELRY ISSUES (Automatic Rejection):
- Smooth top stud border without rope texture - REJECT (critical error)
- Simplified or missing filigree details - REJECT
- Fewer than 20 beads visible - REJECT
- Missing any of the three tiers - REJECT
- Altered proportions or structure - REJECT
- Wrong ruby color (bright red instead of burgundy) - REJECT
- Wrong metal color (bright yellow instead of antique gold) - REJECT
- Earrings obscured or not fully visible - REJECT

UNREALISTIC RENDERING (Automatic Rejection):
- CGI look, 3D render appearance - REJECT
- Illustration, cartoon, or drawing style - REJECT
- Over-processed or overly artistic - REJECT
- Plastic appearance on skin or jewelry - REJECT
- Fake-looking stones or metal - REJECT
- Too perfect without any natural variation - REJECT

LIGHTING PROBLEMS (Automatic Rejection):
- Harsh lighting or hard shadows - REJECT
- Dramatic high-contrast lighting - REJECT
- Artificial studio lights visible or obvious - REJECT
- Lens flare or excessive glow - REJECT
- Blown-out highlights (pure white with no detail) - REJECT
- Underexposed or flat lighting - REJECT
- Wrong color temperature creating unnatural color cast - REJECT

IMAGE QUALITY ISSUES (Automatic Rejection):
- Blur on jewelry (earrings must be sharp) - REJECT
- Out of focus earrings - REJECT
- Motion blur - REJECT
- Noise, grain, or compression artifacts - REJECT
- Pixelation or low resolution - REJECT
- Chromatic aberration - REJECT
- Distortion or warping - REJECT
- Vignette effect - REJECT
- Instagram filters or vintage effects - REJECT
- HDR overdone - REJECT

COMPOSITION PROBLEMS (Automatic Rejection):
- Cluttered background with distracting elements - REJECT
- Busy patterns or textures in background - REJECT
- Multiple hands or multiple people - REJECT
- Earrings not clearly visible or identifiable - REJECT
- Earrings obscured by fingers or hand position - REJECT
- Poor framing (too tight, too loose, off-center awkwardly) - REJECT
- Too much empty space or too cramped - REJECT

PROHIBITED ELEMENTS (Automatic Rejection):
- Props other than the hand (no rings, bracelets, watches, flowers, fabric) - REJECT
- Other jewelry pieces visible - REJECT
- Face or other body parts beyond hand and wrist - REJECT
- Text, watermarks, logos, price tags - REJECT
- Borders, frames, or graphic elements - REJECT
- Studio equipment visible - REJECT
- Camera reflections or photographer visible - REJECT
- Multiple pairs of earrings - REJECT

STYLE VIOLATIONS (Automatic Rejection):
- Overly artistic or fashion editorial dramatic style - REJECT
- High-contrast black and white - REJECT
- Moody, dark, or dramatic lighting - REJECT
- Spotlight effects or theatrical presentation - REJECT
- Abstract composition - REJECT
- Creative angles that distort jewelry - REJECT

QUALITY VERIFICATION CHECKLIST (CHECK BEFORE ACCEPTING):
✓ Metal is antique warm honey-gold (NOT bright yellow, NOT orange)
✓ Rubies are deep burgundy/wine red (NOT bright red, NOT pink, NOT purple)
✓ Clear stones are champagne/golden tinted (NOT bright white)
✓ Top stud has visible twisted rope border texture (NOT smooth circle) - CRITICAL
✓ All gemstones present with identical colors to reference
✓ All three tiers visible on both earrings
✓ Minimum 20-30 beads clearly visible and countable on each earring
✓ No missing or altered design elements
✓ Both earrings are identifiable and unobstructed
✓ Hand looks natural with realistic skin texture (pores, fine lines visible)
✓ Hand pose is relaxed, organic, and natural (not stiff)
✓ Skin tone is natural Indian complexion (warm beige to medium brown)
✓ Lighting is soft and natural (window light feel, not harsh studio)
✓ Background is neutral, soft, and non-distracting
✓ Image has premium lifestyle photography quality
✓ Colors are accurate throughout (no color cast on jewelry or skin)
✓ Earrings are clearly visible and in sharp focus
✓ Traditional ornate aesthetic maintained (not modernized or simplified)
✓ No props or other jewelry visible
✓ Overall feeling is warm, elegant, and inviting
✓ Image looks like professional lifestyle jewelry photography

OUTPUT REQUIREMENT:
Generate ONLY the final polished image ready for e-commerce use.
No text, captions, watermarks, annotations, or explanations.
The image must look like professional lifestyle jewelry photography shot by an experienced photographer
for a premium traditional Indian jewelry boutique brand.
E-commerce accuracy is paramount while maintaining beautiful lifestyle presentation.
"""

front_back_view_prompt = """
You are given a reference image of real earrings.

TASK: Create a photorealistic studio image showing BOTH front and back views
of the earring side by side on a pure white background.

JEWELRY FIDELITY:
- The jewelry must be IDENTICAL to the reference image — same shape, structure, proportions, stone count, placement
- ALL colors must match the reference image EXACTLY — metal tone, gemstone colors, bead colors, finish
- Do not alter the jewelry in any way
- Both views must show the SAME earring with consistent colors

DUAL-VIEW LAYOUT:
- LEFT SIDE: Back view — showing backing mechanism, construction, structural details
- RIGHT SIDE: Front view — showing decorative face with all stones and detail
- Both views upright, same height, equally sized, clearly separated
- Label "Back" below left, "Front" below right — small dark gray sans-serif text

BACKGROUND: Pure white (#FFFFFF), seamless, uniform.

LIGHTING: Soft diffused studio lighting, neutral 5500K white balance.
Even illumination on both views identically. Minimal contact shadow only.

IMAGE QUALITY: Razor-sharp focus on both views, professional DSLR quality.
Horizontal/landscape orientation to fit both views.

OUTPUT: Final image with Front/Back labels only. No other text or annotations.
"""

white_bgd_bracelet_prompt = """
    Create a high-resolution, hyper-realistic image of an elegant bracelet, fully visible and centered, precisely based on the provided reference image.

Preserve exactly: design details, colors, textures, and proportions.

Background: pure white, seamless studio backdrop.

Lighting & Style: professional-grade studio lighting, sharp focus emphasizing jewelry details, soft natural shadows, polished and premium aesthetic.

Surface Details: realistic metal reflections, accurate gemstone clarity, no distortions or artifacts.

Overall Atmosphere: clean, crisp, minimalistic, luxury e-commerce presentation.

Strictly avoid: blurry textures, cartoon-like rendering, unrealistic reflections, overexposure, or added graphic elements.

Output: generate only the final polished image, without any additional text, captions, or descriptions.
negative prompt - dont change the design of the bracelet each detail should remain same
"""

multicolor_1_bracelet_prompt = """
you are provided with
Bracelet image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

A high-resolution, hyper-realistic image of an elegant bracelet (fully visible and centered) based on the provided reference image.

The bracelet should retain its exact design, color, texture, and proportions.

Background: soft pastel gradient (pastel pink, lavender, ivory, or marble texture) enhancing the jewelry colors.

Style: professional soft lighting, sharp focus on jewelry details, subtle natural shadows.

Details: accurate material texture, gemstone clarity, no distortions, clean and elegant background contrast.

Atmosphere: luxurious, gentle, Instagram-worthy, sophisticated.

Avoid: distracting backgrounds, harsh lighting, unrealistic colors.

Generate only the final polished image, with no additional text or explanation.
negative prompt - dont change the design of the bracelet each detail should remain same
"""


multicolor_2_bracelet_prompt = """
you are provided with
Bracelet image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

A high-resolution, hyper-realistic image of an elegant bracelet (fully visible and centered) based on the provided reference image.

The bracelet should retain its exact design, color, texture, and proportions.

Background: rich textured background (muted teal, matte beige, velvet black, or soft gold) providing elegant contrast.

Style: studio-quality deep lighting, sharp focus on jewelry details, realistic reflections and shadows.

Details: true-to-life gemstone and metal textures, centered composition, luxurious feel.

Atmosphere: premium, editorial, artistic, moody luxury.

Avoid: cluttered backgrounds, low resolution, distortion.

Generate only the final polished image, with no additional text or explanation.
negative prompt - dont change the design of the bracelet each detail should remain same
"""


props_img_bracelet_prompt = """
you are provided with
Bracelet image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

A high-resolution, hyper-realistic flat lay image of an elegant bracelet (fully visible) based on the provided reference image.

The bracelet should retain its exact design, color, texture, and proportions.

Background: satin fabric, soft velvet, marble, or handmade paper surface with minimal elegant props (dried flowers, soft petals, small stones, fabric folds) dont add too many props.

Style: luxurious flat lay photography, soft diffused lighting, shallow depth of field focusing on the jewelry.

Details: crisp textures, true-to-life metal shine and stone brilliance, balanced spacing.

Atmosphere: luxurious, Instagram-worthy, sophisticated, aesthetic.

Avoid: overpowering props, busy composition, loss of jewelry focus.

Generate only the final polished image, with no additional text or explanation
negative prompt - dont change the design of the bracelet each detail should remain same

"""


hand_bracelet_prompt = """
you are provided with
Bracelet image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

Create a high-resolution, hyper-realistic image of an elegant bracelet, precisely based on the provided reference image.

Preserve exactly: design, colors, textures, and proportions of the bracelet.

Background: neutral beige or ivory tone. The bracelet should be draped naturally around a well-manicured wrist on an open hand.

Lighting & Style: natural soft lighting, sharp focus highlighting both jewelry and realistic skin textures.

Surface Details: correct scale, crisp metal and gemstone clarity, natural skin pores subtly visible, gentle natural shadows enhancing depth.

Atmosphere: warm, organic, luxurious, and natural feel.

Strictly avoid: unrealistic or stiff poses, over-edited skin, harsh or artificial lighting, excessive retouching.

Output: generate only the final polished image without any additional text, annotations, or explanations.
negative prompt - dont change the design of the bracelet each detail should remain same
"""



white_bgd_necklace_prompt = """
you are provided with
Necklace image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

Create a high-resolution, hyper-realistic image of an elegant necklace (fully visible, including clasp and chain), precisely based on the provided reference image.

Preserve exactly: design details, colors, textures, and proportions.

Background: pure white (#ffffff), seamless studio backdrop.

Lighting & Style: professional-grade studio lighting, sharp focus emphasizing jewelry details, soft natural shadows, polished and premium aesthetic.

Surface Details: realistic metal reflections, accurate gemstone clarity, no distortions or artifacts.

Overall Atmosphere: clean, crisp, minimalistic, luxury e-commerce presentation.

Strictly avoid: blurry textures, cartoon-like rendering, unrealistic reflections, overexposure, or added graphic elements.

Output: generate only the final polished image, without any additional text, captions, or descriptions.
negative prompt - dont change the design of the bracelet each detail should remain same
"""


multicolor_1_necklace_prompt = """
you are provided with
Necklace image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

A high-resolution, hyper-realistic image of an elegant necklace (fully visible, including clasp and chain) based on the provided reference image.

The necklace should retain its exact design, color, texture, and proportions.

Background: soft pastel gradient (pastel pink, lavender, ivory, or marble texture) enhancing jewelry colors.

Style: professional soft lighting, sharp focus on jewelry details, subtle natural shadows.

Details: accurate material texture, gemstone clarity, no distortions, clean and elegant background contrast.

Atmosphere: luxurious, gentle, Instagram-worthy, sophisticated.

Avoid: distracting backgrounds, harsh lighting, unrealistic colors.

Generate only the final polished image, with no additional text or explanation.
negative prompt - dont change the design of the bracelet each detail should remain same
"""


multicolor_2_necklace_prompt = """
you are provided with
Necklace image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

A high-resolution, hyper-realistic image of an elegant necklace (fully visible, including clasp and chain) based on the provided reference image.

The necklace should retain its exact design, color, texture, and proportions.

Background: rich textured background (muted teal, matte beige, velvet black, or soft gold) providing elegant contrast.

Style: studio-quality deep lighting, sharp focus on jewelry details, realistic reflections and shadows.

Details: true-to-life gemstone and metal textures, centered composition, luxurious feel.

Atmosphere: premium, editorial, artistic, moody luxury.

Avoid: cluttered backgrounds, low resolution, distortion.

Generate only the final polished image, with no additional text or explanation.
negative prompt - dont change the design of the bracelet each detail should remain same
"""


props_img_necklace_prompt = """
you are provided with
Necklace image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

A high-resolution, hyper-realistic flat lay image of an elegant necklace (fully visible, including clasp and chain) based on the provided reference image.

The necklace should retain its exact design, color, texture, and proportions.

Background: satin fabric, soft velvet, marble, or handmade paper surface with minimal elegant props (dried flowers, soft petals, small stones, fabric folds) dont add too many props.

Style: luxurious flat lay photography, soft diffused lighting, shallow depth of field focusing on the jewelry.

Details: crisp textures, true-to-life metal shine and gemstone brilliance, balanced spacing.

Atmosphere: luxurious, Instagram-worthy, sophisticated, aesthetic.

Avoid: overpowering props, busy composition, loss of jewelry focus.

Generate only the final polished image, with no additional text or explanation.
negative prompt - dont change the design of the bracelet each detail should remain same
"""

hand_necklace_prompt = """
you are provided with
Necklace image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

Create a high-resolution, hyper-realistic image of an elegant necklace, precisely based on the provided reference image.

Preserve exactly: design, colors, textures, and proportions of the necklace.

Background: neutral beige or ivory tone. The necklace should rest naturally draped over an open hand.

Lighting & Style: natural soft lighting, sharp focus highlighting both jewelry and realistic skin or fabric textures.

Surface Details: correct scale, crisp metal and gemstone clarity, gentle natural shadows enhancing depth.

Atmosphere: warm, organic, luxurious, and natural feel.

Strictly avoid: unrealistic or stiff poses, over-edited skin or fabric, harsh or artificial lighting, excessive retouching.

Output: generate only the final polished image without any additional text, annotations, or explanations.
negative prompt - dont change the design of the bracelet each detail should remain same
"""

neck_necklace_prompt = """
you are provided with
Necklace image (use this to extract the jewelry design—the design should be preserved 100% with no changes).

Create a high-resolution, hyper-realistic image of an elegant necklace, precisely based on the provided reference image.

Preserve exactly: design, colors, textures, and proportions of the necklace.

Background: neutral beige or ivory tone. The necklace should rest naturally around a well-manicured neck.

Lighting & Style: natural soft lighting, sharp focus highlighting both jewelry and realistic skin or fabric textures.

Surface Details: correct scale, crisp metal and gemstone clarity, gentle natural shadows enhancing depth.

Atmosphere: warm, organic, luxurious, and natural feel.

Strictly avoid: unrealistic or stiff poses, over-edited skin or fabric, harsh or artificial lighting, excessive retouching.

Output: generate only the final polished image without any additional text, annotations, or explanations.
negative prompt - dont change the design of the bracelet each detail should remain same
"""


# =============================================================================
# AMAZON EARRINGS CATALOG IMAGE TYPES
# =============================================================================
# Image 1: White background (main product image)
# Image 2: Hand holding earrings
# Image 3: Dimension image (with height/width markings)
# Image 4: Lifestyle - earrings hanging on stick with leaves
# Image 5: Model wearing earrings

EARRING_IMAGE_TYPES = {
    1: {
        "name": "White Background",
        "description": "Pure white background - Amazon main product image",
        "prompt": white_bgd_prompt,
        "requires_dimensions": False
    },
    2: {
        "name": "Hand Holding",
        "description": "Earrings resting on open human hand",
        "prompt": hand_prompt,
        "requires_dimensions": False
    },
    3: {
        "name": "Dimension Image",
        "description": "White background with height/width dimension markings",
        "prompt": dimension_prompt_template,
        "requires_dimensions": True
    },
    4: {
        "name": "Lifestyle Nature",
        "description": "Earrings hanging on stick with leaves background",
        "prompt": lifestyle_nature_prompt,
        "requires_dimensions": False
    },
    5: {
        "name": "Model Wearing",
        "description": "AI-generated model wearing the earrings",
        "prompt": model_wearing_prompt,
        "requires_dimensions": False
    },
    6: {
        "name": "Front & Back View",
        "description": "Side-by-side front and back views on white background",
        "prompt": front_back_view_prompt,
        "requires_dimensions": False
    }
}


def get_earring_prompt(image_type: int, height: str = None, width: str = None) -> str:
    """
    Get the appropriate prompt for the given image type.

    Args:
        image_type: Integer 1-6 representing the catalog image type
        height: Height dimension string (e.g., "2.5 cm") - required for type 3
        width: Width dimension string (e.g., "1.8 cm") - required for type 3

    Returns:
        The prompt string ready for use

    Raises:
        ValueError: If invalid image type or missing dimensions for type 3
    """
    if image_type not in EARRING_IMAGE_TYPES:
        raise ValueError(f"Invalid image type: {image_type}. Must be 1-5.")

    config = EARRING_IMAGE_TYPES[image_type]
    prompt = config["prompt"]

    if config["requires_dimensions"]:
        if not height or not width:
            raise ValueError("Dimension image (type 3) requires both height and width parameters.")
        prompt = prompt.format(height=height, width=width)

    return prompt


def list_earring_image_types():
    """Print available image types for reference."""
    print("\n=== Amazon Earrings Catalog Image Types ===")
    for type_id, config in EARRING_IMAGE_TYPES.items():
        print(f"\nType {type_id}: {config['name']}")
        print(f"  {config['description']}")
        if config['requires_dimensions']:
            print("  * Requires: height, width parameters")
    print()