"""
Audit product catalog for color-mismatched images.

Fetches all products with 2+ images, compares their color histograms pair-wise,
and generates an HTML report flagging products where images have inconsistent colors.

Usage: python audit_product_colors.py
Output: audit_colors.html (open in browser)
"""

import json
import numpy as np
import requests
from itertools import combinations

API_BASE = "http://127.0.0.1:8000"
OUTPUT_FILE = "audit_colors.html"
THRESHOLD = 0.40  # flag products with min pair similarity below this


def compare_color_histograms(hist1, hist2):
    """Histogram intersection — same formula as catalog_pipeline."""
    h1 = np.array(hist1, dtype=np.float32)
    h2 = np.array(hist2, dtype=np.float32)
    return float(np.minimum(h1, h2).sum())


def fetch_all_products():
    resp = requests.get(f"{API_BASE}/catalog/products", params={"limit": 5000})
    resp.raise_for_status()
    return resp.json()


def fetch_product_detail(product_id):
    resp = requests.get(f"{API_BASE}/catalog/products/{product_id}")
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def analyze_product(product):
    """Compare all image pairs within a product. Returns analysis dict or None."""
    images = product.get("images", [])
    if len(images) < 2:
        return None

    # Filter images that have color_hist data
    valid_images = [img for img in images if img.get("color_hist")]
    if len(valid_images) < 2:
        return None

    # Compute all pair-wise color similarities
    pair_sims = []
    for (i, img_a), (j, img_b) in combinations(enumerate(valid_images), 2):
        sim = compare_color_histograms(img_a["color_hist"], img_b["color_hist"])
        pair_sims.append({
            "img_a_idx": i,
            "img_b_idx": j,
            "img_a_id": img_a["image_id"],
            "img_b_id": img_b["image_id"],
            "similarity": sim,
        })

    min_sim = min(p["similarity"] for p in pair_sims)
    avg_sim = sum(p["similarity"] for p in pair_sims) / len(pair_sims)

    if min_sim >= THRESHOLD:
        return None  # all pairs are fine

    # Find outlier: image with lowest average similarity to all others
    img_avg_sims = {}
    for img in valid_images:
        iid = img["image_id"]
        sims_involving = [
            p["similarity"] for p in pair_sims
            if p["img_a_id"] == iid or p["img_b_id"] == iid
        ]
        img_avg_sims[iid] = sum(sims_involving) / len(sims_involving) if sims_involving else 1.0

    outlier_id = min(img_avg_sims, key=img_avg_sims.get)

    # Severity
    if min_sim < 0.20:
        severity = "critical"
    elif min_sim < 0.30:
        severity = "warning"
    else:
        severity = "info"

    return {
        "product_id": product["product_id"],
        "image_count": len(valid_images),
        "images": valid_images,
        "pair_sims": pair_sims,
        "min_sim": min_sim,
        "avg_sim": avg_sim,
        "outlier_id": outlier_id,
        "img_avg_sims": img_avg_sims,
        "severity": severity,
    }


def generate_html(flagged_products):
    """Generate HTML audit report."""

    critical = sum(1 for p in flagged_products if p["severity"] == "critical")
    warning = sum(1 for p in flagged_products if p["severity"] == "warning")
    info = sum(1 for p in flagged_products if p["severity"] == "info")

    product_cards = ""
    for fp in flagged_products:
        pid = fp["product_id"]
        severity = fp["severity"]
        badge_colors = {"critical": "#f44336", "warning": "#ff9800", "info": "#4fc3f7"}

        # Build image grid with per-image avg similarity and remove buttons
        images_html = ""
        for img in fp["images"]:
            iid = img["image_id"]
            s3_url = img["s3_url"]
            img_avg = fp["img_avg_sims"].get(iid, 1.0)
            is_outlier = iid == fp["outlier_id"]

            border_color = "#f44336" if is_outlier else "#333"
            outlier_tag = '<span class="outlier-tag">OUTLIER</span>' if is_outlier else ""

            images_html += f"""
            <div class="audit-image" id="img-{iid}" data-image-id="{iid}" data-product-id="{pid}">
                <a href="{s3_url}" target="_blank">
                    <img src="{s3_url}" style="border-color:{border_color}" loading="lazy">
                </a>
                {outlier_tag}
                <div class="img-stats">Avg: {img_avg:.3f}</div>
                <button class="btn remove" onclick="markRemove('{iid}', '{pid}')">Remove</button>
                <button class="btn keep" onclick="markKeep('{iid}')">Keep</button>
            </div>
            """

        # Build pair similarity table
        pairs_html = ""
        for p in sorted(fp["pair_sims"], key=lambda x: x["similarity"]):
            sim = p["similarity"]
            color = "#f44336" if sim < 0.20 else "#ff9800" if sim < 0.30 else "#4fc3f7" if sim < 0.40 else "#4caf50"
            pairs_html += (
                f'<tr><td>{p["img_a_id"][:12]}</td><td>{p["img_b_id"][:12]}</td>'
                f'<td style="color:{color};font-weight:700">{sim:.3f}</td></tr>'
            )

        product_cards += f"""
        <div class="product-card" id="product-{pid}" data-severity="{severity}" data-product-id="{pid}">
            <div class="product-header">
                <span class="product-id">{pid}</span>
                <span class="badge" style="background:{badge_colors[severity]}">{severity.upper()}</span>
                <span class="stats">
                    Images: <strong>{fp['image_count']}</strong> |
                    Min: <strong>{fp['min_sim']:.3f}</strong> |
                    Avg: <strong>{fp['avg_sim']:.3f}</strong>
                </span>
            </div>
            <div class="product-body">
                <div class="images-grid">{images_html}</div>
                <div class="pairs-table">
                    <h4>Pair Similarities</h4>
                    <table>
                        <tr><th>Image A</th><th>Image B</th><th>Similarity</th></tr>
                        {pairs_html}
                    </table>
                </div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Color Audit — {len(flagged_products)} flagged products</title>
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background: #0f0f0f; color: #e0e0e0;
        padding: 20px; max-width: 1400px; margin: 0 auto;
    }}
    h1 {{ margin-bottom: 10px; color: #fff; }}
    .summary {{
        background: #1a1a2e; padding: 15px 20px; border-radius: 8px;
        margin-bottom: 20px; display: flex; gap: 30px; flex-wrap: wrap;
        align-items: center;
    }}
    .summary .stat {{ text-align: center; }}
    .summary .stat .num {{ font-size: 28px; font-weight: 700; color: #4fc3f7; }}
    .summary .stat .label {{ font-size: 12px; color: #888; text-transform: uppercase; }}
    .filters {{
        background: #1a1a2e; padding: 12px 20px; border-radius: 8px;
        margin-bottom: 20px; display: flex; gap: 15px; align-items: center;
        flex-wrap: wrap;
    }}
    .filters label {{ font-size: 13px; color: #aaa; }}
    .filters select, .filters input {{
        background: #2a2a3e; color: #fff; border: 1px solid #444;
        padding: 6px 10px; border-radius: 4px; font-size: 13px;
    }}
    .bulk-actions {{
        background: #1a1a2e; padding: 12px 20px; border-radius: 8px;
        margin-bottom: 20px; display: flex; gap: 10px; align-items: center;
    }}
    .product-card {{
        background: #1a1a2e; border-radius: 10px; margin-bottom: 15px;
        border: 1px solid #2a2a3e; overflow: hidden;
    }}
    .product-header {{
        padding: 12px 20px; background: #16213e;
        display: flex; align-items: center; gap: 15px; flex-wrap: wrap;
    }}
    .product-id {{ font-weight: 700; color: #4fc3f7; font-size: 16px; }}
    .badge {{
        padding: 3px 10px; border-radius: 12px; font-size: 11px;
        font-weight: 600; color: #fff; text-transform: uppercase;
    }}
    .stats {{ font-size: 13px; color: #aaa; flex: 1; }}
    .stats strong {{ color: #fff; }}
    .product-body {{
        display: flex; gap: 20px; padding: 15px 20px; flex-wrap: wrap;
    }}
    .images-grid {{
        display: flex; gap: 12px; flex-wrap: wrap; flex: 1;
    }}
    .audit-image {{
        text-align: center; position: relative;
    }}
    .audit-image img {{
        width: 160px; height: 160px; object-fit: contain;
        background: #222; border-radius: 6px; border: 2px solid #333;
        cursor: pointer; transition: border-color 0.2s;
    }}
    .audit-image img:hover {{ border-color: #4fc3f7; }}
    .audit-image.marked-remove {{ opacity: 0.3; }}
    .audit-image.marked-remove img {{ border-color: #f44336 !important; }}
    .outlier-tag {{
        position: absolute; top: 4px; left: 4px;
        background: #f44336; color: #fff; font-size: 10px;
        padding: 2px 6px; border-radius: 4px; font-weight: 700;
    }}
    .img-stats {{
        font-size: 11px; color: #888; margin-top: 4px;
    }}
    .btn {{
        padding: 4px 10px; border: none; border-radius: 4px;
        cursor: pointer; font-size: 11px; font-weight: 600;
        margin-top: 4px; transition: transform 0.1s;
    }}
    .btn:hover {{ transform: scale(1.05); }}
    .btn.remove {{ background: #f44336; color: #fff; }}
    .btn.keep {{ background: #4caf50; color: #fff; }}
    .btn.bulk {{ padding: 8px 18px; font-size: 13px; }}
    .btn.execute {{ background: #9c27b0; color: #fff; }}
    .btn.export {{ background: #ff9800; color: #fff; }}
    .pairs-table {{ min-width: 280px; }}
    .pairs-table h4 {{
        font-size: 13px; color: #888; margin-bottom: 8px;
        text-transform: uppercase; letter-spacing: 0.5px;
    }}
    .pairs-table table {{
        width: 100%; border-collapse: collapse; font-size: 12px;
    }}
    .pairs-table th {{
        text-align: left; padding: 4px 8px; color: #888;
        border-bottom: 1px solid #333;
    }}
    .pairs-table td {{
        padding: 4px 8px; border-bottom: 1px solid #222;
    }}
    .counter {{
        position: fixed; bottom: 20px; right: 20px;
        background: #1a1a2e; border: 1px solid #333;
        padding: 12px 20px; border-radius: 8px;
        font-size: 14px; z-index: 100; box-shadow: 0 4px 20px rgba(0,0,0,0.5);
    }}
    .counter .num {{ font-weight: 700; color: #4fc3f7; }}
</style>
</head>
<body>

<h1>Product Color Audit</h1>

<div class="summary">
    <div class="stat"><div class="num">{len(flagged_products)}</div><div class="label">Flagged Products</div></div>
    <div class="stat"><div class="num" style="color:#f44336">{critical}</div><div class="label">Critical (&lt; 0.20)</div></div>
    <div class="stat"><div class="num" style="color:#ff9800">{warning}</div><div class="label">Warning (0.20-0.30)</div></div>
    <div class="stat"><div class="num" style="color:#4fc3f7">{info}</div><div class="label">Info (0.30-0.40)</div></div>
</div>

<div class="filters">
    <label>Filter:</label>
    <select id="filter-severity" onchange="applyFilters()">
        <option value="all">All</option>
        <option value="critical">Critical</option>
        <option value="warning">Warning</option>
        <option value="info">Info</option>
    </select>
    <label>Search product:</label>
    <input type="text" id="filter-product" placeholder="e.g. PRD-00004" oninput="applyFilters()">
</div>

<div class="bulk-actions">
    <button class="btn remove bulk" onclick="autoMarkOutliers()">Auto-Mark All Outliers for Removal</button>
    <button class="btn export bulk" onclick="exportRemovals()">Export Removals JSON</button>
    <button class="btn execute bulk" onclick="executeRemovals()">Execute Removals via API</button>
</div>

<div id="products-container">
{product_cards}
</div>

<div class="counter">
    Marked for removal: <span class="num" id="remove-count">0</span>
</div>

<script>
const removals = {{}};  // image_id -> product_id

function markRemove(imageId, productId) {{
    removals[imageId] = productId;
    const el = document.getElementById('img-' + imageId);
    if (el) el.classList.add('marked-remove');
    updateCounter();
}}

function markKeep(imageId) {{
    delete removals[imageId];
    const el = document.getElementById('img-' + imageId);
    if (el) el.classList.remove('marked-remove');
    updateCounter();
}}

function autoMarkOutliers() {{
    document.querySelectorAll('.outlier-tag').forEach(tag => {{
        const imgDiv = tag.closest('.audit-image');
        if (imgDiv) {{
            const imageId = imgDiv.dataset.imageId;
            const productId = imgDiv.dataset.productId;
            markRemove(imageId, productId);
        }}
    }});
}}

function updateCounter() {{
    document.getElementById('remove-count').textContent = Object.keys(removals).length;
}}

function applyFilters() {{
    const sev = document.getElementById('filter-severity').value;
    const prod = document.getElementById('filter-product').value.trim().toUpperCase();

    document.querySelectorAll('.product-card').forEach(card => {{
        let show = true;
        if (sev !== 'all') {{
            show = card.dataset.severity === sev;
        }}
        if (show && prod) {{
            show = card.dataset.productId.includes(prod);
        }}
        card.style.display = show ? '' : 'none';
    }});
}}

function exportRemovals() {{
    const data = {{
        timestamp: new Date().toISOString(),
        total_removals: Object.keys(removals).length,
        removals: removals,
    }};
    const blob = new Blob([JSON.stringify(data, null, 2)], {{ type: 'application/json' }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'audit_removals.json';
    a.click();
    URL.revokeObjectURL(url);
}}

async function executeRemovals() {{
    const entries = Object.entries(removals);
    if (entries.length === 0) {{
        alert('No images marked for removal.');
        return;
    }}

    if (!confirm(`Remove ${{entries.length}} images? This will deactivate them in the database.`)) return;

    let success = 0, fail = 0;
    const statusEl = document.createElement('div');
    statusEl.style.cssText = 'position:fixed;top:20px;left:50%;transform:translateX(-50%);background:#1a1a2e;border:1px solid #4fc3f7;padding:15px 25px;border-radius:8px;z-index:200;font-size:14px;';
    statusEl.textContent = 'Executing...';
    document.body.appendChild(statusEl);

    for (const [imageId, productId] of entries) {{
        try {{
            const resp = await fetch(
                `{API_BASE}/catalog/products/${{productId}}/images/${{imageId}}/remove`,
                {{ method: 'POST' }}
            );
            if (resp.ok) {{
                success++;
                const el = document.getElementById('img-' + imageId);
                if (el) el.style.display = 'none';
            }} else {{
                fail++;
            }}
        }} catch(e) {{ fail++; }}
        statusEl.textContent = `Executing... ${{success + fail}} / ${{entries.length}}`;
    }}

    statusEl.textContent = `Done! ${{success}} removed, ${{fail}} failed.`;
    setTimeout(() => statusEl.remove(), 5000);
    document.getElementById('remove-count').textContent = '0';
}}
</script>

</body>
</html>"""
    return html


def main():
    print("Fetching all products...")
    products = fetch_all_products()
    multi_image = [p for p in products if p.get("image_count", 0) >= 2]
    print(f"  Total products: {len(products)}")
    print(f"  Products with 2+ images: {len(multi_image)}")

    print("\nAnalyzing color consistency...")
    flagged = []
    for i, p in enumerate(multi_image):
        pid = p["product_id"]
        detail = fetch_product_detail(pid)
        if not detail:
            continue

        result = analyze_product(detail)
        if result:
            flagged.append(result)
            print(f"  FLAGGED {pid}: min={result['min_sim']:.3f} avg={result['avg_sim']:.3f} "
                  f"[{result['severity']}] outlier={result['outlier_id'][:12]}")

        if (i + 1) % 50 == 0:
            print(f"  ... checked {i + 1}/{len(multi_image)} products")

    # Sort by severity (lowest min_sim first)
    flagged.sort(key=lambda x: x["min_sim"])

    print(f"\n  Checked: {len(multi_image)} products")
    print(f"  Flagged: {len(flagged)} products")
    critical = sum(1 for p in flagged if p["severity"] == "critical")
    warning = sum(1 for p in flagged if p["severity"] == "warning")
    info = sum(1 for p in flagged if p["severity"] == "info")
    print(f"    Critical (< 0.20): {critical}")
    print(f"    Warning (0.20-0.30): {warning}")
    print(f"    Info (0.30-0.40): {info}")

    print("\nGenerating HTML report...")
    html = generate_html(flagged)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\nDone! Open {OUTPUT_FILE} in your browser.")


if __name__ == "__main__":
    main()
