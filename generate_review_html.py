"""
Generate an HTML file for manually reviewing catalog review queue items.
Shows each review image side-by-side with the suggested product's existing images.

Usage: python generate_review_html.py
Output: review_comparison.html (open in browser)
"""

import json
import requests

API_BASE = "http://127.0.0.1:8000"
OUTPUT_FILE = "review_comparison.html"


def fetch_all_reviews():
    """Fetch all pending reviews from the API."""
    resp = requests.get(f"{API_BASE}/catalog/reviews", params={"limit": 500})
    resp.raise_for_status()
    return resp.json()


def fetch_product(product_id):
    """Fetch product details including images."""
    resp = requests.get(f"{API_BASE}/catalog/products/{product_id}")
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def generate_html(reviews, products_cache):
    """Generate the HTML comparison page."""

    review_rows = ""
    for i, r in enumerate(reviews):
        rid = r["id"]
        img_url = r["image_s3_url"]
        suggested_pid = r["suggested_product_id"]
        top2_pid = r.get("top2_product_id", "—")
        clip_sim = r["clip_sim"]
        color_sim = r["color_sim"]
        gap = r["gap"]
        top2_clip = r.get("top2_clip_sim", 0) or 0

        # Confidence badge color
        if clip_sim >= 0.92:
            badge = "high"
            badge_label = "Likely Same"
        elif clip_sim >= 0.90:
            badge = "medium"
            badge_label = "Borderline"
        else:
            badge = "low"
            badge_label = "Likely Different"

        # Product images — exclude the review image itself so user only sees OTHER images
        product = products_cache.get(suggested_pid)
        product_imgs_html = ""
        if product and product.get("images"):
            other_imgs = [pimg for pimg in product["images"] if pimg["s3_url"] != img_url]
            if other_imgs:
                for pimg in other_imgs[:6]:
                    product_imgs_html += f'<a href="{pimg["s3_url"]}" target="_blank"><img src="{pimg["s3_url"]}" class="product-img" loading="lazy"></a>\n'
            else:
                product_imgs_html = '<p class="no-images">This product only has the review image — no other images to compare</p>'
        else:
            product_imgs_html = '<p class="no-images">No images found for this product</p>'

        # Top2 product images — also exclude the review image
        top2_product = products_cache.get(top2_pid) if top2_pid and top2_pid != "—" else None
        top2_imgs_html = ""
        if top2_product and top2_product.get("images"):
            top2_other = [pimg for pimg in top2_product["images"] if pimg["s3_url"] != img_url]
            for pimg in top2_other[:4]:
                top2_imgs_html += f'<a href="{pimg["s3_url"]}" target="_blank"><img src="{pimg["s3_url"]}" class="product-img small" loading="lazy"></a>\n'

        top2_section = ""
        if top2_imgs_html:
            top2_section = f"""
            <div class="top2-section">
                <h4>Runner-up: {top2_pid} (clip: {top2_clip:.3f})</h4>
                <div class="product-images">{top2_imgs_html}</div>
            </div>
            """

        review_rows += f"""
        <div class="review-card" id="review-{rid}" data-review-id="{rid}" data-suggested-pid="{suggested_pid}">
            <div class="review-header">
                <span class="review-id">#{rid}</span>
                <span class="badge {badge}">{badge_label}</span>
                <span class="stats">
                    CLIP: <strong>{clip_sim:.3f}</strong> |
                    Color: <strong>{color_sim:.3f}</strong> |
                    Gap: <strong>{gap:.3f}</strong>
                </span>
                <div class="actions">
                    <button class="btn merge" onclick="decide({rid}, 'merge')">Merge into {suggested_pid}</button>
                    <button class="btn new" onclick="decide({rid}, 'new')">New Product</button>
                    <button class="btn skip" onclick="decide({rid}, 'skip')">Skip</button>
                </div>
            </div>
            <div class="review-body">
                <div class="review-image-section">
                    <h4>Review Image</h4>
                    <a href="{img_url}" target="_blank">
                        <img src="{img_url}" class="review-img" loading="lazy"
                             onerror="this.parentElement.innerHTML='<p class=\\'missing\\'>Image not found on S3</p>'">
                    </a>
                </div>
                <div class="product-section">
                    <h4>Suggested: {suggested_pid} (clip: {clip_sim:.3f})</h4>
                    <div class="product-images">{product_imgs_html}</div>
                    {top2_section}
                </div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Catalog Review Queue — {len(reviews)} items</title>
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
    .review-card {{
        background: #1a1a2e; border-radius: 10px; margin-bottom: 15px;
        border: 1px solid #2a2a3e; overflow: hidden;
        transition: border-color 0.2s;
    }}
    .review-card.decided-merge {{ border-color: #4caf50; opacity: 0.6; }}
    .review-card.decided-new {{ border-color: #2196f3; opacity: 0.6; }}
    .review-card.decided-skip {{ border-color: #666; opacity: 0.4; }}
    .review-header {{
        padding: 12px 20px; background: #16213e;
        display: flex; align-items: center; gap: 15px; flex-wrap: wrap;
    }}
    .review-id {{ font-weight: 700; color: #4fc3f7; font-size: 16px; min-width: 50px; }}
    .badge {{
        padding: 3px 10px; border-radius: 12px; font-size: 11px;
        font-weight: 600; text-transform: uppercase;
    }}
    .badge.high {{ background: #4caf50; color: #fff; }}
    .badge.medium {{ background: #ff9800; color: #fff; }}
    .badge.low {{ background: #f44336; color: #fff; }}
    .stats {{ font-size: 13px; color: #aaa; flex: 1; }}
    .stats strong {{ color: #fff; }}
    .actions {{ display: flex; gap: 8px; }}
    .btn {{
        padding: 6px 14px; border: none; border-radius: 5px;
        cursor: pointer; font-size: 12px; font-weight: 600;
        transition: transform 0.1s, opacity 0.1s;
    }}
    .btn:hover {{ transform: scale(1.05); }}
    .btn:active {{ transform: scale(0.95); }}
    .btn.merge {{ background: #4caf50; color: #fff; }}
    .btn.new {{ background: #2196f3; color: #fff; }}
    .btn.skip {{ background: #555; color: #ccc; }}
    .btn.bulk {{ padding: 8px 18px; font-size: 13px; }}
    .btn.export {{ background: #ff9800; color: #fff; }}
    .review-body {{
        display: flex; gap: 20px; padding: 15px 20px;
        flex-wrap: wrap;
    }}
    .review-image-section {{ flex: 0 0 280px; }}
    .review-image-section h4, .product-section h4 {{
        font-size: 13px; color: #888; margin-bottom: 8px;
        text-transform: uppercase; letter-spacing: 0.5px;
    }}
    .review-img {{
        width: 260px; height: 260px; object-fit: contain;
        background: #222; border-radius: 6px; border: 2px solid #333;
    }}
    .product-section {{ flex: 1; min-width: 300px; }}
    .product-images {{
        display: flex; gap: 8px; flex-wrap: wrap;
    }}
    .product-img {{
        width: 150px; height: 150px; object-fit: contain;
        background: #222; border-radius: 6px; border: 1px solid #333;
        cursor: pointer; transition: border-color 0.2s;
    }}
    .product-img:hover {{ border-color: #4fc3f7; }}
    .product-img.small {{ width: 100px; height: 100px; }}
    .top2-section {{ margin-top: 12px; padding-top: 12px; border-top: 1px solid #333; }}
    .no-images {{ color: #666; font-style: italic; }}
    .missing {{ color: #f44336; font-weight: 600; padding: 20px; }}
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

<h1>Catalog Review Queue</h1>

<div class="summary">
    <div class="stat"><div class="num">{len(reviews)}</div><div class="label">Total Reviews</div></div>
    <div class="stat"><div class="num" id="high-count">0</div><div class="label">Likely Same (CLIP &ge; 0.92)</div></div>
    <div class="stat"><div class="num" id="medium-count">0</div><div class="label">Borderline (0.90–0.92)</div></div>
    <div class="stat"><div class="num" id="low-count">0</div><div class="label">Likely Different (&lt; 0.90)</div></div>
</div>

<div class="filters">
    <label>Filter:</label>
    <select id="filter-confidence" onchange="applyFilters()">
        <option value="all">All</option>
        <option value="high">Likely Same (CLIP &ge; 0.92)</option>
        <option value="medium">Borderline (0.90–0.92)</option>
        <option value="low">Likely Different (&lt; 0.90)</option>
        <option value="undecided">Undecided Only</option>
    </select>
    <label>Search product:</label>
    <input type="text" id="filter-product" placeholder="e.g. PRD-00004" oninput="applyFilters()">
</div>

<div class="bulk-actions">
    <button class="btn new bulk" onclick="bulkDecide('new', 'low')">All "Likely Different" → New Product</button>
    <button class="btn merge bulk" onclick="bulkDecide('merge', 'high')">All "Likely Same" → Merge</button>
    <button class="btn export bulk" onclick="exportDecisions()">Export Decisions JSON</button>
    <button class="btn bulk" style="background:#9c27b0;color:#fff" onclick="executeDecisions()">Execute via API</button>
</div>

<div id="reviews-container">
{review_rows}
</div>

<div class="counter">
    Decided: <span class="num" id="decided-count">0</span> / {len(reviews)}
    &nbsp;|&nbsp; Merge: <span id="merge-count">0</span>
    &nbsp;|&nbsp; New: <span id="new-count">0</span>
</div>

<script>
const decisions = {{}};
let totalReviews = {len(reviews)};

// Count badges on load
document.addEventListener('DOMContentLoaded', () => {{
    document.getElementById('high-count').textContent =
        document.querySelectorAll('.badge.high').length;
    document.getElementById('medium-count').textContent =
        document.querySelectorAll('.badge.medium').length;
    document.getElementById('low-count').textContent =
        document.querySelectorAll('.badge.low').length;
}});

function decide(reviewId, action) {{
    decisions[reviewId] = action;
    const card = document.getElementById('review-' + reviewId);
    card.className = 'review-card decided-' + action;
    updateCounters();
}}

function bulkDecide(action, confidence) {{
    document.querySelectorAll('.review-card').forEach(card => {{
        const rid = parseInt(card.dataset.reviewId);
        const badge = card.querySelector('.badge');
        if (badge && badge.classList.contains(confidence)) {{
            decisions[rid] = action;
            card.className = 'review-card decided-' + action;
        }}
    }});
    updateCounters();
}}

function updateCounters() {{
    let merges = 0, news = 0, total = 0;
    for (const [k, v] of Object.entries(decisions)) {{
        if (v === 'merge') merges++;
        if (v === 'new') news++;
        if (v !== 'skip') total++;
    }}
    document.getElementById('decided-count').textContent = Object.keys(decisions).length;
    document.getElementById('merge-count').textContent = merges;
    document.getElementById('new-count').textContent = news;
}}

function applyFilters() {{
    const conf = document.getElementById('filter-confidence').value;
    const prod = document.getElementById('filter-product').value.trim().toUpperCase();

    document.querySelectorAll('.review-card').forEach(card => {{
        let show = true;

        if (conf === 'undecided') {{
            show = !decisions[parseInt(card.dataset.reviewId)];
        }} else if (conf !== 'all') {{
            const badge = card.querySelector('.badge');
            show = badge && badge.classList.contains(conf);
        }}

        if (show && prod) {{
            show = card.dataset.suggestedPid.includes(prod);
        }}

        card.style.display = show ? '' : 'none';
    }});
}}

function exportDecisions() {{
    const data = {{
        timestamp: new Date().toISOString(),
        total_reviews: totalReviews,
        decisions: decisions,
        summary: {{
            merge: Object.values(decisions).filter(v => v === 'merge').length,
            new: Object.values(decisions).filter(v => v === 'new').length,
            skip: Object.values(decisions).filter(v => v === 'skip').length,
        }}
    }};
    const blob = new Blob([JSON.stringify(data, null, 2)], {{ type: 'application/json' }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'review_decisions.json';
    a.click();
    URL.revokeObjectURL(url);
}}

async function executeDecisions() {{
    const mergeIds = [];
    const newIds = [];
    for (const [rid, action] of Object.entries(decisions)) {{
        if (action === 'merge') mergeIds.push(rid);
        if (action === 'new') newIds.push(rid);
    }}

    if (mergeIds.length === 0 && newIds.length === 0) {{
        alert('No decisions to execute. Mark reviews as Merge or New first.');
        return;
    }}

    const msg = `Execute ${{mergeIds.length}} merges and ${{newIds.length}} new products?`;
    if (!confirm(msg)) return;

    let success = 0, fail = 0;
    const statusEl = document.createElement('div');
    statusEl.style.cssText = 'position:fixed;top:20px;left:50%;transform:translateX(-50%);background:#1a1a2e;border:1px solid #4fc3f7;padding:15px 25px;border-radius:8px;z-index:200;font-size:14px;';
    statusEl.textContent = 'Executing...';
    document.body.appendChild(statusEl);

    for (const rid of mergeIds) {{
        try {{
            const formData = new FormData();
            formData.append('reviewed_by', 'manual_review');
            const resp = await fetch(`${{'{API_BASE}'}}/catalog/reviews/${{rid}}/merge`, {{
                method: 'POST', body: formData
            }});
            if (resp.ok) success++; else fail++;
        }} catch(e) {{ fail++; }}
        statusEl.textContent = `Executing... ${{success + fail}} / ${{mergeIds.length + newIds.length}}`;
    }}

    for (const rid of newIds) {{
        try {{
            const formData = new FormData();
            formData.append('reviewed_by', 'manual_review');
            const resp = await fetch(`${{'{API_BASE}'}}/catalog/reviews/${{rid}}/new`, {{
                method: 'POST', body: formData
            }});
            if (resp.ok) success++; else fail++;
        }} catch(e) {{ fail++; }}
        statusEl.textContent = `Executing... ${{success + fail}} / ${{mergeIds.length + newIds.length}}`;
    }}

    statusEl.textContent = `Done! ${{success}} succeeded, ${{fail}} failed.`;
    setTimeout(() => statusEl.remove(), 5000);
}}
</script>

</body>
</html>"""

    return html


def main():
    print("Fetching reviews...")
    reviews = fetch_all_reviews()
    print(f"  Found {len(reviews)} pending reviews")

    # Collect unique product IDs
    product_ids = set()
    for r in reviews:
        product_ids.add(r["suggested_product_id"])
        if r.get("top2_product_id"):
            product_ids.add(r["top2_product_id"])

    print(f"  Fetching {len(product_ids)} products...")
    products_cache = {}
    for pid in sorted(product_ids):
        product = fetch_product(pid)
        if product:
            products_cache[pid] = product
            img_count = len(product.get("images", []))
            print(f"    {pid}: {img_count} images")

    print("Generating HTML...")
    html = generate_html(reviews, products_cache)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\nDone! Open {OUTPUT_FILE} in your browser.")
    print(f"  Reviews: {len(reviews)}")
    print(f"  Products referenced: {len(products_cache)}")


if __name__ == "__main__":
    main()
