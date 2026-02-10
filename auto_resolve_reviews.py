"""
Auto-resolve clear-cut review cases, leave only ambiguous ones for manual review.

Rules:
  - clip_sim < 0.90           → New Product (clearly different)
  - clip_sim >= 0.92 AND
    color_sim >= 0.40          → Merge (clearly same)
  - Everything else            → SKIP (manual review needed)

Usage: python auto_resolve_reviews.py [--dry-run]
"""

import sys
import time
import threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

API_BASE = "http://127.0.0.1:8000"
DRY_RUN = "--dry-run" in sys.argv


def main():
    print("Fetching all pending reviews...")
    resp = requests.get(f"{API_BASE}/catalog/reviews", params={"limit": 1000})
    resp.raise_for_status()
    reviews = resp.json()
    print(f"  Found {len(reviews)} pending reviews\n")

    # Classify — aggressive mode
    auto_new = []
    auto_merge = []
    manual = []

    for r in reviews:
        clip = r["clip_sim"]
        color = r["color_sim"]
        gap = r["gap"]

        # ── Clearly different product ──
        if clip < 0.90:
            auto_new.append(r)
        # ── Very high clip but totally different color → same shape, different material ──
        elif clip >= 0.94 and color < 0.15:
            auto_new.append(r)
        # ── High clip but different color → different product ──
        elif clip < 0.95 and color < 0.25:
            auto_new.append(r)
        # ── Very high clip + moderate color → shape is near-identical, safe merge ──
        elif clip >= 0.93 and color >= 0.30:
            auto_merge.append(r)
        # ── Very high clip + decent color → safe merge ──
        elif clip >= 0.92 and color >= 0.40:
            auto_merge.append(r)
        # ── Good clip + good color → same product ──
        elif clip >= 0.90 and color >= 0.60:
            auto_merge.append(r)
        # ── High clip + very high color → same product even with low gap ──
        elif clip >= 0.90 and color >= 0.75:
            auto_merge.append(r)
        # ── Moderate clip + moderate color + some gap → likely same ──
        elif clip >= 0.91 and color >= 0.45 and gap >= 0.005:
            auto_merge.append(r)
        else:
            manual.append(r)

    print(f"  Auto NEW PRODUCT:")
    print(f"    clip < 0.90:                               {sum(1 for r in auto_new if r['clip_sim'] < 0.90)}")
    print(f"    clip >= 0.94 + color < 0.15:               {sum(1 for r in auto_new if r['clip_sim'] >= 0.94 and r['color_sim'] < 0.15)}")
    print(f"    clip 0.90-0.95 + color < 0.25:             {sum(1 for r in auto_new if r['clip_sim'] >= 0.90 and r['clip_sim'] < 0.95 and r['color_sim'] < 0.25)}")
    print(f"    TOTAL new:                                 {len(auto_new)}")
    print()
    print(f"  Auto MERGE:")
    print(f"    clip >= 0.93 + color >= 0.30:              {sum(1 for r in auto_merge if r['clip_sim'] >= 0.93 and r['color_sim'] >= 0.30)}")
    print(f"    clip >= 0.92 + color >= 0.40:              {sum(1 for r in auto_merge if r['clip_sim'] >= 0.92 and r['clip_sim'] < 0.93 and r['color_sim'] >= 0.40)}")
    print(f"    clip >= 0.90 + color >= 0.60:              {sum(1 for r in auto_merge if r['clip_sim'] < 0.92 and r['color_sim'] >= 0.60)}")
    print(f"    clip >= 0.91 + color >= 0.45 + gap >= 0.005:{sum(1 for r in auto_merge if r['clip_sim'] >= 0.91 and r['clip_sim'] < 0.92 and r['color_sim'] >= 0.45 and r['color_sim'] < 0.60)}")
    print(f"    TOTAL merge:                               {len(auto_merge)}")
    print()
    print(f"  MANUAL review needed:                        {len(manual)}")
    print()

    if DRY_RUN:
        print("[DRY RUN] No changes made. Remove --dry-run to execute.")
        print("\nManual review items:")
        for r in manual:
            print(f"  #{r['id']}  clip={r['clip_sim']:.3f}  color={r['color_sim']:.3f}  "
                  f"gap={r['gap']:.3f}  suggested={r['suggested_product_id']}")
        return

    # Confirm
    total_auto = len(auto_new) + len(auto_merge)
    answer = input(f"\nAuto-resolve {total_auto} reviews? ({len(auto_new)} new + {len(auto_merge)} merge) [y/N]: ")
    if answer.lower() != "y":
        print("Cancelled.")
        return

    WORKERS = 15  # parallel requests

    lock = threading.Lock()
    counters = {"success": 0, "fail": 0}

    def resolve_one(r, action, reviewed_by):
        endpoint = "new" if action == "new" else "merge"
        try:
            resp = requests.post(
                f"{API_BASE}/catalog/reviews/{r['id']}/{endpoint}",
                data={"reviewed_by": reviewed_by}
            )
            with lock:
                if resp.status_code == 200:
                    counters["success"] += 1
                else:
                    counters["fail"] += 1
                    print(f"  FAIL #{r['id']}: {resp.status_code} {resp.text[:100]}")
                done = counters["success"] + counters["fail"]
                if done % 10 == 0:
                    print(f"  ... {done}/{len(auto_new) + len(auto_merge)} done")
        except Exception as e:
            with lock:
                counters["fail"] += 1
                print(f"  ERROR #{r['id']}: {e}")

    # Execute all in parallel
    print(f"\n--- Resolving {len(auto_new)} NEW + {len(auto_merge)} MERGE with {WORKERS} workers ---")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = []
        for r in auto_new:
            futures.append(pool.submit(resolve_one, r, "new", "auto_resolve_low_clip"))
        for r in auto_merge:
            futures.append(pool.submit(resolve_one, r, "merge", "auto_resolve_high_clip"))

        for fut in as_completed(futures):
            fut.result()  # raise any uncaught exceptions

    success = counters["success"]
    fail = counters["fail"]
    print(f"\n  Succeeded: {success}, Failed: {fail}")

    # Summary
    print("=" * 50)
    print(f"DONE!")
    print(f"  Succeeded:            {success}")
    print(f"  Failed:               {fail}")
    print(f"  Remaining for manual: {len(manual)}")
    print()
    print("Run 'python generate_review_html.py' to get HTML for the remaining manual reviews.")


if __name__ == "__main__":
    main()
