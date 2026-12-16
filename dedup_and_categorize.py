#!/usr/bin/env python3
"""Merge snapshots, deduplicate physical casino tables (1 shot per table),
and categorize uncategorized active tables using OpenCV + OpenVINO GPU Vision AI.

Outputs:
  - AllMerged.json
  - settings-data.js
  - dedup-report.json
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np
import openvino as ov
from PIL import Image

import classify_streams

APP_DIR = Path(__file__).resolve().parent
STREAMS_DATA_PATH = APP_DIR / "streams-data.js"
SETTINGS_DATA_PATH = APP_DIR / "settings-data.js"
ALL_MERGED_PATH = APP_DIR / "AllMerged.json"
DEDUP_REPORT_PATH = APP_DIR / "dedup-report.json"

SNAPSHOT_SOURCES = [
    (Path(r"C:\Users\gabriel.stoian\Downloads\snapshots-export.json"), "export"),
    (Path(r"C:\Users\gabriel.stoian\Downloads\snapshots-export (1).json"), "export"),
    (APP_DIR / "AllHidden.json", "fresh"),
    (APP_DIR / "AllLobby.json", "fresh"),
]

MODEL_ID = "helenai/Qwen2.5-VL-3B-Instruct-ov-int4"
OV_DEVICE = "GPU"

PRIVE_UPGRADE_MAP = {
    "Blackjack": "Prive Blackjack",
    "Speed Blackjack": "Prive Blackjack",
    "Baccarat": "Prive Baccarat",
    "Roulette": "Prive Roulette",
    "Auto Roulettes": "Prive Roulette",
}

PRIVE_PROMPT = (
    "Look closely at the casino table felt, signage, and background in this image. "
    "Do you literally see the word PRIVE or PRIVÉ written anywhere? "
    "Answer YES only if PRIVE or PRIVÉ is clearly readable, otherwise NO.\n"
    "Reply with ONE word only: YES or NO."
)

SAME_TABLE_PROMPT = (
    "Look at the LEFT and RIGHT side-by-side snapshots of live casino streams. "
    "Ignore small dealer hand/head movements between frames. "
    "Are both snapshots showing the same casino table, same set/signage, and same presenter/host? "
    "Reply ONE word: SAME or DIFFERENT."
)

# Priority order when a merged cluster had multiple existing categories
CATEGORY_PRIORITY = {
    "Prive Blackjack": 100,
    "Prive Baccarat": 100,
    "Prive Roulette": 100,
    "Speed Blackjack": 80,
    "Auto Roulettes": 80,
    "Bac-Bo": 70,
    "Sic-Bo": 70,
    "Poker": 70,
    "Gameshow": 70,
    "Blackjack": 50,
    "Baccarat": 50,
    "Roulette": 50,
}


def load_stream_directory(path: Path = STREAMS_DATA_PATH) -> list[dict[str, str]]:
    """Parse STREAM_DIRECTORY from streams-data.js without assuming EOF after array."""
    raw = path.read_text(encoding="utf-8")
    idx = raw.find("STREAM_DIRECTORY")
    if idx < 0:
        raise ValueError(f"STREAM_DIRECTORY not found in {path}")
    eq_idx = raw.find("=", idx)
    arr_idx = raw.find("[", eq_idx)
    groups, _ = json.JSONDecoder().raw_decode(raw, arr_idx)
    out: list[dict[str, str]] = []
    for g in groups:
        glabel = g.get("label", "")
        for opt in g.get("options", []):
            url = opt.get("value", "")
            if url:
                out.append({
                    "label": opt.get("label", ""),
                    "group": glabel,
                    "url": url,
                })
    return out


def canonical_table_id(label: str) -> str:
    """Compute canonical physical table key for Stage 1 deduplication."""
    k = label.strip().upper()
    while True:
        nk = re.sub(
            r"-(6LAYER|PGM|RD|MV|M|CC|WC|4K|TEMP|TEST-COLOR|COMPOSER-TEST\d*|GENERIC-GOLD|GOLD\d*|GENERIC)$",
            "",
            k,
            flags=re.I,
        )
        if nk == k:
            m_test = re.match(r"^(.+?)-(TEST\d*)$", k, flags=re.I)
            if m_test and re.search(r"\d", m_test.group(1)):
                nk = m_test.group(1)
        if nk == k:
            break
        k = nk

    k = re.sub(r"^(TO|SO|RAK|VI)-(BC|BJ|UBJ|RW|R|MW)-?0*(\d)", r"\1-\2\3", k)
    k = re.sub(r"^(SO-BJ\d+)-(\d+)\b", r"\1.\2", k)

    m = re.match(r"^SRB-(?:BJ-)?([A-Z]\d+L\d+)\.?([A-Z]+\d+)(?:[.-](\d+))?", k)
    if m:
        base = f"SRB-{m.group(1)}{m.group(2)}"
        if m.group(3):
            base += f".{m.group(3)}"
        return base

    m = re.match(r"^((?:BR|CO)-(?:[A-Z]+-)?F\d+S\d+[A-Z0-9.]*)", k)
    if m:
        return m.group(1)

    m = re.match(r"^([A-Z]+?\d+\.\d+)[A-Z]+", k)
    if m:
        return m.group(1)

    m = re.match(r"^([A-Z0-9.]+(?:-[A-Z0-9.]+)*?\d+\.\d+)", k)
    if m:
        return m.group(1)

    m = re.match(r"^(A\d+)-(TREASURE|LUCKY\d*|SICDOU|TOPCARD|MR\d*)", k)
    if m:
        return f"{m.group(1)}-{m.group(2)}"

    m = re.match(r"^(A\d+[A-Z]+\d*)", k)
    if m:
        return m.group(1)

    m = re.match(r"^([A-Z]{1,5}\d+[A-Z]?)\b", k)
    if m:
        return m.group(1)

    return k


def decode_bgr(data_url: str) -> np.ndarray | None:
    if not data_url or "," not in data_url:
        return None
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=False)
    except Exception:
        return None
    if not raw:
        return None
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    return img


def is_valid_non_dark(img: np.ndarray | None) -> bool:
    if img is None or img.size == 0:
        return False
    return float(img.mean()) >= 18.0 and float(img.std()) >= 12.0


def norm_vec(arr: np.ndarray) -> np.ndarray:
    v = arr.astype(np.float32).reshape(-1)
    v = v - float(v.mean())
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else v


def is_sequential_table_pair(k1: str, k2: str) -> bool:
    """True when two keys share exact studio template and differ only by table digits."""
    return k1 != k2 and re.sub(r"\d+", "#", k1) == re.sub(r"\d+", "#", k2)


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def stitch_side_by_side(img_left: np.ndarray, img_right: np.ndarray) -> Image.Image:
    """Create 720x225 RGB image with a 4px white divider between LEFT and RIGHT."""
    # Each side is 358x225; 358 + 4 + 358 = 720
    left_rgb = cv2.cvtColor(cv2.resize(img_left, (358, 225)), cv2.COLOR_BGR2RGB)
    right_rgb = cv2.cvtColor(cv2.resize(img_right, (358, 225)), cv2.COLOR_BGR2RGB)
    divider = np.full((225, 4, 3), 255, dtype=np.uint8)
    combined = np.concatenate([left_rgb, divider, right_rgb], axis=1)
    return Image.fromarray(combined)


def ask_vlm_same_table(pipe, img_left: np.ndarray, img_right: np.ndarray) -> str:
    stitched = stitch_side_by_side(img_left, img_right)
    ov_img = ov.Tensor(np.asarray(stitched, dtype=np.uint8)[None, ...])
    res = pipe.generate(SAME_TABLE_PROMPT, images=[ov_img], max_new_tokens=6, do_sample=False)
    text = (res.texts[0] if hasattr(res, "texts") and res.texts else str(res)).strip().upper()
    return "SAME" if text.startswith("SAME") else "DIFFERENT"


def ask_vlm_prive(pipe, data_url: str) -> bool:
    _, b64_data = classify_streams.parse_data_url(data_url)
    pil_image = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
    ov_img = ov.Tensor(np.asarray(pil_image, dtype=np.uint8)[None, ...])
    res = pipe.generate(PRIVE_PROMPT, images=[ov_img], max_new_tokens=6, do_sample=False)
    ans = (res.texts[0] if hasattr(res, "texts") and res.texts else str(res)).strip().upper()
    return ans.startswith("YES")


def deterministic_label_fallback(label: str) -> str | None:
    """Safe deterministic fallback ONLY when label unambiguously identifies game type."""
    u = label.strip().upper()
    if not u:
        return None
    if "BC" in u:
        return "Baccarat"
    if "BJ" in u or "UBJ" in u:
        return "Blackjack"
    m_rou = re.search(r"(?:^|-)(R|RA|RW|MR|PR|AMR|AR)(?:-?F?\d)", u)
    if m_rou:
        return "Auto Roulettes" if m_rou.group(1) == "AR" else "Roulette"
    if re.search(r"^SB\d|SICDOU|SICBO", u):
        return "Sic-Bo"
    if re.search(
        r"(?:^|-)MW-?\d|MEGAWHEEL|PLINKO|ZEUSVSH[AY]DES|GRAVITON|DICEBOARD|LUCKY6|TREASURE",
        u,
    ):
        return "Gameshow"
    return None


def main() -> int:
    t_start = time.perf_counter()

    # 1. Merge Snapshots -> AllMerged.json
    merged_by_url: dict[str, dict[str, str]] = {}
    snap_source_by_url: dict[str, str] = {}
    source_counts: dict[str, int] = {}

    for path, src_kind in SNAPSHOT_SOURCES:
        if not path.exists():
            print(f"[merge] Missing (skipped): {path}", flush=True)
            continue
        items = json.loads(path.read_text(encoding="utf-8"))
        source_counts[path.name] = len(items)
        for it in items:
            url = it.get("url", "")
            if not url:
                continue
            merged_by_url[url] = {
                "label": it.get("label", ""),
                "group": it.get("group", ""),
                "url": url,
                "dataUrl": it.get("dataUrl", ""),
            }
            snap_source_by_url[url] = src_kind

    merged_list = list(merged_by_url.values())
    ALL_MERGED_PATH.write_text(json.dumps(merged_list, indent=2), encoding="utf-8")
    print(
        f"[merge] Wrote {ALL_MERGED_PATH.name}: {len(merged_list)} unique snapshots "
        f"(fresh={sum(1 for s in snap_source_by_url.values() if s == 'fresh')}, sources={source_counts})",
        flush=True,
    )

    # 2. Load Stream Universe & Existing Settings
    universe_by_url: dict[str, dict[str, str]] = {}
    for entry in load_stream_directory():
        u = entry["url"]
        if u not in universe_by_url:
            universe_by_url[u] = dict(entry)
    for u, snap in merged_by_url.items():
        if u not in universe_by_url:
            universe_by_url[u] = {
                "label": snap.get("label", ""),
                "group": snap.get("group", ""),
                "url": u,
            }

    settings = classify_streams.load_settings_js(SETTINGS_DATA_PATH)
    orig_hidden_set = set(settings.get("hidden_feeds", []))
    orig_categories: dict[str, list[str]] = settings.get("categories", {})
    orig_cat_counts = {cat: len(urls) for cat, urls in orig_categories.items()}

    existing_cats_by_url: dict[str, list[str]] = {}
    for cat, urls in orig_categories.items():
        for u in urls:
            existing_cats_by_url.setdefault(u, []).append(cat)

    print(
        f"[universe] Total unique URLs: {len(universe_by_url)}, "
        f"orig hidden_feeds: {len(orig_hidden_set)}, orig categorized URLs: {len(existing_cats_by_url)}",
        flush=True,
    )

    # Decode snapshots & check validity once
    decoded_info: dict[str, tuple[np.ndarray | None, bool, str]] = {}
    for u, snap in merged_by_url.items():
        img = decode_bgr(snap.get("dataUrl", ""))
        valid = is_valid_non_dark(img)
        decoded_info[u] = (img, valid, snap_source_by_url[u])

    # 3. Stage 1 Grouping — Canonical Physical Table ID
    raw_canon = {u: canonical_table_id(info["label"]) for u, info in universe_by_url.items()}
    all_canon_set = set(raw_canon.values())

    canon_by_url: dict[str, str] = {}
    for u, key in raw_canon.items():
        if re.match(r"^A\d+\.\d+$", key):
            prefixed = sorted(ck for ck in all_canon_set if ck.endswith("-" + key))
            if prefixed:
                key = prefixed[0]
        canon_by_url[u] = key

    stage1_groups: dict[str, list[str]] = {}
    for u, key in canon_by_url.items():
        stage1_groups.setdefault(key, []).append(u)

    print(f"[stage1] {len(universe_by_url)} URLs -> {len(stage1_groups)} canonical table groups", flush=True)

    # 4. Stage 2 Grouping — OpenCV + OpenVINO Vision AI Visual Duplicate Check
    group_rep: dict[str, dict[str, object]] = {}
    for key, urls in stage1_groups.items():
        best_u = None
        best_rank = -1
        for u in urls:
            if u not in decoded_info:
                continue
            img, valid, src = decoded_info[u]
            if not valid or img is None:
                continue
            rank = (2 if src == "fresh" else 1) * 10 + (0 if u in orig_hidden_set else 1)
            if rank > best_rank:
                best_rank = rank
                best_u = u
        if best_u is None:
            continue
        img, _, src = decoded_info[best_u]
        assert img is not None
        h, w = img.shape[:2]
        full_v = norm_vec(cv2.resize(img, (48, 30)))
        crop = img[int(h * 0.42):int(h * 0.96), int(w * 0.08):int(w * 0.92)]
        tbl_v = norm_vec(cv2.resize(crop, (48, 30)))
        group_rep[key] = {
            "url": best_u,
            "label": universe_by_url[best_u]["label"],
            "src": src,
            "img": img,
            "full": full_v,
            "tbl": tbl_v,
        }

    gkeys = sorted(group_rep.keys())
    uf = UnionFind(list(stage1_groups.keys()))
    auto_merges: list[dict[str, object]] = []
    vlm_candidates: list[tuple[str, str, float, float]] = []

    if gkeys:
        full_mat = np.stack([group_rep[k]["full"] for k in gkeys])
        tbl_mat = np.stack([group_rep[k]["tbl"] for k in gkeys])
        full_sim = full_mat @ full_mat.T
        tbl_sim = tbl_mat @ tbl_mat.T

        for i in range(len(gkeys)):
            k1 = gkeys[i]
            src1 = group_rep[k1]["src"]
            for j in range(i + 1, len(gkeys)):
                k2 = gkeys[j]
                fs = float(full_sim[i, j])
                ts = float(tbl_sim[i, j])
                both_fresh = (src1 == "fresh") and (group_rep[k2]["src"] == "fresh")

                if fs >= 0.996:
                    uf.union(k1, k2)
                    auto_merges.append({
                        "left": k1,
                        "right": k2,
                        "full_sim": round(fs, 4),
                        "table_sim": round(ts, 4),
                    })
                elif fs >= 0.965 or (both_fresh and ts >= 0.985):
                    if not is_sequential_table_pair(k1, k2):
                        vlm_candidates.append((k1, k2, fs, ts))

    print(
        f"[stage2] Valid snapshot groups: {len(gkeys)}, auto_merges (fs>=0.996): {len(auto_merges)}, "
        f"VLM candidate pairs: {len(vlm_candidates)}",
        flush=True,
    )

    pipe = classify_streams.load_openvino_model(MODEL_ID, OV_DEVICE)

    vlm_pair_results: list[dict[str, object]] = []
    vlm_same_count = 0
    for k1, k2, fs, ts in vlm_candidates:
        img1 = group_rep[k1]["img"]
        img2 = group_rep[k2]["img"]
        verdict = ask_vlm_same_table(pipe, img1, img2)
        if verdict == "SAME":
            uf.union(k1, k2)
            vlm_same_count += 1
        vlm_pair_results.append({
            "left": k1,
            "right": k2,
            "left_url": group_rep[k1]["url"],
            "right_url": group_rep[k2]["url"],
            "full_sim": round(fs, 4),
            "table_sim": round(ts, 4),
            "verdict": verdict,
        })
        print(f"  [stage2-vlm] {k1} <-> {k2} (fs={fs:.4f}, ts={ts:.4f}) -> {verdict}", flush=True)

    # Build final clusters after Stage 1 + Stage 2
    clusters: dict[str, list[str]] = {}
    for key, urls in stage1_groups.items():
        root_key = uf.find(key)
        clusters.setdefault(root_key, []).extend(urls)

    print(f"[clusters] Stage 2 merged into {len(clusters)} final physical table clusters", flush=True)

    # 5. Pick 1 Active Winner per Cluster & Hide All Duplicates
    def score_member(u: str, cluster_key: str) -> tuple[int, int, str]:
        label = universe_by_url[u]["label"]
        score = 0
        if u in decoded_info:
            _, valid, src = decoded_info[u]
            if valid and src == "fresh":
                score += 2000
            elif valid:
                score += 1500
            else:
                score += 500
        if not re.search(r"TEST|TEMP|COMPOSER", label, re.I):
            score += 300
        upper_lbl = label.strip().upper()
        canon_u = canon_by_url[u]
        if (
            upper_lbl == canon_u
            or upper_lbl == cluster_key
            or re.search(r"-(Generic|PGM|6Layer|M)$", label.strip(), re.I)
        ):
            score += 200
        if u in existing_cats_by_url:
            score += 100
        if u not in orig_hidden_set:
            score += 50
        return (score, -len(label), u)

    def pick_reused_category(winner_u: str, member_urls: list[str]) -> str | None:
        all_cats: list[str] = []
        for u in member_urls:
            all_cats.extend(existing_cats_by_url.get(u, []))
        if not all_cats:
            return None
        unique_cats = set(all_cats)
        if len(unique_cats) == 1:
            return next(iter(unique_cats))
        winner_cats = existing_cats_by_url.get(winner_u, [])
        winner_cat = winner_cats[0] if winner_cats else None

        def cat_rank(c: str) -> tuple[int, int]:
            prio = CATEGORY_PRIORITY.get(c, 60)
            is_winner = 1 if c == winner_cat else 0
            return (prio, is_winner)

        return max(unique_cats, key=cat_rank)

    def pick_best_cluster_snap(winner_u: str, member_urls: list[str]) -> dict[str, str] | None:
        # Prefer winner's valid snapshot, then any valid fresh snapshot, then any valid snapshot, then winner's snap
        candidates = [winner_u] + [u for u in member_urls if u != winner_u]
        best_u = None
        best_rank = -1
        for u in candidates:
            if u not in merged_by_url:
                continue
            _, valid, src = decoded_info[u]
            rank = (10 if u == winner_u else 0) + (20 if valid else 0) + (5 if src == "fresh" else 0)
            if rank > best_rank:
                best_rank = rank
                best_u = u
        return merged_by_url[best_u] if best_u else None

    new_hidden_feeds: list[str] = []
    new_categories: dict[str, list[str]] = {cat: [] for cat in orig_categories.keys()}
    for cat in classify_streams.CATEGORIES:
        new_categories.setdefault(cat, [])

    dead_hidden_clusters = 0
    active_winners = 0
    categorized_by_reuse = 0
    categorized_by_vlm = 0
    categorized_by_fallback = 0
    uncategorized_active = 0
    vlm_cat_checked = 0

    cluster_reports: list[dict[str, object]] = []

    for cluster_key in sorted(clusters.keys()):
        members = clusters[cluster_key]
        all_orig_hidden = all(u in orig_hidden_set for u in members)
        none_has_snap = all(u not in merged_by_url for u in members)

        if all_orig_hidden and none_has_snap:
            dead_hidden_clusters += 1
            for u in members:
                new_hidden_feeds.append(u)
            cluster_reports.append({
                "cluster_id": cluster_key,
                "status": "dead_hidden",
                "winner_url": None,
                "winner_label": None,
                "category": None,
                "category_source": "dead_hidden",
                "member_count": len(members),
                "members": [
                    {
                        "url": u,
                        "label": universe_by_url[u]["label"],
                        "hidden": True,
                        "had_snapshot": False,
                    }
                    for u in members
                ],
            })
            continue

        # Pick 1 active winner URL; hide all others
        winner_u = max(members, key=lambda u: score_member(u, cluster_key))
        winner_label = universe_by_url[winner_u]["label"]
        active_winners += 1

        for u in members:
            if u != winner_u:
                new_hidden_feeds.append(u)

        # 6. Categorize Uncategorized Winners (Skip Already-Categorized!)
        reused_cat = pick_reused_category(winner_u, members)
        final_cat: str | None = None
        cat_source = "uncategorized"

        if "PLINKO" in winner_label.upper():
            final_cat = "Gameshow"
            cat_source = "label_rule"
            categorized_by_fallback += 1
        elif reused_cat is not None:
            final_cat = reused_cat
            cat_source = "reused_existing"
            categorized_by_reuse += 1
        else:
            snap = pick_best_cluster_snap(winner_u, members)
            vlm_cat: str | None = None
            if snap is not None:
                vlm_cat_checked += 1
                lbl_upper = winner_label.upper()
                if "BC" in lbl_upper:
                    vlm_cat = "Baccarat"
                else:
                    res = classify_streams.classify_with_openvino(
                        {
                            "label": winner_label,
                            "group": universe_by_url[winner_u]["group"],
                            "url": winner_u,
                            "dataUrl": snap["dataUrl"],
                        },
                        pipe,
                    )
                    cand = res.get("category", "Unknown")
                    vlm_cat = cand if cand != "Unknown" else None

                if vlm_cat in PRIVE_UPGRADE_MAP and decoded_info[snap["url"]][1]:
                    if ask_vlm_prive(pipe, snap["dataUrl"]):
                        vlm_cat = PRIVE_UPGRADE_MAP[vlm_cat]

            if vlm_cat is not None:
                final_cat = vlm_cat
                cat_source = "vlm"
                categorized_by_vlm += 1
            else:
                fb_cat = deterministic_label_fallback(winner_label)
                if fb_cat is not None:
                    final_cat = fb_cat
                    cat_source = "label_fallback"
                    categorized_by_fallback += 1
                else:
                    uncategorized_active += 1

        if final_cat is not None:
            new_categories.setdefault(final_cat, []).append(winner_u)

        cluster_reports.append({
            "cluster_id": cluster_key,
            "status": "active_winner",
            "winner_url": winner_u,
            "winner_label": winner_label,
            "category": final_cat,
            "category_source": cat_source,
            "member_count": len(members),
            "members": [
                {
                    "url": u,
                    "label": universe_by_url[u]["label"],
                    "hidden": (u != winner_u),
                    "had_snapshot": (u in merged_by_url),
                }
                for u in members
            ],
        })

    # 7. Save settings-data.js & dedup-report.json
    # Remove any empty non-standard category or keep canonical order
    cleaned_categories: dict[str, list[str]] = {}
    for cat, urls in new_categories.items():
        if urls or cat in orig_categories or cat in classify_streams.CATEGORIES:
            cleaned_categories[cat] = urls

    new_settings = {
        "hidden_feeds": new_hidden_feeds,
        "categories": cleaned_categories,
    }
    classify_streams.save_settings_js(SETTINGS_DATA_PATH, new_settings)

    new_cat_counts = {cat: len(urls) for cat, urls in cleaned_categories.items()}
    elapsed = time.perf_counter() - t_start

    summary = {
        "elapsed_seconds": round(elapsed, 2),
        "total_universe_urls": len(universe_by_url),
        "merged_snapshots": len(merged_list),
        "fresh_snapshots": sum(1 for s in snap_source_by_url.values() if s == "fresh"),
        "stage1_groups": len(stage1_groups),
        "stage2_valid_snapshot_groups": len(gkeys),
        "stage2_auto_merges": len(auto_merges),
        "stage2_vlm_checked": len(vlm_candidates),
        "stage2_vlm_same": vlm_same_count,
        "final_clusters": len(clusters),
        "dead_hidden_clusters": dead_hidden_clusters,
        "active_winners": active_winners,
        "hidden_before": len(orig_hidden_set),
        "hidden_after": len(new_hidden_feeds),
        "categorized_total_before": sum(orig_cat_counts.values()),
        "categorized_total_after": sum(new_cat_counts.values()),
        "categorized_by_reuse": categorized_by_reuse,
        "vlm_categorization_calls": vlm_cat_checked,
        "categorized_by_vlm": categorized_by_vlm,
        "categorized_by_fallback": categorized_by_fallback,
        "uncategorized_active": uncategorized_active,
        "categories_before": orig_cat_counts,
        "categories_after": new_cat_counts,
    }

    report = {
        "summary": summary,
        "stage2_auto_merges": auto_merges,
        "stage2_vlm_pairs": vlm_pair_results,
        "clusters": cluster_reports,
    }
    DEDUP_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== DEDUP & CATEGORIZATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
