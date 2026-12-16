#!/usr/bin/env python3
"""Offline first-frame classifier for StreamViewer snapshots.

Reads `snapshots-export.json` (exported from Project.html) and classifies each
stream into one of the 8 casino table categories using either the Gemini API
or a local Ollama vision model, then updates `settings-data.js`
(`SAVED_SETTINGS.categories`) while preserving `hidden_feeds` and any other
existing categories.

Zero third-party Python dependencies required (uses Python 3 stdlib only).

Examples:
  # Using Gemini API (recommended, fast & accurate)
  set GEMINI_API_KEY=your_key_here
  python classify_streams.py snapshots-export.json

  # Using local Ollama vision model (100% offline/free)
  python classify_streams.py snapshots-export.json --backend ollama --model qwen2.5vl
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

CATEGORIES = [
    "Roulette",
    "Auto Roulettes",
    "Prive Roulette",
    "Baccarat",
    "Prive Baccarat",
    "Blackjack",
    "Speed Blackjack",
    "Prive Blackjack",
    "Bac-Bo",
    "Sic-Bo",
    "Poker",
    "Gameshow",
]

CLASSIFICATION_PROMPT = """You are classifying a live casino studio table stream from its first video frame.
Classify the table into EXACTLY ONE of these categories:
- "Roulette": Roulette wheel and/or roulette number betting layout.
- "Baccarat": Card table with Player / Banker / Tie layout and playing cards (NO dice).
- "Blackjack": Semicircular 7-seat (or 1-to-many) blackjack card table WITHOUT the word "SPEED" on the table.
- "Speed Blackjack": Blackjack card table that has the word "SPEED" (or "SPEED BLACKJACK") printed on the table felt, signage, or overlay.
- "Bac-Bo": Baccarat-style red/blue Player vs Banker table that uses 4 DICE (2 Player dice, 2 Banker dice) instead of cards.
- "Sic-Bo": Dice game with 3 dice (usually in a central dome/shaker) and a grid of dice-sum/combination bets.
- "Poker": Casino poker table (e.g., Texas Hold'em, Three Card Poker, Caribbean Stud, Casino Hold'em).
- "Gameshow": Game show studio with a distinct/theatrical host outfit, a lotto ball machine/camera, or a large prize wheel (e.g., Mega Wheel / Wheel of Fortune style).
- "Unknown": Blank/black/loading frame, test pattern, or completely unrecognizable.

Use the image as the primary source of truth. Stream label/group are provided only as secondary hints.
Respond with JSON only, reasoning first then exact category name:
{"reason": "<short 5-12 word visual reason>", "confidence": "high"|"medium"|"low", "category": "<exact category name from the list above>"}"""


def parse_data_url(data_url: str) -> tuple[str, str]:
    """Return (mime_type, base64_payload) from a data URL."""
    match = re.match(r"^data:([^;]+);base64,(.+)$", data_url, re.DOTALL)
    if not match:
        raise ValueError("Invalid dataUrl format")
    return match.group(1), match.group(2)


def normalize_category(raw: str) -> str:
    """Map model output back to canonical category name or 'Unknown'."""
    if not raw:
        return "Unknown"
    cleaned = raw.strip().lower()
    for cat in CATEGORIES:
        if cleaned == cat.lower():
            return cat
    # Minor fuzzy fallbacks
    if "auto" in cleaned and "roulette" in cleaned:
        return "Auto Roulettes"
    if "speed" in cleaned and "blackjack" in cleaned:
        return "Speed Blackjack"
    if "bac-bo" in cleaned or "bac bo" in cleaned or "bacbo" in cleaned:
        return "Bac-Bo"
    if "sic-bo" in cleaned or "sic bo" in cleaned or "sicbo" in cleaned:
        return "Sic-Bo"
    if "game" in cleaned:
        return "Gameshow"
    for cat in CATEGORIES:
        if cat.lower() in cleaned:
            return cat
    return "Unknown"


def extract_json_object(text: str) -> dict:
    """Parse JSON from a model response, stripping markdown fences if present."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def classify_with_gemini(
    item: dict,
    api_key: str,
    model: str,
    retries: int = 3,
) -> dict:
    """Classify one snapshot via Gemini REST API."""
    mime_type, b64_data = parse_data_url(item["dataUrl"])
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    user_hint = (
        f"Stream label: {item.get('label', '')}\n"
        f"Stream group: {item.get('group', '')}\n"
        f"Classify this frame."
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": CLASSIFICATION_PROMPT + "\n\n" + user_hint},
                    {"inline_data": {"mime_type": mime_type, "data": b64_data}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    body = json.dumps(payload).encode("utf-8")

    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = extract_json_object(text)
            return {
                "category": normalize_category(parsed.get("category", "")),
                "confidence": parsed.get("confidence", "unknown"),
                "reason": parsed.get("reason", ""),
            }
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini HTTP {e.code}: {err_body[:200]}") from e
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise

    return {"category": "Unknown", "confidence": "low", "reason": "Max retries exceeded"}


def load_xpu_model(model_id: str):
    """Load Qwen2.5-VL onto Intel Arc XPU GPU."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.xpu.is_available():
        raise RuntimeError("torch.xpu is not available on this system.")

    print(f"Loading {model_id} onto {torch.xpu.get_device_name(0)}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.float16,
    ).to("xpu")
    model.eval()
    return model, processor


def classify_with_xpu(item: dict, model, processor) -> dict:
    """Classify one snapshot locally on Intel Arc XPU GPU."""
    import io
    import torch
    from PIL import Image

    _, b64_data = parse_data_url(item["dataUrl"])
    pil_image = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
    user_hint = (
        f"Stream label: {item.get('label', '')}\n"
        f"Stream group: {item.get('group', '')}\n"
        f"Classify this frame."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": CLASSIFICATION_PROMPT + "\n\n" + user_hint},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("xpu")

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)

    trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    parsed = extract_json_object(text)
    return {
        "category": normalize_category(parsed.get("category", "")),
        "confidence": parsed.get("confidence", "unknown"),
        "reason": parsed.get("reason", ""),
    }


def download_hf_repo_fast(repo_id: str, dest_dir: Path) -> Path:
    """Download a Hugging Face repo via urllib (8-thread Range for large files) with retries."""
    from huggingface_hub import HfApi

    dest_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)

    for sib in info.siblings:
        fname = sib.rfilename
        expected_size = sib.size or 0
        out_path = dest_dir / fname
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and (expected_size == 0 or out_path.stat().st_size == expected_size):
            continue

        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
        tmp_path = out_path.with_suffix(out_path.suffix + ".part")

        if expected_size > 20 * 1024 * 1024:
            print(f"Downloading {fname} ({expected_size / 1e6:.1f} MB)...", flush=True)
            with open(tmp_path, "wb") as f:
                f.truncate(expected_size)
            n_threads = 8
            chunk = (expected_size + n_threads - 1) // n_threads

            def fetch_part(i: int) -> None:
                s = i * chunk
                e = min(expected_size - 1, s + chunk - 1)
                if s > e:
                    return
                for attempt in range(4):
                    try:
                        req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}"})
                        with urllib.request.urlopen(req, timeout=45) as resp, open(tmp_path, "r+b") as fp:
                            fp.seek(s)
                            pos = s
                            while pos <= e:
                                buf = resp.read(512 * 1024)
                                if not buf:
                                    break
                                fp.write(buf)
                                pos += len(buf)
                        if pos > e:
                            return
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(1.5 * (attempt + 1))

            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                list(pool.map(fetch_part, range(n_threads)))
            tmp_path.replace(out_path)
        else:
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=30) as resp:
                        out_path.write_bytes(resp.read())
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1.0)

    return dest_dir


def load_openvino_model(model_id_or_dir: str, device: str = "GPU"):
    """Load OpenVINO GenAI VLMPipeline onto Intel GPU, NPU, or CPU."""
    import openvino_genai as ov_genai

    p = Path(model_id_or_dir)
    if not p.exists():
        safe_name = model_id_or_dir.replace("/", "--")
        p = Path(__file__).resolve().parent / "models" / safe_name
        download_hf_repo_fast(model_id_or_dir, p)

    cache_dir = str(p / f"ov_cache_{device.lower()}")
    print(f"Loading OpenVINO VLMPipeline from {p} on {device}...", flush=True)
    pipe = ov_genai.VLMPipeline(str(p), device, CACHE_DIR=cache_dir)
    return pipe


def classify_with_openvino(item: dict, pipe) -> dict:
    """Classify one snapshot locally via OpenVINO GenAI VLMPipeline."""
    import io
    import numpy as np
    import openvino as ov
    from PIL import Image

    _, b64_data = parse_data_url(item["dataUrl"])
    pil_image = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
    label = item.get("label", "")
    upper_lbl = label.upper()
    is_bj = "BJ" in upper_lbl
    is_ra = (not is_bj) and bool(re.search(r"(?:^|[^A-Z])RA(?!K)", upper_lbl))

    # Keep full resolution for BJ so small "SPEED" text on the felt stays sharp
    if not is_bj and pil_image.width > 360:
        pil_image = pil_image.resize((360, int(pil_image.height * 360 / pil_image.width)), Image.BILINEAR)
    img_np = np.asarray(pil_image, dtype=np.uint8)
    ov_img = ov.Tensor(img_np[None, ...])

    if is_bj:
        compact_prompt = (
            "Look closely at the Blackjack table felt and signage in this image. "
            "Do you literally see the word SPEED written on the table? "
            "Answer YES only if the word SPEED is clearly readable on the table, otherwise answer NO.\n"
            "Reply with ONE word only: YES or NO."
        )
        res = pipe.generate(compact_prompt, images=[ov_img], max_new_tokens=8, do_sample=False)
        text = (res.texts[0] if hasattr(res, "texts") and res.texts else str(res)).strip()
        is_speed = text.upper().startswith("YES")
        return {
            "category": "Speed Blackjack" if is_speed else "Blackjack",
            "confidence": "high",
            "reason": f"[sbj-checked] SPEED text={text}",
        }
    elif is_ra:
        compact_prompt = (
            "This is a Roulette table. Look at the frame: "
            "is a human presenter/dealer visible at the table, or is it just the roulette wheel with NO presenter?\n"
            f"Label: {label}\n"
            "Reply in 1 line ONLY as: <4-word visual reason> -> <Roulette (if presenter visible) OR Auto Roulettes (if no presenter)>"
        )
    else:
        compact_prompt = (
            "Classify this casino table frame into ONE category: "
            "Roulette (wheel WITH human presenter/dealer), Auto Roulettes (wheel with NO presenter/dealer), "
            "Baccarat, Blackjack, Speed Blackjack (word SPEED on table), "
            "Bac-Bo (4 dice: 2 Player 2 Banker), Sic-Bo (3 dice), Poker, "
            "Gameshow (distinct host outfit, lotto balls, or prize wheel), Unknown.\n"
            f"Label: {label}\n"
            "Reply in 1 line ONLY as: <4-word visual reason> -> <exact category>"
        )
    res = pipe.generate(
        compact_prompt,
        images=[ov_img],
        max_new_tokens=32,
        do_sample=False,
    )
    text = (res.texts[0] if hasattr(res, "texts") and res.texts else str(res)).strip()
    if "->" in text:
        reason, cat_raw = text.rsplit("->", 1)
    elif text.startswith("{"):
        try:
            parsed = extract_json_object(text)
            cat_raw = parsed.get("c") or parsed.get("category") or ""
            reason = parsed.get("r") or parsed.get("reason") or ""
        except Exception:
            reason, cat_raw = text, text
    else:
        reason, cat_raw = text, text

    cat = normalize_category(cat_raw)
    if is_bj and cat not in ("Blackjack", "Speed Blackjack"):
        cat = "Speed Blackjack" if "speed" in text.lower() else "Blackjack"
    elif is_ra and cat not in ("Roulette", "Auto Roulettes"):
        cat = "Auto Roulettes" if ("no presenter" in text.lower() or "auto" in text.lower()) else "Roulette"

    return {
        "category": cat,
        "confidence": "high",
        "reason": reason.strip(),
    }


def classify_with_ollama(
    item: dict,
    ollama_url: str,
    model: str,
    retries: int = 2,
) -> dict:
    """Classify one snapshot via local Ollama /api/chat endpoint."""
    _, b64_data = parse_data_url(item["dataUrl"])
    endpoint = ollama_url.rstrip("/") + "/api/chat"
    user_hint = (
        f"Stream label: {item.get('label', '')}\n"
        f"Stream group: {item.get('group', '')}\n"
        f"Classify this frame."
    )
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": "30m",
        "options": {"temperature": 0.1, "num_predict": 80, "num_ctx": 2048},
        "messages": [
            {
                "role": "user",
                "content": CLASSIFICATION_PROMPT + "\n\n" + user_hint,
                "images": [b64_data],
            }
        ],
    }
    body = json.dumps(payload).encode("utf-8")

    local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    for attempt in range(retries):
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with local_opener.open(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["message"]["content"]
            parsed = extract_json_object(text)
            return {
                "category": normalize_category(parsed.get("category", "")),
                "confidence": parsed.get("confidence", "unknown"),
                "reason": parsed.get("reason", ""),
            }
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.0)
                continue
            raise

    return {"category": "Unknown", "confidence": "low", "reason": "Max retries exceeded"}


def load_xpu_model(model_id: str):
    """Load Qwen2.5-VL onto Intel Arc XPU GPU."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.xpu.is_available():
        raise RuntimeError("torch.xpu is not available on this system.")

    print(f"Loading {model_id} onto {torch.xpu.get_device_name(0)}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.float16,
    ).to("xpu")
    model.eval()
    return model, processor


def classify_with_xpu(item: dict, model, processor) -> dict:
    """Classify one snapshot locally on Intel Arc XPU GPU."""
    import io
    import torch
    from PIL import Image

    _, b64_data = parse_data_url(item["dataUrl"])
    pil_image = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
    user_hint = (
        f"Stream label: {item.get('label', '')}\n"
        f"Stream group: {item.get('group', '')}\n"
        f"Classify this frame."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": CLASSIFICATION_PROMPT + "\n\n" + user_hint},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("xpu")

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)

    trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    parsed = extract_json_object(text)
    return {
        "category": normalize_category(parsed.get("category", "")),
        "confidence": parsed.get("confidence", "unknown"),
        "reason": parsed.get("reason", ""),
    }


def download_hf_repo_fast(repo_id: str, dest_dir: Path) -> Path:
    """Download a Hugging Face repo via urllib (8-thread Range for large files) with retries."""
    from huggingface_hub import HfApi

    dest_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)

    for sib in info.siblings:
        fname = sib.rfilename
        expected_size = sib.size or 0
        out_path = dest_dir / fname
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and (expected_size == 0 or out_path.stat().st_size == expected_size):
            continue

        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
        tmp_path = out_path.with_suffix(out_path.suffix + ".part")

        if expected_size > 20 * 1024 * 1024:
            print(f"Downloading {fname} ({expected_size / 1e6:.1f} MB)...", flush=True)
            with open(tmp_path, "wb") as f:
                f.truncate(expected_size)
            n_threads = 8
            chunk = (expected_size + n_threads - 1) // n_threads

            def fetch_part(i: int) -> None:
                s = i * chunk
                e = min(expected_size - 1, s + chunk - 1)
                if s > e:
                    return
                for attempt in range(4):
                    try:
                        req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}"})
                        with urllib.request.urlopen(req, timeout=45) as resp, open(tmp_path, "r+b") as fp:
                            fp.seek(s)
                            pos = s
                            while pos <= e:
                                buf = resp.read(512 * 1024)
                                if not buf:
                                    break
                                fp.write(buf)
                                pos += len(buf)
                        if pos > e:
                            return
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(1.5 * (attempt + 1))

            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                list(pool.map(fetch_part, range(n_threads)))
            tmp_path.replace(out_path)
        else:
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=30) as resp:
                        out_path.write_bytes(resp.read())
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1.0)

    return dest_dir


def load_openvino_model(model_id_or_dir: str, device: str = "GPU"):
    """Load OpenVINO GenAI VLMPipeline onto Intel GPU, NPU, or CPU."""
    import openvino_genai as ov_genai

    p = Path(model_id_or_dir)
    if not p.exists():
        safe_name = model_id_or_dir.replace("/", "--")
        p = Path(__file__).resolve().parent / "models" / safe_name
        download_hf_repo_fast(model_id_or_dir, p)

    cache_dir = str(p / f"ov_cache_{device.lower()}")
    print(f"Loading OpenVINO VLMPipeline from {p} on {device}...", flush=True)
    pipe = ov_genai.VLMPipeline(str(p), device, CACHE_DIR=cache_dir)
    return pipe


def classify_with_openvino(item: dict, pipe) -> dict:
    """Classify one snapshot locally via OpenVINO GenAI VLMPipeline."""
    import io
    import numpy as np
    import openvino as ov
    from PIL import Image

    _, b64_data = parse_data_url(item["dataUrl"])
    pil_image = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
    label = item.get("label", "")
    upper_lbl = label.upper()
    is_bj = "BJ" in upper_lbl
    is_ra = (not is_bj) and bool(re.search(r"(?:^|[^A-Z])RA(?!K)", upper_lbl))

    # Keep full resolution for BJ so small "SPEED" text on the felt stays sharp
    if not is_bj and pil_image.width > 360:
        pil_image = pil_image.resize((360, int(pil_image.height * 360 / pil_image.width)), Image.BILINEAR)
    img_np = np.asarray(pil_image, dtype=np.uint8)
    ov_img = ov.Tensor(img_np[None, ...])

    if is_bj:
        compact_prompt = (
            "Look closely at the Blackjack table felt and signage in this image. "
            "Do you literally see the word SPEED written on the table? "
            "Answer YES only if the word SPEED is clearly readable on the table, otherwise answer NO.\n"
            "Reply with ONE word only: YES or NO."
        )
        res = pipe.generate(compact_prompt, images=[ov_img], max_new_tokens=8, do_sample=False)
        text = (res.texts[0] if hasattr(res, "texts") and res.texts else str(res)).strip()
        is_speed = text.upper().startswith("YES")
        return {
            "category": "Speed Blackjack" if is_speed else "Blackjack",
            "confidence": "high",
            "reason": f"[sbj-checked] SPEED text={text}",
        }
    elif is_ra:
        compact_prompt = (
            "This is a Roulette table. Look at the frame: "
            "is a human presenter/dealer visible at the table, or is it just the roulette wheel with NO presenter?\n"
            f"Label: {label}\n"
            "Reply in 1 line ONLY as: <4-word visual reason> -> <Roulette (if presenter visible) OR Auto Roulettes (if no presenter)>"
        )
    else:
        compact_prompt = (
            "Classify this casino table frame into ONE category: "
            "Roulette (wheel WITH human presenter/dealer), Auto Roulettes (wheel with NO presenter/dealer), "
            "Baccarat, Blackjack, Speed Blackjack (word SPEED on table), "
            "Bac-Bo (4 dice: 2 Player 2 Banker), Sic-Bo (3 dice), Poker, "
            "Gameshow (distinct host outfit, lotto balls, or prize wheel), Unknown.\n"
            f"Label: {label}\n"
            "Reply in 1 line ONLY as: <4-word visual reason> -> <exact category>"
        )
    res = pipe.generate(
        compact_prompt,
        images=[ov_img],
        max_new_tokens=32,
        do_sample=False,
    )
    text = (res.texts[0] if hasattr(res, "texts") and res.texts else str(res)).strip()
    if "->" in text:
        reason, cat_raw = text.rsplit("->", 1)
    elif text.startswith("{"):
        try:
            parsed = extract_json_object(text)
            cat_raw = parsed.get("c") or parsed.get("category") or ""
            reason = parsed.get("r") or parsed.get("reason") or ""
        except Exception:
            reason, cat_raw = text, text
    else:
        reason, cat_raw = text, text

    cat = normalize_category(cat_raw)
    if is_bj and cat not in ("Blackjack", "Speed Blackjack"):
        cat = "Speed Blackjack" if "speed" in text.lower() else "Blackjack"
    elif is_ra and cat not in ("Roulette", "Auto Roulettes"):
        cat = "Auto Roulettes" if ("no presenter" in text.lower() or "auto" in text.lower()) else "Roulette"

    return {
        "category": cat,
        "confidence": "high",
        "reason": reason.strip(),
    }


def studio_dedup_key(label: str) -> str:
    """Collapse chroma-key/operator variants of the same physical table (e.g. R22.1-UPG, R22.1-Boyle -> R22.1)."""
    k = label.strip()
    # Strip trailing layer/feed tags like -6Layer, -PGM, -RD, -M, -Test, -CC, -WC
    while True:
        nk = re.sub(r"-(6Layer|PGM|RD|M|Test|CC|WC)$", "", k, flags=re.I)
        if nk == k:
            break
        k = nk
    # Collapse operator/chroma-key suffixes after a numbered table ID (e.g. R22.1-UPG -> R22.1, SO-BJ07.1-Ganobet -> SO-BJ07.1)
    k = re.sub(r"^([A-Za-z0-9.-]*\d+\.\d+)-.*$", r"\1", k)
    # Collapse common operator/language suffixes on non-dotted table IDs (e.g. A45MSB-Generic, A45MSB-Indo -> A45MSB)
    k = re.sub(r"-(Generic|Indo|Indonesian|Korean|Ukrainian|Stoiximan|Fonbet|Bet365)$", "", k, flags=re.I)
    return k.lower()


def load_settings_js(path: Path) -> dict:
    """Parse `const SAVED_SETTINGS = { ... };` from settings-data.js."""
    if not path.exists():
        return {"hidden_feeds": [], "categories": {}}
    raw = path.read_text(encoding="utf-8").strip()
    m = re.search(r"const\s+SAVED_SETTINGS\s*=\s*(\{.*\})\s*;?\s*$", raw, re.DOTALL)
    if not m:
        raise ValueError(f"Could not parse SAVED_SETTINGS object in {path}")
    return json.loads(m.group(1))


def run_unhide_originals(snapshots_path: Path, settings_path: Path, model: str, device: str) -> int:
    """Find hidden feeds not duplicating any active feed, unhide them, classify them, and run PRIVE check."""
    import io
    import numpy as np
    import openvino as ov
    from PIL import Image

    settings = load_settings_js(settings_path)
    hidden_list = settings.get("hidden_feeds", [])
    hidden_set = set(hidden_list)

    all_snaps = json.loads(snapshots_path.read_text(encoding="utf-8"))
    report_path = snapshots_path.with_name("classification-results.json")
    existing_results = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else []
    existing_by_url = {r["url"]: r for r in existing_results if "url" in r}

    # Build active keys/labels from non-hidden snapshots + existing active results
    active_keys = set()
    active_labels = set()
    for it in all_snaps:
        if it.get("url") not in hidden_set:
            active_keys.add(studio_dedup_key(it.get("label", "")))
            active_labels.add(it.get("label", "").lower())
    for r in existing_results:
        if r.get("url") not in hidden_set:
            active_keys.add(studio_dedup_key(r.get("label", "")))
            active_labels.add(r.get("label", "").lower())

    hidden_snaps = [it for it in all_snaps if it.get("url") in hidden_set]
    originals = []
    dups_kept_hidden = 0
    for it in hidden_snaps:
        lbl = it.get("label", "")
        if studio_dedup_key(lbl) in active_keys or lbl.lower() in active_labels:
            dups_kept_hidden += 1
        else:
            originals.append(it)

    print(
        f"Hidden in export: {len(hidden_snaps)} | Duplicates of active (stay hidden): {dups_kept_hidden} | "
        f"Originals to unhide & classify: {len(originals)}",
        flush=True,
    )
    if not originals:
        return 0

    pipe = load_openvino_model(model, device)
    prive_map = {
        "Blackjack": "Prive Blackjack",
        "Speed Blackjack": "Prive Blackjack",
        "Baccarat": "Prive Baccarat",
        "Roulette": "Prive Roulette",
        "Auto Roulettes": "Prive Roulette",
    }
    prive_prompt = (
        "Look closely at the casino table felt, signage, and background in this image. "
        "Do you literally see the word PRIVE or PRIVÉ written anywhere? "
        "Answer YES only if PRIVE or PRIVÉ is clearly readable, otherwise NO.\n"
        "Reply with ONE word only: YES or NO."
    )

    new_results = []
    unhide_urls = set()
    for idx, it in enumerate(originals, 1):
        url = it["url"]
        unhide_urls.add(url)
        lbl = it.get("label", "")
        if "BC" in lbl.upper():
            res = {
                "label": lbl,
                "group": it.get("group", ""),
                "url": url,
                "category": "Baccarat",
                "confidence": "high",
                "reason": "[unhidden][rule:BC-in-title] Baccarat",
            }
        else:
            cls = classify_with_openvino(it, pipe)
            res = {
                "label": lbl,
                "group": it.get("group", ""),
                "url": url,
                **cls,
            }

        # Run PRIVE check immediately if applicable
        if res["category"] in prive_map:
            _, b64_data = parse_data_url(it["dataUrl"])
            pil_image = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
            ov_img = ov.Tensor(np.asarray(pil_image, dtype=np.uint8)[None, ...])
            pres = pipe.generate(prive_prompt, images=[ov_img], max_new_tokens=6, do_sample=False)
            ans = (pres.texts[0] if hasattr(pres, "texts") and pres.texts else str(pres)).strip()
            res["prive_checked"] = True
            if ans.upper().startswith("YES"):
                res["category"] = prive_map[res["category"]]
                res["reason"] = f"[prive-checked:YES] {res.get('reason', '')}"

        new_results.append(res)
        existing_by_url[url] = res
        print(f"[{idx}/{len(originals)}] {lbl:<28} -> {res['category']} | {res['reason']}", flush=True)
        if idx % 25 == 0:
            report_path.write_text(json.dumps(list(existing_by_url.values()), indent=2), encoding="utf-8")

    merged = list(existing_by_url.values())
    report_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    # Unhide originals and rebuild categories in settings-data.js
    settings["hidden_feeds"] = [u for u in hidden_list if u not in unhide_urls]
    categories = settings.setdefault("categories", {})
    for cat in CATEGORIES:
        categories[cat] = []
    url_sets = {cat: set() for cat in CATEGORIES}
    for r in merged:
        cat = r.get("category")
        if cat in url_sets and r["url"] not in url_sets[cat]:
            categories[cat].append(r["url"])
            url_sets[cat].add(r["url"])

    save_settings_js(settings_path, settings)

    print(f"\nUnhid {len(unhide_urls)} original streams. Remaining hidden_feeds: {len(settings['hidden_feeds'])}", flush=True)
    print("Updated Category Counts:", flush=True)
    for cat in CATEGORIES:
        print(f"  {cat:<18} {len(categories[cat])}", flush=True)
    print(f"Updated {settings_path}", flush=True)
    return 0


def run_prive_pass(snapshots_path: Path, settings_path: Path, model: str, device: str) -> int:
    """Fast second pass over Blackjack/Baccarat/Roulette snapshots looking for PRIVE / PRIVÉ."""
    import io
    import numpy as np
    import openvino as ov
    from PIL import Image

    report_path = snapshots_path.with_name("classification-results.json")
    if not report_path.exists():
        print(f"Error: {report_path} not found.", file=sys.stderr)
        return 1

    results = json.loads(report_path.read_text(encoding="utf-8"))
    snap_by_url = {
        it["url"]: it
        for it in json.loads(snapshots_path.read_text(encoding="utf-8"))
        if "url" in it and "dataUrl" in it
    }

    prive_map = {
        "Blackjack": "Prive Blackjack",
        "Speed Blackjack": "Prive Blackjack",
        "Baccarat": "Prive Baccarat",
        "Roulette": "Prive Roulette",
        "Auto Roulettes": "Prive Roulette",
    }

    # Group unchecked candidates by studio_dedup_key
    groups: dict[str, list[dict]] = {}
    reps: list[dict] = []
    for r in results:
        if r.get("category") not in prive_map:
            continue
        if r.get("prive_checked"):
            continue
        key = studio_dedup_key(r.get("label", "")) or r["url"]
        if key not in groups:
            groups[key] = [r]
            reps.append(r)
        else:
            groups[key].append(r)

    print(f"PRIVE pass: {len(reps)} unique tables to check ({sum(len(v) for v in groups.values())} total with duplicates).", flush=True)
    if reps:
        pipe = load_openvino_model(model, device)
        prompt = (
            "Look closely at the casino table felt, signage, and background in this image. "
            "Do you literally see the word PRIVE or PRIVÉ written anywhere? "
            "Answer YES only if PRIVE or PRIVÉ is clearly readable, otherwise NO.\n"
            "Reply with ONE word only: YES or NO."
        )
        for idx, rep in enumerate(reps, 1):
            snap = snap_by_url.get(rep["url"])
            is_prive = False
            ans = "NO_SNAP"
            if snap:
                _, b64_data = parse_data_url(snap["dataUrl"])
                pil_image = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
                ov_img = ov.Tensor(np.asarray(pil_image, dtype=np.uint8)[None, ...])
                res = pipe.generate(prompt, images=[ov_img], max_new_tokens=6, do_sample=False)
                ans = (res.texts[0] if hasattr(res, "texts") and res.texts else str(res)).strip()
                is_prive = ans.upper().startswith("YES")

            key = studio_dedup_key(rep.get("label", "")) or rep["url"]
            for member in groups[key]:
                member["prive_checked"] = True
                if is_prive and member["category"] in prive_map:
                    member["category"] = prive_map[member["category"]]
                    member["reason"] = f"[prive-checked:YES] {member.get('reason', '')}"

            if is_prive or idx % 50 == 0:
                print(f"[{idx}/{len(reps)}] {rep.get('label', ''):<28} -> PRIVE={ans} ({rep['category']})", flush=True)
            if idx % 25 == 0:
                report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Rebuild settings-data.js categories cleanly
    settings = load_settings_js(settings_path)
    categories = settings.setdefault("categories", {})
    for cat in CATEGORIES:
        categories[cat] = []
    url_sets = {cat: set() for cat in CATEGORIES}
    for r in results:
        cat = r.get("category")
        if cat in url_sets and r["url"] not in url_sets[cat]:
            categories[cat].append(r["url"])
            url_sets[cat].add(r["url"])

    save_settings_js(settings_path, settings)

    counts = {cat: len(categories[cat]) for cat in CATEGORIES}
    print("\nUpdated Summary:", flush=True)
    for cat, cnt in counts.items():
        print(f"  {cat:<18} {cnt}", flush=True)
    print(f"Updated {settings_path}", flush=True)
    return 0


def save_settings_js(path: Path, settings: dict) -> None:
    """Write SAVED_SETTINGS back to settings-data.js."""
    content = "const SAVED_SETTINGS = " + json.dumps(settings, indent=2) + ";\n"
    path.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classify exported StreamViewer snapshots into game categories."
    )
    parser.add_argument(
        "snapshots_json",
        nargs="?",
        default="snapshots-export.json",
        help="Path to snapshots-export.json (default: snapshots-export.json)",
    )
    parser.add_argument(
        "--backend",
        choices=["openvino", "xpu", "ollama", "gemini"],
        default="openvino",
        help="Vision backend to use (default: openvino)",
    )
    parser.add_argument(
        "--device",
        default="GPU",
        help="OpenVINO device: GPU, NPU, or CPU (default: GPU)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("GEMINI_API_KEY", ""),
        help="Gemini API key (or set GEMINI_API_KEY env var)",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Model name/path (default: helenai/Qwen2.5-VL-3B-Instruct-ov-int4 for openvino GPU)",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--settings",
        default="settings-data.js",
        help="Path to settings-data.js to update (default: settings-data.js)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Concurrent workers (default: 8 for gemini, 1 for ollama)",
    )
    parser.add_argument(
        "--include-hidden",
        action="store_true",
        help="Also classify streams already listed in hidden_feeds",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip URLs already present in classification-results.json",
    )
    parser.add_argument(
        "--dedup-studios",
        action="store_true",
        help="Classify 1 representative per table/chroma-key group and propagate to duplicates",
    )
    parser.add_argument(
        "--prive-pass",
        action="store_true",
        help="Second pass over Blackjack/Baccarat/Roulette results to detect PRIVE tables",
    )
    parser.add_argument(
        "--unhide-originals",
        action="store_true",
        help="Check hidden feeds in snapshots JSON, unhide originals not in active, and classify them",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace the 8 target categories instead of merging with existing entries",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Classify and write classification-results.json without modifying settings-data.js",
    )
    args = parser.parse_args()

    snapshots_path = Path(args.snapshots_json)
    if not snapshots_path.exists():
        downloads_candidate = Path.home() / "Downloads" / snapshots_path.name
        if downloads_candidate.exists():
            snapshots_path = downloads_candidate
        else:
            print(
                f"Error: {snapshots_path} not found (also checked {downloads_candidate}).",
                file=sys.stderr,
            )
            return 1

    if args.backend == "gemini" and not args.api_key:
        print(
            "Error: Gemini backend requires --api-key or GEMINI_API_KEY env var.",
            file=sys.stderr,
        )
        return 1

    if args.backend == "openvino":
        default_ov = (
            "llmware/Qwen2.5-VL-3B-Instruct-ov-int4-npu"
            if args.device.upper() == "NPU"
            else "helenai/Qwen2.5-VL-3B-Instruct-ov-int4"
        )
        model = args.model or default_ov
        workers = 1
    elif args.backend == "xpu":
        model = args.model or "Qwen/Qwen2.5-VL-3B-Instruct"
        workers = 1
    elif args.backend == "gemini":
        model = args.model or "gemini-2.5-flash"
        workers = args.workers or 8
    else:
        model = args.model or "qwen2.5vl:3b"
        workers = args.workers or 1

    if args.prive_pass:
        return run_prive_pass(snapshots_path, Path(args.settings), args.model or "helenai/Qwen2.5-VL-3B-Instruct-ov-int4", args.device)
    if args.unhide_originals:
        return run_unhide_originals(snapshots_path, Path(args.settings), args.model or "helenai/Qwen2.5-VL-3B-Instruct-ov-int4", args.device)

    items = json.loads(snapshots_path.read_text(encoding="utf-8"))
    if not items:
        print("No snapshots found in JSON.", file=sys.stderr)
        return 1

    settings_path = Path(args.settings)
    settings = load_settings_js(settings_path)
    hidden_set = set(settings.get("hidden_feeds", []))
    if not args.include_hidden and hidden_set:
        before = len(items)
        items = [it for it in items if it.get("url") not in hidden_set]
        skipped_hidden = before - len(items)
        if skipped_hidden:
            print(f"Skipping {skipped_hidden} streams already in hidden_feeds.")

    report_path = snapshots_path.with_name("classification-results.json")
    results = []
    if args.resume and report_path.exists():
        try:
            existing = json.loads(report_path.read_text(encoding="utf-8"))
            kept = []
            requeued = 0
            for r in existing:
                lbl_u = r.get("label", "").upper()
                if "BC" in lbl_u:
                    r["category"] = "Baccarat"
                    r["confidence"] = "high"
                    r["reason"] = "[rule:BC-in-title] Baccarat"
                    kept.append(r)
                elif "BJ" in lbl_u and r.get("category") not in ("Blackjack", "Speed Blackjack"):
                    requeued += 1
                elif r.get("category") == "Speed Blackjack" and not r.get("reason", "").startswith("[sbj-checked]"):
                    requeued += 1
                elif re.search(r"(?:^|[^A-Z])RA(?!K)", lbl_u) and not r.get("reason", "").startswith("[ar-checked]"):
                    requeued += 1
                elif r.get("category") == "Roulette" and not r.get("reason", "").startswith("[ar-checked]"):
                    requeued += 1
                else:
                    kept.append(r)
            done_urls = {r["url"] for r in kept if "url" in r}
            results.extend(kept)
            items = [it for it in items if it.get("url") not in done_urls]
            print(f"Resuming: {len(done_urls)} kept, {requeued} re-queued for BJ/RA/Auto-Roulette check, {len(items)} remaining.")
        except Exception:
            pass

    # Fast deterministic rule: any stream with 'BC' in the title is Baccarat
    remaining_after_bc = []
    bc_count = 0
    for it in items:
        if "BC" in it.get("label", "").upper():
            results.append({
                "label": it.get("label", ""),
                "group": it.get("group", ""),
                "url": it["url"],
                "category": "Baccarat",
                "confidence": "high",
                "reason": "[rule:BC-in-title] Baccarat",
            })
            bc_count += 1
        else:
            remaining_after_bc.append(it)
    if bc_count:
        print(f"Rule-classified {bc_count} 'BC' streams as Baccarat -> {len(remaining_after_bc)} remaining.")
    items = remaining_after_bc

    dup_map: dict[str, list[dict]] = {}
    if args.dedup_studios:
        reps = []
        seen_keys: dict[str, dict] = {}
        # Seed with already-classified results when resuming
        for r in results:
            key = studio_dedup_key(r.get("label", ""))
            if key and key not in seen_keys:
                seen_keys[key] = r
        for it in items:
            key = studio_dedup_key(it.get("label", ""))
            if key in seen_keys and "category" in seen_keys[key]:
                # Already have a classified representative from --resume
                base = seen_keys[key]
                results.append({
                    "label": it.get("label", ""),
                    "group": it.get("group", ""),
                    "url": it["url"],
                    "category": base["category"],
                    "confidence": base.get("confidence", "high"),
                    "reason": f"[dedup:{base.get('label', '')}] {base.get('reason', '')}",
                })
            elif key in dup_map:
                dup_map[key].append(it)
            else:
                dup_map[key] = []
                reps.append(it)
        skipped_dups = len(items) - len(reps)
        if skipped_dups:
            print(f"Deduplicated {skipped_dups} chroma-key/studio variants -> {len(reps)} unique tables to classify.")
        items = reps

    print(
        f"Classifying {len(items)} snapshots using {args.backend} ({model}) "
        f"with {workers} workers..."
    )

    errors = 0

    ov_pipe = load_openvino_model(model, args.device) if args.backend == "openvino" else None
    xpu_bundle = load_xpu_model(model) if args.backend == "xpu" else None

    def run_one(idx_item: tuple[int, dict]) -> tuple[int, dict]:
        idx, item = idx_item
        if args.backend == "openvino":
            res = classify_with_openvino(item, ov_pipe)
        elif args.backend == "xpu":
            res = classify_with_xpu(item, xpu_bundle[0], xpu_bundle[1])
        elif args.backend == "gemini":
            res = classify_with_gemini(item, args.api_key, model)
        else:
            res = classify_with_ollama(item, args.ollama_url, model)
        return idx, {
            "label": item.get("label", ""),
            "group": item.get("group", ""),
            "url": item["url"],
            **res,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, (i, it)) for i, it in enumerate(items)]
        completed = 0
        for fut in as_completed(futures):
            completed += 1
            try:
                _, res = fut.result()
                if res.get("category") in ("Roulette", "Auto Roulettes") and not res.get("reason", "").startswith("[ar-checked]"):
                    res["reason"] = "[ar-checked] " + res.get("reason", "")
                results.append(res)
                if args.dedup_studios:
                    key = studio_dedup_key(res.get("label", ""))
                    for dup_it in dup_map.get(key, []):
                        results.append({
                            "label": dup_it.get("label", ""),
                            "group": dup_it.get("group", ""),
                            "url": dup_it["url"],
                            "category": res["category"],
                            "confidence": res.get("confidence", "high"),
                            "reason": f"[dedup:{res.get('label', '')}] {res.get('reason', '')}",
                        })
                print(
                    f"[{completed}/{len(items)}] {res['label']:<28} -> "
                    f"{res['category']} ({res['confidence']}) | {res['reason']}",
                    flush=True,
                )
                if completed % 25 == 0:
                    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            except Exception as exc:
                errors += 1
                print(f"[{completed}/{len(items)}] ERROR: {exc}", file=sys.stderr)

    # Save detailed audit log
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summarize counts
    counts = {cat: 0 for cat in CATEGORIES}
    counts["Unknown"] = 0
    for r in results:
        counts[r["category"]] = counts.get(r["category"], 0) + 1

    print("\nSummary:")
    for cat, count in counts.items():
        print(f"  {cat:<18} {count}")
    if errors:
        print(f"  Errors:            {errors}")
    print(f"Detailed log saved to: {report_path}")

    if args.dry_run:
        print("Dry run enabled; settings-data.js was not modified.")
        return 0

    categories = settings.setdefault("categories", {})

    # Clear target categories if --replace, otherwise merge
    for cat in CATEGORIES:
        if args.replace or cat not in categories:
            categories[cat] = []

    url_sets = {cat: set(categories[cat]) for cat in CATEGORIES}
    for r in results:
        cat = r["category"]
        if cat in url_sets and r["url"] not in url_sets[cat]:
            categories[cat].append(r["url"])
            url_sets[cat].add(r["url"])

    save_settings_js(settings_path, settings)
    print(f"\nUpdated {settings_path} with classified categories.")
    print(
        "Note: If you have old categories cached in browser localStorage, run "
        "localStorage.removeItem('monitor_custom_categories'); location.reload(); "
        "in DevTools console to load the updated settings-data.js."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
