"""EasyOCR HTTP-service voor BSPool LCD OCR."""

from __future__ import annotations

import base64
import io
import logging
import os

import easyocr
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__)

log.info("EasyOCR model laden...")
READER = easyocr.Reader(["en"], gpu=False, verbose=False)
log.info("EasyOCR klaar.")

MIN_SIDE = 120
MAG_RATIO = 2.5


def _prepare_array(img: Image.Image) -> np.ndarray:
    """Upscale kleine crops zodat EasyOCR cijfers kan lezen."""
    if max(img.size) < MIN_SIDE:
        scale = MIN_SIDE / max(img.size)
        img = img.resize(
            (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return np.array(img.convert("RGB"))


@app.route("/health", methods=["GET"])
def health() -> tuple:
    return jsonify({"status": "ok", "engine": "easyocr"}), 200


@app.route("/ocr", methods=["POST"])
def ocr() -> tuple:
    data = request.get_json(force=True, silent=True) or {}
    if "image_b64" not in data:
        return jsonify({"error": "image_b64 ontbreekt"}), 400

    img_bytes = base64.b64decode(data["image_b64"])
    img = Image.open(io.BytesIO(img_bytes))
    arr = _prepare_array(img)

    allowlist = data.get("allowlist") or None
    kwargs: dict = {
        "detail": 1,
        "paragraph": bool(data.get("paragraph", False)),
        "mag_ratio": float(data.get("mag_ratio", MAG_RATIO)),
        "width_ths": 0.5,
        "height_ths": 0.5,
    }
    if allowlist:
        kwargs["allowlist"] = allowlist

    results = READER.readtext(arr, **kwargs)

    items = [
        {"text": text.strip(), "confidence": float(conf)}
        for _bbox, text, conf in results
        if conf > 0.05 and text.strip()
    ]
    items.sort(key=lambda x: x["confidence"], reverse=True)

    best_text = " ".join(i["text"] for i in items)
    best_conf = items[0]["confidence"] if items else 0.0

    log.info("OCR: %r (conf=%.2f, size=%s)", best_text[:80], best_conf, img.size)
    return jsonify({"text": best_text, "confidence": best_conf, "items": items}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8765))
    log.info("EasyOCR API op port %d (waitress)", port)
    from waitress import serve

    serve(app, host="0.0.0.0", port=port, threads=2)
