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


@app.route("/health", methods=["GET"])
def health() -> tuple:
    return jsonify({"status": "ok", "engine": "easyocr"}), 200


@app.route("/ocr", methods=["POST"])
def ocr() -> tuple:
    data = request.get_json(force=True, silent=True) or {}
    if "image_b64" not in data:
        return jsonify({"error": "image_b64 ontbreekt"}), 400

    img_bytes = base64.b64decode(data["image_b64"])
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    arr = np.array(img)

    allowlist = data.get("allowlist", "0123456789.%VvmMoO-:")
    paragraph = bool(data.get("paragraph", False))

    results = READER.readtext(
        arr,
        allowlist=allowlist,
        paragraph=paragraph,
        detail=1,
    )

    items = [
        {"text": text.strip(), "confidence": float(conf)}
        for _bbox, text, conf in results
        if conf > 0.05 and text.strip()
    ]
    items.sort(key=lambda x: x["confidence"], reverse=True)

    best_text = " ".join(i["text"] for i in items)
    best_conf = items[0]["confidence"] if items else 0.0

    log.info("OCR: %r (conf=%.2f)", best_text[:80], best_conf)
    return jsonify({"text": best_text, "confidence": best_conf, "items": items}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8765))
    log.info("EasyOCR API op port %d", port)
    app.run(host="0.0.0.0", port=port, threaded=True)
