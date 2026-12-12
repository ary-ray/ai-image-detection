# ==============================================================================
# TruthLens AI — Python Inference Microservice (Step 1)
# Runs on http://127.0.0.1:5001
# Expected weights in this folder:
#   - python_pipeline/efficientnet_b0_best.pth
#   - (optional) python_pipeline/resnet50_best.pth
# ==============================================================================

import base64
import io
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import models, transforms

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HOST = os.getenv("INFERENCE_HOST", "127.0.0.1")
PORT = int(os.getenv("INFERENCE_PORT", "5001"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EFFNET_WEIGHTS_PATH = os.getenv(
    "EFFNET_WEIGHTS_PATH",
    os.path.join(BASE_DIR, "efficientnet_b0_best.pth"),
)
RESNET_WEIGHTS_PATH = os.getenv(
    "RESNET_WEIGHTS_PATH",
    os.path.join(BASE_DIR, "resnet50_best.pth"),
)

# Exact Colab class order verified in notebook: ["Real", "AI-Generated"]
DEFAULT_CLASS_NAMES = ["Real", "AI-Generated"]

# ------------------------------------------------------------------------------
# Evaluation Preprocessing Transforms (Must match Colab eval_transforms!)
# Check against Colab notebook:
#   1. Resize: (224, 224) with Bicubic interpolation
#   2. Tensor conversion: scales pixel values to [0.0, 1.0]
#   3. Normalization: ImageNet Mean=[0.485, 0.456, 0.406], Std=[0.229, 0.224, 0.225]
# ------------------------------------------------------------------------------
eval_transforms = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

app = Flask(__name__)
CORS(app)

LOADED_MODELS: Dict[str, Tuple[nn.Module, List[str]]] = {}


def _extract_state_dict(raw_obj: Any) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    class_names = DEFAULT_CLASS_NAMES
    if isinstance(raw_obj, dict):
        if "class_names" in raw_obj and isinstance(raw_obj["class_names"], (list, tuple)):
            class_names = list(raw_obj["class_names"])
        if "model_state_dict" in raw_obj:
            state = raw_obj["model_state_dict"]
        elif "state_dict" in raw_obj:
            state = raw_obj["state_dict"]
        else:
            state = raw_obj
    else:
        state = raw_obj

    # Strip optional DataParallel "module." prefix
    cleaned = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state.items()
    }
    return cleaned, class_names


def _load_efficientnet_b0(weights_path: str) -> Tuple[nn.Module, List[str]]:
    raw = torch.load(weights_path, map_location=DEVICE)
    state_dict, class_names = _extract_state_dict(raw)

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features

    if "classifier.1.weight" in state_dict:
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, 2),
        )
    elif "classifier.weight" in state_dict:
        model.classifier = nn.Linear(in_features, 2)
    else:
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, 2),
        )

    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE).eval()
    return model, class_names


def _load_resnet50(weights_path: str) -> Tuple[nn.Module, List[str]]:
    raw = torch.load(weights_path, map_location=DEVICE)
    state_dict, class_names = _extract_state_dict(raw)

    model = models.resnet50(weights=None)
    in_features = model.fc.in_features

    if "fc.1.weight" in state_dict:
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 2),
        )
    else:
        model.fc = nn.Linear(in_features, 2)

    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE).eval()
    return model, class_names


def get_model(preferred_model: str) -> Tuple[nn.Module, str, List[str]]:
    # Prefer requested model; fall back to available loaded weights if needed
    if preferred_model == "ResNet-50" and os.path.exists(RESNET_WEIGHTS_PATH):
        if "ResNet-50" not in LOADED_MODELS:
            LOADED_MODELS["ResNet-50"] = _load_resnet50(RESNET_WEIGHTS_PATH)
        model, class_names = LOADED_MODELS["ResNet-50"]
        return model, "ResNet-50", class_names

    if os.path.exists(EFFNET_WEIGHTS_PATH):
        if "EfficientNet-B0" not in LOADED_MODELS:
            LOADED_MODELS["EfficientNet-B0"] = _load_efficientnet_b0(EFFNET_WEIGHTS_PATH)
        model, class_names = LOADED_MODELS["EfficientNet-B0"]
        return model, "EfficientNet-B0", class_names

    if os.path.exists(RESNET_WEIGHTS_PATH):
        if "ResNet-50" not in LOADED_MODELS:
            LOADED_MODELS["ResNet-50"] = _load_resnet50(RESNET_WEIGHTS_PATH)
        model, class_names = LOADED_MODELS["ResNet-50"]
        return model, "ResNet-50", class_names

    raise FileNotFoundError(
        f"No trained .pth weights found. Place 'efficientnet_b0_best.pth' inside {BASE_DIR}"
    )


def compute_gradcam(
    model: nn.Module,
    model_name: str,
    tensor: torch.Tensor,
    target_class_idx: int,
) -> List[List[float]]:
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    target_layer = model.features[-1] if model_name == "EfficientNet-B0" else model.layer4[-1]

    fwd_hook = target_layer.register_forward_hook(lambda _m, _inp, out: activations.append(out.detach()))
    bwd_hook = target_layer.register_full_backward_hook(lambda _m, _gin, gout: gradients.append(gout[0].detach()))

    try:
        model.zero_grad()
        logits = model(tensor)
        score = logits[0, target_class_idx]
        score.backward()

        act = activations[0][0]   # [C, H, W]
        grad = gradients[0][0]    # [C, H, W]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0))
        max_val = float(cam.max().item())
        if max_val > 0:
            cam = cam / max_val
        return np.round(cam.cpu().numpy(), 3).tolist()
    finally:
        fwd_hook.remove()
        bwd_hook.remove()


def compute_pixel_forensic_indicators(pil_rgb: Image.Image) -> Dict[str, float]:
    """Computes genuine DSP indicators from the 224x224 RGB image alongside CNN inference."""
    resized = pil_rgb.resize((224, 224), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float64)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 1. 2D FFT High-frequency spectral ratio
    fshift = np.fft.fftshift(np.fft.fft2(lum - lum.mean()))
    mag = np.abs(fshift)
    h, w = lum.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mid_energy = float(np.sum(mag[(radius >= 14) & (radius < 40)] ** 2)) + 1e-9
    high_energy = float(np.sum(mag[radius >= 40] ** 2)) + 1e-9
    ratio = high_energy / mid_energy
    freq_score = float(np.clip((0.35 - ratio) * 160.0 + 18.0, 4.0, 98.0))

    # 2. High-pass noise residual variance
    padded = np.pad(lum, 1, mode="edge")
    neighbor_mean = (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2] + padded[1:-1, 2:]
        + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    ) / 8.0
    residual = lum - neighbor_mean
    noise_var = float(np.var(residual))
    noise_score = float(np.clip(75.0 - noise_var * 2.2, 5.0, 98.0))

    # 3. Sobel edge gradient coherence
    gx = -padded[:-2, :-2] + padded[:-2, 2:] - 2 * padded[1:-1, :-2] + 2 * padded[1:-1, 2:] - padded[2:, :-2] + padded[2:, 2:]
    gy = -padded[:-2, :-2] - 2 * padded[:-2, 1:-1] - padded[:-2, 2:] + padded[2:, :-2] + 2 * padded[2:, 1:-1] + padded[2:, 2:]
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    strong_ratio = float(np.mean(grad_mag > 65.0))
    edge_score = float(np.clip(35.0 + strong_ratio * 150.0, 10.0, 98.0))

    # 4. Texture entropy approximation via quantized intensity histogram
    hist, _ = np.histogram(lum, bins=16, range=(0, 256), density=True)
    probs = hist[hist > 0]
    entropy = float(-np.sum(probs * np.log2(probs)))
    texture_score = float(np.clip((entropy / 4.0) * 90.0, 10.0, 98.0))

    # 5. Inter-channel chroma gradient smoothness
    rg_diff = np.abs(np.diff(arr[:, :, 0] - arr[:, :, 1], axis=1))
    grad_smooth = float(np.clip(np.mean(rg_diff <= 2.0) * 100.0, 10.0, 98.0))

    return {
        "frequencyArtifacts": round(freq_score, 1),
        "textureConsistency": round(texture_score, 1),
        "edgeCoherence": round(edge_score, 1),
        "noiseDistribution": round(noise_score, 1),
        "gradientSmoothness": round(grad_smooth, 1),
    }


def _decode_request_image() -> Image.Image:
    if "image" in request.files:
        raw_bytes = request.files["image"].read()
    else:
        payload = request.get_json(silent=True) or {}
        b64 = payload.get("imageBase64") or ""
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        if not b64:
            raise ValueError("Missing image file or imageBase64 payload.")
        raw_bytes = base64.b64decode(b64)

    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return img


# ------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    effnet_exists = os.path.exists(EFFNET_WEIGHTS_PATH)
    resnet_exists = os.path.exists(RESNET_WEIGHTS_PATH)

    # Pre-warm EfficientNet-B0 if checkpoint is present
    load_error: Optional[str] = None
    if effnet_exists and "EfficientNet-B0" not in LOADED_MODELS:
        try:
            LOADED_MODELS["EfficientNet-B0"] = _load_efficientnet_b0(EFFNET_WEIGHTS_PATH)
        except Exception as exc:
            load_error = str(exc)

    return jsonify({
        "status": "ok",
        "device": str(DEVICE),
        "model_loaded": len(LOADED_MODELS) > 0,
        "weights": {
            "efficientnet_b0": effnet_exists,
            "resnet50": resnet_exists,
        },
        "eval_transforms": {
            "resize": "224x224 (BICUBIC)",
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
        },
        **({"load_error": load_error} if load_error else {}),
    }), 200


@app.route("/predict", methods=["POST"])
@app.route("/api/detect/analyze", methods=["POST"])
def predict():
    preferred_model = "EfficientNet-B0"
    if request.is_json:
        preferred_model = (request.get_json(silent=True) or {}).get("preferredModel", "EfficientNet-B0")
    else:
        preferred_model = request.form.get("preferredModel", "EfficientNet-B0")

    try:
        t_prep0 = time.perf_counter()
        pil_rgb = _decode_request_image()
        tensor = eval_transforms(pil_rgb).unsqueeze(0).to(DEVICE)
        preprocessing_ms = round((time.perf_counter() - t_prep0) * 1000.0, 2)
    except Exception as exc:
        return jsonify({"error": f"Image preprocessing failed: {exc}"}), 400

    try:
        model, active_model_name, class_names = get_model(preferred_model)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())

    real_idx = class_names.index("Real") if "Real" in class_names else 0
    ai_idx = class_names.index("AI-Generated") if "AI-Generated" in class_names else 1

    real_prob = round(float(probs[real_idx].item()) * 100.0, 1)
    ai_prob = round(float(probs[ai_idx].item()) * 100.0, 1)
    classification = class_names[pred_idx] if pred_idx < len(class_names) else ("AI-Generated" if pred_idx == 1 else "Real")
    confidence = round(float(probs[pred_idx].item()) * 100.0, 1)

    cam_heatmap = compute_gradcam(model, active_model_name, tensor, pred_idx)
    indicators = compute_pixel_forensic_indicators(pil_rgb)
    inference_ms = round((time.perf_counter() - t_inf0) * 1000.0, 2)

    return jsonify({
        "classification": classification,
        "confidence": confidence,
        "modelUsed": active_model_name,
        "preprocessingTimeMs": preprocessing_ms,
        "inferenceTimeMs": inference_ms,
        "probabilities": {
            "real": real_prob,
            "aiGenerated": ai_prob,
        },
        "indicators": indicators,
        "camHeatmapData": cam_heatmap,
    }), 200


if __name__ == "__main__":
    print(f"Starting TruthLens Python Inference Server on http://{HOST}:{PORT} (Device: {DEVICE})")
    app.run(host=HOST, port=PORT, debug=False)
