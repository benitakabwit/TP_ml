import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO

# Le modèle doit être dans le même dossier que ce fichier app.py
model = YOLO("best.pt")
MODEL_NAMES = model.names if isinstance(model.names, dict) else {i: name for i, name in enumerate(model.names)}
KNOWN_LABELS = {str(name) for name in MODEL_NAMES.values()}

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

:root {
    --bg-soft: #f4f7f6;
    --panel: #ffffff;
    --ink: #132a2d;
    --accent: #0f766e;
    --accent-2: #d97706;
}

.gradio-container {
    font-family: 'Space Grotesk', sans-serif;
    color: var(--ink);
    background:
      radial-gradient(circle at 0% 0%, #e8f4f1 0%, transparent 35%),
      radial-gradient(circle at 100% 100%, #fff3d8 0%, transparent 30%),
      var(--bg-soft);
}

.app-shell {
    max-width: 1240px;
    margin: 0 auto;
}

.hero {
    background: linear-gradient(135deg, #0f766e 0%, #115e59 45%, #134e4a 100%);
    color: white;
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 14px 40px rgba(10, 40, 40, 0.25);
}

.hint {
    margin-top: 10px;
    color: #dbf5f2;
    font-size: 0.95rem;
}

.panel {
    border: 1px solid #d9e4e2;
    border-radius: 14px;
    padding: 14px;
    background: var(--panel);
    box-shadow: 0 8px 24px rgba(16, 42, 46, 0.06);
}

.sub-title {
    font-weight: 700;
    margin: 2px 0 10px 2px;
    font-size: 1.03rem;
}

.status-chip {
    border: 1px solid #d2dfdd;
    border-radius: 999px;
    padding: 8px 12px;
    background: #f8fbfa;
    font-size: 0.92rem;
    display: inline-block;
    margin: 0 8px 8px 0;
}

.image-frame {
    border: 1px solid #d5dfde;
    border-radius: 14px;
    overflow: hidden;
}

.image-frame img {
    object-fit: contain;
}

.footer-note {
    opacity: 0.8;
    font-size: 0.9rem;
    margin-top: 8px;
}

@media (max-width: 860px) {
    .hero { padding: 14px 14px; border-radius: 14px; }
    .panel { padding: 10px; }
}
"""

def preprocess_image(image: np.ndarray) -> np.ndarray:
    if image is None:
        return None

    # Ensure a 3-channel RGB image before inference.
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    # Resize very large images to keep inference responsive.
    h, w = image.shape[:2]
    max_side = max(h, w)
    if max_side > 1280:
        scale = 1280 / max_side
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    return image


def resize_for_display(image: np.ndarray, max_width: int = 1200, max_height: int = 760) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale < 1.0:
        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def _infer_detections(image: np.ndarray, conf: float, imgsz: int):
    result = model(image, conf=conf, imgsz=imgsz, verbose=False)[0]
    detections = []
    boxes = result.boxes
    if boxes is None:
        return detections

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append(
            {
                "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "conf": float(box.conf.item()),
                "label": str(result.names.get(int(box.cls.item()), int(box.cls.item()))),
            }
        )
    return detections


def _iou(a_xyxy, b_xyxy):
    ax1, ay1, ax2, ay2 = a_xyxy
    bx1, by1, bx2, by2 = b_xyxy

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _nms_by_label(detections, iou_thr=0.45):
    detections = sorted(detections, key=lambda d: d["conf"], reverse=True)
    kept = []

    for det in detections:
        should_keep = True
        for k in kept:
            if k["label"] == det["label"] and _iou(k["xyxy"], det["xyxy"]) > iou_thr:
                should_keep = False
                break
        if should_keep:
            kept.append(det)

    return kept


def _tile_starts(length: int, tile: int, stride: int):
    starts = [0]
    pos = 0
    while pos + tile < length:
        pos += stride
        starts.append(min(pos, max(0, length - tile)))
        if starts[-1] == max(0, length - tile):
            break
    return sorted(set(starts))


def detect_faces(image: np.ndarray, distant_mode: bool):
    detections = _infer_detections(image, conf=0.12, imgsz=1280)
    if not distant_mode:
        return _nms_by_label(detections)

    h, w = image.shape[:2]
    tile_w = min(960, w)
    tile_h = min(960, h)
    stride_w = max(256, int(tile_w * 0.75))
    stride_h = max(256, int(tile_h * 0.75))

    for y0 in _tile_starts(h, tile_h, stride_h):
        for x0 in _tile_starts(w, tile_w, stride_w):
            tile = image[y0:y0 + tile_h, x0:x0 + tile_w]
            tile_dets = _infer_detections(tile, conf=0.08, imgsz=960)
            for det in tile_dets:
                x1, y1, x2, y2 = det["xyxy"]
                det["xyxy"] = [x1 + x0, y1 + y0, x2 + x0, y2 + y0]
                detections.append(det)

    return _nms_by_label(detections)


def draw_and_summarize(image_bgr: np.ndarray, detections, min_conf: float, show_unknown: bool):
    if not detections:
        return image_bgr, "Aucun visage/personne détecté(e)."

    counts = {}
    best_conf = {}
    rejected_counts = {}
    rejected_best_conf = {}
    unknown_count = 0

    for det in detections:
        conf = det["conf"]
        label = det["label"]
        known_and_confident = (label in KNOWN_LABELS) and (conf >= min_conf)

        if (label in KNOWN_LABELS) and (conf < min_conf):
            rejected_counts[label] = rejected_counts.get(label, 0) + 1
            rejected_best_conf[label] = max(rejected_best_conf.get(label, 0.0), conf)

        if not known_and_confident and not show_unknown:
            continue

        x1, y1, x2, y2 = map(int, det["xyxy"])
        if known_and_confident:
            display_label = f"{label} ({conf:.2f})"
            color = (60, 190, 95)
            counts[label] = counts.get(label, 0) + 1
            best_conf[label] = max(best_conf.get(label, 0.0), conf)
        else:
            display_label = f"Inconnu ({conf:.2f})"
            color = (0, 165, 255)
            unknown_count += 1

        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 3)

        # Improve readability of names by adapting font size to face box size.
        box_h = max(1, y2 - y1)
        font_scale = max(0.75, min(1.25, box_h / 140.0))
        font_thickness = max(2, int(font_scale * 2))
        (tw, th), baseline = cv2.getTextSize(display_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

        text_x = max(4, x1)
        text_y = max(th + 8, y1 - 10)

        bg_x1 = text_x - 6
        bg_y1 = text_y - th - 6
        bg_x2 = text_x + tw + 6
        bg_y2 = text_y + baseline + 4

        cv2.rectangle(image_bgr, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(
            image_bgr,
            display_label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    lines = [
        "Personnes reconnues (déjà entraînées):"
    ]
    if counts:
        for label in sorted(counts):
            lines.append(f"- {label}: {counts[label]} détection(s), confiance max {best_conf[label]:.2f}")
    else:
        lines.append("- Aucune personne connue reconnue.")

    if show_unknown and unknown_count > 0:
        lines.append(f"- Inconnu: {unknown_count} détection(s)")

    if rejected_counts:
        lines.append("")
        lines.append("Détections rejetées (confiance < seuil):")
        for label in sorted(rejected_counts):
            lines.append(f"- {label}: {rejected_counts[label]} rejet(s), confiance max {rejected_best_conf[label]:.2f}")

    lines.append("")
    lines.append("Classes connues du modèle: " + ", ".join(sorted(KNOWN_LABELS)))
    return image_bgr, "\n".join(lines)


def build_status_html(detections, min_conf: float):
    total = len(detections)
    known = 0
    unknown = 0
    for det in detections:
        if det["label"] in KNOWN_LABELS and det["conf"] >= min_conf:
            known += 1
        else:
            unknown += 1

    return (
        f"<span class='status-chip'><b>Detections totales:</b> {total}</span>"
        f"<span class='status-chip'><b>Connues:</b> {known}</span>"
        f"<span class='status-chip'><b>Inconnues/Rejetees:</b> {unknown}</span>"
        f"<span class='status-chip'><b>Seuil:</b> {min_conf:.2f}</span>"
    )


def predict_image(image, min_conf, show_unknown, distant_mode):
    image = preprocess_image(image)
    if image is None:
        return None, "Aucune image recue.", ""

    detections = detect_faces(image, distant_mode=distant_mode)

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    annotated_bgr, summary = draw_and_summarize(image_bgr, detections, min_conf, show_unknown)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    annotated_rgb = resize_for_display(annotated_rgb)
    status_html = build_status_html(detections, min_conf)
    return annotated_rgb, summary, status_html


with gr.Blocks(css=CUSTOM_CSS, title="Reconnaissance Faciale - TP Machine Learning") as interface:
    with gr.Column(elem_classes="app-shell"):
        gr.Markdown(
            """
            <div class='hero'>
              <h1>Application Professionnelle de Reconnaissance Faciale</h1>
              <p>Analyse multi-personnes: detection des visages puis reconnaissance des classes entraînees.</p>
              <div class='hint'>Workflow: charger/capturer une image, ajuster les options, puis analyser.</div>
            </div>
            """
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=1, elem_classes="panel"):
                gr.Markdown("<div class='sub-title'>1) Entree image</div>")
                input_image = gr.Image(
                    sources=["upload", "webcam"],
                    type="numpy",
                    label="Photo / Camera",
                    height=520,
                    elem_classes="image-frame"
                )

            with gr.Column(scale=1, elem_classes="panel"):
                gr.Markdown("<div class='sub-title'>2) Resultat visuel</div>")
                output_image = gr.Image(type="numpy", label="Image analysee", height=520, elem_classes="image-frame")

        with gr.Row(equal_height=True):
            with gr.Column(scale=1, elem_classes="panel"):
                gr.Markdown("<div class='sub-title'>3) Parametres d'analyse</div>")
                min_conf = gr.Slider(
                    minimum=0.20,
                    maximum=0.95,
                    value=0.55,
                    step=0.01,
                    label="Seuil de reconnaissance (confiance)"
                )
                show_unknown = gr.Checkbox(
                    value=False,
                    label="Afficher les visages inconnus"
                )
                distant_mode = gr.Checkbox(
                    value=True,
                    label="Mode visages lointains (plus lent, plus precis)"
                )

                with gr.Row():
                    analyze_btn = gr.Button("Analyser l'image", variant="primary")
                    clear_btn = gr.Button("Reinitialiser", variant="secondary")

                status_html = gr.HTML()
                gr.Markdown("<div class='footer-note'>Astuce: baissez le seuil (0.30-0.45) pour les photos de groupe lointaines.</div>")

            with gr.Column(scale=1, elem_classes="panel"):
                gr.Markdown("<div class='sub-title'>4) Rapport automatique</div>")
                output_text = gr.Textbox(label="Resume de classification", lines=14)

        analyze_btn.click(
            fn=predict_image,
            inputs=[input_image, min_conf, show_unknown, distant_mode],
            outputs=[output_image, output_text, status_html]
        )

        clear_btn.click(
            fn=lambda: (None, "", ""),
            inputs=None,
            outputs=[output_image, output_text, status_html]
        )

if __name__ == "__main__":
    # Lancement du serveur web local
    interface.launch()