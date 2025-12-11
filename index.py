import streamlit as st
import cv2
import torch
import numpy as np
from ultralytics import YOLO

st.set_page_config(page_title="Vehicle Safety Assist – Live Webcam", layout="wide")
st.title("🚗 Vehicle Safety Assist – Live Webcam (YOLO + Depth + Warnings)")

FRAME_WIDTH  = 416
FRAME_HEIGHT = 416
CONF_THRES   = 0.6

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load models (cached)

@st.cache_resource
def load_models():
    yolo = YOLO("yolov8n.pt")

    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    midas.to(device).eval()

    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform

    return yolo, midas, transform


yolo, midas, transform = load_models()



# 2. Helper functions
def classify_object(label: str) -> str:
    vehicles = {"car", "bus", "truck", "motorcycle", "bicycle", "train"}
    if label == "person":
        return "PERSON"
    elif label in vehicles:
        return "VEHICLE"
    return "OTHER"


def compute_depth(frame_bgr):
    """
    Compute depth + normalized depth + visualization.
    Also auto-detect whether closer objects have higher or lower depth values.
    """
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inp = transform(img_rgb).to(device)

    with torch.no_grad():
        pred = midas(inp)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=frame_bgr.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth = pred.cpu().numpy()
    dmin, dmax = depth.min(), depth.max()
    depth_norm = (depth - dmin) / (dmax - dmin + 1e-6)

    h, w = depth_norm.shape
    top_region    = depth_norm[: int(0.3 * h), :]
    bottom_region = depth_norm[int(0.7 * h):, :]

    top_avg    = float(np.mean(top_region))
    bottom_avg = float(np.mean(bottom_region))

    closer_bigger = bottom_avg > top_avg  # True: bigger depth_norm = closer

    depth_vis = (depth_norm * 255).astype("uint8")
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)

    return depth, depth_norm, depth_vis, closer_bigger


def estimate_distance_level(
    depth_norm,
    x1, y1, x2, y2,
    img_h, img_w,
    category: str,
    closer_bigger: bool
):
    """
    Hybrid distance using:
      - depth at object center (adaptive orientation)
      - bounding-box height (size)
    """
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)

    h, w = depth_norm.shape
    cx = np.clip(cx, 0, w - 1)
    cy = np.clip(cy, 0, h - 1)

    d = float(depth_norm[cy, cx])

    # Convert depth_norm to "closeness" based on orientation
    if closer_bigger:
        depth_score = d          # bigger depth_norm = closer
    else:
        depth_score = 1.0 - d    # smaller depth_norm = closer

    # box size score
    box_h = y2 - y1
    height_ratio = box_h / float(img_h)

    # combine: depth is more important than size
    final_score = depth_score * 0.75 + height_ratio * 0.25

    # Base thresholds
    if final_score > 0.70:
        level = "NEAR"
    elif final_score > 0.45:
        level = "MEDIUM"
    else:
        level = "FAR"

    # For OTHER objects, more conservative
    if category == "OTHER":
        if final_score > 0.80:
            level = "NEAR"
        elif final_score > 0.50:
            level = "MEDIUM"
        else:
            level = "FAR"

    return level, final_score



# 3. Streamlit UI
st.write(
    "Click **Start Camera** to run real-time detection. "
    "Press `Ctrl+C` in the terminal or stop the app to stop the stream."
)

start_button = st.button("▶ Start Camera")

video_col, depth_col = st.columns(2)
video_placeholder = video_col.empty()
depth_placeholder = depth_col.empty()
suggestion_placeholder = st.empty()

if start_button:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ Could not open webcam. Check camera permissions or close other apps using the camera.")
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        suggestion_placeholder.info("Camera started. Analysing frames...")

        # Simple loop: run for some frames; stop the app to exit
        while True:
            ret, frame = cap.read()
            if not ret:
                suggestion_placeholder.error("Failed to read frame from webcam.")
                break

            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            img_h, img_w, _ = frame.shape

            # Depth + orientation
            depth, depth_norm, depth_vis, closer_bigger = compute_depth(frame)

            # YOLO detection
            results = yolo(frame, imgsz=FRAME_WIDTH, verbose=False)
            display = frame.copy()

            warning_active = False
            warning_objects = []

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    if conf < CONF_THRES:
                        continue

                    cls_id   = int(box.cls[0])
                    cls_name = yolo.names[cls_id]
                    category = classify_object(cls_name)

                    level, score = estimate_distance_level(
                        depth_norm,
                        x1, y1, x2, y2,
                        img_h, img_w,
                        category,
                        closer_bigger
                    )

                    if level == "NEAR" and category in ["PERSON", "VEHICLE"]:
                        warning_active = True
                        warning_objects.append(f"{category} ({cls_name})")

                    if level == "NEAR":
                        color = (0, 0, 255)
                    elif level == "MEDIUM":
                        color = (0, 255, 255)
                    else:
                        color = (0, 255, 0)

                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    label_text = f"{category}|{cls_name} {level}"
                    cv2.putText(
                        display,
                        label_text,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2
                    )

            # Suggestion banner text
            if warning_active:
                suggestion_placeholder.warning(
                    "⚠ WARNING: Vehicle/Pedestrian too close! -> " + ", ".join(warning_objects)
                )
            else:
                suggestion_placeholder.success("✅ Safe distance. Monitoring...")

            # Show frames in Streamlit
            video_placeholder.image(
                cv2.cvtColor(display, cv2.COLOR_BGR2RGB),
                channels="RGB",
                caption="Realtime Detection + Proximity Warning",
                use_container_width=True,
            )

            depth_placeholder.image(
                cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB),
                channels="RGB",
                caption="Depth Map (visual only)",
                use_container_width=True,
            )

            # Tiny break so Streamlit can refresh UI
            if not st.session_state.get("keep_running", True):
                break

        cap.release()
        suggestion_placeholder.info("Camera stopped.")

