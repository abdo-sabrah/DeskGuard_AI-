import io
import tempfile
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DeskGuard AI",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# CUSTOM CSS
# ==========================================

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background-color: #0b1120; color: #e5e7eb; }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }
    [data-testid="stSidebar"] * { color: #e5e7eb; }

    .hero {
        background: linear-gradient(120deg, #10243e, #123d5a, #075985);
        padding: 32px;
        border-radius: 18px;
        border: 1px solid #164e63;
        margin-bottom: 25px;
    }
    .hero h1 { color: #ffffff; font-size: 34px; font-weight: 800; margin-bottom: 8px; }
    .hero p { color: #cbd5e1; font-size: 15px; margin-bottom: 0; }

    .section-title {
        color: #f8fafc;
        font-size: 21px;
        font-weight: 700;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    .info-panel {
        background: #172235;
        border: 1px solid #293b54;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 15px;
    }
    .info-panel h3 { color: #f8fafc; font-size: 17px; margin-bottom: 10px; }
    .info-panel p { color: #94a3b8; font-size: 13px; }

    .stButton > button {
        background: linear-gradient(90deg, #0891b2, #06b6d4);
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 20px;
        font-weight: 700;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #0e7490, #0891b2);
        color: white;
        border: none;
    }

    [data-testid="stMetric"] {
        background: #172235;
        border: 1px solid #293b54;
        border-radius: 12px;
        padding: 15px;
    }
    [data-testid="stMetricLabel"] { color: #94a3b8; }
    [data-testid="stMetricValue"] { color: #22d3ee; }

    .stTabs [data-baseweb="tab"] { color: #cbd5e1; }
    .stTabs [aria-selected="true"] { color: #22d3ee !important; }

    .footer { text-align: center; color: #64748b; font-size: 12px; padding: 25px 0 10px 0; }
    hr { border-color: #293b54; }
</style>
"""


def html(markup: str) -> None:
    """Render HTML safely. dedent() prevents Markdown from treating
    indented HTML as a code block."""
    st.markdown(textwrap.dedent(markup).strip(), unsafe_allow_html=True)


def section(title: str) -> None:
    html(f'<div class="section-title">{title}</div>')


html(CUSTOM_CSS)


# ==========================================
# MODEL
# ==========================================

MODEL_PATH = Path("models/DeskGuard_best.pt")

ICONS = {
    "chair": "🪑", "desk": "🗄️", "keyboard": "⌨️", "laptop": "💻",
    "mouse": "🖱️", "person": "👤", "tv": "📺", "phone": "📱",
    "mobile phone": "📱", "wallet": "👛", "id_card": "🪪",
    "headphones": "🎧", "earphones": "🎧", "bottle": "🍼", "book": "📘",
}


def get_icon(class_name: str) -> str:
    return ICONS.get(class_name.lower(), "📦")


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str) -> YOLO:
    return YOLO(path)


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model = load_model(str(MODEL_PATH))
CLASS_NAMES = [str(n) for n in model.names.values()]


# ==========================================
# SESSION STATE
# ==========================================

DEFAULT_STATE = {
    "analysis_history": [],
    "dashboard_result": None,
    "image_result": None,
    "video_result": None,
    "baseline": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# HELPERS
# ==========================================

def load_image(uploaded_file) -> Image.Image:
    """Read the upload from its bytes (safe to call repeatedly) and fix
    phone-photo rotation."""
    image = Image.open(io.BytesIO(uploaded_file.getvalue()))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def run_detection(image: Image.Image, conf: float, iou: float):
    """Run YOLO on one image. Returns (annotated PIL image, detections)."""
    result = model.predict(
        source=image, conf=conf, iou=iou, imgsz=640, verbose=False
    )[0]

    annotated = Image.fromarray(np.ascontiguousarray(result.plot()[:, :, ::-1]))

    detections = []
    if result.boxes is not None and len(result.boxes) > 0:
        for cls_id, score in zip(result.boxes.cls.tolist(),
                                 result.boxes.conf.tolist()):
            detections.append({
                "Class": str(model.names[int(cls_id)]),
                "Confidence": float(score),
            })
    return annotated, detections


def get_detection_statistics(detections: list) -> dict:
    counts = Counter(d["Class"].strip().lower() for d in detections)
    total = len(detections)
    avg_conf = (
        float(np.mean([d["Confidence"] for d in detections])) * 100
        if total else 0.0
    )
    return {
        "counts": counts,
        "total": total,
        "people": counts.get("person", 0),
        "average_confidence": avg_conf,
    }


def detections_dataframe(detections: list) -> pd.DataFrame:
    df = pd.DataFrame(detections)
    df["Confidence"] = (df["Confidence"] * 100).round(2).astype(str) + "%"
    return df


def analyze_image(uploaded_file, conf: float, iou: float) -> dict:
    original = load_image(uploaded_file)
    annotated, detections = run_detection(original, conf, iou)
    return {
        "original": original,
        "annotated": annotated,
        "detections": detections,
        "filename": uploaded_file.name,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def save_analysis(source: str, filename: str, detections: list) -> None:
    stats = get_detection_statistics(detections)
    st.session_state.analysis_history.insert(0, {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Source": source,
        "File": filename,
        "Objects": stats["total"],
        "People": stats["people"],
    })
    st.session_state.analysis_history = st.session_state.analysis_history[:10]


# ==========================================
# SHARED UI BLOCKS
# ==========================================

def render_results(result: dict, key: str) -> dict:
    """Metrics, before/after images, categories, details and download."""
    detections = result["detections"]
    stats = get_detection_statistics(detections)

    st.markdown("---")
    section("Analysis Overview")
    st.caption(f"{result['filename']}  •  analyzed {result['time']}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Objects", stats["total"])
    m2.metric("People Detected", stats["people"])
    m3.metric("Object Categories", len(stats["counts"]))
    m4.metric("Average Confidence", f'{stats["average_confidence"]:.1f}%')

    section("Detection Results")
    left, right = st.columns(2)
    with left:
        st.markdown("**Original Image**")
        st.image(result["original"], width="stretch")
    with right:
        st.markdown("**Detected Objects**")
        st.image(result["annotated"], width="stretch")

    st.markdown("---")
    st.markdown("### Object Categories")

    columns = st.columns(4)
    for i, class_name in enumerate(CLASS_NAMES):
        with columns[i % 4]:
            with st.container(border=True):
                st.markdown(f"### {get_icon(class_name)}")
                st.markdown(f"**{class_name.title()}**")
                st.metric("Detected", stats["counts"].get(class_name.lower(), 0))

    if stats["counts"]:
        st.markdown("### Objects per Class")
        st.bar_chart(pd.Series(dict(stats["counts"]), name="Count"))

    st.markdown("---")
    st.markdown("### Detection Details")
    if detections:
        st.dataframe(detections_dataframe(detections),
                     width="stretch", hide_index=True)
    else:
        st.info("No objects were detected. Try lowering the confidence threshold.")

    st.download_button(
        "⬇️ Download Annotated Image",
        data=to_png_bytes(result["annotated"]),
        file_name=f"deskguard_{key}.png",
        mime="image/png",
        key=f"download_{key}",
    )
    return stats


def render_baseline_check(current_counts: Counter) -> None:
    """Compare the current scan against a saved 'what belongs on my desk'
    baseline and raise alerts."""
    st.markdown("---")
    section("Desk Security Check")

    b1, b2 = st.columns(2)
    if b1.button("📌 Set this scan as baseline", key="set_baseline"):
        st.session_state.baseline = dict(current_counts)
        st.toast("Baseline saved")
    if b2.button("🗑️ Clear baseline", key="clear_baseline"):
        st.session_state.baseline = None

    baseline = st.session_state.baseline
    if baseline is None:
        st.info("Set a baseline from a scan of your desk as it should look. "
                "Later scans will be compared against it.")
        return

    st.caption("Baseline: " + ", ".join(f"{n} × {c}" for c, n in baseline.items()))

    missing = Counter(baseline) - Counter(current_counts)
    new = Counter(current_counts) - Counter(baseline)

    if not missing and not new:
        st.success("✅ Desk matches the baseline. Nothing missing, nothing new.")
    for item, n in missing.items():
        st.error(f"🚨 Missing: {n} × {item}")
    for item, n in new.items():
        st.warning(f"⚠️ New object: {n} × {item}")


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("## 🖥️ DeskGuard AI")
    st.caption("Intelligent Workstation Monitoring")
    st.markdown("---")

    selected_page = st.radio(
        "NAVIGATION", ["Dashboard", "Image Detection", "Video Detection"]
    )

    st.markdown("---")
    st.markdown("### Detection Settings")
    confidence = st.slider("Confidence Threshold", 0.05, 1.0, 0.25, 0.05)
    iou_threshold = st.slider("IoU Threshold", 0.1, 0.9, 0.45, 0.05,
                              help="Higher values keep more overlapping boxes.")

    st.markdown("---")
    st.markdown("### Model Information")
    st.caption(f"File: {MODEL_PATH.name}")
    st.caption(f"{len(CLASS_NAMES)} classes: " + ", ".join(CLASS_NAMES))

    st.markdown("---")
    st.caption("DeskGuard AI  •  Computer Vision Project")


# ==========================================
# HEADER
# ==========================================

html("""
<div class="hero">
    <h1>DeskGuard AI</h1>
    <p>Intelligent Workstation Monitoring Using Computer Vision.
    Detect and analyze workstation objects with AI.</p>
</div>
""")


# ==========================================
# PAGES
# ==========================================

def page_dashboard() -> None:
    section("Workstation Dashboard")
    st.write("Upload a workstation image to analyze its contents "
             "and check it against your baseline.")

    uploaded = st.file_uploader("Upload workstation image",
                                type=["jpg", "jpeg", "png"],
                                key="dashboard_upload")

    if uploaded is not None and st.button("🔍 Analyze Workstation",
                                          key="dashboard_analyze"):
        with st.spinner("Analyzing workstation image..."):
            result = analyze_image(uploaded, confidence, iou_threshold)
        st.session_state.dashboard_result = result
        save_analysis("Dashboard", result["filename"], result["detections"])

    result = st.session_state.dashboard_result
    if result is not None:
        stats = render_results(result, key="dashboard")
        render_baseline_check(stats["counts"])
    else:
        st.markdown("---")
        st.info("Upload a workstation image and click 'Analyze Workstation' "
                "to see the detection results.")

    st.markdown("---")
    section("Recent Activity")
    if st.session_state.analysis_history:
        st.dataframe(pd.DataFrame(st.session_state.analysis_history),
                     width="stretch", hide_index=True)
    else:
        st.caption("No analysis activity yet.")


def page_image() -> None:
    section("Image Detection")
    st.write("Upload an image to detect workstation objects "
             "using the trained YOLO model.")

    uploaded = st.file_uploader("Choose an image",
                                type=["jpg", "jpeg", "png"],
                                key="image_detection_upload")

    if uploaded is not None:
        if st.session_state.image_result is None:
            st.markdown("### Uploaded Image")
            st.image(load_image(uploaded), width="stretch")

        if st.button("🚀 Run Image Detection", key="image_run"):
            with st.spinner("Running object detection..."):
                result = analyze_image(uploaded, confidence, iou_threshold)
            st.session_state.image_result = result
            save_analysis("Image", result["filename"], result["detections"])
            st.success("Image detection completed!")

    # Result is read from session state, so it survives reruns
    # (e.g. clicking the download button).
    if st.session_state.image_result is not None:
        render_results(st.session_state.image_result, key="image")


def page_video() -> None:
    section("Video Detection")
    st.write("Upload a workstation video. DeskGuard analyzes frames and "
             "tracks how many objects and people appear over time.")

    uploaded = st.file_uploader("Choose a video",
                                type=["mp4", "avi", "mov", "mkv"],
                                key="video_upload")

    frame_step = st.slider(
        "Analyze every Nth frame", 1, 30, 5,
        help="Higher = faster processing, lower = more detail.",
    )

    if uploaded is not None and st.button("🎬 Run Video Detection",
                                          key="video_run"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        progress = st.progress(0.0, text="Starting...")
        preview = st.empty()
        rows, frame_idx = [], 0

        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % frame_step == 0:
                    result = model.predict(
                        source=frame, conf=confidence, iou=iou_threshold,
                        imgsz=640, verbose=False,
                    )[0]

                    names = [str(model.names[int(c)]).lower()
                             for c in result.boxes.cls.tolist()]
                    counts = Counter(names)

                    rows.append({
                        "Frame": frame_idx,
                        "Time (s)": round(frame_idx / fps, 2),
                        "Objects": len(names),
                        "People": counts.get("person", 0),
                        **counts,
                    })

                    preview.image(
                        np.ascontiguousarray(result.plot()[:, :, ::-1]),
                        caption=f"Frame {frame_idx}",
                        width="stretch",
                    )

                frame_idx += 1
                progress.progress(
                    min(frame_idx / total_frames, 1.0),
                    text=f"Processing frame {frame_idx} of {total_frames}",
                )
        finally:
            cap.release()
            Path(tmp_path).unlink(missing_ok=True)

        progress.empty()

        if rows:
            st.session_state.video_result = {
                "df": pd.DataFrame(rows).fillna(0),
                "filename": uploaded.name,
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_analysis("Video", uploaded.name, [])
            st.success("Video analysis completed!")
        else:
            st.warning("No frames could be read from this video.")

    result = st.session_state.video_result
    if result is not None:
        df = result["df"]

        st.markdown("---")
        section("Video Summary")
        st.caption(f"{result['filename']}  •  analyzed {result['time']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Frames Analyzed", len(df))
        m2.metric("Peak People", int(df["People"].max()))
        m3.metric("Peak Objects", int(df["Objects"].max()))
        m4.metric("Avg Objects / Frame", f'{df["Objects"].mean():.1f}')

        st.markdown("### Objects Over Time")
        st.line_chart(df.set_index("Time (s)")[["Objects", "People"]])

        st.markdown("### Frame-by-Frame Results")
        st.dataframe(df, width="stretch", hide_index=True)

        st.download_button(
            "⬇️ Download Results (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="deskguard_video_results.csv",
            mime="text/csv",
            key="download_video_csv",
        )


if selected_page == "Dashboard":
    page_dashboard()
elif selected_page == "Image Detection":
    page_image()
else:
    page_video()


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")
html("""
<div class="footer">
    DeskGuard AI | Intelligent Workstation Monitoring
    <br>
    Powered by YOLO and Streamlit
</div>
""")