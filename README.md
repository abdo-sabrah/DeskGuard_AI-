# DeskGuard AI 🖥️
### Intelligent Workstation Monitoring Using Computer Vision

**DeskGuard AI** is an AI-powered workstation monitoring project that uses computer vision and YOLO-based object detection to identify and analyze objects in workstation environments.

The project combines dataset preparation, model development, experimental evaluation, and an interactive Streamlit application into one complete AI engineering workflow.

## 🚀 Project Overview

The main objective of DeskGuard AI is to explore how computer vision can be applied to workstation environments through object detection.

The project follows an iterative development approach: starting with initial model experiments, identifying limitations, improving the experimental methodology, and integrating the detection model into an interactive web application.

## ✨ Application Features

- **Object Detection:** Identify workstation objects using a trained YOLO model.
- **Image Analysis:** Upload workstation images and visualize predictions.
- **Confidence Threshold:** Adjust the minimum confidence required for detections.
- **Detection Statistics:** Display object counts and confidence information.
- **Annotated Images:** Visualize bounding boxes and download detection results.
- **Interactive Dashboard:** Explore detection results through a Streamlit interface.
- **Video Detection:** Planned extension for video-based workstation analysis.

## 🧠 Detection Categories

The application is configured to recognize seven object classes:

| Class ID | Category |
|---|---|
| 0 | Chair |
| 1 | Desk |
| 2 | Keyboard |
| 3 | Laptop |
| 4 | Mouse |
| 5 | Person |
| 6 | TV |

## 🔬 Our Model Development Journey

The development process was divided into two major stages, documented in two separate Jupyter Notebooks.

### Notebook 1 — Initial Model Development

The first notebook focused on establishing the initial object detection pipeline and exploring different training approaches.

Main activities included:

- Exploring the USTHB dataset and its seven object classes.
- Training a YOLOv8s model using the USTHB dataset.
- Inspecting and cleaning Office dataset annotations, including removing unwanted classes.
- Establishing an Office COCO-pretrained baseline.
- Experimenting with USTHB-based transfer initialization.
- Comparing precision, recall, mAP@50, and mAP@50–95.
- Investigating differences between validation and test performance.

**Outcome:** Established the initial training and evaluation workflow and identified areas requiring stronger experimental controls and dataset validation.

### Notebook 2 — Improved Experimental Methodology

The second notebook focused on making the experiments more systematic, reliable, and reproducible.

Key improvements included:

- **Multiple Random Seeds:** Repeated experiments using three random seeds to evaluate consistency.
- **Consistent Class Mapping:** Standardized class remapping across experiments.
- **Data Leakage Auditing:** Added near-duplicate detection and data-leakage checks.
- **Clean-Test Evaluation:** Improved evaluation using a clean test set.
- **Statistical Comparison:** Compared results using mean and standard deviation rather than relying on a single run.
- **Model Selection:** Used validation performance for model selection.
- **Ensemble Experiment:** Investigated Weighted Boxes Fusion (WBF) as an additional experiment.

**Outcome:** Introduced a more systematic experimental methodology and a stronger basis for comparing object detection approaches.

## Application Screenshots

### 1. Dashboard

The DeskGuard AI dashboard interface, showing the application's monitoring overview.

![Dashboard - View 1](assets/screenshots/dashboard/dashboard_1.png)

![Dashboard - View 2](assets/screenshots/dashboard/dashboard_2.png)

![Dashboard - View 3](assets/screenshots/dashboard/dashboard_3.png)

### 2. Image Detection

Example of object detection on an uploaded image, with detected objects and bounding boxes displayed.

![Image Detection](assets/screenshots/image_detection/image_detection.png)

### 3. Video Detection

Examples of object detection during video processing.

![Video Detection - Example 1](assets/screenshots/video_detection/video_detection_1.png)

![Video Detection - Example 2](assets/screenshots/video_detection/video_detection_2.png)

## 🛠️ Technologies and Tools

- Python
- YOLOv8
- Ultralytics
- PyTorch
- OpenCV
- Streamlit
- NumPy
- Pandas
- Jupyter Notebook

## 📁 Repository Structure

```text
deskguard_ai/
│
├── app.py
├── requirements.txt
├── packages.txt
├── README.md
│
├── models/
│   └── DeskGuard_best.pt
│
├── notebooks/
│   ├── 01_initial_model_development.ipynb
│   └── 02_improved_experimental_methodology.ipynb
│
└── assets/
    └── screenshots/
        ├── dashboard.png
        ├── image_detection.png
        └── detection_results.png
```

## ⚙️ Installation and Local Execution

### 1. Clone the repository

```bash
git clone https://github.com/abdo-sabrah/deskguard_ai-.git
cd deskguard_ai-
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud**.

Deployment configuration:

- `app.py` — Main application entry point.
- `requirements.txt` — Python dependencies.
- `packages.txt` — Required Linux system packages.
- `models/DeskGuard_best.pt` — Trained YOLO model checkpoint.

## 🔮 Future Improvements

- Complete video detection and analysis.
- Integrate object tracking across video frames.
- Explore workstation activity analytics.
- Improve detection performance and generalization.
- Expand supported object categories.
- Enhance dashboard reporting and visualization.

## 👨‍💻 Author

**Abdullah Abdelhakeem Sabrah**

**AI Engineer | Computer Vision | Deep Learning**

GitHub: [@abdo-sabrah](https://github.com/abdo-sabrah)

## 📄 Project Purpose

This project demonstrates practical AI engineering skills across computer vision, deep learning, dataset preparation, experimental evaluation, application development, and deployment.
