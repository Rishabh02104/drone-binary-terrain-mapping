# Roadmap | Drone road detection and measurement

[Open the measurement demo](https://roadmap-road-measurement.vercel.app/) · [Browser source](web/) · [Streamlit app](app.py)

The aerial imagery did not support reliable 3D reconstruction, so I focused on a measurable question: how much of a frame is road? The browser demo compares campus DJI 0681 with its dataset annotation. It counts white pixels and converts them to estimated area when a scale is supplied. The annotation includes rooftop pixels, a useful example of how false positives affect measurements.

The Vercel demo uses a fixed dataset pair, not inference. For uploads, trained models and GIS tools use the Python setup below. Model weights are not included. To run just the demo, use `cd web`, `npm ci`, then `npm run dev`.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:FF6B35,100:080808&height=180&section=header&text=DRONE%20MAPPING&fontSize=50&fontColor=FF6B35&fontAlignY=55&animation=fadeIn&desc=TERRAIN+MAPPING++INFRASTRUCTURE+ANALYSIS+PIPELINE&descSize=11&descAlignY=78&descColor=ffffff" />

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Space+Mono&size=18&duration=3000&pause=800&color=FF6B35&center=true&vCenter=true&width=600&lines=UAV+Aerial+Imagery+Segmentation;Dual+Engines:+U-Net+%26+Patch-CNN;Euclidean+Distance+Transform+Widths;GeoJSON+GIS+Spatial+Projection" alt="Typing SVG" />
</p>

<img src="https://komarev.com/ghpvc/?username=Rishabh02104-dronemapping&color=FF6B35&style=for-the-badge&label=SPATIAL+ACCESS" />
<img src="https://img.shields.io/badge/STATUS-COMPLETE-00ff41?style=for-the-badge&logo=statuspage&logoColor=black" />
<img src="https://img.shields.io/badge/VERSION-v1.0.0-00E5FF?style=for-the-badge&logo=semver&logoColor=white" />

<br/><br/>

<a href="https://github.com/Rishabh02104/drone-binary-terrain-mapping"><img src="https://img.shields.io/badge/🌐_REPOSITORY-000000?style=for-the-badge&logo=github&logoColor=FF6B35" /></a>

</div>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11e8-908a-139a6edaec5c.gif" />

---

## ⚙️ SYSTEM SPECIFICATIONS

**Drone-Based Terrain Mapping & Infrastructure Analysis Pipeline** is an advanced drone-based aerial imaging pipeline designed to segment, classify, and mathematically analyze road networks and land coverage from high-resolution UAV imagery. Features dual architectures (**Patch-CNN** for land coverage and **U-Net** for semantic segmentation), dynamic metric estimation (curved skeleton lengths and local width profiles), a live **Streamlit** dashboard with interactive manual mask annotators, and geoprojected **GIS / GeoJSON** exporters.

<div align="center">

| PARAMETER | DESCRIPTION / VALUE |
|:---|:---|
| 🛸 **SYSTEM TYPE** | Computer Vision Terrain Mapping & Infrastructure Analysis Pipeline |
| 🧠 **NEURAL CORES** | U-Net Semantic Segmentation Core + Patch-based CNN Classifier |
| 📐 **ANALYTICS ENGINE** | Topological skeletonization + Euclidean Distance Transform road width |
| 💻 **WORK AREA** | Streamlit interactive web dashboard + Manual canvas labeling annotator |
| 🗺️ **GIS INTEGRATION** | Dynamic geographic geo-projection (GPS heading/pitch calibration) |
| 📊 **LAND CATEGORIES** | 9-category terrain classifications mapping |

</div>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11e8-908a-139a6edaec5c.gif" />

---

## 🛠️ SUBSYSTEM TECHNOLOGY MATRIX

<div align="center">

**`[ PYTHON CORE ]`**

<img src="https://skillicons.dev/icons?i=python&theme=dark" />

**`[ COMPUTER VISION & MACHINE LEARNING ]`**

<img src="https://skillicons.dev/icons?i=pytorch,opencv&theme=dark" />
<br/>
<img src="https://img.shields.io/badge/Scikit--Image-888888?style=for-the-badge" />
<img src="https://img.shields.io/badge/Numpy-013243?style=for-the-badge&logo=numpy&logoColor=white" />

**`[ WORKSPACE & DATA ]`**

<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
<img src="https://img.shields.io/badge/GeoJSON-00C7B7?style=for-the-badge&logo=geojson&logoColor=white" />

</div>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11e8-908a-139a6edaec5c.gif" />

---

## 📐 MATHEMATICAL FORMULATION

### 1. Geometric Spatial Projection
Ground distance representation per pixel is calculated using the drone's altitude and the camera's field of view (FOV):

$$\text{Ground Footprint Width } (W_{\text{ground}}) = 2 \times H \times \tan\left(\frac{\text{FOV}_{\text{horizontal}}}{2}\right)$$

$$\text{Meters Per Pixel Scale } (S) = \frac{W_{\text{ground}}}{W_{\text{image}}}$$

Where:
*   $H$ is the drone's flight altitude above ground level (e.g., $80\text{ m}$).
*   $\text{FOV}$ is the horizontal camera Field of View (e.g., $84^\circ$).
*   $W_{\text{image}}$ is the image width in pixels.

The altitude calculation assumes a downward-facing camera and flat ground. The default flight parameters are examples, not measured telemetry. Satellite maps use the supplied meters per pixel. Known-width calibration is optional and makes the resulting width dependent on that reference.

Road length sums connected skeleton edges, not gaps between roads. Each branch or loop exports as its own GeoJSON LineString. Area counts foreground pixels after mask cleanup, multiplied by the square of the scale. Bounding boxes are not road polygons.

Run `python -m unittest test_geometry test_tiled_inference` for synthetic geometry and image alignment checks. The bundled Auroville scene also appears in the training directory: mask agreement there is not a held-out accuracy estimate. OpenStreetMap comparison samples roads in the shared footprint; disagreement may reflect alignment, incomplete map data or segmentation errors.

### 2. Centerline Width EDT Measurement
For every coordinate $(x, y)$ along the road's skeleton (centerline):

$$\text{Local Road Width } (w_i) = 2 \times \text{EDT}(x, y) \times S$$

Where $\text{EDT}(x, y)$ is the Euclidean Distance Transform calculating the minimum distance from $(x, y)$ to the nearest non-road boundary pixel. To eliminate boundary noise, the minimum and maximum widths exclude the endpoints (outer $15\%$).

### 3. Dice-BCE Optimization Loss
The U-Net semantic segmentation network is trained by minimizing the sum of Binary Cross-Entropy and Dice Loss to handle class imbalance:

$$\mathcal{L}_{\text{Dice-BCE}} = -\frac{1}{N}\sum_{i=1}^N \left[ y_i \log(p_i) + (1-y_i)\log(1-p_i) \right] + \left( 1 - \frac{2 \sum_i p_i y_i + 1}{\sum_i p_i + \sum_i y_i + 1} \right)$$

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11e8-908a-139a6edaec5c.gif" />

---

## 📂 CODEBASE STRUCTURE

```
├── app.py                      # Streamlit interactive web dashboard
├── surface_map.py              # Core geometry, skeletonization & model inference logic
├── train_unet.py               # U-Net architecture, custom dataset loader & training loop
├── train_cnn.py                # Multi-class and Binary Patch-CNN training pipeline
├── generate_masks.py           # Mask bootstrapping utility for DJI image datasets
├── evaluate_test_image.py      # CLI comparative evaluation script
├── segmentation_dataset/       # U-Net dataset directory
│   ├── Images/                 # High-resolution drone training images
│   └── masks/                  # Corresponding binary segmentation masks
├── images/                     # Evaluation images directory
│   └── test_image.jpg          # Test image for metric calibration
├── models/                     # Saved network weights (.pth files)
└── requirements.txt            # Python dependencies list
```

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11e8-908a-139a6edaec5c.gif" />

---

## 💻 INSTALLATION & RUNNING

### 1. Installation
```bash
# Clone repository
git clone https://github.com/Rishabh02104/drone-binary-terrain-mapping.git
cd drone-binary-terrain-mapping

# Install requirements
pip install -r requirements.txt
```

### 2. Launch live dashboard
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

### 3. Run comparative evaluation (CLI)
Compare results between Patch-CNN and U-Net models on the test image:
```bash
python evaluate_test_image.py
```

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11e8-908a-139a6edaec5c.gif" />

---

## 📊 QUANTITATIVE MODEL PERFORMANCE

*Measured on test crop at 80m altitude:*

| Model Metric | Patch-based CNN | U-Net Segmentation |
| :--- | :---: | :---: |
| **Centerline Length** | $26.46\text{ m}$ | **$66.75\text{ m}$** *(Continuous path)* |
| **Average Road Width** | $25.12\text{ m}$ | **$23.57\text{ m}$** *(Smooth edges)* |
| **Total Road Area** | $664.63\text{ m}^2$ | **$1573.59\text{ m}^2$** |
| **Visual observation** | Blocky edges | Smoother contour |

These are two estimates on one crop, not ground-truth accuracy measurements.

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11e8-908a-139a6edaec5c.gif" />

---

## 📬 SYSTEM CORE CONNECTION

```bash
╔══════════════════════════════════════════════════════════════════╗
║  [session_id]  :: rishavendrasharma9353@gmail.com               ║
║  [port]        :: 8501 — Streamlit UI dashboard                 ║
║  [stack]       :: Python · PyTorch · Streamlit · OpenCV         ║
║  [uptime]      :: building since 2022 — no signs of stopping    ║
║  [last_commit] :: metrics/euclidean-distance-transform-widths   ║
║  [status]      :: OPEN TO SDE-1 ROLES — immediate joiner        ║
╚══════════════════════════════════════════════════════════════════╝
```

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:080808,100:FF6B35&height=100&section=footer" />
