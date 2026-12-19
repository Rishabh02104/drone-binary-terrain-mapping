![ Roadmap | Computer vision and road measurement ](assets/cover.svg)

# Roadmap | Drone road detection and measurement

[Open Roadmap](https://roadmap-road-measurement.streamlit.app/) · [Streamlit app](app.py) · [Cloud entry point](cloud.py)

The aerial imagery did not support reliable 3D reconstruction, so I focused on a measurable question: how much of a frame is road? The app supports uploaded imagery, road masks, calibrated measurements, land classification and GIS exports.

The three trained models and class mapping are included in `models/`. Use Python 3.11 and `streamlit run cloud.py` for public hosting with downloadable annotations, or `streamlit run app.py` for local dataset editing. The separate `web/` example only measures a fixed annotation.

## Walk through a real prediction

Open the [hosted app](https://roadmap-road-measurement.streamlit.app/), choose **U-Net Semantic Segmentation** and keep **Use Default Test Image** selected. Set altitude to 80 m, horizontal field of view to 84 degrees and threshold to 0.50. Leave known-width calibration off. Click **Execute Analysis Pipeline**.

![Default road analysis input](images/test_image.jpg)

| Estimated length | Mean width | Width range | Surface area | Road coverage |
| ---: | ---: | ---: | ---: | ---: |
| 26.68 m | 3.02 m | 1.29–3.86 m | 111.68 m² | 0.96% |

These are outputs from a live run on the bundled 224 × 126 image. The altitude and field of view are assumptions. **This example demonstrates the pipeline, not survey accuracy.** Inspect the red classification overlay and blue centerline before downloading the binary mask, annotated image or measurements JSON.

## From a photograph to a measurement

```mermaid
flowchart LR
  A[Image] --> B[U-Net]
  A --> C[Binary patch CNN]
  B & C --> D[Clean road mask]
  D --> E[Skeleton edges]
  D --> F[Distance transform]
  D --> G[Foreground pixels]
  E --> H[Length]
  E & F --> I[Width profile]
  G --> J[Area]
  E --> K[GeoJSON lines]
```

### Five workspaces in one app

| Workspace | What you can investigate |
| --- | --- |
| Inference and telemetry | Compare the road outline from a patch classifier with a dense segmentation mask. Change the probability threshold and inspect gaps. |
| Manual mask annotation | Draw labels on an image. The cloud version downloads a mask; the local version can save it to the training dataset. |
| GIS export | Supply reference coordinates and inspect projected road paths as GeoJSON. Check alignment against a known location. |
| Land cover | Use the separate nine-class model to inspect the terrain overlay and class distribution. |
| City-scale mapping | Run tiled segmentation on a larger map and compare the result with OpenStreetMap where available. |

**Try a sensitivity check:** keep the mask fixed and double the assumed altitude with known-width calibration disabled and no map scale supplied. The estimated length and widths should double, while the estimated area should quadruple. The road coverage percentage shouldn't move at all.

## Measurement notebook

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


## Source map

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


The [cloud entry point](cloud.py) runs the same [Streamlit application](app.py) with public annotation handling. See [tiled inference](tiled_inference.py) for tile alignment and [OSM comparison](osm_compare.py) for the reference matching logic.

## Run locally

Use Python 3.11 in a virtual environment. The three saved models are included in the repository.

```sh
git clone https://github.com/Rishabh02104/drone-binary-terrain-mapping.git
cd drone-binary-terrain-mapping
python -m pip install -r requirements.txt
python -m unittest test_geometry test_tiled_inference
streamlit run app.py
```

Open http://localhost:8501. Use `streamlit run cloud.py` to reproduce the public annotation workflow. Run `python evaluate_test_image.py` separately for a command-line comparison.

<details>
<summary>Earlier model comparison and why its numbers differ</summary>

The original project notes recorded a separate test crop at 80 m. The full calibration settings were not recorded alongside this table. Don't compare these numbers directly with the hosted run above or infer that a larger mask is more accurate.

| Model Metric | Patch-based CNN | U-Net Segmentation |
| :--- | :---: | :---: |
| **Centerline Length** | $26.46\text{ m}$ | **$66.75\text{ m}$** *(Continuous path)* |
| **Average Road Width** | $25.12\text{ m}$ | **$23.57\text{ m}$** *(Smooth edges)* |
| **Total Road Area** | $664.63\text{ m}^2$ | **$1573.59\text{ m}^2$** |
| **Visual observation** | Blocky edges | Smoother contour |

These are two estimates on one crop, not ground-truth accuracy measurements.


</details>

---

[Rishavendra Sharma](https://github.com/Rishabh02104) · [Portfolio V2](https://rishavendra-os-v2.vercel.app/) · [Kaggle learning notes](https://rishavendra-os-v2.vercel.app/#kaggle-hub)
