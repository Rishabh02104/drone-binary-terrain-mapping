import streamlit as st
import cv2
import numpy as np
import torch
import hashlib
import tempfile
import os
import json
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# Import model structures and inference functions
from surface_map import (
    SimpleCNN, 
    process_image_patch_cnn, 
    process_image_unet, 
    process_image_multiclass,
    extract_metrics_and_visuals
)
from train_unet import UNet
from tiled_inference import run_tiled_inference, export_prediction_geojson
from osm_compare import fetch_osm_roads, evaluate_predictions


# Set page config
st.set_page_config(
    page_title="Drone Terrain Analysis & Measurement Studio",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (CSS) for premium look and feel
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
        color: #ffffff;
    }
    .metric-card {
        background-color: #1e293b;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 5px solid #3b82f6;
        margin-bottom: 10px;
    }
    .metric-title {
        font-size: 14px;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 24px;
        color: #f8fafc;
        font-weight: 700;
    }
    .header-style {
        background: linear-gradient(135deg, #1e3a8a, #3b82f6);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.3);
    }
    .header-title {
        color: white !important;
        font-size: 32px !important;
        font-weight: 800 !important;
        margin-bottom: 5px !important;
    }
    .header-subtitle {
        color: #bfdbfe !important;
        font-size: 16px !important;
    }
    .legend-box {
        display: inline-block;
        width: 15px;
        height: 15px;
        margin-right: 8px;
        border-radius: 3px;
        vertical-align: middle;
    }
    .legend-item {
        margin-bottom: 5px;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# Cache models
@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    cnn_model = None
    if os.path.exists("models/cnn_binary_model.pth"):
        cnn_model = SimpleCNN(num_classes=2).to(device)
        cnn_model.load_state_dict(torch.load("models/cnn_binary_model.pth", map_location=device))
        cnn_model.eval()
        
    unet_model = None
    if os.path.exists("models/unet_road_model.pth"):
        unet_model = UNet().to(device)
        unet_model.load_state_dict(torch.load("models/unet_road_model.pth", map_location=device))
        unet_model.eval()
        
    multiclass_model = None
    class_mapping = None
    if os.path.exists("models/cnn_multiclass_model.pth") and os.path.exists("models/multiclass_mapping.json"):
        with open("models/multiclass_mapping.json", "r") as f:
            class_mapping = json.load(f)
        multiclass_model = SimpleCNN(num_classes=len(class_mapping)).to(device)
        multiclass_model.load_state_dict(torch.load("models/cnn_multiclass_model.pth", map_location=device))
        multiclass_model.eval()
        
    return cnn_model, unet_model, multiclass_model, class_mapping, device

cnn_model, unet_model, multiclass_model, class_mapping, device = load_models()

# Premium Header
st.markdown("""
<div class="header-style">
    <div class="header-title">🛸 DRONE TERRAIN ANALYSIS & METRICS STUDIO</div>
    <div class="header-subtitle">Real-time Road Extraction, Curved Width Skeletonization, Manual Mask Labeling & GIS Export</div>
</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR
# ======================================
st.sidebar.header("⚙️ Configuration & Inputs")

model_option = st.sidebar.selectbox(
    "Choose Extraction Model",
    ["U-Net Semantic Segmentation", "Patch-based CNN"]
)

# Flight parameters
st.sidebar.subheader("✈️ Flight Telemetry")
altitude = st.sidebar.slider("Drone Altitude (meters)", 10, 200, 80, step=5)
fov = st.sidebar.slider("Horizontal Field of View (deg)", 30, 120, 84)

# Threshold and calibration parameters
st.sidebar.subheader("📐 Calibration & Confidence")
threshold = st.sidebar.slider("Road Probability Threshold", 0.1, 0.99, 0.5 if model_option.startswith("U-Net") else 0.65)
use_calibration = st.sidebar.checkbox("Use Known Road Width Calibration", False)
known_width = st.sidebar.slider("Known Road Width (meters)", 1.0, 50.0, 25.0, step=0.5, disabled=not use_calibration)

# Tabs
tab_inf, tab_ann, tab_gis, tab_multi, tab_city = st.tabs([
    "🔍 Inference & Telemetry Analysis",
    "✏️ Manual Mask Annotation Studio",
    "🌍 GIS / GeoJSON Export",
    "🗺️ Multi-Class Terrain Map",
    "🏙️ City-Scale Mapping & OSM Compare"
])

# Shared image load helper
def get_loaded_image():
    source_img = st.radio(
        "Image Source", 
        ["Use Default Test Image", "Use Auroville Satellite Map", "Upload Custom Image"], 
        key="src_image_radio"
    )
    image = None
    if source_img == "Use Default Test Image":
        default_path = "images/test_image.jpg"
        if os.path.exists(default_path):
            image = cv2.imread(default_path)
        else:
            st.error("Default test image not found.")
    elif source_img == "Use Auroville Satellite Map":
        auroville_path = "images/auroville_satellite.jpg"
        if os.path.exists(auroville_path):
            image = cv2.imread(auroville_path)
        else:
            st.warning("Auroville Satellite Map not found. Go to the 'City-Scale Mapping' tab to download it first.")
    else:
        uploaded_file = st.file_uploader("Upload Drone Image (JPG/PNG)", type=["jpg", "png", "jpeg"], key="uploaded_file_loader")
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)
    return image

# ======================================
# TAB 1: INFERENCE & TELEMETRY ANALYSIS
# ======================================
with tab_inf:
    st.subheader("Image Analysis Pipeline")
    if model_option == "Patch-based CNN":
        st.caption("Coarse patch classification includes paved paths. Use U-Net for pixel-level road boundaries.")
    
    col_input, col_run = st.columns([1, 2])
    
    with col_input:
        input_image = get_loaded_image()
        satellite = st.session_state["src_image_radio"] == "Use Auroville Satellite Map"
        satellite_meta = None
        if satellite and os.path.isfile("images/auroville_satellite_metadata.json"):
            with open("images/auroville_satellite_metadata.json") as f:
                satellite_meta = json.load(f)
            st.caption("Satellite scale from map metadata overrides drone settings.")
        source_key = None if input_image is None else (input_image.shape, hashlib.sha256(input_image).digest())
        analysis_key = (source_key, model_option, threshold, altitude, fov, use_calibration, known_width)
        if st.session_state.get("analysis_key") != analysis_key:
            for key in ("last_metrics", "last_skeleton", "last_road_mask", "geojson_export", "visuals"):
                st.session_state.pop(key, None)
            st.session_state["analysis_key"] = analysis_key
        if input_image is not None:
            st.image(cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB), caption="Source Image", use_container_width=True)
            
    with col_run:
        if input_image is None:
            st.info("Please load or upload an image to begin.")
        else:
            st.success("Image successfully loaded.")
            
            active_model = None
            if model_option == "Patch-based CNN":
                active_model = cnn_model
                model_name = "Patch CNN"
            else:
                active_model = unet_model
                model_name = "U-Net"
                
            if active_model is None:
                st.warning(f"⚠️ {model_option} model weights not found. Make sure the model exists in the models/ folder.")
            else:
                if st.button("🚀 Execute Analysis Pipeline"):
                    with st.spinner("Analyzing image..."):
                        settings = dict(drone_height=altitude, fov_deg=fov, road_threshold=threshold,
                                        use_calibration=use_calibration, known_road_width=known_width)
                        if satellite_meta:
                            settings["map_scale"] = satellite_meta["meters_per_pixel"]
                        if model_option == "Patch-based CNN":
                            result = process_image_patch_cnn(input_image, active_model, device, **settings)
                        elif max(input_image.shape[:2]) > 512:
                            mask = run_tiled_inference(input_image, active_model, device,
                                                       road_threshold=settings.pop("road_threshold"))
                            result = extract_metrics_and_visuals(input_image, mask, **settings)
                        else:
                            result = process_image_unet(input_image, active_model, device, **settings)
                        road_mask, metrics, skeleton, class_blend, blended, combined_view = result

                        # Store in session state for GIS tab
                        st.session_state["last_skeleton"] = skeleton
                        st.session_state["last_road_mask"] = road_mask
                        st.session_state["last_metrics"] = metrics
                        st.session_state["img_shape"] = input_image.shape
                        
                        st.session_state["visuals"] = class_blend, blended
                        st.session_state.pop("geojson_export", None)

                if "last_metrics" in st.session_state:
                    metrics = st.session_state["last_metrics"]
                    road_mask = st.session_state["last_road_mask"]
                    class_blend, blended = st.session_state["visuals"]
                    if not road_mask.any():
                        st.warning("No road pixels detected. Check the input, threshold and model.")
                    elif satellite_meta:
                        st.caption(f"Map scale: {metrics['meters_per_pixel']:.4f} m/px")
                    elif use_calibration:
                        st.caption("Scale estimated from your reference width; width is not an independent measurement.")
                    else:
                        st.caption("Estimated from altitude and horizontal FOV assuming a flat surface and a downward-facing camera.")
                    st.download_button("Download measurements (JSON)", json.dumps(metrics, indent=2),
                                       "measurements.json", "application/json")
                    # Display metrics
                    m_col1, m_col2, m_col3 = st.columns(3)
                    m_col4, m_col5, m_col6 = st.columns(3)

                    with m_col1:
                        st.markdown(f'<div class="metric-card"><div class="metric-title">Length</div><div class="metric-value">{round(metrics["length_m"], 2)} m</div></div>', unsafe_allow_html=True)
                    with m_col2:
                        st.markdown(f'<div class="metric-card"><div class="metric-title">Average Width</div><div class="metric-value">{round(metrics["avg_width_m"], 2)} m</div></div>', unsafe_allow_html=True)
                    with m_col3:
                        st.markdown(f'<div class="metric-card"><div class="metric-title">Minimum Width</div><div class="metric-value">{round(metrics["min_width_m"], 2)} m</div></div>', unsafe_allow_html=True)
                    with m_col4:
                        st.markdown(f'<div class="metric-card"><div class="metric-title">Maximum Width</div><div class="metric-value">{round(metrics["max_width_m"], 2)} m</div></div>', unsafe_allow_html=True)
                    with m_col5:
                        st.markdown(f'<div class="metric-card"><div class="metric-title">Road Surface Area</div><div class="metric-value">{round(metrics["area_m2"], 2)} m²</div></div>', unsafe_allow_html=True)
                    with m_col6:
                        st.markdown(f'<div class="metric-card"><div class="metric-title">Road Coverage</div><div class="metric-value">{round(metrics["coverage_percent"], 2)}%</div></div>', unsafe_allow_html=True)
                        
                    # Visual outputs
                    st.subheader("Visual Mapping Outputs")
                    vis_col1, vis_col2 = st.columns(2)

                    with vis_col1:
                        st.image(cv2.cvtColor(class_blend, cv2.COLOR_BGR2RGB), caption="Terrain Classification Overlay (Red = Road, Green = Non-road)", use_container_width=True)
                    with vis_col2:
                        st.image(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB), caption="Final Output (Blue Centerline, Yellow Bounding Box)", use_container_width=True)
                        
                    # Downloads
                    st.subheader("💾 Export Image Data")
                    down_col1, down_col2 = st.columns(2)

                    with down_col1:
                        _, encoded_mask = cv2.imencode('.png', road_mask)
                        st.download_button(
                            label="Download Road Mask (Binary PNG)",
                            data=encoded_mask.tobytes(),
                            file_name="road_mask.png",
                            mime="image/png"
                        )
                    with down_col2:
                        _, encoded_blended = cv2.imencode('.png', blended)
                        st.download_button(
                            label="Download Telemetry Annotated Image (PNG)",
                            data=encoded_blended.tobytes(),
                            file_name="annotated_output.png",
                            mime="image/png"
                        )

# ======================================
# TAB 2: MANUAL MASK ANNOTATION STUDIO
# ======================================
with tab_ann:
    st.subheader("Road Mask Labeling & Dataset Builder")
    st.markdown("""
    Create binary ground truth masks for training the U-Net model by drawing over the roads.
    Draw with **White** color for Road pixels. Paint with **Black** for Eraser.
    """)
    
    img_dir = "segmentation_dataset/Images"
    masks_dir = "segmentation_dataset/masks"
    
    if not os.path.exists(img_dir):
        st.error(f"Image directory '{img_dir}' does not exist. Please place your DJI drone images there.")
    else:
        files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        if not files:
            st.warning("No images found in segmentation_dataset/Images.")
        else:
            annotated_files = []
            if os.path.exists(masks_dir):
                annotated_files = [os.path.splitext(f)[0] for f in os.listdir(masks_dir) if f.lower().endswith('.png')]
                
            progress = sum(os.path.splitext(name)[0] in annotated_files for name in files)
            st.metric("Total Images Annotated", f"{progress} / {len(files)}")
            st.progress(progress / len(files))
            
            col_list, col_draw = st.columns([1, 3])
            
            with col_list:
                selected_file = st.selectbox("Select Image to Annotate", files)
                
                base_name = os.path.splitext(selected_file)[0]
                has_mask = base_name in annotated_files
                
                if has_mask:
                    st.success("✅ Already Annotated!")
                else:
                    st.info("❌ Annotation Pending")
                
                st.subheader("Brush Settings")
                stroke_width = st.slider("Brush Size", 2, 50, 15)
                tool_mode = st.radio("Tool Mode", ["Road (White Brush)", "Eraser (Black Brush)"])
                stroke_color = "#FFFFFF" if tool_mode == "Road (White Brush)" else "#000000"
                
            with col_draw:
                img_path = os.path.join(img_dir, selected_file)
                pil_img = Image.open(img_path).convert("RGB")
                
                canvas_result = st_canvas(
                    fill_color="rgba(255, 255, 255, 1.0)",
                    stroke_width=stroke_width,
                    stroke_color=stroke_color,
                    background_image=pil_img,
                    update_streamlit=True,
                    height=max(1, round(750 * pil_img.height / pil_img.width)),
                    width=750,
                    drawing_mode="freedraw",
                    key="drawable_canvas_" + selected_file,
                )
                
                public = os.getenv("ROADMAP_PUBLIC") == "1"
                overwrite = public or not has_mask or st.checkbox("Replace existing annotation", key="replace_"+selected_file)
                if st.button("Prepare mask download" if public else "💾 Save Annotation Mask", disabled=not overwrite):
                    if canvas_result.image_data is not None:
                        drawn_data = canvas_result.image_data
                        drawn_mask = (drawn_data[:, :, 0] > 0) | (drawn_data[:, :, 1] > 0) | (drawn_data[:, :, 2] > 0)
                        binary_mask = (drawn_mask * 255).astype(np.uint8)
                        
                        orig_w, orig_h = pil_img.size
                        full_res_mask = cv2.resize(binary_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                        
                        if public:
                            st.download_button("Download mask", cv2.imencode(".png", full_res_mask)[1].tobytes(), f"{base_name}.png", "image/png")
                        else:
                            os.makedirs(masks_dir, exist_ok=True)
                            dest_mask_path = os.path.join(masks_dir, f"{base_name}.png")
                            if not cv2.imwrite(dest_mask_path, full_res_mask):
                                st.error("Could not write annotation.")
                                st.stop()
                            st.success(f"Successfully saved mask to {dest_mask_path}!")
                            st.rerun()

# ======================================
# TAB 3: GIS / GEOJSON EXPORT
# ======================================
with tab_gis:
    st.subheader("Georeferencing & Export")
    st.markdown("""
    Export drone road detections, skeleton centerlines, and bounding boxes to a standard **GeoJSON** file.
    Enter flight metadata to project pixel coordinate paths to true GPS latitude/longitude.
    """)
    
    col_coords, col_geojson = st.columns([1, 2])
    
    with col_coords:
        st.subheader("🌍 Reference Coordinates")
        gis_lat, gis_lon = 26.864, 80.978
        if satellite_meta:
            gis_lat = (satellite_meta["top_left_lat"] + satellite_meta["bottom_right_lat"]) / 2
            gis_lon = (satellite_meta["top_left_lon"] + satellite_meta["bottom_right_lon"]) / 2
        mock_lat = st.number_input("Image Center Latitude", min_value=-89.999999, max_value=89.999999, value=gis_lat, format="%.6f", key="gis_lat_input")
        mock_lon = st.number_input("Image Center Longitude", min_value=-180.0, max_value=180.0, value=gis_lon, format="%.6f", key="gis_lon_input")
        mock_heading = st.slider("Drone Heading Angle (deg from North)", 0, 360, 0, key="gis_heading_slider")
        
    coords = (mock_lat, mock_lon, mock_heading)
    if st.session_state.get("gis_coords") != coords:
        st.session_state.pop("geojson_export", None)
        st.session_state["gis_coords"] = coords
    with col_geojson:
        if "last_metrics" not in st.session_state or not st.session_state["last_skeleton"].any():
            st.info("Please run the analysis pipeline in Tab 1 first to generate road geometries.")
        else:
            metrics = st.session_state["last_metrics"]
            skeleton = st.session_state["last_skeleton"]
            road_mask = st.session_state["last_road_mask"]
            h, w, _ = st.session_state["img_shape"]
            meters_per_pixel = metrics["meters_per_pixel"]
            
            st.success("✅ Road Geometry Available for Geoprojection")
            
            if st.button("🗺️ Generate GeoJSON Data"):
                with st.spinner("Projecting pixel coordinates to GPS..."):
                    geojson_data = export_prediction_geojson(
                        skeleton, road_mask, metrics, mock_lat, mock_lon, mock_heading, meters_per_pixel
                    )
                    if not satellite_meta:
                        geojson_data["metadata"].update(drone_altitude_m=altitude, camera_fov_deg=fov)
                    st.session_state["geojson_export"] = json.dumps(geojson_data, indent=2)

            if "geojson_export" in st.session_state:
                st.subheader("GeoJSON Data Preview")
                st.code(st.session_state["geojson_export"][:600] + "\n... (truncated preview) ...", language="json")
                
                st.download_button(
                    label="💾 Download Full GeoJSON File",
                    data=st.session_state["geojson_export"],
                    file_name="drone_road_measurement.geojson",
                    mime="application/json"
                )

# ======================================
# TAB 4: MULTI-CLASS TERRAIN MAP
# ======================================
with tab_multi:
    st.subheader("9-Class Land Coverage Classification")
    st.markdown("""
    Classify drone image patches into 9 distinct land coverage and terrain categories:
    **Buildings**, **Cemented road**, **Coloured paver path**, **Grass Ground**, **Non-Road**, **Road**, **Sand path**, **Vegetations**, and **Solar panels**.
    """)
    
    col_m_input, col_m_run = st.columns([1, 2])
    
    with col_m_input:
        # Load image (separate file uploader so states don't clash)
        source_multi = st.radio(
            "Select Classification Image Source",
            ["Use Default Test Image", "Use Auroville Satellite Map", "Upload Custom Image"],
            key="src_multi_radio"
        )
        multiclass_img = None
        if source_multi == "Use Default Test Image":
            multiclass_img = cv2.imread("images/test_image.jpg")
        elif source_multi == "Use Auroville Satellite Map":
            auroville_path = "images/auroville_satellite.jpg"
            if os.path.exists(auroville_path):
                multiclass_img = cv2.imread(auroville_path)
            else:
                st.warning("Auroville Satellite Map not found. Go to the 'City-Scale Mapping' tab to download it first.")
        else:
            uploaded_multi = st.file_uploader("Upload Image (JPG/PNG)", type=["jpg", "jpeg", "png"], key="multi_upload")
            if uploaded_multi is not None:
                file_bytes = np.asarray(bytearray(uploaded_multi.getvalue()), dtype=np.uint8)
                multiclass_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                
        if multiclass_img is not None:
            st.image(cv2.cvtColor(multiclass_img, cv2.COLOR_BGR2RGB), caption="Classification Image", use_container_width=True)
            
    with col_m_run:
        if multiclass_model is None or class_mapping is None:
            st.warning("⚠️ Multi-Class CNN Model weights or class mapping JSON not found. Train the model using `python train_cnn.py --mode multiclass`.")
        else:
            st.success("✅ Multi-Class CNN Model Loaded Successfully.")
            
            # Show Color Legend
            st.subheader("🎨 Terrain Class Color Legend")
            legend_cols = st.columns(3)
            
            colors_html = {
                "Buildings": ("#808080", "Buildings"),
                "Cemented road": ("#dcbebe", "Cemented Road"),
                "Coloured paver path": ("#b469ff", "Coloured Pavers"),
                "Grass Ground": ("#32dc32", "Grass Ground"),
                "Non-Road": ("#1e5096", "Non-Road (General)"),
                "Road": ("#ff0000", "Asphalt Road"),
                "Sand path": ("#64dcdc", "Sand Path"),
                "Vegetations": ("#006400", "Vegetations / Trees"),
                "solar panels": ("#0000ff", "Solar Panels")
            }
            
            for i, (name, (hex_c, label)) in enumerate(colors_html.items()):
                col_idx = i % 3
                with legend_cols[col_idx]:
                    st.markdown(f'<div class="legend-item"><div class="legend-box" style="background-color: {hex_c};"></div>{label}</div>', unsafe_allow_html=True)

            if multiclass_img is None:
                st.info("Load a valid image to classify terrain.")
            elif st.button("🚀 Run Multi-Class Classification"):
                with st.spinner("Running 9-class CNN inference..."):
                    multiclass_map, blended_map = process_image_multiclass(
                        multiclass_img, multiclass_model, device, class_mapping,
                        patch_size=56, stride=16
                    )

                    # Display Classification Overlay
                    st.subheader("Land Classification Overlay")
                    st.image(cv2.cvtColor(blended_map, cv2.COLOR_BGR2RGB), caption="Terrain Map (50% Original / 50% Classification Layer)", use_container_width=True)

                    # Calculate Coverage Statistics
                    # Extract patch classifications by colors
                    h, w, _ = multiclass_map.shape
                    total_pixels = h * w

                    st.subheader("📊 Land Coverage Distribution")

                    # Compute percentage of each color
                    color_mapping_rgb = {
                        "Buildings": [128, 128, 128],
                        "Cemented road": [220, 220, 220],
                        "Coloured paver path": [255, 105, 180], # BGR to RGB conversion handling
                        "Grass Ground": [50, 220, 50],
                        "Non-Road": [150, 80, 30],
                        "Road": [255, 0, 0],
                        "Sand path": [220, 220, 100],
                        "Vegetations": [0, 100, 0],
                        "solar panels": [0, 0, 255]
                    }

                    # Flat classification array matching BGR colors
                    flat_map = multiclass_map.reshape(-1, 3)

                    # Count matching patches (by unique colors)
                    unique_colors, counts = np.unique(flat_map, axis=0, return_counts=True)

                    # Print progress bars for classes present
                    stats = {}
                    for class_name, rgb in color_mapping_rgb.items():
                        bgr = rgb[::-1]
                        # Find matching count
                        match_count = 0
                        for uc, count in zip(unique_colors, counts):
                            if np.array_equal(uc, bgr):
                                match_count = count
                                break
                        percent = (match_count / total_pixels) * 100
                        if percent > 0.05: # only show if present
                            stats[class_name] = percent
                            
                    # Sort stats by percentage
                    sorted_stats = sorted(stats.items(), key=lambda x: x[1], reverse=True)

                    for name, pct in sorted_stats:
                        hex_c = colors_html[name][0]
                        st.markdown(f"**{name}**: {round(pct, 2)}%")
                        st.progress(pct / 100.0)
                        
                    # Save / Download classification image
                    _, encoded_blend = cv2.imencode('.png', blended_map)
                    st.download_button(
                        label="Download Terrain Coverage Map (PNG)",
                        data=encoded_blend.tobytes(),
                        file_name="multiclass_terrain_map.png",
                        mime="image/png"
                    )

# ======================================
# TAB 5: CITY-SCALE MAPPING & OSM COMPARE
# ======================================
with tab_city:
    st.subheader("Auroville Spiral Road Network Mapping & OSM Verification")
    st.markdown("""
    Run tiled inference offline. Optional OpenStreetMap comparison sends the map bounds to public Overpass servers, not the image.
    """)
    
    col_c1, col_c2 = st.columns([1, 2])
    with col_c1:
        st.subheader("Select Map Source")
        source_city = st.radio(
            "Select Map Image Source",
            ["Use Auroville Satellite Map", "Use Current Test Image", "Upload Large Custom Image"],
            key="src_city_radio"
        )
        
        # Default coordinates and scale values
        default_lat = 12.006900
        default_lon = 79.810500
        default_scale = 0.30
        
        city_img = None
        auroville_path = "images/auroville_satellite.jpg"
        
        if source_city == "Use Current Test Image":
            city_img = cv2.imread("images/test_image.jpg")
        elif source_city == "Use Auroville Satellite Map":
            if not os.path.exists(auroville_path):
                st.warning("Auroville Satellite Map not found locally.")
                if st.button("📥 Download Auroville Satellite Map"):
                    with st.spinner("Downloading and stitching Auroville satellite tiles (zoom=17, 3x3 grid)..."):
                        from download_auroville_map import get_auroville_satellite_map
                        success = get_auroville_satellite_map(
                            lat=12.006900,
                            lon=79.810500,
                            zoom=17,
                            grid_size=3,
                            output_path=auroville_path
                        )
                        if success:
                            st.success("Successfully downloaded stitched Auroville satellite map!")
                            st.rerun()
            else:
                city_img = cv2.imread(auroville_path)
                meta_path = auroville_path.replace(".jpg", "_metadata.json")
                if os.path.exists(meta_path):
                    try:
                        with open(meta_path, "r") as f:
                            meta = json.load(f)
                        default_lat = meta.get("center_lat", 12.006900)
                        default_lon = meta.get("center_lon", 79.810500)
                        if all(k in meta for k in ("top_left_lat","bottom_right_lat","top_left_lon","bottom_right_lon")):
                            default_lat = (meta["top_left_lat"] + meta["bottom_right_lat"]) / 2
                            default_lon = (meta["top_left_lon"] + meta["bottom_right_lon"]) / 2
                        default_scale = meta.get("meters_per_pixel", 1.1682)
                    except Exception as e:
                        pass
        else:
            uploaded_city = st.file_uploader("Upload Large Map Image (JPG/PNG)", type=["jpg", "jpeg", "png"], key="city_upload")
            if uploaded_city is not None:
                file_bytes = np.asarray(bytearray(uploaded_city.getvalue()), dtype=np.uint8)
                city_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                
        st.subheader("🌍 Target Coordinates & Scale")
        city_lat = st.number_input("Center Latitude", min_value=-89.999999, max_value=89.999999, value=default_lat, format="%.6f", key="city_lat_val")
        city_lon = st.number_input("Center Longitude", min_value=-180.0, max_value=180.0, value=default_lon, format="%.6f", key="city_lon_val")
        city_radius = st.slider("Query Bounding Box Radius (km)", 0.5, 3.0, 1.5, step=0.1, key="city_radius_val")
        city_scale = st.number_input("Map Scale (meters per pixel)", min_value=0.0001, value=default_scale, format="%.4f", key="city_scale_val")
        city_heading = st.slider("Drone Heading (degrees)", 0, 360, 0, key="city_heading_val")
        
        if city_img is not None:
            st.image(cv2.cvtColor(city_img, cv2.COLOR_BGR2RGB), caption="Large Map Input", use_container_width=True)
            
    with col_c2:
        if unet_model is None:
            st.warning("⚠️ U-Net Model weights not found. Please train U-Net using Tab 1/CLI first.")
        else:
            st.success("✅ U-Net Semantic Segmentation Model Ready.")
            
            city_key = (source_city, city_lat, city_lon, city_heading, city_scale, threshold,
                        hashlib.sha256(city_img).digest() if city_img is not None else None)
            if st.session_state.get("city_key") != city_key:
                st.session_state.pop("city_result", None)
                st.session_state["city_key"] = city_key
            if st.button("Run tiled inference", key="run_city_btn", disabled=city_img is None):
                with st.spinner("Segmenting the map..."):
                    predicted = run_tiled_inference(city_img, unet_model, device, road_threshold=threshold)
                    mask, metrics, skeleton, _, _, combined = extract_metrics_and_visuals(
                        city_img, predicted, map_scale=city_scale
                    )
                    data = export_prediction_geojson(skeleton, mask, metrics, city_lat, city_lon,
                                                     city_heading, city_scale)
                    st.session_state["city_result"] = combined, data

            if "city_result" in st.session_state:
                combined, data = st.session_state["city_result"]
                st.image(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB), use_container_width=True)
                summary = data["metadata"]["metrics"]
                st.write(f"Centerline: {summary['length_m']:.2f} m | Mask area: {summary['area_m2']:.2f} m²")
                st.download_button("Download predicted roads", json.dumps(data), "predicted_roads.geojson",
                                   "application/geo+json")
                if not summary["length_m"]:
                    st.warning("No measurable centerlines. Check the model and threshold.")
                elif st.button("Compare with OpenStreetMap"):
                    with tempfile.TemporaryDirectory() as folder:
                        pred_path = os.path.join(folder, "pred.geojson")
                        osm_path = os.path.join(folder, "osm.geojson")
                        with open(pred_path, "w") as f:
                            json.dump(data, f)
                        with st.spinner("Fetching the reference network..."):
                            if fetch_osm_roads(city_lat, city_lon, city_radius, osm_path):
                                comparison = evaluate_predictions(pred_path, osm_path)
                                if comparison:
                                    st.write({k: round(comparison[k], 3) for k in ("precision", "recall", "f1_score")})
                                    st.caption("Agreement with mapped roads at 15 m tolerance, not ground-truth accuracy.")
                                else:
                                    st.warning("No overlapping reference network for comparison.")
                                with open(osm_path, "rb") as f:
                                    st.download_button("Download OSM roads", f.read(), "osm_roads.geojson",
                                                       "application/geo+json")
                            else:
                                st.warning("OpenStreetMap unavailable. Predictions are still downloadable.")

