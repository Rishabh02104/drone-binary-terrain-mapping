import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt
import os

# ======================================
# SETTINGS
# ======================================

MODEL_PATH = "models/cnn_binary_model.pth"
UNET_MODEL_PATH = "models/unet_road_model.pth"
MULTICLASS_MODEL_PATH = "models/cnn_multiclass_model.pth"
IMAGE_PATH = "images/test_image.jpg"

PATCH_SIZE = 56
STRIDE = 16
ROAD_THRESHOLD = 0.65

DRONE_HEIGHT = 80
FOV_DEG = 84

USE_CALIBRATION = False
KNOWN_ROAD_WIDTH = 25  # adjust (25–30)

# ======================================
# MODEL ARCHITECTURES
# ======================================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# ======================================
# CENTERLINE PATH TRACING
# ======================================

def skeleton_paths(skeleton):
    """Split an 8-connected pixel graph at junctions, preserving loops and gaps."""
    points = set(zip(*np.where(skeleton)))
    graph = {}
    for y, x in points:
        adjacent = []
        for dy, dx in ((0, 1), (1, 0), (-1, 0), (0, -1),
                       (1, 1), (-1, -1), (-1, 1), (1, -1)):
            # Don't shortcut a right angle with an extra diagonal.
            if dx and dy and ((y, x + dx) in points or (y + dy, x) in points):
                continue
            if (y + dy, x + dx) in points:
                adjacent.append((y + dy, x + dx))
        graph[y, x] = adjacent

    visited = set()
    paths = []
    # Visit endpoints and junctions first, then any remaining closed loops.
    for start in sorted(points, key=lambda p: (len(graph[p]) == 2, p)):
        for neighbor in graph[start]:
            if (start, neighbor) in visited:
                continue
            path = [start]
            current, following = start, neighbor
            while (current, following) not in visited:
                visited.update(((current, following), (following, current)))
                path.append(following)
                links = graph[following]
                if len(links) != 2:
                    break
                current, following = following, links[1] if links[0] == current else links[0]
            paths.append(path)
    return paths


def path_length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0


# ======================================
# SHARED GEOMETRIC & VISUAL ANALYSIS
# ======================================

def extract_metrics_and_visuals(image, road_mask,
                                drone_height=80, fov_deg=84,
                                use_calibration=False, known_road_width=25, map_scale=None):
    """
    Given a binary road mask, computes physical metrics (length, dynamic widths, area)
    and generates visual overlays (skeleton centerline, bounding box, combined view).
    """
    h, w, _ = image.shape
    
    if road_mask.shape != (h, w):
        raise ValueError("Mask and image dimensions differ")
    road_mask = (road_mask > 0).astype(np.uint8) * 255
    # 1. Clean mask morphologically
    kernel = np.ones((5, 5), np.uint8)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kernel)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)

    # 2. Skeletonization & Distance Transform
    binary_road = (road_mask > 0)
    skeleton = np.zeros_like(binary_road)
    local_widths_px = np.array([])
    length_px = 0.0
    
    if np.any(binary_road):
        skeleton = skeletonize(binary_road)
        distance_map = distance_transform_edt(np.pad(binary_road, 1))[1:-1, 1:-1]
        paths = skeleton_paths(skeleton)
        length_px = sum(path_length(path) for path in paths)
        samples = np.zeros_like(skeleton)
        for path in paths:
            margin = int(len(path) * 0.15) if path[0] != path[-1] else 0
            for y, x in path[margin:len(path)-margin]:
                samples[y, x] = True
        local_widths_px = 2 * distance_map[samples]

    if map_scale is not None:
        if not np.isfinite(map_scale) or map_scale <= 0:
            raise ValueError("Map scale must be finite and positive")
        meters_per_pixel = map_scale
    else:
        if not 0 < fov_deg < 180 or not np.isfinite(drone_height) or drone_height <= 0:
            raise ValueError("Invalid camera geometry")
        meters_per_pixel = 2 * drone_height * np.tan(np.radians(fov_deg) / 2) / w

    if len(local_widths_px) > 0:
        # Use median width for calibration to be robust against local outliers/spurs
        median_width_px = np.median(local_widths_px)
        if use_calibration and map_scale is None:
            if not np.isfinite(known_road_width) or known_road_width <= 0:
                raise ValueError("Known width must be finite and positive")
            meters_per_pixel = known_road_width / median_width_px
            
        real_length = length_px * meters_per_pixel
        real_widths = local_widths_px * meters_per_pixel
        avg_width_m = np.mean(real_widths)
        min_width_m = np.min(real_widths)
        max_width_m = np.max(real_widths)
    else:
        real_length = 0.0
        avg_width_m = 0.0
        min_width_m = 0.0
        max_width_m = 0.0

    # Count the union of road pixels once, including intersections.
    real_area = np.count_nonzero(binary_road) * meters_per_pixel ** 2
    coverage_percent = (np.sum(binary_road) / (h * w)) * 100

    metrics = {
        "length_m": real_length,
        "avg_width_m": avg_width_m,
        "min_width_m": min_width_m,
        "max_width_m": max_width_m,
        "area_m2": real_area,
        "coverage_percent": coverage_percent,
        "meters_per_pixel": meters_per_pixel
    }

    # 3. Visualizations
    # Colored classification map
    classification_map = np.zeros_like(image)
    classification_map[road_mask == 255] = (0, 0, 255)   # Road → Red
    classification_map[road_mask == 0] = (0, 255, 0)     # Non-road → Green
    classification_blend = cv2.addWeighted(image, 0.6, classification_map, 0.4, 0)

    # Annotated Output
    output = image.copy()
    output[skeleton] = (255, 0, 0)  # Draw centerline in bright blue
    
    # Draw minAreaRect bounding box (bright yellow)
    contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest_contour)
        box = cv2.boxPoints(rect)
        box = np.intp(box)
        cv2.drawContours(output, [box], 0, (0, 255, 255), 2)

    # Blend overlay mask
    colored_mask = np.zeros_like(image)
    colored_mask[road_mask == 255] = (0, 0, 255)
    blended = cv2.addWeighted(output, 0.7, colored_mask, 0.3, 0)

    # Keep small source images visible; their metrics are displayed separately.
    if w >= 480 and h >= 240:
        cv2.rectangle(blended, (10, 10), (460, 180), (0, 0, 0), -1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(blended, "DRONE TERRAIN ANALYSIS (SKELETON)", (20, 35), font, 0.6, (0, 255, 255), 2)
        cv2.putText(blended, f"Length: {round(real_length, 2)} m", (20, 65), font, 0.55, (255, 255, 255), 2)
        cv2.putText(blended, f"Avg Width: {round(avg_width_m, 2)} m (min: {round(min_width_m, 2)}, max: {round(max_width_m, 2)})", (20, 90), font, 0.5, (255, 255, 255), 2)
        cv2.putText(blended, f"Area: {round(real_area, 2)} m^2", (20, 115), font, 0.55, (255, 255, 255), 2)
        cv2.putText(blended, f"Coverage: {round(coverage_percent, 1)}%", (20, 140), font, 0.55, (255, 255, 255), 2)

    # Combined views
    top_row = np.hstack((image, classification_blend))
    bottom_row = np.hstack((cv2.cvtColor(road_mask, cv2.COLOR_GRAY2BGR), blended))
    combined_view = np.vstack((top_row, bottom_row))

    return road_mask, metrics, skeleton, classification_blend, blended, combined_view

# ======================================
# METHOD 1: PATCH-BASED CNN INFERENCE (BINARY)
# ======================================

def _patch_batches(image, patch_size, stride, batch_size=16):
    if not 0 < stride <= patch_size:
        raise ValueError("Expected 0 < stride <= patch_size")

    def offsets(size):
        last = max(0, size - patch_size)
        return [*range(0, last, stride), last]

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor()
    ])
    coords, tensors = [], []
    for y in offsets(image.shape[0]):
        for x in offsets(image.shape[1]):
            coords.append((x, y))
            tensors.append(transform(rgb[y:y+patch_size, x:x+patch_size]))
            if len(coords) == batch_size:
                yield coords, torch.stack(tensors)
                coords, tensors = [], []
    if coords:
        yield coords, torch.stack(tensors)


def process_image_patch_cnn(image, model, device,
                            patch_size=56, stride=16, road_threshold=0.65,
                            drone_height=80, fov_deg=84,
                            use_calibration=False, known_road_width=25, map_scale=None):
    """
    Runs patch-based CNN inference on the image using batching.
    """
    votes = np.zeros(image.shape[:2], dtype=np.float32)
    counts = np.zeros_like(votes)
    with torch.inference_mode():
        for coords, batch in _patch_batches(image, patch_size, stride):
            probs = model(batch.to(device)).softmax(dim=1)[:, 1].tolist()
            for (x, y), prob in zip(coords, probs):
                votes[y:y+patch_size, x:x+patch_size] += prob
                counts[y:y+patch_size, x:x+patch_size] += 1
    road_mask = (votes > road_threshold * counts).astype(np.uint8) * 255
    return extract_metrics_and_visuals(
        image, road_mask, drone_height, fov_deg, use_calibration, known_road_width, map_scale
    )

# ======================================
# METHOD 2: U-NET SEMANTIC SEGMENTATION INFERENCE
# ======================================

def process_image_unet(image, model, device,
                       drone_height=80, fov_deg=84,
                       use_calibration=False, known_road_width=25, road_threshold=0.5, map_scale=None):
    """
    Runs pixel-level U-Net segmentation on the image.
    """
    h, w, _ = image.shape
    
    # 1. Resize and normalize
    img_resized = cv2.resize(image, (256, 256))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    # 2. Forward pass
    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.sigmoid(output).squeeze().cpu().numpy()
        
    # 3. Postprocess mask back to original resolution
    road_mask = (cv2.resize(prob, (w, h)) > road_threshold).astype(np.uint8) * 255
    
    return extract_metrics_and_visuals(
        image, road_mask, drone_height, fov_deg, use_calibration, known_road_width, map_scale
    )

# ======================================
# METHOD 3: PATCH-BASED CNN INFERENCE (MULTICLASS)
# ======================================

def process_image_multiclass(image, model, device, class_mapping,
                            patch_size=56, stride=16):
    """
    Runs patch-based multiclass classification on the image to generate
    a rich, color-coded terrain coverage map.
    """
    h, w, _ = image.shape
    
    multiclass_map = np.zeros_like(image)
    
    # Reverse key-values for lookup
    idx_to_class = {v: k for k, v in class_mapping.items()}
    
    # Color palette for 9 terrain categories: (B, G, R)
    class_colors = {
        "Buildings": (128, 128, 128),           # Gray
        "Cemented road": (220, 220, 220),       # Light Gray
        "Coloured paver path": (180, 105, 255),  # Violet/Pink
        "Grass Ground": (50, 220, 50),          # Bright Green
        "Non-Road": (30, 80, 150),              # Brown
        "Road": (0, 0, 255),                    # Red
        "Sand path": (100, 220, 220),           # Sand/Yellow
        "Vegetations": (0, 100, 0),             # Dark Green
        "solar panels": (255, 0, 0)             # Blue
    }

    with torch.inference_mode():
        for coords, batch in _patch_batches(image, patch_size, stride):
            preds = model(batch.to(device)).argmax(dim=1).tolist()
            for (x, y), pred in zip(coords, preds):
                color = class_colors[idx_to_class[pred]]
                multiclass_map[y:y+patch_size, x:x+patch_size] = color

    # Blend with original image
    blended = cv2.addWeighted(image, 0.5, multiclass_map, 0.5, 0)
    return multiclass_map, blended

# ======================================
# MAIN EXECUTION (STANDALONE RUN)
# ======================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}. Run train_cnn.py first.")
        exit()

    model = SimpleCNN(num_classes=2).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    # Load Image
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Image not found at {IMAGE_PATH}.")
        exit()

    image = cv2.imread(IMAGE_PATH)
    
    # Process
    print("Processing image with batch inference and skeleton measurements...")
    import time
    start_time = time.time()
    road_mask, metrics, skeleton, classification_blend, blended, combined_view = process_image_patch_cnn(
        image, model, device,
        patch_size=PATCH_SIZE,
        stride=STRIDE,
        road_threshold=ROAD_THRESHOLD,
        drone_height=DRONE_HEIGHT,
        fov_deg=FOV_DEG,
        use_calibration=USE_CALIBRATION,
        known_road_width=KNOWN_ROAD_WIDTH
    )
    print(f"Processed in {time.time() - start_time:.2f} seconds.")

    # Print Results
    print("\n==== FINAL RESULTS (SKELETON MEASUREMENT) ====")
    print("Road Length (m):", round(metrics["length_m"], 2))
    print("Avg Road Width (m):", round(metrics["avg_width_m"], 2))
    print("Min Road Width (m):", round(metrics["min_width_m"], 2))
    print("Max Road Width (m):", round(metrics["max_width_m"], 2))
    print("Road Area (m²):", round(metrics["area_m2"], 2))
    print("Coverage (%):", round(metrics["coverage_percent"], 2))

    # Save Outputs
    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/road_mask.jpg", road_mask)
    cv2.imwrite("outputs/classification_map.jpg", classification_blend)
    cv2.imwrite("outputs/final_output.jpg", blended)
    cv2.imwrite("outputs/combined_view.jpg", combined_view)
    print("Outputs saved successfully in 'outputs/' folder.")

    # Show Windows
    import sys
    if "--no-show" not in sys.argv:
        cv2.imshow("1. Original Image", image)
        cv2.imshow("2. Road Mask (Binary)", road_mask)
        cv2.imshow("3. Road vs Non-Road", classification_blend)
        cv2.imshow("4. Final Output (Skeleton Overlay)", blended)
        cv2.imshow("5. Combined View (Presentation)", combined_view)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Headless mode: skipped displaying OpenCV windows.")
