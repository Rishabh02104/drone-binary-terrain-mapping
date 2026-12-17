import os
import cv2
import torch
import json
import numpy as np
from PIL import Image
from train_unet import UNet
from surface_map import extract_metrics_and_visuals, skeleton_paths, path_length

# Helper function to project pixel coordinate to GPS
def pixel_to_gps(x, y, w, h, lat_c, lon_c, heading_deg, meters_per_pixel):
    cx, cy = w / 2.0, h / 2.0
    dx = (x - cx) * meters_per_pixel
    dy = (cy - y) * meters_per_pixel  # image y increases downwards
    
    rad = np.radians(heading_deg)
    d_east = dx * np.cos(rad) + dy * np.sin(rad)
    d_north = -dx * np.sin(rad) + dy * np.cos(rad)
    
    r_earth = 6378137.0
    d_lat = d_north / r_earth * (180.0 / np.pi)
    d_lon = d_east / (r_earth * np.cos(np.radians(lat_c))) * (180.0 / np.pi)
    
    return lat_c + d_lat, lon_c + d_lon

def run_tiled_inference(image_or_path, model, device, tile_size=256, overlap=32,
                        batch_size=8, road_threshold=0.5):
    stride = tile_size - 2 * overlap
    if overlap < 0 or stride <= 0 or batch_size <= 0 or not 0 <= road_threshold <= 1:
        raise ValueError("Invalid tile size, overlap, batch size or threshold")

    if isinstance(image_or_path, (str, os.PathLike)):
        image = Image.open(image_or_path)
    else:
        image = Image.fromarray(cv2.cvtColor(image_or_path, cv2.COLOR_BGR2RGB))

    with image, torch.inference_mode():
        w, h = image.size
        mask = np.zeros((h, w), dtype=np.uint8)
        tiles, positions = [], []
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                box = (x-overlap, y-overlap, x+stride+overlap, y+stride+overlap)
                tiles.append(np.asarray(image.crop(box).convert("RGB")))
                positions.append((y, x))
                if len(tiles) < batch_size and (y+stride < h or x+stride < w):
                    continue
                inputs = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2)
                predictions = model(inputs.to(device).float() / 255).sigmoid().squeeze(1)
                for (row, col), prob in zip(positions, predictions.cpu().numpy()):
                    # Discard context on both sides and clip the last tile to the image.
                    target = mask[row:row+stride, col:col+stride]
                    rh, rw = target.shape
                    target[:] = (prob[overlap:overlap+rh, overlap:overlap+rw] > road_threshold) * 255
                tiles.clear()
                positions.clear()
        return mask


# Export predicted coordinates to standard GeoJSON
def export_prediction_geojson(skeleton, road_mask, metrics, lat, lon, heading, meters_per_pixel, output_file=None):
    h, w = road_mask.shape
    if not (-90 < lat < 90 and -180 <= lon <= 180 and np.isfinite(heading)):
        raise ValueError("Invalid map coordinates or heading")
    if not np.isfinite(meters_per_pixel) or meters_per_pixel <= 0:
        raise ValueError("Invalid map scale")

    def project(x, y):
        return list(reversed(pixel_to_gps(x, y, w, h, lat, lon, heading, meters_per_pixel)))

    features = []
    for path in skeleton_paths(skeleton):
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [project(x,y) for y,x in path]},
            "properties": {"feature_type": "road_centerline",
                           "length_m": path_length(path) * meters_per_pixel},
        })

    contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) <= 0:
            continue
        ring = [project(float(x), float(y)) for x,y in cv2.boxPoints(rect)]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring + [ring[0]]]},
            "properties": {"feature_type": "road_bounding_box"},
        })

    geojson_data = {
        "type": "FeatureCollection",
        "metadata": {
            "metrics": metrics,
            "image_size_px": [w, h],
            "center_lat": lat,
            "center_lon": lon,
            "heading_deg": heading,
            "scale_m_per_px": meters_per_pixel
        },
        "features": features
    }
    
    if output_file is None:
        return geojson_data
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(geojson_data, f, indent=2)
    print(f"Exported prediction road geometries to {output_file}.")
    return geojson_data

# Main CLI execution
def process_large_image(image_path, model_path, lat, lon, heading, meters_per_pixel, output_mask_path, output_geojson_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running tiled inference on {device}...")
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return False
        
    # Load U-Net Model
    model = UNet().to(device)
    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at {model_path}")
        return False
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Run sliding window
    road_mask = run_tiled_inference(image, model, device, tile_size=256, overlap=32)
    
    road_mask, metrics, skeleton, _, _, combined_view = extract_metrics_and_visuals(
        image, road_mask, map_scale=meters_per_pixel
    )
    os.makedirs(os.path.dirname(output_mask_path) or ".", exist_ok=True)
    if not cv2.imwrite(output_mask_path, combined_view):
        raise OSError(f"Could not write {output_mask_path}")
    print(f"Saved visualization output to {output_mask_path}.")
    
    # Export georeferenced GeoJSON
    export_prediction_geojson(skeleton, road_mask, metrics, lat, lon, heading, meters_per_pixel, output_geojson_path)
    
    print("\nTiled Inference Metrics:")
    print(json.dumps(metrics, indent=2))
    return True

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Tiled Inference for Large Scale Aerial Maps.")
    parser.add_argument("--image", type=str, default="images/test_image.jpg", help="Path to large image")
    parser.add_argument("--model", type=str, default="models/unet_road_model.pth", help="Path to model weights")
    parser.add_argument("--lat", type=float, default=12.006900, help="Center latitude (Auroville default: 12.006900)")
    parser.add_argument("--lon", type=float, default=79.810500, help="Center longitude (Auroville default: 79.810500)")
    parser.add_argument("--heading", type=float, default=0.0, help="Drone heading angle in degrees")
    parser.add_argument("--scale", type=float, default=0.3, help="Meters per pixel scale")
    parser.add_argument("--output_mask", type=str, default="outputs/tiled_road_mask.jpg", help="Path to save output overlay")
    parser.add_argument("--output_geojson", type=str, default="outputs/predicted_roads.geojson", help="Path to save output GeoJSON")
    args = parser.parse_args()
    
    process_large_image(
        args.image, args.model, args.lat, args.lon, args.heading, args.scale,
        args.output_mask, args.output_geojson
    )
