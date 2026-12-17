import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from osm_compare import evaluate_predictions
from surface_map import (extract_metrics_and_visuals, path_length, process_image_patch_cnn,
                         process_image_unet, skeleton_paths)
from tiled_inference import export_prediction_geojson


class GeometryTests(unittest.TestCase):
    def test_junction_loop_diagonal_and_gap(self):
        mask = np.zeros((20, 20), bool)
        mask[2, 1:8] = True
        mask[2:6, 4] = True
        mask[8:13, 8:13] = True
        mask[9:12, 9:12] = False
        mask[15, 15] = mask[16, 16] = True
        paths = skeleton_paths(mask)
        self.assertEqual(len(paths), 5)
        self.assertAlmostEqual(sum(map(path_length, paths)), 9 + 16 + np.sqrt(2))
        self.assertEqual(sum(p[0] == p[-1] for p in paths), 1)

    def test_export_matches_non_overlapping_roads(self):
        image = np.zeros((64, 80, 3), np.uint8)
        mask = image[:, :, 0].copy()
        mask[5:13, 5:75] = mask[36:44, 5:75] = 255
        clean, metrics, skeleton, *_ = extract_metrics_and_visuals(
            image, mask, use_calibration=True, map_scale=0.25)
        self.assertEqual(metrics["area_m2"], 2 * 8 * 70 * 0.25**2)
        data = export_prediction_geojson(skeleton, clean, metrics, 12, 80, 90, 0.25)
        lines = [f for f in data["features"] if f["geometry"]["type"] == "LineString"]
        self.assertEqual(len(lines), 2)
        self.assertAlmostEqual(sum(f["properties"]["length_m"] for f in lines), metrics["length_m"])
        with tempfile.TemporaryDirectory() as root:
            pred, ref = Path(root)/"pred.json", Path(root)/"osm.json"
            pred.write_text(json.dumps(data))
            data["features"].append({"geometry":{"type":"LineString","coordinates":[[80,12.002],[80,12.003]]}})
            ref.write_text(json.dumps(data))
            self.assertEqual(evaluate_predictions(pred, ref, 1)["f1_score"], 1)

    def test_scale_and_empty_mask(self):
        image = np.zeros((64, 64, 3), np.uint8)
        for scale in [0, -1, np.nan]:
            with self.assertRaises(ValueError):
                extract_metrics_and_visuals(image, image[:, :, 0], map_scale=scale)
        _, metrics, *_ = extract_metrics_and_visuals(image, image[:, :, 0])
        self.assertEqual(metrics["length_m"], 0)
        self.assertEqual(metrics["area_m2"], 0)

    def test_unet_uses_threshold(self):
        image = np.zeros((32, 32, 3), np.uint8)
        def logits(batch):
            return torch.zeros_like(batch[:, :1])
        for threshold, value in [(0.4, 255), (0.6, 0)]:
            result = process_image_unet(image, logits, "cpu", road_threshold=threshold)
            self.assertTrue(np.all(result[0] == value))

    def test_patch_rgb_and_partial_edges(self):
        def classify(batch):
            return batch[:, [2, 0], 0, 0] * 10
        for h, w in [(36, 19), (56, 56), (71, 89)]:
            image = np.zeros((h, w, 3), np.uint8)
            image[:, :, 2] = 255
            mask, *_ = process_image_patch_cnn(image, classify, "cpu")
            self.assertTrue(mask.all())
