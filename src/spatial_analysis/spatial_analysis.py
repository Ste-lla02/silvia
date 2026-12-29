import math
import os

import cv2
import numpy as np
import pandas as pd

from src.preprocessing.image_loader import parse_date
from src.segmentation.mask_evaluation import compute_roundness, compute_eccentricity

COLUMNS = ['c_id', 'centroid_y', 'centroid_x', 'perimeter_px', 'perimeter_m', 'area_px', 'area_m2',
           'nn_distance_px', 'nn_distance_m', 'inner_green', 'outer_green', 'vegetation_difference',
           'roundness', 'eccentricity', 'confirmed']
VEGETATION_RULES = ('lower', 'higher', 'none')


class Analysis:
    """Heuristic evaluation of the masks of an image.

    Spatial analysis: perimeter, area, position of the centres and distance of
    each centre from the nearest one. Vegetation analysis: comparison of a
    vegetation index inside each mask and in a ring around it. A mask is
    confirmed as a vegetation pattern when it satisfies the configured rules.
    """

    def __init__(self, conf):
        self.folder = conf.get('analysisfolder')
        self.channels = conf.get('analysis_channels')
        self.max_dist = conf.get('max_dist')
        self._next_c_id = 0
        w = conf.get('real_width_m')
        self.real_width_m = None if (float(w) == 0.0) else float(w)
        h = conf.get('real_height_m')
        self.real_height_m = None if (float(h) == 0.0) else float(h)
        self.vegetation_rule = conf.get('vegetation_rule')
        self.min_vegetation_difference = conf.get('min_vegetation_difference')
        self.min_centre_distance = conf.get('min_centre_distance')
        self.max_centre_distance = conf.get('max_centre_distance')

    def get_channels(self):
        return list(self.channels)

    def get_analysisfolder(self):
        return self.folder

    def get_max_dist(self):
        return self.max_dist

    def save_analysisdata(self, folder_path, data, image_filename, channel_name, kind='analysis'):
        file_name = f"{image_filename}_{channel_name}_{kind}.csv"
        fullpath = os.path.join(folder_path, file_name)
        data.to_csv(fullpath, index=False)
        print(f"Analisi di {image_filename} salvate in {fullpath}")

    def compute_centroid(self, mask_segmentation):
        coords = np.argwhere(mask_segmentation)
        return tuple(coords.mean(axis=0))

    def compute_perimeter_px(self, mask_segmentation) -> float:
        return np.logical_xor(mask_segmentation, np.roll(mask_segmentation, 1, axis=0)).sum() + np.logical_xor(mask_segmentation, np.roll(mask_segmentation, 1, axis=1)).sum()

    def resolution(self, height, width, pixel_size):
        """Metres per pixel (x, y): from real_width_m/real_height_m when given,
        otherwise from the pixel size of the image; None if unknown."""
        if self.real_width_m is not None and self.real_height_m is not None:
            return self.real_width_m / width, self.real_height_m / height
        return pixel_size

    @staticmethod
    def vegetation_inside_outside(mask, index, valid):
        """Mean of the vegetation index inside the mask and in a ring around it,
        as wide as the radius of the mask; pixels outside the area of interest
        are ignored. Values in 0..1; None when there is no pixel to look at."""
        seg = mask['segmentation'].astype(bool)
        radius = max(2, int(round(math.sqrt(seg.sum() / math.pi))))
        ys, xs = np.where(seg)
        if len(ys) == 0:
            return None, None
        top, bottom = max(0, ys.min() - radius), min(seg.shape[0], ys.max() + radius + 1)
        left, right = max(0, xs.min() - radius), min(seg.shape[1], xs.max() + radius + 1)
        window = seg[top:bottom, left:right]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        ring = cv2.dilate(window.astype(np.uint8), kernel).astype(bool) & ~window
        values = index[top:bottom, left:right]
        usable = valid[top:bottom, left:right]
        inner = values[window & usable]
        outer = values[ring & usable]
        inner_mean = float(inner.mean()) / 255.0 if inner.size else None
        outer_mean = float(outer.mean()) / 255.0 if outer.size else None
        return inner_mean, outer_mean

    @staticmethod
    def nearest_distances(centres: np.ndarray) -> np.ndarray:
        """Distance of every centre from the nearest other centre (NaN with a single centre)."""
        count = len(centres)
        if count < 2:
            return np.full(count, np.nan)
        deltas = centres[:, None, :] - centres[None, :, :]
        distances = np.hypot(deltas[..., 0], deltas[..., 1])
        np.fill_diagonal(distances, np.inf)
        return distances.min(axis=1)

    def confirm(self, difference, nn_distance) -> bool:
        """Applies the heuristics: vegetation contrast and distance between centres."""
        if self.vegetation_rule != 'none':
            if difference is None:
                return False
            signed = -difference if self.vegetation_rule == 'lower' else difference
            if signed < self.min_vegetation_difference:
                return False
        if self.min_centre_distance > 0 or self.max_centre_distance > 0:
            if nn_distance is None or np.isnan(nn_distance):
                return False
            if nn_distance < self.min_centre_distance:
                return False
            if 0 < self.max_centre_distance < nn_distance:
                return False
        return True

    def extract_mask_features(self, height, width, masks: list, vegetation=None, valid=None,
                              pixel_size=None) -> pd.DataFrame:
        """One row per mask. ``vegetation`` is the vegetation index of the image (0..255),
        ``valid`` the pixels inside the area of interest, ``pixel_size`` the metres per pixel."""
        resolution = self.resolution(height, width, pixel_size)
        centres = np.array([self.compute_centroid(m['segmentation'])[::-1] for m in masks], dtype=float).reshape(-1, 2)
        nn_px = self.nearest_distances(centres)
        if resolution is not None:
            nn_m = self.nearest_distances(centres * np.array(resolution))
        records = []
        for position, mask in enumerate(masks):
            seg = mask['segmentation']
            cx, cy = centres[position]
            perimeter_px = self.compute_perimeter_px(seg)
            area_px = mask['area']
            inner, outer, difference = None, None, None
            if vegetation is not None:
                usable = valid if valid is not None else np.ones(seg.shape, dtype=bool)
                inner, outer = self.vegetation_inside_outside(mask, vegetation, usable)
                if inner is not None and outer is not None:
                    difference = inner - outer
            mask['inner_green'], mask['outer_green'] = inner, outer
            for key, function in (('roundness', compute_roundness), ('eccentricity', compute_eccentricity)):
                if mask.get(key) is None:
                    mask[key] = function(mask)
            c_id = self._next_c_id
            self._next_c_id += 1
            records.append({
                'c_id': c_id,
                'centroid_y': cy,
                'centroid_x': cx,
                'perimeter_px': perimeter_px,
                'perimeter_m': perimeter_px * math.sqrt(resolution[0] * resolution[1]) if resolution else None,
                'area_px': area_px,
                'area_m2': area_px * resolution[0] * resolution[1] if resolution else None,
                'nn_distance_px': nn_px[position],
                'nn_distance_m': nn_m[position] if resolution else None,
                'inner_green': inner,
                'outer_green': outer,
                'vegetation_difference': difference,
                'roundness': mask['roundness'],
                'eccentricity': mask['eccentricity'],
                'confirmed': self.confirm(difference, nn_px[position]),
            })
            mask['confirmed'] = records[-1]['confirmed']
        return pd.DataFrame.from_records(records, columns=COLUMNS)

    def summarize(self, data: pd.DataFrame, image_filename, channel_name, image_date, valid=None,
                  pixel_size=None, height=None, width=None) -> pd.DataFrame:
        """Figures on the whole image: number of masks, density and distribution of the centres.

        The Clark-Evans index compares the mean distance between nearest centres
        with the one expected for centres placed at random: about 1 for a random
        arrangement, below 1 for clustered centres, above 1 for a regular one."""
        confirmed = data[data['confirmed'] == True]
        area_px = int(valid.sum()) if valid is not None else height * width
        resolution = self.resolution(height, width, pixel_size)
        area_km2 = area_px * resolution[0] * resolution[1] / 1e6 if resolution else None

        def clark_evans(frame):
            distances = frame['nn_distance_px'].dropna()
            if len(frame) < 2 or area_px == 0 or distances.empty:
                return None
            expected = 0.5 / math.sqrt(len(frame) / area_px)
            return float(distances.mean() / expected)

        def mean(frame, column):
            values = frame[column].dropna() if len(frame) else []
            return float(values.mean()) if len(values) else None

        row = {
            'image': image_filename,
            'channel': channel_name,
            'date': parse_date(str(image_date)) if image_date else None,
            'masks': len(data),
            'confirmed': len(confirmed),
            'analysed_area_px': area_px,
            'analysed_area_km2': area_km2,
            'density_per_km2': len(data) / area_km2 if area_km2 else None,
            'confirmed_density_per_km2': len(confirmed) / area_km2 if area_km2 else None,
            'mean_area_m2': mean(data, 'area_m2'),
            'mean_nn_distance_px': mean(data, 'nn_distance_px'),
            'mean_nn_distance_m': mean(data, 'nn_distance_m'),
            'clark_evans_index': clark_evans(data),
            'mean_vegetation_difference': mean(data, 'vegetation_difference'),
        }
        return pd.DataFrame.from_records([row])

    @staticmethod
    def draw_outcome(image, masks):
        """The image with the outline of the masks: green if confirmed, red otherwise."""
        canvas = np.ascontiguousarray(np.array(image.convert('RGB')))
        for mask in masks:
            contours, _ = cv2.findContours(mask['segmentation'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            colour = (0, 255, 0) if mask.get('confirmed') else (255, 0, 0)
            cv2.drawContours(canvas, contours, -1, colour, 1)
        return canvas

    def match_mask_ids(self, prev_df: pd.DataFrame, curr_df: pd.DataFrame, max_dist):
        curr = curr_df.copy()

        if prev_df is None or prev_df.empty:
            return curr

        prev_coords = prev_df[['centroid_x', 'centroid_y']].values
        prev_ids = prev_df['c_id'].values

        curr_coords = curr[['centroid_x', 'centroid_y']].values
        for i, (x, y) in enumerate(curr_coords):
            dists = np.hypot(prev_coords[:, 0] - x,
                             prev_coords[:, 1] - y)
            j = np.argmin(dists)
            if dists[j] <= max_dist:
                curr.at[i, 'c_id'] = int(prev_ids[j])
        return curr

    def add_date(self, curr_df: pd.DataFrame, image_date):
        """Adds the acquisition date of the image: an ISO string (YYYY-MM-DD, or
        YYYY-MM when the day is unknown) or a file name holding it."""
        curr_df['date'] = parse_date(str(image_date)) if image_date else None
        return curr_df
