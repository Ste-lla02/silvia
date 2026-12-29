"""Discovery and composition of the input images.

DAPHNE delivers one single-band GeoTIFF per spectral band, named
``<scene>.<band>.tif`` (e.g. ``2023_06_10.sur_refl_b01.tif`` for MODIS or
``LC09_168061_20231002.SR_B4.tif`` for Landsat). This module groups the band
files by scene, composes them into one RGB image and keeps the metadata
(sensor, acquisition date, georeferencing) needed by the following steps.
Ordinary images (jpg, png, multi-band tif) are loaded as they are.
"""
import math
import os
import re
from datetime import date

import numpy as np
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import transform as warp_transform

RASTER_EXTENSIONS = ('.tif', '.tiff')
UNKNOWN_SENSOR = 'UNKNOWN'

# sensor name, band-name pattern, band number of each RGB channel and, when a
# band is not available, the band used in its place
SENSORS = [
    {
        'name': 'MODIS',
        'pattern': re.compile(r'^sur_refl_b0*(\d+)$', re.IGNORECASE),
        'rgb': {'red': 1, 'green': 4, 'blue': 3},
        'fallback': {'green': 2},   # near infrared: false-colour composite
    },
    {
        'name': 'LANDSAT',
        'pattern': re.compile(r'^SR_B0*(\d+)$', re.IGNORECASE),
        'rgb': {'red': 4, 'green': 3, 'blue': 2},
        'fallback': {},
    },
]

FULL_DATE = re.compile(r'(?<!\d)((?:19|20)\d{2})[_-]?(0[1-9]|1[0-2])[_-]?(0[1-9]|[12]\d|3[01])(?!\d)')
MONTH_DATE = re.compile(r'(?<!\d)((?:19|20)\d{2})[_-]?(0[1-9]|1[0-2])')


def parse_date(name: str):
    """Returns the acquisition date found in a file name as an ISO string:
    ``YYYY-MM-DD`` or, when the day is not there, ``YYYY-MM``; None if no date is found."""
    for match in FULL_DATE.finditer(name):
        year, month, day = (int(x) for x in match.groups())
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            continue
    match = MONTH_DATE.search(name)
    if match:
        return f'{match.group(1)}-{match.group(2)}'
    return None


def _sanitize(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9_-]+', '_', name).strip('_')


def _identify(band_names):
    """Returns (sensor description, {band number: band name}) for a group of band names."""
    for sensor in SENSORS:
        numbers = dict()
        for band_name in band_names:
            match = sensor['pattern'].match(band_name)
            if match:
                numbers[int(match.group(1))] = band_name
        if len(numbers) == len(band_names):
            return sensor, numbers
    return None, dict()


def _read_band(path):
    with rasterio.open(path) as source:
        band = source.read(1, masked=True)
        crs = source.crs.to_wkt() if source.crs else None
        transform = tuple(source.transform)[:6] if source.crs else None
    data = np.ma.filled(band.astype(np.float32), np.nan)
    return data, crs, transform


def _stretch(bands):
    """Maps the bands on 0-255 with one linear stretch (2nd-98th percentile of the
    valid pixels) shared by all the bands, so that the ratios between them are kept."""
    stack = np.stack(bands, axis=-1)
    valid = np.isfinite(stack)
    if not valid.any():
        raise ValueError('the image has no valid pixels')
    low, high = np.percentile(stack[valid], [2, 98])
    if high <= low:
        high = low + 1.0
    scaled = (np.nan_to_num(stack, nan=low) - low) / (high - low)
    return (np.clip(scaled, 0.0, 1.0) * 255).astype(np.uint8)


def _compose(scene, band_files):
    """Builds the RGB image of a scene delivered as one file per band."""
    sensor, numbers = _identify(list(band_files.keys()))
    used = dict()
    if sensor is not None:
        for channel, number in sensor['rgb'].items():
            if number not in numbers and channel in sensor['fallback']:
                replacement = sensor['fallback'][channel]
                if replacement in numbers:
                    print(f"{scene}: band {number} ({channel}) not available, "
                          f"using band {replacement}: the composite is in false colours")
                    number = replacement
            if number not in numbers:
                raise ValueError(f"{scene}: missing band for the {channel} channel "
                                 f"(available: {', '.join(sorted(band_files))})")
            used[channel] = numbers[number]
        sensor_name = sensor['name']
    else:
        names = sorted(band_files)
        if len(names) < 3:
            names = [names[0]] * 3
        else:
            print(f"{scene}: unknown band names, using {names[:3]} as red, green and blue")
        used = dict(zip(('red', 'green', 'blue'), names[:3]))
        sensor_name = UNKNOWN_SENSOR
    bands, crs, transform, shape = [], None, None, None
    for channel in ('red', 'green', 'blue'):
        data, crs, transform = _read_band(band_files[used[channel]])
        if shape is not None and data.shape != shape:
            raise ValueError(f"{scene}: the bands have different sizes ({shape} and {data.shape})")
        shape = data.shape
        bands.append(data)
    image = Image.fromarray(_stretch(bands), 'RGB')
    return image, {'sensor': sensor_name, 'bands': used, 'crs': crs, 'transform': transform}


def _load_raster(path):
    """Loads a tif holding the whole image: the first three bands, or the only one, are used."""
    with rasterio.open(path) as source:
        count = min(source.count, 3)
        data = source.read(list(range(1, count + 1)), masked=True)
        crs = source.crs.to_wkt() if source.crs else None
        transform = tuple(source.transform)[:6] if source.crs else None
        is_bytes = all(dtype == 'uint8' for dtype in source.dtypes[:count])
    bands = [np.ma.filled(band.astype(np.float32), np.nan) for band in data]
    if len(bands) < 3:
        bands = [bands[0]] * 3
    if is_bytes:
        pixels = np.nan_to_num(np.stack(bands, axis=-1)).astype(np.uint8)
    else:
        pixels = _stretch(bands)
    return Image.fromarray(pixels, 'RGB'), {'sensor': UNKNOWN_SENSOR, 'bands': None, 'crs': crs, 'transform': transform}


def load_images(input_directory: str, filetype: str, sensors=None) -> dict:
    """Loads the images found in the input folder (subfolders included).

    Returns ``{image name: {'image': PIL RGB image, 'meta': {...}}}`` sorted by
    sensor and acquisition date. ``sensors`` restricts the result to the listed
    sensors (case insensitive); when empty, every image is returned.
    """
    wanted = [s.upper() for s in (sensors or []) if s]
    extension = filetype.lower()
    extensions = RASTER_EXTENSIONS if extension in RASTER_EXTENSIONS else (extension,)
    scenes, singles = dict(), list()
    for folder, _, filenames in os.walk(input_directory):
        for filename in sorted(filenames):
            if not filename.lower().endswith(extensions):
                continue
            path = os.path.join(folder, filename)
            parts = os.path.splitext(filename)[0].split('.')
            if extensions == RASTER_EXTENSIONS and len(parts) >= 2:
                scene, band = '.'.join(parts[:-1]), parts[-1]
                scenes.setdefault(scene, dict())[band] = path
            else:
                singles.append((parts[0], path))
    loaded = list()
    for scene, band_files in scenes.items():
        try:
            image, meta = _compose(scene, band_files)
        except Exception as e:
            print(f'{scene}: image discarded, {e}')
            continue
        loaded.append((scene, image, meta))
    for scene, path in singles:
        try:
            if extensions == RASTER_EXTENSIONS:
                image, meta = _load_raster(path)
            else:
                image = Image.open(path).convert('RGB')
                meta = {'sensor': UNKNOWN_SENSOR, 'bands': None, 'crs': None, 'transform': None}
        except Exception as e:
            print(f'{scene}: image discarded, {e}')
            continue
        loaded.append((scene, image, meta))
    images = dict()
    for scene, image, meta in loaded:
        if wanted and meta['sensor'] not in wanted:
            continue
        meta['date'] = parse_date(scene)
        known = meta['sensor'] != UNKNOWN_SENSOR
        name = _sanitize(f"{meta['sensor']}_{scene}" if known else scene)
        while name in images:
            name += '_bis'
        images[name] = {'image': image, 'meta': meta}
    ordered = sorted(images.items(), key=lambda x: sort_key(x[0], x[1]['meta']))
    return dict(ordered)


def sort_key(name, meta):
    meta = meta or dict()
    return meta.get('sensor') or '', meta.get('date') or '', name


def earth_to_pixel(points, meta):
    """Converts (longitude, latitude) points into (column, row) pixel coordinates
    of a georeferenced image."""
    longitudes = [p[0] for p in points]
    latitudes = [p[1] for p in points]
    xs, ys = warp_transform('EPSG:4326', CRS.from_wkt(meta['crs']), longitudes, latitudes)
    inverse = ~Affine(*meta['transform'])
    return [inverse * (x, y) for x, y in zip(xs, ys)]


def _haversine(lon1, lat1, lon2, lat2) -> float:
    radius = 6371000.0
    lon1, lat1, lon2, lat2 = map(math.radians, (lon1, lat1, lon2, lat2))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def pixel_size(meta, configuration, cropped_size):
    """Width and height in metres of a pixel of the cropped (and scaled) image.

    They come from the georeferencing of the image; for an image without it they
    are derived from the extent of ``areaofinterest_earth``, which is then taken
    as the area covered by the cropped image. None when neither is available.
    """
    meta = meta or dict()
    scaling = configuration.get('image_scaling')
    if meta.get('crs') and meta.get('transform'):
        crs = CRS.from_wkt(meta['crs'])
        transform = Affine(*meta['transform'])
        width, height = abs(transform.a), abs(transform.e)
        if crs.is_geographic:
            # pixel expressed in degrees: converted at the latitude of the image origin
            longitude, latitude = transform.c, transform.f
            width = _haversine(longitude, latitude, longitude + width, latitude)
            height = _haversine(longitude, latitude, longitude, latitude - height)
        else:
            factor = crs.linear_units_factor[1]
            width, height = width * factor, height * factor
        return width / scaling, height / scaling
    earth = configuration.get('areaofinterest_earth')
    if earth:
        longitudes = [p[0] for p in earth]
        latitudes = [p[1] for p in earth]
        middle = (min(latitudes) + max(latitudes)) / 2
        width = _haversine(min(longitudes), middle, max(longitudes), middle)
        height = _haversine(min(longitudes), min(latitudes), min(longitudes), max(latitudes))
        return width / cropped_size[0], height / cropped_size[1]
    return None
