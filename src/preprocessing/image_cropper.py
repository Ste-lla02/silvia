import math

from PIL import Image, ImageDraw
from src.preprocessing.image_loader import earth_to_pixel
from src.utils.utils import adjust_coordinate_rectangle


def area_of_interest(image, configuration, meta=None):
    """Returns the polygon to crop, in pixel coordinates of the image.

    For a georeferenced image the polygon comes from ``areaofinterest_earth``
    (longitude, latitude), so that the same configuration fits images of any size
    and resolution; otherwise ``areaofinterest_image`` (pixels) is used. When
    neither is given the whole image is taken.
    """
    earth = configuration.get('areaofinterest_earth')
    pixels = configuration.get('areaofinterest_image')
    georeferenced = meta is not None and meta.get('crs') and meta.get('transform')
    if georeferenced and earth:
        return earth_to_pixel(earth, meta), 'areaofinterest_earth'
    if pixels:
        return [tuple(p) for p in pixels], 'areaofinterest_image'
    width, height = image.size
    return [(0, 0), (width, 0), (width, height), (0, height)], 'whole image'


def crop_image_with_polygon(image, configuration, meta=None):
    points, origin = area_of_interest(image, configuration, meta)
    scaling_factor = configuration.get("image_scaling")
    width, height = image.size

    x_min, x_max, y_min, y_max = adjust_coordinate_rectangle(points)
    left, upper = max(0, math.floor(x_min)), max(0, math.floor(y_min))
    right, lower = min(width, math.ceil(x_max)), min(height, math.ceil(y_max))
    if right <= left or lower <= upper:
        raise ValueError(f"the area of interest ({origin}: x {x_min:.0f}..{x_max:.0f}, y {y_min:.0f}..{y_max:.0f}) "
                         f"is outside the image, which is {width}x{height} pixels")
    if (left, upper, right, lower) != (math.floor(x_min), math.floor(y_min), math.ceil(x_max), math.ceil(y_max)):
        print(f"The area of interest ({origin}) exceeds the image: cropping limited to the {width}x{height} image")

    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon([(float(x), float(y)) for x, y in points], fill=255)

    result = Image.new("RGBA", image.size)
    result.paste(image, mask=mask)
    result_cropped = result.crop((left, upper, right, lower))

    new_size = (max(1, int(result_cropped.width * scaling_factor)), max(1, int(result_cropped.height * scaling_factor)))
    result_cropped = result_cropped.resize(new_size, Image.LANCZOS)
    return result_cropped
