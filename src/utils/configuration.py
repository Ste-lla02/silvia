import ast
from configparser import ConfigParser

DENOISERS = ('none', 'median', 'gaussian', 'bilateral')
ENHANCERS = ('none', 'clahe', 'equalize')
VEGETATION_INDICES = ('ndvi_vari', 'ndvi_tgi', 'ndvi_gli', 'ndvi_ngrdi', 'ndvi_exg')
VEGETATION_RULES = ('lower', 'higher', 'none')


class Configuration:
    """Parameters of one analysis, read from the content of an ini file.

    Every request builds its own instance: nothing is shared between requests.
    """

    def __init__(self, content: str):
        self.board = dict()
        self.load(content)

    def get(self, key):
        return self.board[key]

    def put(self, key, value):
        self.board[key] = value

    @staticmethod
    def tolist(value):
        if value is None:
            return []
        return [x.strip() for x in str(value).split(',') if x.strip()]

    @staticmethod
    def choice(value, key, allowed):
        value = str(value).strip().lower()
        if value not in allowed:
            raise ValueError(f"parameter '{key}' must be one of: " + ', '.join(allowed))
        return value

    @staticmethod
    def tobool(value):
        return str(value).strip().lower() in ('true', 'yes', '1', 'on')

    def load(self, configuration_content: str):
        reader = ConfigParser()
        reader.read_string(configuration_content)

        def option(section, key, default=None):
            if not reader.has_section(section):
                return default
            value = reader.get(section, key, fallback=None)
            return default if value is None or value.strip() == '' else value.strip()

        def required(section, key):
            value = option(section, key)
            if value is None:
                raise ValueError(f"missing parameter '{key}' in section [{section}] of the configuration")
            return value

        def literal(section, key):
            value = option(section, key)
            if value is None:
                return None
            try:
                return ast.literal_eval(value)
            except (ValueError, SyntaxError):
                raise ValueError(f"parameter '{key}' in section [{section}] is not a valid list of points")

        try:
            # Main
            self.put('basefolder', required('main', 'basefolder'))
            self.put('imagefolder', option('main', 'imagefolder', 'src'))
            self.put('croppedfolder', option('main', 'croppedfolder', 'cropped'))
            self.put('splittedfolder', option('main', 'splittedfolder', 'splitted'))
            self.put('maskfolder', option('main', 'maskfolder', 'mask'))
            self.put('picklefolder', option('main', 'picklefolder', 'dumps'))
            self.put('picklefusionfolder', option('main', 'picklefusionfolder', 'fusion_dumps'))
            self.put('fusionfolder', option('main', 'fusionfolder', 'fusion'))
            self.put('ntfy_topic', option('main', 'ntfy_topic'))
            # General
            self.put('epsilon_ndvi', float(option('general', 'epsilon_ndvi', 0.2)))
            # Area
            self.put('areaofinterest_earth', literal('area', 'areaofinterest_earth'))
            self.put('areaofinterest_image', literal('area', 'areaofinterest_image'))
            self.put('imagetype', option('area', 'imagetype', '.jpg'))
            self.put('sensors', self.tolist(option('area', 'sensors')))
            self.put('image_scaling', float(option('area', 'image_scaling', 0.2)))
            self.put('channels', self.tolist(option('area', 'channels', 'plain')))
            # Preprocessing
            self.put('denoise', self.choice(option('preprocessing', 'denoise', 'none'), 'denoise', DENOISERS))
            self.put('denoise_size', int(option('preprocessing', 'denoise_size', 3)))
            self.put('enhance', self.choice(option('preprocessing', 'enhance', 'none'), 'enhance', ENHANCERS))
            # SAM
            model = self.tolist(required('sam', 'sam_model'))
            if len(model) != 2:
                raise ValueError("parameter 'sam_model' must be '<checkpoint file>,<model kind>'")
            self.put('sam_model', model[0])
            self.put('sam_kind', model[1])
            self.put('sam_platform', option('sam', 'sam_platform', 'cpu'))
            self.put('points_per_side', int(option('sam', 'points_per_side', 32)))
            self.put('min_mask_quality', float(option('sam', 'min_mask_quality', 0.8)))
            self.put('min_mask_stability', float(option('sam', 'min_mask_stability', 0.9)))
            self.put('layers', int(option('sam', 'layers', 1)))
            self.put('crop_n_points_downscale_factor', int(option('sam', 'crop_n_points_downscale_factor', 2)))
            self.put('min_mask_region_area', int(option('sam', 'min_mask_region_area', 50)))
            # Filtering
            self.put('filters', self.tolist(option('filters', 'filters')))
            self.put('min_roundness', float(option('filters', 'min_roundness', 0)))
            self.put('max_roundness', float(option('filters', 'max_roundness', 1)))
            self.put('min_eccentricity', float(option('filters', 'min_eccentricity', 0)))
            self.put('max_eccentricity', float(option('filters', 'max_eccentricity', 1)))
            self.put('min_iou', float(option('filters', 'min_iou', 0)))
            self.put('max_iou', float(option('filters', 'max_iou', 1)))
            self.put('min_stability', float(option('filters', 'min_stability', 0)))
            self.put('max_stability', float(option('filters', 'max_stability', 1)))
            self.put('min_meters', float(option('filters', 'min_meters', 0)))
            self.put('max_meters', float(option('filters', 'max_meters', 'inf')))
            self.put('max_percentage', float(option('filters', 'max_percentage', 100)))
            self.put('min_percentage', float(option('filters', 'min_percentage', 0)))
            self.put('max_pixels', float(option('filters', 'max_pixels', 'inf')))
            self.put('min_pixels', float(option('filters', 'min_pixels', 0)))
            # Control
            self.put('save_images', self.tobool(option('control', 'save_images', True)))
            self.put('clean_images', self.tobool(option('control', 'clean_images', True)))
            self.put('clean_pickles', self.tobool(option('control', 'clean_pickles', True)))
            self.put('keep_workfolder', self.tobool(option('control', 'keep_workfolder', False)))
            # Fusion
            self.put('masters', self.tolist(option('fusion', 'masters')))
            self.put('slaves', self.tolist(option('fusion', 'slaves')))
            self.put('inter_slave_operator', option('fusion', 'inter_slave_operator', 'any'))
            self.put('inter_master_operator', option('fusion', 'inter_master_operator', 'any'))
            self.put('fusion_channel', option('fusion', 'fusion_channel', 'fusion'))
            self.put('th1', float(option('fusion', 'th1', 0)))
            self.put('th2', float(option('fusion', 'th2', 0.5)))
            # Analysis
            channels = self.tolist(option('analysis', 'analysis_channels'))
            self.put('analysis_channels', channels or [self.get('fusion_channel')])
            self.put('analysisfolder', option('analysis', 'analysisfolder', 'analysis'))
            self.put('max_dist', float(option('analysis', 'max_dist', 20.0)))
            self.put('real_height_m', float(option('analysis', 'real_height_m', 0.0)))
            self.put('real_width_m', float(option('analysis', 'real_width_m', 0.0)))
            index = option('analysis', 'vegetation_index', 'ndvi_exg')
            self.put('vegetation_index', self.choice(index, 'vegetation_index', VEGETATION_INDICES))
            rule = option('analysis', 'vegetation_rule', 'lower')
            self.put('vegetation_rule', self.choice(rule, 'vegetation_rule', VEGETATION_RULES))
            self.put('min_vegetation_difference', float(option('analysis', 'min_vegetation_difference', 0.0)))
            self.put('min_centre_distance', float(option('analysis', 'min_centre_distance', 0.0)))
            self.put('max_centre_distance', float(option('analysis', 'max_centre_distance', 0.0)))
        except ValueError as e:
            raise ValueError(f'invalid configuration: {e}') from e
