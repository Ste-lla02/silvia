import os

import numpy as np
from PIL import Image

from src.core.core_model import State
from src.preprocessing.enhancement import preprocess_image
from src.preprocessing.image_loader import pixel_size
from src.segmentation.image_fusion import Fusion
from src.segmentation.evaluator import MaskFeaturing
from src.preprocessing.image_cropper import crop_image_with_polygon
from src.preprocessing.preprocessing import splitting_broker
from src.segmentation.sam_generator import Segmenter
from src.spatial_analysis.spatial_analysis import Analysis
from src.utils.configuration import Configuration
from src.segmentation.mask_evaluation import compute_roundness, compute_eccentricity
from src.utils.utils import FileCleaner, send_ntfy_notification, send_ntfy_error
from itertools import chain

class Processor:
    def __init__(self, conf: Configuration, base_folder: str):
        self.conf = conf
        self.base_folder = base_folder
        self.images = State(self.conf, base_folder)
        self.errors = dict()

    def full_process(self):
        self.build()
        self.fusion()
        self.analysis()

    def build(self):
        # Starting
        topic = self.conf.get('ntfy_topic')
        if not self.images.get_base_images():
            raise ValueError('no image to process among the files of the experiment')
        segmenter = None
        for image_filename in self.images.get_base_images():
            # Cropping
            image_name = os.path.basename(image_filename).split('.')[0]
            if not self.images.check_pickle(image_name):
                image = self.images.get_original(image_name)
                try:
                    meta = self.images.get_meta(image_name)
                    cropped_image = crop_image_with_polygon(image, self.conf, meta)
                    # Noise filtering and enhancement
                    cropped_image = preprocess_image(cropped_image, self.conf)
                    size = pixel_size(meta, self.conf, cropped_image.size)
                    self.images.set_pixel_size(image_name, size)
                    pixel_area = size[0] * size[1] if size else None
                    self.images.add_cropped(image_name, cropped_image)
                    # Splitting
                    channels = self.conf.get('channels')
                    for channel in channels:
                        splitting_function = splitting_broker[channel]
                        splitted = splitting_function(cropped_image, image_name)
                        self.images.add_channel(image_name, splitted, channel)
                    # Segmentation
                    if segmenter is None:
                        # the model is loaded once for all the images
                        segmenter = Segmenter(self.conf)
                    f = MaskFeaturing(self.conf)
                    for channel in channels:
                        to_segment = self.images.get_channel(image_name, channel)
                        print(f"Masks Generation is running for image {image_name} channel {channel}...")
                        masks = segmenter.mask_generation(to_segment, pixel_area)
                        print(f"Filtering for image {image_name} channel {channel}...")
                        masks = list(filter(lambda x: f.filter(x), masks))
                        self.images.add_masks(image_name, masks, channel)
                    # Serializing
                    self.images.save_pickle(image_name)
                except Exception as e:
                    print(image_name + ': ' +  str(e))
                    self.errors[image_name] = str(e)
                    send_ntfy_error(topic, image_name, str(e))
                finally:
                    self.images.remove(image_name)
        if self.errors and not self.images.processed_images():
            details = '; '.join(f'{name}: {error}' for name, error in self.errors.items())
            raise ValueError('no image could be processed (' + details + ')')
        send_ntfy_notification(topic)

    def fusion(self):
        topic = self.conf.get('ntfy_topic')
        self.images.load_pickle()
        fusion_engine = Fusion(self.conf)
        fusion_channel = fusion_engine.get_fusion_channel()
        channel_names = fusion_engine.get_channels()
        for image_filename in self.images.get_base_images():
            print(f"Fusion is running for image {image_filename}...")
            image = self.images.get_cropped(image_filename)
            masks = self.images.get_masks(image_filename, channel_names)
            self.images.clean_fusion(image_filename, fusion_channel)
            for mask in chain.from_iterable(masks.values()):
                mask['merged'] = False
            merged_masks = fusion_engine.mask_voting(masks, channel_names)
            # the fused masks get the descriptors used by the analysis
            for mask in merged_masks:
                mask['roundness'] = compute_roundness(mask)
                mask['eccentricity'] = compute_eccentricity(mask)
            print(f"Number of merged masks {len(merged_masks) if merged_masks else 0}")
            self.images.add_fusion(merged_masks, image, image_filename, fusion_channel)
            # Serializing
            self.images.save_fusion_pickle(image_filename)
            self.images.save_pickle(image_filename)
        send_ntfy_notification(topic)

    def analysis(self):
        topic = self.conf.get('ntfy_topic')
        self.images.load_pickle()
        analysis_engine = Analysis(self.conf)
        channel_names = analysis_engine.get_channels()
        folder_path = os.path.join(self.base_folder, analysis_engine.get_analysisfolder())
        os.makedirs(folder_path, exist_ok=True)
        max_dist = analysis_engine.get_max_dist()
        prev_dfs = {ch: None for ch in channel_names}
        prev_sensor = None
        for image_filename in self.images.get_base_images():
            # images of different sensors are not comparable: the tracking starts again
            sensor = self.images.get_sensor(image_filename)
            if sensor != prev_sensor:
                prev_dfs = {ch: None for ch in channel_names}
                prev_sensor = sensor
            masks = self.images.get_masks(image_filename, channel_names)
            cropped = self.images.get_cropped(image_filename)
            # vegetation index of the image and pixels inside the area of interest
            index_function = splitting_broker[self.conf.get('vegetation_index')]
            vegetation = np.array(index_function(cropped, image_filename))
            valid = np.array(cropped.getchannel('A')) > 0
            size = self.images.get_pixel_size(image_filename)
            image_date = self.images.get_date(image_filename)
            for channel_name in channel_names:
                print(f"Analysis is running for image {image_filename} and channel {channel_name}...")
                height, width = self.images.get_image_shape(image_filename)
                curr_df = analysis_engine.extract_mask_features(height, width, masks[channel_name], vegetation, valid, size)
                curr_df = analysis_engine.add_date(curr_df, image_date)
                if prev_dfs[channel_name] is not None:
                    curr_df = analysis_engine.match_mask_ids(prev_dfs[channel_name], curr_df, max_dist)
                summary = analysis_engine.summarize(curr_df, image_filename, channel_name, image_date, valid, size, height, width)
                # Serializing
                analysis_engine.save_analysisdata(folder_path, curr_df, image_filename, channel_name)
                analysis_engine.save_analysisdata(folder_path, summary, image_filename, channel_name, 'summary')
                outcome = Image.fromarray(analysis_engine.draw_outcome(cropped, masks[channel_name]))
                outcome.save(os.path.join(folder_path, f"{image_filename}_{channel_name}_confirmed.png"))
                prev_dfs[channel_name] = curr_df
            # Serializing
            # images.save_pickle(image_filename)
        send_ntfy_notification(topic)


# todo: aggiungere al processor
def clean(conf: Configuration):
    cleaner = FileCleaner(conf)
    cleaner.clean()
