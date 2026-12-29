import glob
import os
from typing import List

from PIL import Image
import cv2, numpy as np
import pickle
from src.preprocessing.image_loader import load_images, parse_date, sort_key
from src.utils.utils import cv2_to_pil, pil_to_cv2

class State:
    def __init__(self, conf, base_folder: str):
        self.base_folder = base_folder
        self.save_flag = conf.get('save_images')
        self.filetype = conf.get('imagetype')
        self.sensors = conf.get('sensors')
        self.input_directory = base_folder + '/' + conf.get('imagefolder')
        self.cropped_directory = base_folder + '/' + conf.get('croppedfolder')
        self.splitting_directory = base_folder + '/' + conf.get('splittedfolder')
        self.mask_directory = base_folder + '/' + conf.get("maskfolder")
        self.pickle = base_folder + '/' + conf.get('picklefolder')
        self.fusion_directory = base_folder + '/' + conf.get("fusionfolder")
        self.fusion_pickle = base_folder + '/' + conf.get("picklefusionfolder")
        self.clean()

    def clean(self):
        loaded = load_images(self.input_directory, self.filetype, self.sensors)
        self.images = dict()
        for image_name, item in loaded.items():
            self.images[image_name] = {}
            self.images[image_name]['original'] = item['image']
            self.images[image_name]['meta'] = item['meta']
            self.images[image_name]['masks'] = {}

    def get_meta(self, image_name: str) -> dict:
        return self.images[image_name].get('meta') or dict()

    def set_pixel_size(self, image_name: str, size):
        self.images[image_name]['pixel_size'] = size

    def get_pixel_size(self, image_name: str):
        """Metres per pixel (x, y) of the cropped image; None if unknown."""
        return self.images[image_name].get('pixel_size')

    def get_sensor(self, image_name: str):
        return self.get_meta(image_name).get('sensor')

    def get_date(self, image_name: str):
        return self.get_meta(image_name).get('date') or parse_date(image_name)

    def sort_images(self):
        ordered = sorted(self.images.items(), key=lambda x: sort_key(x[0], x[1].get('meta')))
        self.images = dict(ordered)

    def make_overall_image(self, image_name, masks, channel):
        blended = None
        base_image = self.get_channel(image_name, channel)
        if len(masks) > 0:
            h, w = masks[0]['segmentation'].shape
            overlay = np.zeros((h, w, 3), dtype=np.uint8)
            for mask in masks:
                mask_img = mask['segmentation'].astype(np.uint8)
                color = np.random.randint(0, 255, (3,), dtype=np.uint8)
                overlay[mask_img > 0] = color
            if base_image is not None:
                base_img = pil_to_cv2(base_image)
                base_img = cv2.cvtColor(base_img, cv2.COLOR_RGB2BGR)
                alpha = 0.35
                blended = cv2.addWeighted(base_img, 1 - alpha, overlay, alpha, 0)
            else:
                blended = overlay
        return blended

    def remove(self, image_name: str):
        del self.images[image_name]

    def get_base_images(self):
        return list(self.images.keys())

    def get_original(self, image_name: str) -> Image:
        return self.images[image_name]['original']

    def set_original(self, image_name: str, image: Image):
        self.images[image_name]['original'] = image

    def get_channel(self, image_name: str, channel_name: str) -> Image:
        return self.images[image_name][channel_name]

    def get_masks(self, image_name: str, channels: List[str]) -> dict():
        retval = dict()
        for channel in channels:
            if channel not in self.images[image_name]['masks']:
                raise ValueError(f"image {image_name} has no masks for channel '{channel}': "
                                 "run the operation that produces them first")
            retval[channel] = self.images[image_name]['masks'][channel]['singles']
        return retval

    def get_image_shape(self, image_name):
        """Height and width of the image the masks refer to (cropped and scaled)."""
        width, height = self.images[image_name]['cropped'].size
        return height, width

    def add_original(self, image_name, image):
        self.images[image_name]['cropped'] = image
        filename = f"{image_name}_cropped.png"
        self.save_image_and_log(image,self.cropped_directory,filename)

    def get_cropped(self, image_name: str) -> Image:
        return self.images[image_name]['cropped']

    def add_cropped(self, image_name, image):
        self.images[image_name]['cropped'] = image
        filename = f"{image_name}_cropped.png"
        self.save_image_and_log(image,self.cropped_directory,filename)

    def add_channel(self, image_name, image, channel):
        self.images[image_name][channel] = image
        filename = f"{image_name}_{channel}.png"
        self.save_image_and_log(image,self.splitting_directory,filename)

    def add_mask(self, image_name, mask, channel):
        channels = self.images[image_name]['masks'].keys()
        if not channel in channels:
            self.images[image_name]['masks'][channel] = {'singles': list(), 'merged': None}
        self.images[image_name]['masks'][channel]['singles'].append(mask)
        filename = f"{image_name}_{channel}_mask_{mask['id']}.png"
        mask_pillow = cv2_to_pil(mask['segmentation'])
        self.save_image_and_log(mask_pillow, self.mask_directory, filename)

    def add_masks(self, image_name, masks, channel):
        self.images[image_name]['masks'][channel] = {'singles': list(), 'merged': None}
        for mask in masks:
            self.add_mask(image_name, mask, channel)
        merged = self.make_overall_image(image_name, masks, channel)
        self.images[image_name]['masks'][channel]['merged'] = merged
        if merged is not None:
            merged_pillow = cv2_to_pil(merged)
            filename = f"{image_name}_{channel}_mergedmasks.png"
            self.save_image_and_log(merged_pillow, self.mask_directory, filename)

    def save_image_and_log(self, image, directory, filename):
        if self.save_flag:
            os.makedirs(directory, exist_ok=True)  # Crea directory se non esiste
            output_path = os.path.join(directory, filename)
            image.save(output_path)
            print(f"Immagine salvata: {output_path}")

    def save_pickle(self, image_name):
        filename = f'{image_name}.pickle'
        os.makedirs(self.pickle, exist_ok=True)  # Crea directory se non esiste
        output_path = os.path.join(self.pickle,filename)
        with open(output_path, "wb") as f:
            pickle.dump(self.images[image_name], f)

    def check_pickle(self, image_name):
        filename = f'{image_name}.pickle'
        pattern = os.path.join(self.pickle, filename)
        check = glob.glob(pattern)
        return check

    def processed_images(self):
        """Names of the images whose build step has been completed."""
        if not os.path.isdir(self.pickle):
            return []
        return [os.path.splitext(f)[0] for f in os.listdir(self.pickle) if f.endswith(('.pkl', '.pickle'))]

    def load_pickle(self):
        self.images = dict()
        filenames = list(os.listdir(self.pickle)) if os.path.isdir(self.pickle) else []
        for filename in filenames:
            if not filename.endswith(('.pkl', '.pickle')):
                continue
            image_name = os.path.splitext(filename)[0]
            input_path = os.path.join(self.pickle, filename)
            with open(input_path, "rb") as f:
                temp = pickle.load(f)
                self.images[image_name] = temp
        self.sort_images()

    def add_fusion(self, merged_masks, image, image_filename, channel):
        width, height = image.size
        merged_mask = np.zeros((height, width), dtype=bool)
        self.images[image_filename]['masks'][channel] = {'singles': list(), 'merged': None}
        for mask in merged_masks:
            self.add_mask(image_filename, mask, channel)
            merged_mask = np.logical_or(merged_mask, mask['segmentation'])
        self.images[image_filename]['masks'][channel]['merged'] = merged_mask
        binary_image = (merged_mask * 255).astype(np.uint8)
        pil_img = Image.fromarray(binary_image)
        self.images[image_filename][channel] = pil_img
        fusion_filename = f"{image_filename}_fusion.png"
        self.save_image_and_log(pil_img, self.fusion_directory, fusion_filename)

    def clean_fusion(self, image_filename, channel):
        if channel in self.images[image_filename]['masks']:
            self.images[image_filename]['masks'][channel]['singles'] = []

    def get_fusion(self, image_name: str) -> Image:
        return self.images[image_name]['fusion']

    def save_fusion_pickle(self, image_name):
        fusion_filename = f"{image_name}_fusion.pickle"
        os.makedirs(self.fusion_pickle, exist_ok=True)  # Crea directory se non esiste
        output_path = os.path.join(self.fusion_pickle, fusion_filename)
        with open(output_path, "wb") as f:
            pickle.dump(self.images[image_name], f)
