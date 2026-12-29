from src.utils.configuration import Configuration
import shutil, os, numpy as np, cv2, requests
import rasterio
import numpy as np
from PIL import Image

def leq(a: float, b: float) -> bool:
    return a <= b

def geq(a: float, b: float) -> bool:
    return a >= b

def pil_to_cv2(pil_image):
    cv2_image = np.array(pil_image)
    cv2_image = cv2.cvtColor(cv2_image, cv2.COLOR_RGB2BGR)
    return cv2_image

def cv2_to_pil(cv2_image):
    pil_image = Image.fromarray(cv2_image)
    return pil_image

def adjust_coordinate_rectangle(points):
    x_coords, y_coords = zip(*points)
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    return x_min, x_max, y_min, y_max

def _send_ntfy(topic, message):
    """Posts a notification to the ntfy.sh topic of the configuration, if any.
    The message holds no information on the user or on the machine."""
    if not topic:
        return
    try:
        response = requests.post(f"https://ntfy.sh/{topic}", data=message.encode('utf-8'), timeout=10)
        if response.status_code == 200:
            print(f"Notification sent to topic '{topic}'.")
        else:
            print(f"Failed to send notification: {response.text}")
    except requests.RequestException as e:
        print(f"Failed to send notification: {e}")

def send_ntfy_notification(topic):
    _send_ntfy(topic, "SILVIA: step completed")

def send_ntfy_error(topic, image_name, error):
    _send_ntfy(topic, f"SILVIA: error on image {image_name}: {error}")

def send_ntfy_warning(topic, image_name, error):
    _send_ntfy(topic, f"SILVIA: warning on image {image_name}: {error}")


class FileCleaner():
    folder_register = {
        'image': ('clean_images',['croppedfolder', 'splittedfolder', 'maskfolder']),
        'pickle': ('clean_pickles',['picklefolder'])
    }

    def __init__(self, conf: Configuration):
        self.conf = conf

    def clean(self):
        for folder_kind in FileCleaner.folder_register.keys():
            flag_name, folder_names = FileCleaner.folder_register[folder_kind]
            flag = self.conf.get(flag_name)
            if flag:
                for folder_name in folder_names:
                    folder = self.conf.get(folder_name)
                    shutil.rmtree(folder)
                    os.makedirs(folder)


def wget_download(url,output_path):
    resp = requests.get(url)
    with open(output_path, "wb") as f:
        f.write(resp.content)
    return True

def messagemaker(image_flag, data_flag):
    responses = {
        (True, True): 'no error',
        (True, False): 'error in data retrival',
        (False, True): 'error in image retrival',
        (False, False): 'error in both retrivals'
    }
    message = responses[(image_flag, data_flag)]
    return message

def normalize_band(band):
    band = band.astype(np.float32)
    band = np.nan_to_num(band)
    return ((band - band.min()) / (band.max() - band.min()) * 255).astype(np.uint8)

def tif_to_png(tif_image):
    bands_norm = [normalize_band(b) for b in tif_image]
    if len(bands_norm) >= 3:
        rgb = np.stack(bands_norm[:3], axis=-1)
    else:
        rgb = np.stack([bands_norm[0]] * 3, axis=-1)
    return rgb.astype(np.uint8)
