<h1 align="center">SILVIA
  <br/>
  <sub>Segmentation and Identification for satelLite Vegetation pattern ImAges</sub>
</h1>

<p align="center">
  <a href="https://python.org"><img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white"></a>
  <img alt="OS" src="https://img.shields.io/badge/OS-Linux%20%7C%20macOS%20%7C%20Windows-informational">
  <a href="https://github.com/facebookresearch/segment-anything"><img alt="SAM" src="https://img.shields.io/badge/SAM-v1-blue"></a>
  <a href="https://github.com/Ste-lla02/silvia/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/Ste-lla02/silvia?style=social"></a>
</p>

<p align="center">
  <img src="legacy/Figures/silvia_pipeline.png" alt="SILVIA Pipeline Workflow" width="80%">
</p>

**SILVIA** is a modular image segmentation pipeline designed for the detection and analysis of vegetation patterns in high-resolution satellite imagery.

The framework integrates the Segment Anything Model (SAM) with domain-specific preprocessing, geometric filtering, and multi-channel mask fusion techniques to support robust and reproducible environmental analysis.

**Relation to Other Projects**  

SILVIA is the segmentation and analysis component of the **TITANIA** framework, a modular architecture designed to integrate satellite data acquisition and vegetation pattern analysis within a unified and reproducible workflow.

In particular, SILVIA is designed to process data acquired through **[DAPHNE](https://github.com/stefanomarrone/daphne)**, the data acquisition module of the TITANIA framework.

Beyond environmental monitoring, the SILVIA pipeline has been adapted to other application domains, including medical image analysis. This cross-domain reuse highlights the domain-independent design of the pipeline and its suitability for different image-based analysis tasks.


---

## Motivation

Vegetation patterns such as fairy circles, gaps, rings, and clustered structures are important indicators of ecosystem dynamics, soil conditions, and environmental stress in arid and semi-arid regions.  
However, automated detection of these patterns from satellite imagery remains challenging due to:

- heterogeneous image sources and resolutions,
- absence of labelled datasets,
- sensitivity to noise (e.g., clouds, shadows),
- variability in vegetation appearance.

SILVIA addresses these challenges by combining **foundation-model-based segmentation** with **pre- and post-processing, and fusion strategies**, without requiring supervised training.

---

## Main Features

- **SAM-based segmentation**  
  Automatic generation of segmentation masks without task-specific training.

- **Multi-representation processing**  
  - RGB satellite images,
  - individual spectral channels,
  - vegetation index–derived images (e.g. ExG, NDVI when available).

- **Configurable geometric filtering**
  - area constraints,
  - roundness,
  - eccentricity,
  - segmentation stability and quality scores.

- **Multi-channel mask fusion**  
  Voting-based mechanisms to:
  - reduce false positives (FP),
  - reduce false negatives (FN),  
  depending on the selected fusion policy.

- **Heuristic analysis**  
  Spatial descriptors and inside/outside vegetation comparison to confirm the detected patterns.

- **Research-oriented and extensible**  
  Designed to support experimentation, reproducibility, and adaptation to different domains.

---

## Pipeline Overview

The SILVIA pipeline is structured into five main stages:

1. **Preprocessing**
   - composition of the spectral bands of a scene into an RGB image,
   - cropping of the area of interest and resizing,
   - optional noise filtering and contrast enhancement,
   - spectral decomposition and vegetation index computation.

2. **Mask Generation**
   - application of SAM to each image representation,
   - extraction of geometric and quality attributes.

3. **Filtering**
   - removal of low-quality or geometrically inconsistent masks.

4. **Channel Fusion**
   - voting-based fusion of masks obtained from different channels.

5. **Analysis**
   - spatial descriptors of each mask (perimeter, area, distance from the nearest mask) and of the whole
     image (density, distribution of the centres),
   - comparison of a vegetation index inside and around each mask,
   - confirmation of the masks satisfying the configured heuristics.

---
## Prerequisites

* Python 3.10 or later, with the packages listed in `requirements.txt`:

  ```bash
  pip install -r requirements.txt
  ```

  On a machine without a GPU the CPU build of PyTorch is much smaller:

  ```bash
  pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
  ```

* A running [MongoDB Service](https://github.com/stefanomarrone/mongodb_service), holding the images of
  the experiments (stored there by [DAPHNE](https://github.com/stefanomarrone/daphne)) and receiving the results.
* A SAM checkpoint: the one named in the configuration is downloaded automatically at the first run
  (about 2.4 GB for `vit_h`).

---
## Execution

SILVIA is a web service. It is started with:

```bash
python api_main.py [port] [mongodb_service_address] [mongodb_service_port]
```

Missing arguments are taken from the environment variables `SILVIA_PORT`, `MONGODB_ADDRESS` and
`MONGODB_PORT`, then from the defaults `1814`, `127.0.0.1` and `1812`. `SILVIA_HOST` is the address
the service listens on (default `127.0.0.1`).

### With Docker

```bash
docker compose up -d --build
```

The MongoDB Service must have been started first with its own `docker compose up -d`: SILVIA joins its
network. The service answers on `127.0.0.1:1814`; the folders `models/` (SAM checkpoints) and `data/`
(working files) are shared with the host. The image uses the CPU build of PyTorch; see the `Dockerfile`
for a GPU build.

### API

* **GET /health**: tells whether the service is running.
* **POST /execute**: runs one or more analyses. The body is:

  ```json
  {
    "analyses": [
      {
        "experimentname": "first_experiment",
        "files": ["LANDSAT09_lat-1.346889_lon36.860099_2023-06-01_12_to_2024-05-01_12.zip"],
        "operation": "full",
        "configuration": "[main]\nbasefolder: data\n..."
      }
    ]
  }
  ```

  * `experimentname`: the experiment whose images are read from the MongoDB Service;
  * `files` (optional): the archives to use among those stored for the experiment; all of them by default;
  * `operation` (optional): `full` (default) runs the whole pipeline; `build` runs preprocessing,
    segmentation and filtering; `fusion` and `analysis` run the corresponding stage on an experiment already
    built; `clean` removes the working files of the experiment;
  * `configuration`: the content of the configuration file (see below).

  For each analysis the response reports the outcome, the error message and the archive of the results,
  stored in the MongoDB Service among the files of the experiment as `SILVIA_<experiment>_results.zip`.

A complete request is in `inputs/input.json`.

---
## Configuration

The configuration is an ini file. `basefolder` and `sam_model` are required; every other parameter has a default.

| Section | Parameter | Description |
|---|---|---|
| `main` | `basefolder` | Folder of the working files; each experiment uses a subfolder of its own. |
| `main` | `imagefolder`, `croppedfolder`, `splittedfolder`, `maskfolder`, `fusionfolder`, `picklefolder`, `picklefusionfolder` | Names of the subfolders of an experiment. |
| `main` | `ntfy_topic` | Optional [ntfy.sh](https://ntfy.sh) topic notified at the end of each stage. Nothing is sent when it is missing. |
| `area` | `areaofinterest_earth` | Polygon to analyse, as `(longitude, latitude)` points. Used for georeferenced images. |
| `area` | `areaofinterest_image` | Polygon to analyse, in pixels. Used for images without georeferencing. Without any polygon the whole image is analysed. |
| `area` | `imagetype` | Extension of the input images (`.tif`, `.jpg`, `.png`). |
| `area` | `sensors` | Sensors to process (`MODIS`, `LANDSAT`); all of them if empty. |
| `area` | `channels` | Representations given to SAM: `plain`, `red`, `green`, `blue`, `ndvi_exg`, `ndvi_vari`, `ndvi_tgi`, `ndvi_gli`, `ndvi_ngrdi`. |
| `area` | `image_scaling` | Scaling factor applied after the crop. |
| `preprocessing` | `denoise`, `denoise_size` | Noise filter (`none`, `median`, `gaussian`, `bilateral`) and its window in pixels. |
| `preprocessing` | `enhance` | Contrast enhancement: `none`, `clahe`, `equalize`. |
| `sam` | `sam_model` | Checkpoint file and model kind, e.g. `models/sam_vit_h_4b8939.pth,vit_h`. |
| `sam` | `sam_platform` | `cpu` or `cuda`. |
| `sam` | `points_per_side`, `min_mask_quality`, `min_mask_stability`, `layers`, `crop_n_points_downscale_factor`, `min_mask_region_area` | Parameters of the SAM automatic mask generator. |
| `filters` | `filters` | Constraints to apply, among the `min_`/`max_` pairs below. |
| `filters` | `roundness`, `eccentricity`, `iou`, `stability`, `pixels`, `percentage`, `meters` | Each with a `min_` and a `max_` value. `meters` is the area in square metres, `percentage` the share of the image. |
| `fusion` | `masters`, `slaves` | Channels to fuse. The slaves are combined first, the result is then combined with the masters. |
| `fusion` | `inter_slave_operator`, `inter_master_operator` | `all`: a region is kept if found on every channel; `any`: if found on at least one. |
| `fusion` | `th1`, `th2` | Two masks are the same region if their IoU exceeds `th1`; they are merged into their union if the IoU is at least `th2`, into their intersection otherwise. |
| `fusion` | `fusion_channel` | Name of the channel holding the fused masks. |
| `analysis` | `analysis_channels` | Channels to analyse (default: the fusion channel). |
| `analysis` | `vegetation_index` | Index compared inside and around each mask (default `ndvi_exg`). |
| `analysis` | `vegetation_rule`, `min_vegetation_difference` | `lower`: a mask is confirmed if the index inside is lower than around it by at least the given difference (0..1); `higher`: the opposite; `none`: no check. |
| `analysis` | `min_centre_distance`, `max_centre_distance` | Optional limits, in pixels, on the distance from the nearest mask. |
| `analysis` | `max_dist` | Maximum distance, in pixels, to recognise the same region in consecutive images. |
| `analysis` | `real_width_m`, `real_height_m` | Size of the analysed area in metres, for images without georeferencing. |
| `control` | `save_images` | Whether the intermediate images are saved. |
| `control` | `keep_workfolder` | Whether the working files are kept after a `full` operation. |
| `control` | `clean_images`, `clean_pickles` | What the `clean` operation removes. |

**Input images.** DAPHNE delivers one GeoTIFF per spectral band, named `<scene>.<band>.tif`. SILVIA
groups them by scene and composes the red, green and blue bands into one image (MODIS: bands 1, 4, 3;
Landsat: bands 4, 3, 2). Ordinary RGB images are used as they are.

---
## Output

The archive of the results contains:

- `cropped/`: the analysed area of each image;
- `splitted/`: the representations given to SAM;
- `mask/`: the masks kept by the filters and their overview on every channel;
- `fusion/`: the image of the fused masks;
- `analysis/`: for each image and channel, `*_analysis.csv` (one row per mask: position, perimeter, area,
  distance from the nearest mask, vegetation index inside and outside, shape descriptors, outcome of the
  confirmation), `*_summary.csv` (number and density of the masks, mean distances, Clark-Evans index of the
  distribution of the centres) and `*_confirmed.png` (confirmed masks outlined in green, the others in red).

These outputs can be used for:

- spatial analysis of vegetation patterns,
- temporal comparison across different acquisition times,
- environmental monitoring and ecosystem studies.

---

## Replication Package

The `replication/` directory contains a request and a script that run SILVIA on the images acquired by
the replication package of DAPHNE. See `replication/README.md`.


---

## Acknowledgement

This software has been supported by Italian Ministry of University and Research (MIUR), PNRR PRIN 2022 Project: A multidisciplinary approach to evaluate ecosystems resilience under climate
change (*MatForPat*), Grant no. P2022WC2ZZ.


---

## License
The software is licensed according to the GNU General Public License v3.0 (see License file).

---
## Citation and Contact

**Citation**  

If you find this work useful for your research, please consider citing:

```bibtex
@article{silvia2025,
  title = {Detecting Vegetation Patterns in Satellite Images: {SILVIA}, a Segmentation-Based Approach},
  author = {de Biase, Maria Stella and De Fazio, Roberta and Marrone, Stefano},
  journal = {Procedia Computer Science},
  year = {2025},
  doi = {10.1016/j.procs.2025.10.020}
}
```

**Contact**  
For questions or collaborations:


**Maria Stella de Biase**  
University of Campania “Luigi Vanvitelli”  
📧 mariastella.debiase@unicampania.it

**Stefano Marrone**  
University of Campania “Luigi Vanvitelli”  
📧 stefano.marrone@unicampania.it

---
