# SILVIA replication package

This package runs SILVIA on the images acquired by the replication package of
[DAPHNE](https://github.com/stefanomarrone/daphne): a Landsat 9 scene of the Nairobi area
(experiment `first_experiment`).

## Content

* `input.json`: the request sent to SILVIA, i.e. the experiment to analyse, the archive to use among
  those stored by DAPHNE and the configuration of the pipeline;
* `replication_package.py`: the script sending the request to the `POST /execute` endpoint.

## Steps

1. Start the [MongoDB Service](https://github.com/stefanomarrone/mongodb_service):
   `docker compose up -d` in its folder.
2. Start DAPHNE and run its replication package (see its `replication/README.md`): the images of
   `first_experiment` are now stored in the MongoDB Service.
3. Start SILVIA: `docker compose up -d` in the root folder of this repository (or
   `python api_main.py`, see the main README).
4. Run the package:

   ```bash
   python replication/replication_package.py
   ```

   The arguments are optional: `replication_package.py [host] [port] [input file] [operation]`
   (defaults: `127.0.0.1`, `1814`, `input.json`, `full`).

At the first run SILVIA downloads the SAM checkpoint (`sam_vit_h_4b8939.pth`, about 2.4 GB) into
`models/`. On a CPU the analysis of the image takes about four minutes.

## Expected result

```json
{
  "reponses": [
    {
      "configurationname": "first_experiment",
      "response": true,
      "errormessage": "no error",
      "files": [
        {
          "filename": "SILVIA_first_experiment_results.zip",
          "result": true
        }
      ]
    }
  ]
}
```

The results are stored in the MongoDB Service among the files of the experiment and can be
downloaded with:

```bash
curl -o results.zip "http://127.0.0.1:1812/matforpat?configuration_name=first_experiment&filename=SILVIA_first_experiment_results.zip"
```

The archive contains:

* `cropped/`: the area of interest cut out of the RGB composite of the scene;
* `splitted/`: the spectral channels given to SAM;
* `mask/`: the masks kept by the filters, one image each, and their overview on every channel;
* `fusion/`: the image of the fused masks;
* `analysis/`: `*_analysis.csv` (one row per mask: position, perimeter, area, distance from the
  nearest mask, vegetation index inside and outside, outcome of the confirmation),
  `*_summary.csv` (figures on the whole image) and `*_confirmed.png` (confirmed masks outlined in
  green, the others in red).

The number of masks may change slightly with the version of PyTorch and with the hardware. Earth
Engine may also deliver a different scene if its catalogue changes: the results then change
accordingly.
