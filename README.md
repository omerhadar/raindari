# rain-nowcast

A small web app that forecasts rain for the next 60-90 minutes at your location, from weather radar.
Inside Israel it uses the Israel Meteorological Service (IMS) radar, every 5 minutes; elsewhere, or
as a fallback, RainViewer's free radar. The page shows the last hour of radar, a minute-by-minute
forecast map, the chance of rain at your spot and the rain expected in the next hour.

![Map frames](docs/map_frames.png)

*The latest IMS radar image, then the predicted images the map shows at +10, +30, +60 and +90 minutes.*

## Quick start

    pip install -r requirements.txt
    python run.py                 # this computer: http://localhost:8000

To share it:

    python run.py --new-key       # create the shared access link (shown once); again = replace the key
    python run.py --lan           # your network:  https://<lan-ip>:8443
    python run.py --public        # the internet:  https://<public-ip>:8443 (--port N to change)

A one-off forecast in the terminal (RainViewer, anywhere):

    python -m nowcast --lat 32.08 --lon 34.78

## How it works

1. **Radar and motion.** The radar is decoded from the published images' colors to rain rate and dBZ.
   Dense optical flow between frames gives the motion of the rain.
2. **Chance of rain** (`nowcast/netmodel.py`). A small U-Net sees the radar on a 2 km grid, with older
   frames lined up along the motion, plus the motion, the place and the time of day. It outputs a chance
   map for every 5 minutes up to 90, once per radar frame; each request reads it at the place the air
   comes from. A small calibrated model (`nowcast/chance.py`) covers the first 5 minutes and is the
   fallback without PyTorch.
3. **Predicted radar** (`nowcast/dgmr.py`, `nowcast/dgmrrain.py`). DeepMind's DGMR, a generative model
   of radar, ported to PyTorch and fine-tuned on ~110 rainy days of IMS radar. From the last 4 frames it
   draws 4 possible futures of the whole radar area at ~1 km, every 5 minutes up to 90 minutes, in about
   a second on a GPU. They keep sharp showers instead of blurring into smooth patches.
4. **Putting it together** (`nowcast/engine.py`). The map shows the first future, with the minutes
   between frames moved along the motion. The chance at your spot combines the chance network with the
   futures' rain at and around it (a fitted logistic model); the rain amount is the futures' mean,
   scaled by a fitted factor.
5. **Legacy image network (v2)** (`nowcast/imgmodel.py`, `nowcast/imgrain.py`). The app's own network
   that predicts the radar 10 minutes at a time from the last hour of radar and tracked rain cells
   (`nowcast/cells.py`). It is used, the same way, when there is no GPU or no DGMR weights, and is kept
   for research.

![Tracked rain cells](docs/cells.png)

*Tracked rain cells, outlined by stage (yellow new, green growing, white mature, red decaying,
magenta came in from outside the radar). [Animation](docs/cells.gif).*

Inside the IMS area, the forecast for the whole area is computed in the background whenever a new
radar frame arrives (a few seconds); a request only reads it at its position (~20 ms). Without the
model files, a GPU or PyTorch the app falls back step by step: DGMR, then v2, then the chance network
alone, then the simple model and the radar moved with the wind.

How these choices were made, with the test scores: [docs/RESEARCH.md](docs/RESEARCH.md). The scripts
for those experiments (other network inputs, satellite, DeepMind's DGMR) are in `research/`.

## Training

Every IMS frame the server sees is kept in `archive/ims/` (~12 MB a day). IMS's public feed also keeps
older frames. Retrain as rainy days add up (then restart the server):

    python tools/fetch_archive.py --scan 2026-12-01 2026-12-31   # find rainy days (one frame per hour)
    python tools/fetch_archive.py 2026-12-10 ...                  # fetch those days in full
    python tools/build_dataset.py                                  # chance-network examples -> archive/net/
    cd tools
    python collect.py && python fit_chance.py --save               # simple model (0-5 min, fallback)
    python train_net.py --all                                      # chance network -> nowcast/data/net_model.pt
    python build_frames.py && python build_cells.py && python build_truth.py
    python train_img.py --all --loss v2                            # legacy image network -> nowcast/data/img_model_v2.pt
    python fit_img_rain.py                                         # its chance/amount fit -> nowcast/data/img_rain.json

DGMR (needs DeepMind's released weights, exported once with `research/dgmr_export.py`; a GPU):

    python research/build_dgmr_data.py                             # radar at ~1 km -> archive/dgmr/frames/
    python research/train_dgmr.py --fold 3 --run ft2               # test version, without 4 held-out days
    python research/train_dgmr.py --predict 3 --run ft2            # its forecasts for those days
    python research/fit_dgmr_rain.py --run ft2                     # chance/amount fit -> nowcast/data/dgmr_rain.json
    python research/train_dgmr.py --all --run ft2                  # all days (~3 h on an RTX 4070 Ti)
    python research/train_dgmr.py --export --run ft2               # -> nowcast/data/dgmr_ft.pt

Each training script can also train test versions (`--fold 0..3`) to score against held-out days;
the scripts use at most ~80% of the machine.

## Data and credits

- Radar: [Israel Meteorological Service](https://ims.gov.il); reuse is subject to the IMS terms of use.
  [RainViewer](https://www.rainviewer.com) outside Israel.
- Map: [Leaflet](https://leafletjs.com) with © [OpenStreetMap](https://www.openstreetmap.org/copyright)
  contributors.
- Nowcast: `nowcast/dgmr.py` is a PyTorch port of DeepMind's DGMR generator (Ravuri et al., *Skilful
  precipitation nowcasting using deep generative models of radar*, Nature 2021), whose released model
  is licensed CC BY 4.0; the app uses it fine-tuned on IMS radar. The weights are not included in this
  repository (see Training).
