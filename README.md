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
3. **Predicted radar images** (`nowcast/imgmodel.py`). A second network predicts the radar itself, 10
   minutes at a time, each step feeding the next, up to 90 minutes. Besides the last hour of radar it
   sees tracked rain cells (`nowcast/cells.py`): patches of rain followed from frame to frame, with their
   size, peak, age, growth, merges and splits, painted over their area and moved with the wind.
4. **Putting it together** (`nowcast/imgrain.py`, `nowcast/engine.py`). The map shows the predicted
   images, with the minutes between them moved along the motion. The chance at your spot combines the
   chance network with the predicted rain at and around it (a fitted logistic model). The rain amount
   comes from the predicted dBZ (Marshall-Palmer), corrected for the 2 km averaging.

![Tracked rain cells](docs/cells.png)

*Tracked rain cells, outlined by stage (yellow new, green growing, white mature, red decaying,
magenta came in from outside the radar). [Animation](docs/cells.gif).*

Inside the IMS area, the forecast for the whole area is computed in the background whenever a new
radar frame arrives (a few seconds); a request only reads it at its position (~20 ms). Without the
model files or PyTorch the app falls back step by step to the simpler methods.

How these choices were made, with the test scores: [docs/RESEARCH.md](docs/RESEARCH.md).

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
    python train_img.py --all --loss v2                            # image network -> nowcast/data/img_model_v2.pt
    python fit_img_rain.py                                         # chance/amount fit -> nowcast/data/img_rain.json

Each training script can also train test versions (`--fold 0..3`) to score against held-out days;
the scripts use at most ~80% of the machine.

## Running on the internet

Security in network modes:
- One shared key (192 random bits); only its SHA-256 hash is stored. The link sets a
  Secure/HttpOnly/SameSite=Lax cookie and the key is removed from the address bar.
- Every wrong key costs a 1 s delay; 5 wrong keys lock an address out for an hour, and a burst of
  wrong keys from everywhere restricts access to recently logged-in addresses.
- Per-address rate limits; at most 2 forecasts calculated at once.
- Strict Content-Security-Policy, no referrer, no framing; Leaflet loaded with SRI hashes.
- GET only, no API docs, generic error messages; details go to `logs/server.log` (queries and keys
  are never logged).

HTTPS: without a domain, a self-signed certificate (each device shows a one-time warning). With a
DuckDNS name, a free Let's Encrypt certificate, proven through a DNS record so only the app's port
needs forwarding:

1. Put your DuckDNS token in `secrets/duckdns.ini` as `dns_duckdns_token=<token>`.
2. `python run.py --set-domain NAME.duckdns.org`, then `python run.py --get-cert`.
3. `python run.py --public` then uses the certificate, keeps the DNS record pointed at the current IP
   and renews the certificate when it has under 30 days left.

Certbot runs from `.certbot-venv` through `tools/certbot_user.py` (no admin rights needed). Local
settings, keys and certificates live in `secrets/`, which is never committed.

## Data and credits

- Radar: [Israel Meteorological Service](https://ims.gov.il); reuse is subject to the IMS terms of use.
  [RainViewer](https://www.rainviewer.com) outside Israel.
- Map: [Leaflet](https://leafletjs.com) with © [OpenStreetMap](https://www.openstreetmap.org/copyright)
  contributors.
- `nowcast/dgmr.py` is a PyTorch port of DeepMind's DGMR generator (Ravuri et al., Nature 2021), whose
  released model is licensed CC BY 4.0; the weights are not included in this repository.
