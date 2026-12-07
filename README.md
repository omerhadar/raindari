# rain-nowcast

Short-range rain prediction for one position from free RainViewer radar.

    pip install -r requirements.txt
    python -m nowcast --lat 32.08 --lon 34.78            # motion from 2 frames
    python -m nowcast --lat 32.08 --lon 34.78 --pairs 3  # motion averaged over 4 frames

How it works:
1. Download the radar tiles around the position (zoom 7, ~1 km/px) and decode colors to dBZ
   with RainViewer's color table (`nowcast/data/rainviewer_colors.csv`).
2. Dense optical flow (OpenCV Farneback) between consecutive frames -> motion field;
   motion is spread from rainy areas into empty ones.
3. Backward semi-Lagrangian extrapolation moves the latest frame forward.
4. Hindcast: the same method predicts the latest frame from older ones and is scored (CSI)
   against what the radar showed, next to "nothing moves" persistence.

Output: tables in the terminal, `out/hindcast.png` (input / predicted / actual) and
`out/forecast.png` (now, +20, +40, +60 min). Downloaded tiles are cached in `.cache/`.

## Web app

    python run.py                        # this computer: http://localhost:8000
    python run.py --lan                  # your Wi-Fi:  https://<lan-ip>:8443
    python run.py --public               # internet:    https://<public-ip>:25565

    python run.py --new-key              # the shared access link (shown once); again = replace key
    python run.py --key-info

Radar: IMS (5-minute frames) inside Israel, RainViewer elsewhere or as a fallback.
The page asks for your location (or tap the map), shows the last hour of radar and a
60-minute forecast per minute, and refreshes every minute.

### Speed

Inside the IMS radar area, one forecast for the whole area is computed in the background
whenever IMS publishes a new frame (`nowcast/engine.py`, ~5-10 s every 5 minutes). A
request only moves a small spot around its position along that motion (~20 ms), and map
images are shared: the area is split into 12 overlapping ~400 km windows. Motion is
measured once per pair of radar frames, at half resolution, and reused. Outside IMS
coverage (RainViewer) each position is computed on request (~3 s) and cached.

### Forecast accuracy and the chance model

Tested on 241 past forecasts from 8 rainy days (`tools/evaluate.py`), the moved radar
image is good for ~20-30 minutes. After that, accuracy drops because showers form and
fade, not because of wrong motion: even the motion that really happened next only
lifts 60-minute CSI from 0.14 to 0.16. So the chance at your spot comes from a small
calibrated model (`nowcast/chance.py`). It looks at how much rain there is 2-40 km
around the place the air comes from, how heavy it is, and whether it grew in the
last 15 minutes. When it says 30%, it rained about 30% of the time.

From 5 minutes on, the chance comes from a small neural network (`nowcast/netmodel.py`,
a U-Net, run on the GPU if there is one) trained on the radar archive. The optical flow
still does the moving: the network gets the radar on a 2 km grid with the frames from
10/20/30 minutes earlier lined up along the motion, plus the motion, the place and the
time of day. It outputs a chance map for every 5 minutes up to 90, computed once per
radar frame (~1 s); each request reads it at the place the air comes from. So it learns
what moving can't explain: showers growing, dying and forming, and where/when they tend to.
Without torch or `nowcast/data/net_model.pt` the app falls back to the simple model.

Tested on 16 rainy days, each block of 4 consecutive days predicted by a network that
never saw them (Brier at points, lower is better; base rate ~0.042):

| lead | simple model | network |
|---|---|---|
| 10 min | 0.0209 | 0.0210 |
| 30 min | 0.0311 | 0.0298 |
| 60 min | 0.0372 | 0.0353 |
| 90 min | 0.0395 | 0.0377 |

Every IMS frame the server sees is kept in `archive/ims/` (~12 MB a day). Retrain as
the season adds rainy days (then restart the server):

    python tools/fetch_archive.py --scan 2026-12-01 2026-12-31   # find rainy days (IMS keeps ~4 months)
    python tools/fetch_archive.py 2026-12-10 ...                  # fetch those days in full
    python tools/build_dataset.py                                  # network examples -> archive/net/
    python tools/train_net.py --fold 0   (1, 2, 3)                 # optional: test versions
    cd tools && python collect.py && python fit_chance.py          # compare simple model vs network
    python fit_chance.py --save                                    # simple model (0-5 min, fallback)
    python train_net.py --all                                      # the app's network (~5 min on a GPU)

### Security (network modes)
- One shared key (192 random bits); only its SHA-256 hash is stored (`secrets/keys.json`). The link
  sets a Secure/HttpOnly/SameSite=Lax cookie and the key is removed from the address bar.
- Every wrong key counts (link or cookie) and costs a 1 s delay. 5 wrong keys from one address ->
  that address is locked out for an hour. 30 wrong keys in an hour from all addresses together ->
  only addresses that logged in within the last 24 h are still checked.
- Per-address rate limits; at most 2 forecasts calculated at once.
- Strict Content-Security-Policy, no referrer, no framing; Leaflet loaded with SRI hashes.
- No API docs, GET only, generic error messages; details go to `logs/server.log`
  (queries and keys are never logged).
- Old radar files are deleted from `.cache/` automatically.
- HTTPS: with a domain, a real Let's Encrypt certificate (below); otherwise self-signed
  (each device shows a one-time warning).

### Domain and certificate (DuckDNS + Let's Encrypt)
1. Create a name at duckdns.org; put the token in `secrets/duckdns.ini` as `dns_duckdns_token=<token>`.
2. `python run.py --set-domain NAME.duckdns.org` then `python run.py --get-cert`.
3. `python run.py --public` serves https://NAME.duckdns.org:25565 with that certificate.

Ownership is proven through a DuckDNS DNS record, so only the app's port needs forwarding.
Certbot (in `.certbot-venv`, run through `tools/certbot_user.py` so it works without admin
rights) is used only to get the certificate; the key and certificate live in `secrets/le/`.
While `--public` runs it updates DuckDNS to the current IP every 6 hours and renews the
certificate when it has under 30 days left, loading it without a restart.
