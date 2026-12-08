# Research notes

How the forecast got to where it is: what was tested, the scores, and why things were kept or dropped.
The app itself is described in the [README](../README.md).

Unless noted, tests use rainy days from the IMS archive split into 4 blocks of consecutive days; each
block is predicted by a version trained without it (a storm lasting several days stays in one block).

## Moving the radar is good for ~20-30 minutes

Moving the latest radar image along the measured motion (optical flow), tested on 241 past forecasts
from 8 rainy days (`tools/evaluate.py`), is useful for about 20-30 minutes. After that, accuracy drops
because showers form and fade, not because of wrong motion: even the motion that really happened next
only lifts 60-minute CSI from 0.14 to 0.16. So the forecast needs to learn growth and decay, not just
better motion. That led to the chance models and the networks below.

## Chance of rain: simple model vs network

A small calibrated model (`nowcast/chance.py`, fitted by `tools/fit_chance.py`) looks at the rain 2-40 km
around the place the air comes from, how heavy it is and whether it grew in the last 15 minutes. A small
U-Net (`nowcast/netmodel.py`) does the same job from the radar itself. On 16 rainy days (Brier score at
points, lower is better; base rate ~0.042):

| lead | simple model | network |
|---|---|---|
| 10 min | 0.0209 | 0.0210 |
| 30 min | 0.0311 | 0.0298 |
| 60 min | 0.0372 | 0.0353 |
| 90 min | 0.0395 | 0.0377 |

Decision: the network from 5 minutes on, the simple model for 0-5 minutes and as the fallback.
Other inputs for the network (terrain, weather-model conditions, sea temperature, rain cells) can be
compared with `research/fetch_env.py`, `research/run_variants.py` and `python tools/train_net.py --compare`.

## Predicting the radar images

### The first loss dried the rain up

The image network (`nowcast/imgmodel.py`) first learned only the error at each 2 km cell. A shower
predicted 5 km off was punished twice (once where it is, once where it should be), so the network learned
to drop uncertain rain: by 90 minutes it showed only 9% of the real rain area. The v2 loss
(`loss_v2` in `tools/train_img.py`) adds the error over ~10 and ~40 km areas, scores for rain at 20 and
35 dBZ, and a penalty on the total rain area.

![Real radar vs predictions](prediction_v1_v2.png)

*A held-out day (2 Dec 2026, 11:10). Rows: the real radar, moving the latest radar with the wind, the
first network ("old net", dries up), the v2 loss ("new net"). "area" is the predicted rain area as a share
of the real one.*

### Scores of v2 vs moving the radar

| lead | CSI 20 dBZ, wind | CSI 20 dBZ, v2 | FSS 40 km, wind | FSS 40 km, v2 | rain area vs real, wind | rain area vs real, v2 |
|---|---|---|---|---|---|---|
| 10 min | 0.494 | 0.504 | 0.967 | 0.973 | 0.88 | 0.97 |
| 30 min | 0.259 | 0.278 | 0.869 | 0.893 | 0.87 | 0.97 |
| 60 min | 0.129 | 0.154 | 0.698 | 0.761 | 0.84 | 0.90 |
| 90 min | 0.073 | 0.099 | 0.537 | 0.624 | 0.78 | 0.78 |

### Using the images for the chance and amounts

- The predicted images alone give a chance of rain ~4% worse (Brier) than the chance network: a network
  trained only for the chance does that job better. Combined with it in a logistic fit
  (`tools/eval_img_rain.py`, `tools/fit_img_rain.py`) they beat it by ~2% (6.6% at 10 minutes). Kept.
- Rain amounts: Marshall-Palmer from the predicted dBZ. The 2 km averages count only ~70% of the real
  rain, so a fitted factor (×1.40) corrects that. Over the next 60/90 minutes it gets totals of ≥1 mm right
  more often than moving the radar (CSI 0.270/0.278 vs 0.251/0.244). Kept.

### Tried, didn't help

- Satellite infrared (IMS cloud-top temperature, hourly; `nowcast/satellite.py`, `research/fetch_sat.py`,
  `research/build_sat.py`, `train_img.py --sat`): tied v2 up to 30 minutes and was worse after (FSS 40 km at
  90 minutes 0.586 vs 0.624). The pictures are 30-90 minutes old by the time they can be used, and 16 days
  is little to learn from.
- Trend maps (how the rain changed over the last 10-60 minutes, following the air; `train_img.py
  --trend`): a small gain at long leads only, not worth the extra inputs. v2 kept.

## DeepMind's DGMR

DGMR (Ravuri et al., *Skilful precipitation nowcasting using deep generative models of radar*, Nature
2021) is a conditional GAN trained on years of UK radar. DeepMind released the generator (CC BY 4.0).
It draws possible futures that look like real radar instead of a smooth average.

### Used unchanged (zero-shot)

Tested in its 256 km square around central Israel on 641 held-out forecasts (every 2nd one), one drawn
future (`research/dgmr_inputs.py`, `research/run_dgmr.py`, `research/eval_dgmr.py`):

| score | method | 10 min | 30 min | 60 min | 90 min |
|---|---|---|---|---|---|
| CSI 20 dBZ | wind | .504 | .267 | .134 | .076 |
| CSI 20 dBZ | v2 | .514 | .286 | .159 | .102 |
| CSI 20 dBZ | DGMR | .485 | .298 | .190 | .125 |
| CSI 35 dBZ | v2 | .253 | .047 | .007 | .001 |
| CSI 35 dBZ | DGMR | .256 | .082 | .026 | .011 |
| FSS 40 km | v2 | .974 | .897 | .769 | .632 |
| FSS 40 km | DGMR | .969 | .903 | .807 | .699 |

Chance of rain, Brier skill vs the chance network alone (each fitted on the other blocks):

| method | 10 min | 30 min | 60 min | 90 min |
|---|---|---|---|---|
| v2 + chance network | 6.9% | 2.1% | 1.7% | 1.2% |
| DGMR + chance network | 8.1% | 5.1% | 5.1% | 4.8% |
| v2 + DGMR + chance network | 10.3% | 5.3% | 5.1% | 4.7% |

Rain totals: over 60 minutes DGMR counts 94% of the real rain before correction (v2 72%), and gets
totals of ≥1 mm right more often (CSI 0.335 vs 0.275; 0.342 vs 0.285 over 90 minutes).

![DGMR vs v2](dgmr_v2_compare.png)

*Held-out 2 Dec 2026, 10:00, in DGMR's square: the real radar, moving it with the wind, v2, and two of
DGMR's futures. v2 blurs into smooth patches after ~30 minutes; DGMR keeps sharp showers and heavy cores.*

### Fine-tuning on IMS radar

DGMR is ported to PyTorch (`nowcast/dgmr.py`): `research/dgmr_export.py` saves the weights DeepMind's graph
uses and `research/dgmr_port.py` checks the port against TensorFlow's output (max relative difference
~5e-5). On a GPU it draws 4 futures in ~0.15 s (vs ~4.5 s on the CPU with TensorFlow).

`research/train_dgmr.py` fine-tunes it as in the paper: spatial and temporal discriminators (trained from
scratch, since DeepMind didn't release them; first alone against the unchanged generator), hinge loss and
the grid-cell regulariser, with a small generator learning rate. First test, 12 training days, held-out
3-6 Dec 2026 (260 forecasts, one future):

| score | method | 10 min | 20 min | 30 min | 60 min | 90 min |
|---|---|---|---|---|---|---|
| CSI 20 dBZ | v2 | .523 | .379 | .292 | .159 | .096 |
| CSI 20 dBZ | DGMR | .499 | .380 | .312 | .201 | .127 |
| CSI 20 dBZ | DGMR fine-tuned | .525 | .409 | .324 | .200 | .129 |
| FSS 40 km | DGMR | .972 | .944 | .914 | .815 | .700 |
| FSS 40 km | DGMR fine-tuned | .973 | .950 | .925 | .841 | .732 |

Fine-tuning closes DGMR's gap at 10 minutes and helps up to ~30 minutes and in placing the rain (FSS);
at 60-90 minutes 12 days were not enough. It also shows too much rain area early on (115% at 10 min).

### Fine-tuning on 108 rainy days

The same, with the older seasons found below (108 training days; same held-out 3-6 Dec 2026):

| score | method | 10 min | 20 min | 30 min | 60 min | 90 min |
|---|---|---|---|---|---|---|
| CSI 20 dBZ | v2 | .523 | .379 | .292 | .159 | .096 |
| CSI 20 dBZ | DGMR, 12 days | .525 | .409 | .324 | .200 | .129 |
| CSI 20 dBZ | DGMR, 108 days | .516 | .401 | .337 | .226 | .160 |
| CSI 35 dBZ | v2 | .225 | .081 | .036 | .007 | .002 |
| CSI 35 dBZ | DGMR, 108 days | .239 | .119 | .069 | .026 | .015 |
| FSS 40 km | v2 | .975 | .940 | .898 | .760 | .604 |
| FSS 40 km | DGMR, 108 days | .977 | .953 | .925 | .849 | .779 |
| rain area vs real | v2 | .99 | .99 | 1.00 | .87 | .75 |
| rain area vs real | DGMR, 108 days | 1.09 | 1.10 | 1.09 | .97 | .90 |

More data helps most where 12 days didn't: at 60-90 minutes (CSI at 90 minutes 1.7x v2's; FSS 40 km
.779 vs .604). Decision: DGMR fine-tuned on all days became the app's forecast (map, chance and
amounts, `nowcast/dgmrrain.py`); v2 stays as the fallback when there is no GPU or the DGMR files are
missing.

Chance and amounts (`research/fit_dgmr_rain.py`, fitted on 3 of the 4 held-out days and scored on the
4th, in turn): Brier skill vs the chance network alone

| method | 10 min | 30 min | 60 min | 90 min |
|---|---|---|---|---|
| v2 + chance network | 7.2% | 2.1% | 1.4% | 1.2% |
| DGMR (108 days) + chance network | 10.2% | 7.8% | 8.3% | 7.6% |

Next-60-minute totals per 2 km cell: mean error 0.101 mm vs v2's 0.114, CSI for ≥1 mm 0.348 vs 0.272.
DGMR's futures need almost no scaling (×0.95; v2 ×1.40).

Running it over the whole radar area at once: DGMR's latent noise is drawn as a grid at the input's
size (24 x 20 for 768 x 640 km), as DeepMind's own larger release does, so there are no tile seams.
Scored in the same square (`research/dgmr_full_check.py`) it matches the 256 km runs (CSI 20 dBZ at
90 minutes .162, FSS 40 km .786). 4 futures of the whole area take ~0.8 s on an RTX 4070 Ti, drawn one
at a time (~4 GB; all 4 at once need ~13 GB and are slower).

Next to try: the rain cells, place and hour as extra inputs.

## More data

IMS's public radar feed turned out to still hold 5-minute frames back to mid-November 2024 (with gaps,
e.g. June-August 2026), not only ~4 months. An hourly scan (`tools/fetch_archive.py --scan`) found 96
rainy days in the 2024-25 and 2025-26 winters, on top of the 16 used above. The old frames use the same
image format and color scale.
