# ❄️ SlipSense: live winter road friction from roadside cameras

[![SlipSense live map of Finland with icy, slippery and good road cameras](docs/live-map.jpg)](https://main.d4moe9fslfe46.amplifyapp.com/)

**Problem.** Ice is invisible to drivers until it's too late, and road friction sensors are expensive.
Finland has only a few dozen road sites with optical friction sensors, but hundreds of roadside cameras.

**What SlipSense does.** Every 20 minutes it reads public road camera images, estimates **road friction
(0 = ice, 1 = dry asphalt)** from each image with a deep learning model, and publishes a live map,
plain-language driver advisories and email alerts. It covers **blind spots**: cameras with no friction
sensor nearby. Where a sensor *does* exist, it checks itself live against it (**Camera vs sensor** view). Anyone can also
**check their own photo**: upload a road picture (or pull a live camera) and get a friction estimate in seconds.

**Live demo:** https://main.d4moe9fslfe46.amplifyapp.com · **Live API:** https://o9zdr4mhj9.execute-api.ap-southeast-2.amazonaws.com/predictions · **Demo video:** https://youtu.be/52L8UyeOdhs · **Slides:** [docs/SlipSense.pptx](docs/SlipSense.pptx) · **Slides (PDF):** [docs/SlipSense.pdf](docs/SlipSense.pdf)

## How it works

```mermaid
flowchart LR
  DT[("Fintraffic Digitraffic<br>cameras + weather + friction sensors")]
  S1["EventBridge Scheduler<br>20 min"] --> C["Lambda: collector"]
  DT --> C --> S3[("Amazon S3<br>images + labels")]
  S3 -->|dataset| K["Training: WCamNet-W<br>laptop GPU, RTX 4050"]
  K -->|model.pth| S3
  S2["EventBridge Scheduler<br>20 min"] --> P["Lambda container: predictor<br>WCamNet on CPU"]
  DT --> P
  S3 --> P
  P --> B["Amazon Bedrock<br>driver advisory"]
  P --> N["Amazon SNS<br>icy-road alerts"]
  P --> S3
  W["Website<br>AWS Amplify Hosting"] --> A["API Gateway HTTP API"] --> L["Lambda: API"] --> S3
  A -->|POST /analyze| P
```

| Layer | AWS service |
|---|---|
| Scheduling | Amazon EventBridge Scheduler |
| Data collection, prediction, API | AWS Lambda (zip + container image via Amazon ECR) |
| Storage (images, labels, models, predictions) | Amazon S3 |
| Driver advisories | Amazon Bedrock (Amazon Nova Lite) wired in; rule-based fallback runs until Bedrock is enabled on our account |
| Alerts | Amazon SNS |
| Public API | Amazon API Gateway (HTTP API) |
| Website | AWS Amplify Hosting |
| Infrastructure as code | AWS SAM (`template.yaml`) |

## Check a photo
The **Check a photo** tab (https://main.d4moe9fslfe46.amplifyapp.com/?view=check) sends a road image to
`POST /analyze` on the same HTTP API, served by the predictor Lambda.
- Upload your own photo (resized to 1024 px in the browser, not stored) or try a random live Digitraffic camera.
- Returns friction μ (0–1), a level (ICY / SLIPPERY / GOOD GRIP) and driving advice.
- Image-only WCamNet by default; if you enter air or road temperature it uses WCamNet-W with those values.
- **Snow-cover guard.** The model was trained on elevated roadside cameras, so bright first-person snow photos
  are out of distribution and can come back as "good". When at least 40% of the road area looks like white or
  bluish snow, the estimate is capped (40% snow → slippery, 80%+ → icy) and the answer says so. On our 2,749
  labelled images this threshold triggers on 7.8% of good-grip images and 35.5% of slippery/icy ones. It is a
  simple colour heuristic, not part of the trained model.
- **Loading state.** While the request runs, the photo shows a scanning overlay with staged status text, a
  progress bar, a seconds counter and a placeholder result card; controls are locked, and errors get a
  "Try again" button. The first request after a quiet spell is slower while Lambda loads the model, and the
  page tells you so.

## The model
Based on **WCamNet** ([Ojala & Alamikkotervo, 2024](https://arxiv.org/abs/2404.16578),
[code](https://github.com/ojalar/wcamnet), MIT): a frozen **DINOv2 ViT-B/14** foundation model provides
general visual features, a small CNN "HD branch" adds fine texture, and two residual
squeeze-and-excitation blocks regress friction.

Our changes:
- **WCamNet-W, weather fusion.** Air temperature, road temperature, humidity, dew point and precipitation
  from the nearest road weather station go through a small MLP and are fused with the image features.
  The paper lists this as future work.
- **Our own dataset.** The paper's data was never released, so we built a collector and are releasing ours (see below).
- **Fixes to the original code:** the CSV column bug, training ran 1 epoch instead of 15, and CUDA was hard-coded.
  Also adds AMP, balanced sampling, best-checkpoint saving and station-wise splits.
- **448 px input** (paper: 602) so it runs on CPU in Lambda.

## Results
Dataset: 2,749 camera images from 252 camera views, paired with 188 road weather stations across Finland,
collected 19–20 Dec 2026. Splits are by station, so the 707 test images come from 38 stations the model never saw.

| Model | Test MAE ↓ | Test RMSE ↓ | Same icy / slippery / good level as the sensor ↑ |
|---|---|---|---|
| Predict-the-mean baseline | 0.232 | – | 55% |
| WCamNet (image only) | 0.158 | 0.217 | 66% |
| **WCamNet-W (image + weather, ours)** | **0.130** | **0.194** | **71%** |
| Paper's WCamNet (their data, 2 months) | 0.150 | 0.195 | – |

Weather fusion cuts the error by 18% against the image-only model on the same split. Trained on a laptop
RTX 4050 at 448 px (8 epochs, AdamW, lr 1e-4, best epoch picked by validation MAE). The first live run after
deployment scored MAE 0.097 with 70% level agreement on 20 sensor-equipped cameras. Over 72 live runs since deployment (19–20 Dec 2026), level agreement with those 20 sensor cameras averaged 82% (mean MAE 0.129). The **Camera vs sensor**
tab on the website keeps measuring this every 20 minutes.

The datasets differ (ours covers two days, the paper's two months), so the paper row is context, not a
head-to-head comparison.

## Open dataset
`tools/export_dataset.py` packages the collected images, friction labels and weather readings with
station-wise splits and a dataset card. Released at https://main.d4moe9fslfe46.amplifyapp.com/slipsense-dataset.zip (535 MB, 2,749 images) under CC BY 4.0.

## Run it yourself
- Deploy everything: [DEPLOY.md](DEPLOY.md)
- Train: [TRAINING_AND_DEPLOY.md](TRAINING_AND_DEPLOY.md)

```
collector/   Lambda that pairs cameras with friction stations and saves images + labels
model/       WCamNet / WCamNet-W, dataset code, training script
inference/   prediction Lambda (container), Bedrock advisory, SNS alerts, live accuracy
api/         read API Lambda
web/         single-page website (Leaflet map, Camera vs sensor, Check a photo)
tools/       open-dataset exporter
template.yaml  AWS SAM template for the whole backend
```

## Credits and license
- Road camera images, road weather and friction data: **Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/)**, licensed **CC BY 4.0**.
- WCamNet architecture and original code © 2024 Risto Ojala (MIT).
- DINOv2 © Meta Platforms (Apache 2.0).
- Map tiles © Esri, HERE, Garmin, © OpenStreetMap contributors.
- SlipSense code: MIT. SlipSense is an experimental project, not an official road condition service.
