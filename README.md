# ❄️ SlipSense

**Live winter road friction from ordinary roadside cameras.**

[**Live demo**](https://main.d4moe9fslfe46.amplifyapp.com/) · [**Demo video**](https://youtu.be/52L8UyeOdhs) · Built for [Winter Hacks](https://www.wemakedevs.org/aws/winter) by WeMakeDevs, December 2026

[![SlipSense live map of Finland with icy, slippery and good road cameras](docs/live-map.jpg)](https://main.d4moe9fslfe46.amplifyapp.com/)

## The problem

Ice is hard for drivers to see until it's too late, and road friction sensors are expensive.
Finland has only a few dozen road sites with optical friction sensors, but hundreds of roadside cameras.

## What SlipSense does

Every 20 minutes, SlipSense reads public Finnish road camera images and estimates **road friction**
for each one with a deep learning model, from 0 (ice) to 1 (dry asphalt).

- **Live map** of icy, slippery and good spots.
- **Blind spots:** covers cameras with no friction sensor nearby, where no other friction estimate is available.
- **Camera vs sensor:** where a sensor does exist, compares each prediction with the real reading and tracks the error over time.
- **Check a photo** (live demo): upload any road photo and get a friction estimate.
- **Driver advisories** in plain language, and email alerts when new icy sections appear.

## How it works

```mermaid
flowchart LR
  DT[(Fintraffic Digitraffic\ncameras + weather + friction sensors)]
  S1[EventBridge Scheduler\n20 min] --> C[Lambda: collector]
  DT --> C --> S3[(Amazon S3\nimages + labels)]
  S3 -->|dataset| K[Training: WCamNet-W\nfree Kaggle GPU]
  K -->|model.pth| S3
  S2[EventBridge Scheduler\n20 min] --> P[Lambda container: predictor\nWCamNet on CPU]
  DT --> P
  S3 --> P
  P --> B[Amazon Bedrock\ndriver advisory]
  P --> N[Amazon SNS\nicy-road alerts]
  P --> S3
  W[Website\nAWS Amplify Hosting] --> A[API Gateway HTTP API] --> L[Lambda: API] --> S3
```

| Layer | AWS service |
|---|---|
| Scheduling | Amazon EventBridge Scheduler |
| Data collection, prediction, API | AWS Lambda (zip + container image via Amazon ECR) |
| Storage (images, labels, models, predictions) | Amazon S3 |
| Driver advisories | Amazon Bedrock, with a rule-based fallback |
| Alerts | Amazon SNS |
| Public API | Amazon API Gateway (HTTP API) |
| Website | AWS Amplify Hosting |
| Infrastructure as code | AWS SAM (`template.yaml`) |

## The model
Based on **WCamNet** ([Ojala & Alamikkotervo, 2024](https://arxiv.org/abs/2404.16578),
[code](https://github.com/ojalar/wcamnet), MIT): a frozen **DINOv2 ViT-B/14** foundation model provides
general visual features, a small CNN "HD branch" adds fine texture, and two residual
squeeze-and-excitation blocks regress friction.

What SlipSense adds:
- **WCamNet-W, weather fusion.** Air temperature, road temperature, humidity, dew point and precipitation
  from the nearest road weather station go through a small MLP and are fused with the image features.
  The paper lists this as future work.
- **A new dataset.** The paper's data was never released, so SlipSense collects its own (see below).
- **Fixes to the original code:** the CSV column bug, training ran 1 epoch instead of 15, and CUDA was hard-coded.
  Also adds AMP, balanced sampling, best-checkpoint saving and station-wise splits.
- **448 px input** (paper: 602) so it runs on CPU in Lambda.

## Results

| Model | Test MAE (0–1 scale, lower is better) |
|---|---|
| **SlipSense, image only** | **0.158** |
| WCamNet paper, on its own data | 0.150 |

The test uses road stations the model never saw in training. The paper's figure comes from a different
dataset, so it's a reference point, not a direct comparison.

**Live check:** in one run on 29 December 2026, SlipSense had an MAE of 0.177 across 20 camera views and
matched the sensor's icy, slippery or good level in 90% of them. This changes with every run, and the live
sites can include stations used in training, so the test result above is the fairer measure. See the latest
numbers under **Camera vs sensor** in the [live demo](https://main.d4moe9fslfe46.amplifyapp.com/).

## Open dataset

Camera images paired with friction sensor and weather readings, split by station.
[Download it](https://main.d4moe9fslfe46.amplifyapp.com/slipsense-dataset.zip) (561 MB, CC BY 4.0), or build your own
copy with `tools/export_dataset.py`.

## Run it yourself
- Deploy everything: [DEPLOY.md](DEPLOY.md)
- Train: [TRAINING_AND_DEPLOY.md](TRAINING_AND_DEPLOY.md)

```
collector/   Lambda that pairs cameras with friction stations and saves images + labels
model/       WCamNet / WCamNet-W, dataset code, training script
inference/   prediction Lambda (container), Bedrock advisory, SNS alerts, live accuracy
api/         read API Lambda
web/         single-page map website (Leaflet)
tools/       open-dataset exporter
template.yaml  AWS SAM template for the whole backend
```

## Credits and license
- Road camera images, road weather and friction data: **Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/)**, licensed **CC BY 4.0**.
- WCamNet architecture and original code © 2024 Risto Ojala (MIT).
- DINOv2 © Meta Platforms (Apache 2.0).
- Map © OpenStreetMap contributors, with tiles from Esri (live demo) and CARTO (this repo).
- SlipSense code: MIT. SlipSense is an experimental project, not an official road condition service.
