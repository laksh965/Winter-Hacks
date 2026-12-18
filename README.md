# ❄️ SlipSense: live winter road friction from roadside cameras

**Problem.** Ice is invisible to drivers until it's too late, and road friction sensors are expensive.
Finland has only a few dozen road sites with optical friction sensors, but hundreds of roadside cameras.

**What SlipSense does.** Every 20 minutes it reads public road camera images, estimates **road friction
(0 = ice, 1 = dry asphalt)** from each image with a deep learning model, and publishes a live map,
plain-language driver advisories and email alerts. It covers **blind spots**: cameras with no friction
sensor nearby. Where a sensor *does* exist, it checks itself live against it (**Camera vs sensor** view).

**Live demo:** `https://<your-amplify-url>` · **Demo video:** `<link>`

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
| Driver advisories | Amazon Bedrock (Claude), rule-based fallback |
| Alerts | Amazon SNS |
| Public API | Amazon API Gateway (HTTP API) |
| Website | AWS Amplify Hosting |
| Infrastructure as code | AWS SAM (`template.yaml`) |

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
| Model | Test MAE | Test RMSE |
|---|---|---|
| Predict-the-mean baseline | _fill_ | |
| WCamNet (image only) | _fill_ | _fill_ |
| WCamNet-W (image + weather) | _fill_ | _fill_ |
| Paper's WCamNet (their data, 2 months) | 0.150 | 0.195 |

Test stations are never seen in training. The live check on the website keeps measuring error after deployment.

## Open dataset
`tools/export_dataset.py` packages the collected images, friction labels and weather readings with
station-wise splits and a dataset card. Released at: `<Kaggle / Hugging Face link>` under CC BY 4.0.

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
- Map © OpenStreetMap contributors © CARTO.
- SlipSense code: MIT. SlipSense is an experimental project, not an official road condition service.
