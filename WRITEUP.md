# SlipSense: seeing black ice through road cameras

**Live demo:** https://main.d4moe9fslfe46.amplifyapp.com · **Live API:** https://o9zdr4mhj9.execute-api.ap-southeast-2.amazonaws.com/predictions
· **Open dataset:** https://main.d4moe9fslfe46.amplifyapp.com/slipsense-dataset.zip · **Demo video:** https://youtu.be/52L8UyeOdhs · **Slides:** [docs/SlipSense.pptx](docs/SlipSense.pptx) · **Slides (PDF):** [docs/SlipSense.pdf](docs/SlipSense.pdf)

## The winter problem
In winter, the most dangerous part of a road is the part you can't see: thin ice, packed snow, slush
refreezing at night. Friction, meaning how much grip your tyres have, decides whether a car stops or slides.
Road authorities measure it with optical friction sensors, but those cost thousands of euros each, so only
a few dozen sites have one. Roadside cameras are cheap and already everywhere, but nobody reads friction from them.

## What we built
**SlipSense** is a live, fully serverless system on AWS that turns public road camera images into
friction estimates every 20 minutes:
- **Live map** of icy, slippery and good roads, with the actual camera image behind each estimate.
- **Blind spots:** cameras with no friction sensor nearby, where SlipSense is the only estimate available.
- **Camera vs sensor:** a live, honest check of the model against real friction sensors, with error over time.
- **Check a photo:** upload any road picture, or pick a live camera, and get a friction estimate, level and
  advice in seconds, with a clear loading screen while the model runs. A snow-cover guard caps the estimate on
  snowy first-person photos that look unlike the training cameras.
- **Driver advisories** in plain language, generated from the predictions (Amazon Bedrock with a rule-based fallback).
- **Email alerts** (Amazon SNS) when new icy sections appear.
- **An open dataset** of camera images paired with friction readings, which didn't publicly exist before.

## How it works
See the architecture diagram in the [README](README.md#how-it-works).

1. **Collect.** An EventBridge-scheduled collector pairs each Finnish road camera with the nearest road weather
   station that has an optical friction sensor (≤ 1.5 km), and saves image + friction + weather every 20 minutes.
2. **Train.** WCamNet (DINOv2 foundation model + CNN + squeeze-and-excitation blocks, from a 2024 research paper),
   extended by us with **weather fusion (WCamNet-W)**: air and road temperature, humidity, dew point and
   precipitation from the nearest weather station go through a small MLP and are fused with the image features.
   The paper lists this as future work. Trained with station-wise splits on a laptop GPU.
3. **Serve.** A container-image Lambda runs the model on CPU, scores 20 sensor-equipped and 20 blind-spot cameras,
   writes the advisory, fires SNS alerts, and stores results in S3. API Gateway and Lambda serve them to a
   website on Amplify Hosting. The same predictor Lambda also answers `POST /analyze` for the Check a photo tab.
   The whole backend is one AWS SAM template, deployed in ap-southeast-2.

## Results
- **Dataset:** 2,749 images from 252 camera views and 188 friction-sensor stations, collected 19–20 Dec 2026.
- **Test (38 unseen stations, 707 images):**

| Model | MAE ↓ | RMSE ↓ | Same icy / slippery / good level as sensor ↑ |
|---|---|---|---|
| Predict-the-mean baseline | 0.232 | – | 55% |
| WCamNet, image only | 0.158 | 0.217 | 66% |
| **WCamNet-W, image + weather (ours)** | **0.130** | **0.194** | **71%** |

  Weather fusion lowers the error by 18% against the image-only model. For context, the paper reports
  MAE 0.150 on its own two-month dataset.
- **Live:** the first run after deployment scored MAE 0.097 and 70% level agreement on 20 sensor-equipped cameras.
  The website's Camera vs sensor tab tracks this every 20 minutes.

## Challenges
- The paper's code was public but its data wasn't, so we built our own data pipeline and collected 2,700+ labelled
  images in about a day.
- Our AWS account was limited to one region (Sydney), and Bedrock model calls are not yet enabled on it, so
  advisories currently use the rule-based fallback. The Bedrock path (Amazon Nova Lite) is wired in and switches
  on as soon as the account allows it.
- No GPU in our AWS plan: we trained on a laptop GPU and engineered the model to run on CPU inside Lambda (448 px input).
- Phone and dashcam photos look very different from elevated roadside cameras; snowy first-person photos could
  come back as "good grip". We added a snow-cover guard (caps the estimate when ≥40% of the road area is snow;
  on our labelled images it triggers on 7.8% of good-grip and 35.5% of slippery/icy images) and say so in the answer.
- We found and fixed bugs in the reference code (wrong CSV columns, 1 epoch instead of 15, hard-coded CUDA).

## What's next
Longer data collection (weeks, not days), night and infrared images, per-lane estimates, more countries' open
camera feeds, and pushing alerts to navigation apps.

## Credits
Data: Fintraffic / digitraffic.fi (CC BY 4.0). Model: WCamNet, Ojala & Alamikkotervo (2024). DINOv2 by Meta.
Team: Laksh965.
