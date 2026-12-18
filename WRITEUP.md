# SlipSense: seeing black ice through road cameras (writeup draft)

> Draft for the Winter Hacks submission. Replace every _fill_ with real numbers and links before posting.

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
- **Driver advisories** written by Amazon Bedrock from the predictions.
- **Email alerts** (Amazon SNS) when new icy sections appear.
- **An open dataset** of camera images paired with friction readings, which didn't publicly exist before.

## How it works
_(insert architecture diagram from README)_

1. **Collect.** An EventBridge-scheduled Lambda pairs each Finnish road camera with the nearest road weather
   station that has an optical friction sensor (≤ 1.5 km), and saves image + friction + weather to S3 every 15 minutes.
2. **Train.** WCamNet (DINOv2 foundation model + CNN + squeeze-and-excitation blocks, from a 2024 research paper),
   extended by us with weather fusion (WCamNet-W). Trained on a free Kaggle GPU with station-wise splits.
3. **Serve.** A container-image Lambda runs the model on CPU, scores validated and blind-spot cameras, asks
   Bedrock for an advisory, fires SNS alerts, and writes results to S3. API Gateway and Lambda serve them to a
   website on Amplify Hosting. The whole backend is one AWS SAM template.

## Results
- Dataset: _fill_ images from _fill_ cameras / _fill_ friction stations, collected _fill_ → _fill_.
- Test MAE: image only _fill_, with weather _fill_, predict-the-mean baseline _fill_ (paper: 0.150 on 2 months of data).
- Live camera-vs-sensor MAE during judging: see the website.

## Challenges
- The paper's code was public but its data wasn't, so we built our own data pipeline in a day while the clock ran.
- No GPU on our AWS plan: we trained on Kaggle and engineered the model to run on CPU inside Lambda (448 px input).
- We found and fixed bugs in the reference code (wrong CSV columns, 1 epoch instead of 15).

## What's next
Night and infrared images, per-lane estimates, more countries' open camera feeds, and pushing alerts to
navigation apps.

## Credits
Data: Fintraffic / digitraffic.fi (CC BY 4.0). Model: WCamNet, Ojala & Alamikkotervo (2024). DINOv2 by Meta.
Team: _fill_.
