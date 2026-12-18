# Demo video script (target 2:40, hard limit 3:00)

| Time | Show | Say |
|---|---|---|
| 0:00–0:15 | Night road camera image with snow | "In winter, the most dangerous thing on the road is ice you can't see. Friction sensors measure it, but only at a few dozen sites in all of Finland." |
| 0:15–0:30 | SlipSense map, zoomed out | "SlipSense reads road friction from public road cameras, which already exist by the hundreds, and updates every 20 minutes on AWS." |
| 0:30–1:00 | Click an icy marker, then the popup with the live image | "This camera shows packed snow. Our model says friction 0.22, which is icy. Here's the advisory Amazon Bedrock wrote for drivers." |
| 1:00–1:20 | Click the "Blind spots only" filter | "These dashed markers are blind spots, with no friction sensor anywhere nearby. Here, SlipSense is the only friction estimate there is." |
| 1:20–1:50 | Camera vs sensor tab | "Can you trust it? Wherever a sensor exists, we check ourselves live. Here's this run's error, and here's every camera next to its sensor." |
| 1:50–2:20 | Architecture diagram, then a quick tour of the AWS console: S3 data, Lambda logs, EventBridge schedules, SNS email | "Under the hood: EventBridge, Lambda, S3, a containerised model on Lambda, Bedrock, SNS, API Gateway and Amplify, all deployed from one SAM template." |
| 2:20–2:40 | Results table + dataset page | "We built on WCamNet from a 2024 paper, added weather fusion, fixed the reference code, and we're releasing our dataset openly." |
| 2:40–2:50 | Map again | "SlipSense: see the ice before you feel it." |

Recording tips: use a 1080p screen recording (OBS or the Windows Game Bar with Win+Alt+R), record the voice separately if it's noisy, and keep the browser zoom at 110%.
