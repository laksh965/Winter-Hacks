# Demo video script (target 2:58, hard limit 3:00)

Open these tabs before recording:
1. https://main.d4moe9fslfe46.amplifyapp.com (live map)
2. https://main.d4moe9fslfe46.amplifyapp.com/?view=compare (Camera vs sensor)
3. https://main.d4moe9fslfe46.amplifyapp.com/?view=check (Check a photo), with a snowy road photo saved on the desktop
4. The README on GitHub, scrolled to "How it works" and "Results"
5. AWS console, region **Asia Pacific (Sydney)**: Lambda functions list, the S3 data bucket, an SNS alert email in Gmail

| Time | Show | Say |
|---|---|---|
| 0:00–0:15 | A snowy road camera image (click any marker on the map) | "In winter, the most dangerous thing on the road is ice you can't see. Friction sensors measure it, but only at a few dozen sites in all of Finland." |
| 0:15–0:30 | SlipSense map, zoomed out | "SlipSense reads road friction from public road cameras, which already exist by the hundreds, and updates every 20 minutes on AWS." |
| 0:30–1:00 | Click one of the "Most slippery" rows, then the popup with the live image; point at the advisory card | "This camera shows packed snow. Our model rates it icy. The advisory card tells drivers where it's worst and what to do." |
| 1:00–1:20 | Click the "Blind spots only" filter | "These dashed markers are blind spots, with no friction sensor anywhere nearby. Here, SlipSense is the only friction estimate there is." |
| 1:20–1:50 | Camera vs sensor tab | "Can you trust it? Wherever a sensor exists, we check ourselves live. On cameras it has never seen, the model's error is 0.13 on a 0-to-1 scale, against 0.23 for guessing the average, and it gets the right icy, slippery or good level 71% of the time." |
| 1:50–2:15 | Check a photo tab: drag in the snowy road photo, let the scanning loading screen run, show the result. Then click "Try a live Finnish road camera" | "You can also check any photo yourself. Snowy roads come back slippery or icy, and it says when the snow check capped the estimate. Or pull a live camera and compare it with the map." |
| 2:15–2:35 | README architecture diagram, then the AWS console: Lambda functions, S3 bucket, the SNS email | "Under the hood: EventBridge, Lambda, S3, a containerised model on Lambda, SNS alerts, API Gateway and Amplify, all deployed from one SAM template, with Bedrock wired in for the advisories." |
| 2:35–2:50 | README Results table, then the "Download our open dataset" link in the site footer | "We built on WCamNet from a 2024 paper and added weather fusion, which cut the error by 18%. We're releasing our 2,700-image dataset openly." |
| 2:50–2:58 | Map again | "SlipSense: see the ice before you feel it." |

Recording tips: use a 1080p screen recording (Windows Game Bar: Win+Alt+R, or OBS). Record the voice separately if
the room is noisy, and keep the browser zoom at 110%.
