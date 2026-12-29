# Deploy SlipSense end to end (beginner guide)

When you're done, you'll have a public website link for the judges, backed by a live pipeline:

```
EventBridge Scheduler ──every 20 min──> Collector Lambda ──> S3 (images + friction labels)
EventBridge Scheduler ──every 20 min──> Predict Lambda (WCamNet on CPU, container image)
                                          ├─ reads model from S3, scores latest camera images
                                          ├─ Amazon Bedrock writes the driver advisory
                                          ├─ Amazon SNS emails you when icy roads appear
                                          └─ writes predictions/latest.json to S3
Website (AWS Amplify Hosting) ──> API Gateway (HTTP API) ──> API Lambda ──> latest.json
```
Everything except the website deploys from `template.yaml` with two commands. Use one region throughout. Ours runs in **ap-southeast-2** (Sydney), because new AWS accounts created as an Organizations project are limited to their assigned region; use us-east-1 or any region your account allows.

---

## 0. One-time setup on your laptop (about 20 min)

Install these three tools and restart your terminal afterwards:
1. **AWS CLI v2**: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html
2. **AWS SAM CLI**: https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html
3. **Docker Desktop**: https://www.docker.com/products/docker-desktop/. Open it and leave it running while you deploy.

Check the installs. Each command should print a version number:
```
aws --version
sam --version
docker --version
```

**Give your laptop AWS access:**
1. In the AWS console, go to **IAM**, then **Users**, then **Create user**. Name it `slipsense-deployer`.
2. Choose **Attach policies directly** and tick **AdministratorAccess**, then create the user.
3. Open the user, go to the **Security credentials** tab, click **Create access key**, choose **Command Line Interface (CLI)**, and copy both keys.
4. Run `aws configure`. Paste both keys, enter your region (we used `ap-southeast-2`), and output format `json`.
5. Never commit these keys to GitHub.

## 1. (Optional) Turn on Bedrock for AI advisories

1. Go to **Amazon Bedrock**, then **Model catalog**, and open **Amazon Nova Lite**.
2. If it asks you to request or enable access, do that.
3. Copy the **inference profile ID**. In Sydney (`ap-southeast-2`) it is `apac.amazon.nova-lite-v1:0`.

If your Free plan account blocks Bedrock, skip this step. The app falls back to rule-based advisory text and keeps working.

## 2. Deploy the backend (about 15 min the first time)

From the `slipsense/` folder:
```
sam build --use-container
sam deploy --guided
```
Answer the prompts like this:

| Prompt | Answer |
|---|---|
| Stack Name | `slipsense` |
| AWS Region | `ap-southeast-2` (or your account's region) |
| Parameter AlertEmail | your email (or press Enter for none) |
| Parameter ModelKey | press Enter |
| Parameter BedrockModelId | the ID from step 1, or press Enter |
| Parameter MaxValidated | press Enter (20) |
| Parameter MaxBlindSpots | press Enter (20) |
| Parameter PredictMemory | press Enter (3008) |
| Confirm changes before deploy | `N` |
| Allow SAM CLI IAM role creation | `Y` |
| Disable rollback | `N` |
| ApiFunction has no authentication. Is this okay? | `Y` |
| Save arguments to configuration file | `Y` |
| Create managed ECR repositories for all functions? | `Y` |

When it finishes, it prints **Outputs**. Copy `ApiUrl` and `DataBucketName` somewhere safe.

To redeploy later, after any code change, you only need: `sam build --use-container && sam deploy`

**Things to check after deploying:**
- If you entered an email, open the "AWS Notification - Subscription Confirmation" email and click **Confirm**.
- After about 20 minutes, files should appear in S3 under `<DataBucketName>/raw/labels/`. That means the collector is running.
- Opening `ApiUrl` in a browser should show JSON. It will say "Model not deployed yet" until you upload a model, which is expected.

**If you already made the collector by hand in the console:** go to **EventBridge**, then **Scheduler**, and delete your old schedule so data isn't collected twice. Then copy the old data into the new bucket:
`aws s3 sync s3://OLD-BUCKET/raw s3://NEW-BUCKET/raw`

## 3. Upload the trained model

Train on Kaggle following `TRAINING_AND_DEPLOY.md`, part A. Then upload the model:
```
aws s3 cp wcamnet_w.pth s3://<DataBucketName>/models/wcamnet_w.pth
```
The next prediction run, within 20 minutes, picks it up. To run it immediately, go to **Lambda**, open the `PredictFunction`, open the **Test** tab, and run it with `{}`.

**When you upload a newer model with the same name:** run `sam deploy` again, or change any environment variable on the PredictFunction in the console and save. Either one forces the Lambda to reload the model.

## 4. Put the website live on Amplify (about 5 min)

1. Open `web/config.js` and replace the URL with your `ApiUrl`.
2. Zip the **contents** of the `web/` folder. `index.html` and `config.js` must be at the top level of the zip, not inside a subfolder.
3. Go to **AWS Amplify**, click **Create new app**, choose **Deploy without Git**, and then **Next**.
4. Name the app `slipsense`, use branch name `main`, drag in the zip, and click **Save and deploy**.
5. You'll get a public URL like `https://main.xxxxxxxx.amplifyapp.com`. That's the link for the judges.

To update the site later, open the app in Amplify, choose **Deploy updates**, and drag in a new zip.

## 5. Before judging

- Open the site and check three things: markers are on the map, the advisory shows text, and clicking a marker shows the live camera image.
- In **Lambda**, open each function and check **Monitor**, then **View CloudWatch logs**. A run with no `ERROR` lines is healthy.
- For the demo video, record the map, click an icy marker, and show the AWS console with the S3 data, the Lambda logs, and the schedules.

## Cost and cleanup

- S3, the API, the collector and Amplify all fit in the free tier or cost cents.
- The prediction Lambda is the only real cost: about $1 a day at 3 GB memory every 20 minutes. It comes out of your credits.
- Once judging is over, delete everything with `sam delete --stack-name slipsense`. Empty the bucket first if it asks you to. Then delete the Amplify app in the console.

## Troubleshooting

| Problem | Fix |
|---|---|
| `sam build` says Docker isn't running | Open Docker Desktop and wait until it says "running". |
| Deploy fails on `MemorySize` | Your account caps Lambda memory at 3008 MB. Keep `PredictMemory` at 3008. |
| Predict Lambda times out | Lower both counts, for example `sam deploy --parameter-overrides MaxValidated=12 MaxBlindSpots=12`. |
| Website says "Could not reach the API" | Check that `config.js` has the exact `ApiUrl` ending in `/predictions`. |
| Advisory never says "by Amazon Bedrock" | Bedrock access isn't enabled or the model ID is wrong. CloudWatch logs show `bedrock failed`. The app still works without it. |
