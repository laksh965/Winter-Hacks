# SlipSense collector: setup guide

> **Update:** `DEPLOY.md` now deploys this collector and the rest of the app in one go. Use it instead of steps 3 to 5 below. You still need step 2 (the laptop test).

Use region **us-east-1 (N. Virginia)** for everything. It has SageMaker GPUs and Bedrock Claude, and keeping a single region makes the setup simpler.

## Step 1: Request GPU quota (5 min, do it first)
1. Open the AWS console and go to **Service Quotas**, then **AWS services**, then **Amazon SageMaker**.
2. Search for each quota below, open it, click **Request increase at account level**, and set the value to **1**:
   - `ml.g5.xlarge for training job usage`
   - `ml.g4dn.xlarge for training job usage` (backup)
   - `ml.g4dn.xlarge for endpoint usage`
3. Approval can take anywhere from minutes to a day, so keep working on the other steps.

## Step 2: Test the collector on your laptop (2 min)
You need Python 3.10 or newer. No pip installs are required.
```
python lambda_function.py --local ./out --max-images 5
```
The script prints a JSON summary line. Check that it shows:
- `friction_stations` above 0
- `paired_cameras` above 0
- a list of names under `friction_sensor_names`

Images get saved to `out/raw/images/` and labels to `out/raw/labels/`. **Paste that summary line back to Claude**, because Claude can't reach Digitraffic from its own environment.

## Step 3: Create an S3 bucket
Go to **S3**, click **Create bucket**, and name it `slipsense-data-<something-unique>`. Leave every other setting at its default.

## Step 4: Create the Lambda
1. Go to **Lambda** and click **Create function**. Choose **Author from scratch**, name it `slipsense-collector`, and pick runtime **Python 3.12**.
2. Paste the contents of `lambda_function.py` into the code editor and click **Deploy**.
3. Open **Configuration**, then **General configuration**, then **Edit**. Set **Timeout** to 5 min and **Memory** to 512 MB.
4. Open **Configuration**, then **Environment variables**, and add `BUCKET` = your bucket name.
5. Open **Configuration**, then **Permissions**, and click the role name. In IAM, choose **Add permissions**, then **Create inline policy**, then the **JSON** tab, and paste:
```json
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"s3:PutObject","Resource":"arn:aws:s3:::YOUR-BUCKET/*"}]}
```
6. Back in the Lambda, open the **Test** tab and run it with an empty event `{}`. Check that the output shows `images_saved` above 0.

## Step 5: Schedule it every 15 minutes
1. Go to **Amazon EventBridge**, then **Scheduler**, then **Create schedule**.
2. Set the pattern to **Recurring**, **Rate-based**, `15 minutes`, and turn **Flexible time window** off.
3. For the target, choose **AWS Lambda Invoke** and select `slipsense-collector`.
4. Under permissions, choose **Create new role**, then click **Create**.

To check it's working, wait about 30 minutes. You should see new files under `raw/labels/<date>/` in the bucket, and run logs in CloudWatch under `/aws/lambda/slipsense-collector`.

## Step 6: Quick housekeeping
- In **Billing**, open **Budgets** and create a cost budget with an email alert at a limit you choose (for example, half of your credits).
- In **Amazon Bedrock**, open **Model access** and make sure a Claude model is enabled in us-east-1.

## What each run saves
- `raw/images/<preset>/<UTC time>.jpg`: the latest image from each camera preset that's within 1.5 km of a road weather station with a friction sensor.
- `raw/labels/<date>/<UTC time>.jsonl`: one line per image. Each line holds the raw friction reading (`grip`, averaged over the station's sensors), `friction_factor` (scaled to 0 to 1, as in the paper), the distance between camera and station, and all of the station's sensor readings, such as air and road temperature and humidity. The model's weather-fusion part will use those readings.
