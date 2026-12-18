"""Public read API: GET /predictions -> latest predictions JSON from S3."""
import json
import os

import boto3

s3 = boto3.client("s3")


def handler(event, context):
    try:
        body = s3.get_object(Bucket=os.environ["BUCKET"], Key="predictions/latest.json")["Body"].read()
        code = 200
    except s3.exceptions.NoSuchKey:
        body, code = json.dumps({"status": "warming_up", "cameras": [],
                                 "advisory": "First predictions are on the way."}).encode(), 200
    return {"statusCode": code,
            "headers": {"Content-Type": "application/json", "Cache-Control": "max-age=60"},
            "body": body.decode()}
