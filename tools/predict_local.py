"""Run the SlipSense prediction pipeline on this machine (no AWS needed).

Same logic as the prediction Lambda (inference/app.py), but S3 is replaced by a
local folder, so the result can be published as a static file next to the website.

  python tools/predict_local.py --model models/wcamnet_w.pth --out web
  python tools/predict_local.py ... --loop 20     # repeat every 20 minutes

Writes <out>/latest.json (what the website reads) and <out>/metrics.json (accuracy history).
"""
import argparse
import json
import os
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("inference", "model", "collector"):
    sys.path.insert(0, os.path.join(ROOT, sub))


class LocalS3:
    """The few S3 calls app.py makes, backed by a local folder."""

    def __init__(self, root, model_path):
        self.root, self.model_path = root, model_path

    def _path(self, key):
        # predictions/latest.json -> <out>/latest.json ; history goes in a subfolder
        return os.path.join(self.root, key.split("predictions/", 1)[-1])

    def put_object(self, Bucket, Key, Body, ContentType=None):
        p = self._path(Key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(Body)

    def get_object(self, Bucket, Key):
        with open(self._path(Key), "rb") as f:
            data = f.read()
        return {"Body": types.SimpleNamespace(read=lambda: data)}

    def download_file(self, Bucket, Key, path):
        import shutil
        shutil.copyfile(self.model_path, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "web"))
    ap.add_argument("--loop", type=float, default=0, help="minutes between runs (0 = run once)")
    ap.add_argument("--max-validated", default="40")
    ap.add_argument("--max-blind", default="40")
    a = ap.parse_args()

    os.environ.setdefault("BUCKET", "local")
    os.environ["MODEL_KEY"] = "local"
    os.environ.setdefault("MAX_VALIDATED", a.max_validated)
    os.environ.setdefault("MAX_BLIND_SPOTS", a.max_blind)
    os.environ.pop("BEDROCK_MODEL_ID", None)  # rule-based advisory, no cloud calls
    os.environ.pop("ALERT_TOPIC_ARN", None)

    s3 = LocalS3(os.path.abspath(a.out), os.path.abspath(a.model))
    sys.modules["boto3"] = types.SimpleNamespace(client=lambda *_a, **_k: s3)
    import lambda_function
    sys.modules["collector"] = lambda_function
    import torch
    import app
    from predictor import Predictor
    # app.py would download the model to /tmp; load the local checkpoint directly instead.
    app._pred = Predictor(a.model, device="cuda" if torch.cuda.is_available() else "cpu")

    while True:
        print(json.dumps(app.handler({}, None)))
        if not a.loop:
            break
        time.sleep(a.loop * 60)


if __name__ == "__main__":
    main()
