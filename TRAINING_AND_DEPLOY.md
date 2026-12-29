# SlipSense: train on Kaggle, predict on AWS (no AWS GPU needed)

```
slipsense/
  collector/lambda_function.py   data collector Lambda (already set up from collector/README.md)
  model/wcamnet.py               fixed WCamNet + optional weather fusion
  model/data.py                  reads collector output, splits by station, balances friction
  model/train.py                 training script (GPU if available, else CPU)
  inference/                     CPU prediction Lambda (container image)
```

## What we actually ran (laptop GPU)

The submitted model was trained on a laptop RTX 4050 (6 GB) from collector output saved locally:
```
python collector/lambda_function.py --local ./collector/out        # every 20 min
cd model
python train.py --data ../collector/out --out ../runs --epochs 8 --img 448 --weather --workers 4 --lr 1e-4 --name wcamnet_w2
python evaluate.py --data ../collector/out --ckpt ../runs/wcamnet_w2.pth --out ../runs/wcamnet_w2_metrics.json
aws s3 cp ../runs/wcamnet_w2.pth s3://<DataBucketName>/models/wcamnet_w.pth
```
Keep `--workers` at 4 or lower on 16 GB of RAM. With 8 workers, the loaders ran out of memory in epoch 9.
`train_cached.py` is a CPU-only alternative: it caches the frozen backbone features once, so it fits on a machine
without a GPU.

## A. Train on Kaggle (free GPU)

**1. Get the data out of S3** (on a laptop with the AWS CLI configured):
```
aws s3 sync s3://<DataBucketName>/raw ./slipsense-data/raw
cd slipsense-data && zip -qr ../slipsense-data.zip raw
```
AWS CloudShell also works if the data is under ~900 MB. Run the same commands there, then use **Actions > Download file**.

**2. Upload to Kaggle.**
- Go to kaggle.com > Create > New Dataset. Upload `slipsense-data.zip`, keep it Private, and name it `slipsense-data`.
- Create a second dataset named `slipsense-code` from the `model/` folder (all three .py files). If you have a GitHub repo, you can `git clone` it in the notebook instead.

**3. Create a notebook.**
- Add both datasets with **+ Add Input**.
- Under Settings, set **Accelerator** to GPU T4 x2 or P100 and turn **Internet** on. Kaggle requires a verified phone number for both.

Cells:
```
!cp /kaggle/input/slipsense-code/*.py .
!nvidia-smi
# quick check first (2 epochs), then the real run
!python train.py --data /kaggle/input/slipsense-data --out /kaggle/working --epochs 2 --img 448
!python train.py --data /kaggle/input/slipsense-data --out /kaggle/working --epochs 12 --img 448 --name wcamnet_img
!python train.py --data /kaggle/input/slipsense-data --out /kaggle/working --epochs 12 --img 448 --weather --name wcamnet_w
```
- If `--data` can't find files, run `!ls -R /kaggle/input/slipsense-data | head`. Kaggle sometimes unzips into an extra folder; point `--data` at the folder that contains `raw/`.
- For long runs, use **Save Version > Save & Run All**. The run continues in the background and the files show up in the version's Output tab.
- Each run prints val MAE per epoch and saves `<name>.pth` (best val MAE) plus `<name>_metrics.json`. The metrics file includes a "predict the mean" baseline, so you can honestly show the model beats it.
- `--img 448` is about 2x cheaper than the paper's 602 and makes CPU prediction practical. You can try 602 if time allows.
- Note for the writeup: the original repo used SGD and the paper grid-searched the learning rate. We use AdamW with lr 3e-4, which works without a search. If loss stalls, try `--lr 1e-4` or `--lr 1e-3`.

**4. Upload the best model** to `s3://<DataBucketName>/models/wcamnet_w.pth`. See DEPLOY.md, step 3.

## B. Live predictions on AWS

See **DEPLOY.md**. It deploys the whole pipeline (collector, prediction Lambda, API, alerts) with `sam build --use-container && sam deploy --guided`, plus the website on Amplify.

## Tested
- The training script and prediction handler were smoke-tested on fake data, with a small DINOv2 and with mocked Digitraffic calls, both image-only and weather fusion.
- Nothing has been tested yet against the live Digitraffic API or on Kaggle and AWS.
- The weather sensor names in `model/data.py` (`ILMA`, `TIE_1`, `ILMAN_KOSTEUS`, `KASTEPISTE`, `SADE_INTENSITEETTI`) are best guesses. Check them against the `sensors` field in a real collector label file.
