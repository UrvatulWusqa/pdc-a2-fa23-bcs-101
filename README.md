# PDC Assignment 2: Food-101 on multi-GPU Kaggle + Jenkins retraining loop

**Student:** Urva tul Wusqa (FA23-BCS-101) · **Course:** CSC334 Parallel and Distributed Computing

A ResNet-50 food classifier (101 classes) is fine-tuned on Kaggle with **2 × T4 GPUs** (PyTorch
DistributedDataParallel). It's served by a FastAPI app in a Docker container on AWS EC2, and a Jenkins
Freestyle job retrains and redeploys it whenever a new data batch is pushed to this repository.

| | |
|---|---|
| Web app | `http://15.135.133.36:8000` (`/accuracy`, `/predict`, `/docs`) |
| Jenkins | `http://15.135.133.36:8080/job/pdc-a2-retrain/` (anonymous read) |
| Docker Hub | [`urvatulwusqa/fa23-bcs-101-food101`](https://hub.docker.com/r/urvatulwusqa/fa23-bcs-101-food101) (`latest` + `build-N`) |

## Repository layout

```
config/FA23-BCS-101.json   personal split config (seed, fractions)
split.py                   Appendix A split script (unchanged)
data/train.txt, test.txt   output of split.py (image IDs only; images stay on Kaggle)
data/<batch>.csv           data batches (image_id,label) pushed to trigger retraining
kaggle/train.py            training script run on Kaggle (first run + retraining)
kaggle/kernel-metadata.json  Kaggle kernel definition (GPU, internet, dataset sources)
app/                       FastAPI service (main.py, requirements.txt)
Dockerfile                 CPU inference image: app + model.pt + metrics.json
```

The split was produced with:

```
python split.py config/FA23-BCS-101.json <food-101 folder with meta/ and images/> data
```

This gives 70,700 training and 20,200 test images, 700 and 200 per class. The remaining 10% is reserved
for the instructor, and it doesn't appear in this repository.

## Training on Kaggle (`kaggle/train.py`)

The kernel reads the images directly from the Kaggle dataset `dansbecker/food-101`. It also uses two
private datasets: `…-data`, which holds the ID lists and batches, and `…-ckpt`, which holds the model
currently in production.

* **First run** (no `model.pt` in the checkpoint dataset): ImageNet-pretrained ResNet-50, all of
  `train.txt`, 18 epochs, one process per GPU (DDP over NCCL), mixed precision, SGD with warm-up and a
  cosine schedule, label smoothing 0.1.
* **Later runs** (a `model.pt` exists): load it and train 5 more epochs on the new batch rows plus
  30,000 random `train.txt` images. The class always comes from the CSV `label` column.
* Every run evaluates top-1 accuracy on `test.txt` (never used for training) and writes `model.pt`
  and `metrics.json`. `gpus` and `train_minutes` always describe the first full training run.
* The log prints the GPU count. A separate benchmark run timed one epoch on 1 GPU and on 2 GPUs.

## Web app

```
GET  /accuracy  -> {"accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"}
POST /predict   -> multipart field "image" -> {"label", "confidence"}
```

Values come from the `metrics.json` packaged into the image next to `model.pt`, so `/accuracy` always
describes the model being served. Preprocessing matches the test evaluation: resize 256, center crop
224, ImageNet normalisation.

## Jenkins pipeline (Freestyle job `pdc-a2-retrain`)

* **Trigger:** GitHub webhook → `http://15.135.133.36:8080/github-webhook/` with the
  "GitHub hook trigger for GITScm polling" option, on SCM = this repository, branch `main`.
* **Secrets:** the Kaggle username and API token and the Docker Hub token are stored in Jenkins
  Credentials and injected as environment variables. They never appear in the repository or the log.
* **Execute shell:**
  1. `git diff --name-only HEAD~1 HEAD -- data/` finds the batch CSV that the latest commit added or
     changed. If there is none, the build stops successfully. Otherwise the batch is uploaded as a new
     version of the private data dataset (`kaggle datasets version`), and the build waits until
     `kaggle datasets status` reports `ready`.
  2. `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4` starts the retraining on GPU T4 x2.
  3. `kaggle kernels status` is polled until the run is `COMPLETE`:
     * **Queued** or **running** counts as waiting, because Kaggle sometimes queues GPU runs.
     * The build fails only if Kaggle reports **ERROR** or **CANCEL**.
     * Failed status checks (network or API hiccups) are retried.
     * A safety limit stops the wait after **12 hours**.
     * The log gets a line on every status change, plus a heartbeat every 15 minutes.
  4. `kaggle kernels output` downloads `model.pt` and `metrics.json`.
* **Gate:** the new accuracy is compared with `curl http://localhost:8000/accuracy`, counted as 0 if
  the app is down.
  * **Better:** upload `model.pt` as a new checkpoint version, `docker build`, push `:latest` and
    `:build-$BUILD_NUMBER`, `docker rm -f` then `docker run -d --restart always -p 8000:8000`, and
    print **`model deployed`**.
  * **Not better:** print **`model rejected`** and finish successfully without deploying anything.
* **Visibility:** "Logged-in users can do anything" with "Allow anonymous read access".

Jenkins (systemd) and the app container (`--restart always`) both start automatically after a VM reboot,
and the Elastic IP keeps the address stable.
