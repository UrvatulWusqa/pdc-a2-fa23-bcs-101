"""Food-101 trainer for Kaggle (GPU T4 x2), PDC Assignment 2, FA23-BCS-101.

One script, two cases (decided from the attached checkpoint dataset):
  * First run  - no model.pt yet: ImageNet-pretrained ResNet-50, all of train.txt, FIRST_EPOCHS epochs.
  * Later runs - model.pt exists: load it, RETRAIN_EPOCHS epochs on the new batch rows
                 (class taken from the CSV "label" column) + 30,000 random train.txt images.
Accuracy is always top-1 on test.txt, which is never used for training.

Multi-GPU: one process per GPU (DistributedDataParallel, NCCL), started with spawn.
Mixed precision on the T4s. Progress is logged every 100 steps.
Outputs (in /kaggle/working): model.pt, metrics.json, run_log.json.
"""
import json, os, random, subprocess, sys, time
from pathlib import Path

BENCH = False            # True only for the separate 1-GPU vs 2-GPU timing run
FIRST_EPOCHS = 18
RETRAIN_EPOCHS = 5
RETRAIN_SAMPLE = 30_000
STUDENT_ID = "FA23-BCS-101"
TRAIN_RES, EVAL_RESIZE, EVAL_CROP = 224, 256, 224
BATCH_PER_GPU = 128
FIRST_LR, RETRAIN_LR = 0.05, 0.004   # peak SGD learning rate for a global batch of 256
WORKERS_PER_GPU = 3
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
T0 = time.time()

os.environ.setdefault("NCCL_P2P_DISABLE", "1")   # avoids P2P hangs seen on some T4 x2 hosts
os.environ.setdefault("NCCL_IB_DISABLE", "1")


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def walk(root, depth=9):
    """Yield files under root, skipping the 101k image folders and macOS junk."""
    root = Path(root)
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in ("images", "__MACOSX")]
        if len(Path(d).relative_to(root).parts) >= depth:
            dirs[:] = []
        for f in files:
            yield Path(d) / f


def find_inputs():
    food = data = ckpt = None
    for f in walk(INPUT):
        if f.name == "classes.txt" and f.parent.name == "meta" and (f.parent.parent / "images").is_dir():
            food = f.parent.parent
        elif f.name == "latest_batch.txt":
            data = f.parent
        elif f.name == "model.pt":
            ckpt = f.parent
    if food is None or data is None:
        raise SystemExit(f"inputs not found: food={food} data={data}")
    return food, data, ckpt


def gpu_count():
    # asked in a child process so the parent process never touches CUDA itself
    code = "import torch,json;print(json.dumps([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    names = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else []
    return len(names), names


# ---------------------------------------------------------------- data
def read_ids(p):
    return [l.strip() for l in open(p) if l.strip()]


def warm_cache(root, ids, threads=64):
    """Read every image file once, in parallel, so it sits in the OS page cache.

    /kaggle/input is network storage: reading 70k JPEGs cold from 3 loader workers runs at
    ~50 img/s, which made the first measured epoch disk-bound (and made the first benchmark
    report a meaningless 7.8x speedup). One parallel pass up front makes every timed epoch
    measure the GPUs, not the disk."""
    from concurrent.futures import ThreadPoolExecutor
    t = time.time()
    read = lambda i: len((root / "images" / f"{i}.jpg").read_bytes())
    with ThreadPoolExecutor(threads) as ex:
        size = sum(ex.map(read, ids, chunksize=256))
    sec = time.time() - t
    log(f"page cache warmed: {len(ids)} images, {size / 2**30:.2f} GiB in {sec:.0f}s ({len(ids) / sec:.0f} files/s)")
    return round(sec, 1)


class Images:
    def __init__(self, items, root, train):
        self.items, self.root, self.train = items, root, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import numpy as np, torch
        from PIL import Image
        import torchvision.transforms as T
        img_id, label = self.items[i]
        img = Image.open(self.root / "images" / f"{img_id}.jpg")
        if self.train:
            img.draft("RGB", (TRAIN_RES, TRAIN_RES))         # faster JPEG decode, train only
            img = img.convert("RGB")
            img = T.RandomResizedCrop(TRAIN_RES, scale=(0.25, 1.0))(img)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        else:                                                  # identical to app/main.py
            img = T.CenterCrop(EVAL_CROP)(T.Resize(EVAL_RESIZE)(img.convert("RGB")))
        return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1), label


def loader(items, root, train, rank, world, bs, seed=0):
    import torch
    from torch.utils.data import DataLoader, DistributedSampler, Subset
    ds = Images(items, root, train)
    if train:
        sampler = DistributedSampler(ds, world, rank, shuffle=True, seed=seed, drop_last=True)
        return DataLoader(ds, bs, sampler=sampler, num_workers=WORKERS_PER_GPU, pin_memory=True,
                          drop_last=True, persistent_workers=True, prefetch_factor=4)
    # evaluation: plain strided shard, so every test image is counted exactly once
    return DataLoader(Subset(ds, list(range(rank, len(ds), world))), bs, num_workers=WORKERS_PER_GPU,
                      pin_memory=True)


# ---------------------------------------------------------------- model
def build_model(num_classes, ckpt_path=None):
    import torch, torchvision
    if ckpt_path:
        m = torchvision.models.resnet50()
        m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True)["state_dict"])
    else:
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
    return m


def to_input(x, dev):
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
    x = x.to(dev, non_blocking=True).float()
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def evaluate(model, items, root, rank, world, dev):
    import torch, torch.distributed as dist
    model.eval()
    correct = torch.zeros(2, device=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in loader(items, root, False, rank, world, 256):
            pred = model(to_input(x, dev)).argmax(1)
            correct[0] += (pred.cpu() == y).sum().item()
            correct[1] += len(y)
    if world > 1:
        dist.all_reduce(correct)
    return (correct[0] / correct[1]).item(), int(correct[1].item())


def worker(rank, world, cfg):
    import math, torch, torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(cfg["port"]))
    global T0
    T0 = cfg["t0"]                       # spawned workers re-import this file; keep one clock for the log
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    if world > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.backends.cudnn.benchmark = True
    root = Path(cfg["food"])
    model = build_model(len(cfg["classes"]), cfg["ckpt"]).to(dev).to(memory_format=torch.channels_last)
    net = DDP(model, device_ids=[rank], gradient_as_bucket_view=True) if world > 1 else model
    train_items = [tuple(t) for t in cfg["train_items"]]
    dl = loader(train_items, root, True, rank, world, BATCH_PER_GPU, seed=cfg["seed"])
    log(f"rank {rank}/{world} ready on {torch.cuda.get_device_name(rank)}: {len(dl)} steps per epoch")
    steps = cfg["epochs"] * len(dl)
    warm = len(dl) if cfg["warmup"] else 0
    peak = cfg["lr"] * BATCH_PER_GPU * world / 256
    opt = torch.optim.SGD(net.parameters(), lr=peak, momentum=0.9, nesterov=True, weight_decay=5e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda")
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    epochs = []
    for ep in range(cfg["epochs"]):
        net.train()
        dl.sampler.set_epoch(ep)
        torch.cuda.synchronize(); t = time.time()
        tot = torch.zeros(2, device=dev)
        for step, (x, y) in enumerate(dl, 1):
            if rank == 0 and step % 100 == 0:   # progress, so a stall is visible within minutes
                log(f"  epoch {ep + 1} step {step}/{len(dl)}: {step * BATCH_PER_GPU * world / (time.time() - t):.0f} img/s")
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(to_input(x, dev)), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += torch.stack([loss.detach().float() * len(y), torch.tensor(float(len(y)), device=dev)])
        torch.cuda.synchronize()
        if world > 1:
            dist.all_reduce(tot)
        sec = time.time() - t
        epochs.append({"epoch": ep + 1, "seconds": round(sec, 1), "loss": round((tot[0] / tot[1]).item(), 4),
                       "images_per_sec": round(tot[1].item() / sec, 1)})
        if rank == 0:
            log(f"epoch {ep + 1}/{cfg['epochs']} on {world} GPU(s): {sec:.1f}s, "
                f"loss {epochs[-1]['loss']}, {epochs[-1]['images_per_sec']} img/s")
    acc, n = (None, 0) if cfg["skip_eval"] else evaluate(net, cfg["test_items"], root, rank, world, dev)
    if rank == 0:
        if acc is not None:
            log(f"test top-1 accuracy = {acc:.4f} on {n} test images")
        res = {"accuracy": acc, "n_test": n, "epochs": epochs}
        if cfg["save"]:
            torch.save({"arch": "resnet50", "classes": cfg["classes"], "eval_resize": EVAL_RESIZE,
                        "eval_crop": EVAL_CROP,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, OUT / "model.pt")
        json.dump(res, open(cfg["result"], "w"))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def run(world, **cfg):
    import torch.multiprocessing as mp
    cfg.update(port=29500 + random.randint(0, 2000), result=str(OUT / f"_result_{world}.json"), t0=T0)
    # spawn (fresh interpreter per GPU): forking a parent whose OpenMP thread pool is already
    # running can deadlock the child, which is what hung the first benchmark attempt
    mp.start_processes(worker, args=(world, cfg), nprocs=world, start_method="spawn", join=True)
    return json.load(open(cfg["result"]))


# ---------------------------------------------------------------- main
def main():
    import torch, torchvision
    n_gpu, names = gpu_count()
    log(f"GPU count: {n_gpu} -> {names}")
    log(f"torch {torch.__version__}, torchvision {torchvision.__version__}, CPUs {os.cpu_count()}")
    if n_gpu < 1:
        raise SystemExit("no GPU attached")
    food, data, ckpt = find_inputs()
    log(f"food-101: {food}\ndata: {data}\ncheckpoint: {ckpt}")
    classes = sorted(read_ids(food / "meta" / "classes.txt"))
    cidx = {c: i for i, c in enumerate(classes)}
    lab = lambda img_id: cidx[img_id.split("/")[0]]
    train_ids, test_ids = read_ids(data / "train.txt"), read_ids(data / "test.txt")
    assert not set(train_ids) & set(test_ids), "train/test overlap"
    test_items = [(i, lab(i)) for i in test_ids]
    batch = (data / "latest_batch.txt").read_text().strip() or "none"
    torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)  # cache weights once
    common = dict(food=str(food), classes=classes, test_items=test_items, seed=random.randint(0, 10**6))

    if BENCH:
        all_train = [(i, lab(i)) for i in train_ids]
        bench = {"gpu_names": names, "images": len(all_train), "batch_per_gpu": BATCH_PER_GPU,
                 "cache_warm_seconds": warm_cache(food, train_ids)}    # both timed epochs read from RAM
        for w in (1, 2):
            r = run(w, train_items=all_train, ckpt=None, epochs=1, lr=FIRST_LR, warmup=True,
                    skip_eval=True, save=False, **common)
            bench[f"epoch_seconds_{w}gpu"] = r["epochs"][0]["seconds"]
            bench[f"images_per_sec_{w}gpu"] = r["epochs"][0]["images_per_sec"]
        bench["speedup"] = round(bench["epoch_seconds_1gpu"] / bench["epoch_seconds_2gpu"], 2)
        log("BENCH", json.dumps(bench))
        json.dump(bench, open(OUT / "bench.json", "w"), indent=2)
        return

    if ckpt is None:                                           # ---- first run
        log(f"FIRST RUN: ImageNet ResNet-50, {len(train_ids)} train images, {FIRST_EPOCHS} epochs, {n_gpu} GPUs")
        warm_cache(food, train_ids + test_ids)
        r = run(n_gpu, train_items=[(i, lab(i)) for i in train_ids], ckpt=None, epochs=FIRST_EPOCHS,
                lr=FIRST_LR, warmup=True, skip_eval=False, save=True, **common)
        metrics = {"accuracy": round(r["accuracy"], 4), "model_version": "first-run", "trained_on_batch": "none",
                   "gpus": n_gpu, "train_minutes": round((time.time() - T0) / 60, 1), "student_id": STUDENT_ID}
    else:                                                      # ---- retrain on a new batch
        import csv
        prev = json.load(open(ckpt / "metrics.json"))
        rows = list(csv.DictReader(open(data / f"{batch}.csv", newline="")))
        new, bad = [], 0
        for row in rows:
            img_id, label = row["image_id"].strip(), row["label"].strip()
            if label in cidx and (food / "images" / f"{img_id}.jpg").exists():
                new.append((img_id, cidx[label]))               # class always from the label column
            else:
                bad += 1
        if not new:
            raise SystemExit(f"batch {batch}: no usable rows")
        sample = random.Random().sample(train_ids, RETRAIN_SAMPLE)
        items = new + [(i, lab(i)) for i in sample]
        log(f"RETRAIN on batch '{batch}': {len(new)} batch rows (skipped {bad}) + {len(sample)} train.txt "
            f"images, {RETRAIN_EPOCHS} epochs from {ckpt / 'model.pt'}")
        warm_cache(food, [i for i, _ in items] + test_ids)
        r = run(n_gpu, train_items=items, ckpt=str(ckpt / "model.pt"), epochs=RETRAIN_EPOCHS, lr=RETRAIN_LR,
                warmup=False, skip_eval=False, save=True, **common)
        metrics = {"accuracy": round(r["accuracy"], 4), "model_version": "pending", "trained_on_batch": batch,
                   "gpus": prev["gpus"], "train_minutes": prev["train_minutes"], "student_id": STUDENT_ID}
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    json.dump({"batch": batch, "gpus_used": n_gpu, "gpu_names": names, "run_minutes": round((time.time() - T0) / 60, 1),
               "n_test": r["n_test"], "epochs": r["epochs"]}, open(OUT / "run_log.json", "w"), indent=2)
    for f in OUT.glob("_result_*.json"):
        f.unlink()
    log("METRICS", json.dumps(metrics))


if __name__ == "__main__":   # required: spawned workers import this file as __mp_main__
    main()
