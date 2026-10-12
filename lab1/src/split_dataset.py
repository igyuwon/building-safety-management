# split_dataset.py — gt.csv의 세그먼트 split을 그대로 따라 프레임 분할
# (시각/융합 평가와 YOLO 학습이 정확히 같은 시간 구간을 쓰도록 보장)
import os, csv, glob, shutil
from config import *

seg_split = {}
with open(GT_CSV) as fp:
    for row in csv.DictReader(fp):
        seg_split[int(row["seg"])] = row["split"]

files = sorted(glob.glob(f"{FRAMES_DIR}/*.jpg"))
count = {"train": 0, "val": 0, "test": 0, "drop": 0}

for i, f in enumerate(files):
    seg = i // FPS
    sp = seg_split.get(seg)
    if sp is None:
        count["drop"] += 1
        continue
    os.makedirs(f"{DATASET}/images/{sp}", exist_ok=True)
    os.makedirs(f"{DATASET}/labels/{sp}", exist_ok=True)
    name = os.path.basename(f)
    shutil.copy(f, f"{DATASET}/images/{sp}/{name}")
    shutil.copy(os.path.join(LABELS_DIR, name.replace(".jpg", ".txt")),
                f"{DATASET}/labels/{sp}/{name.replace('.jpg', '.txt')}")
    count[sp] += 1

print(count)

yaml = f"""path: {DATASET}
train: images/train
val: images/val
test: images/test

names:
  0: blue
  1: yellow
  2: red
"""
open(f"{DATASET}/data.yaml", "w").write(yaml)
print(f"data.yaml 생성 → {DATASET}/data.yaml")
print("\n학습 명령:")
print(f"yolo detect train data={DATASET}/data.yaml model=yolo11n.pt epochs=100 imgsz=960 hsv_h=0.0 fliplr=0.0 project={WORKDIR}/runs name=led_av")
