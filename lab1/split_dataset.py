# /home/kevin/naver/split_dataset.py
import glob, os, shutil

SRC_IMG = "/home/kevin/naver/frames"
SRC_LBL = "/home/kevin/naver/labels"
DST = "/home/kevin/naver/dataset"

# 라벨이 있는 프레임만 사용 (스킵된 프레임 제외), 시간순 정렬
lbls = sorted(glob.glob(f"{SRC_LBL}/*.txt"))
n = len(lbls)
splits = {
    "train": lbls[: int(n * 0.7)],
    "val":   lbls[int(n * 0.7): int(n * 0.9)],
    "test":  lbls[int(n * 0.9):],
}

for split, files in splits.items():
    os.makedirs(f"{DST}/images/{split}", exist_ok=True)
    os.makedirs(f"{DST}/labels/{split}", exist_ok=True)
    for lf in files:
        name = os.path.basename(lf)
        img = os.path.join(SRC_IMG, name.replace(".txt", ".jpg"))
        if not os.path.exists(img):
            continue
        shutil.copy(img, f"{DST}/images/{split}/")
        shutil.copy(lf,  f"{DST}/labels/{split}/")
    print(f"{split}: {len(files)}장")