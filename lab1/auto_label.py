# auto_label.py
import cv2, glob
import numpy as np

# (기계, 색) → (cx, cy) 픽셀 좌표 — 프레임 1장 보고 1회만 지정
LED_POS = {
    (1, "green"): (120, 300), (1, "blue"): (170, 300),
    (1, "yellow"): (220, 300), (1, "red"): (270, 300),
    (2, "green"): (420, 300), (2, "blue"): (470, 300),
    (2, "yellow"): (520, 300), (2, "red"): (570, 300),
    (3, "green"): (720, 300), (3, "blue"): (770, 300),
    (3, "yellow"): (820, 300), (3, "red"): (870, 300),
}
CLASSES = {"green": 0, "blue": 1, "yellow": 2, "red": 3}
R = 15          # LED 주변 샘플링 반경
BOX = 40        # 라벨 bbox 크기
THRESH = 180    # 밝기 임계값 (아래 히스토그램으로 조정)

def is_on(frame, cx, cy):
    patch = frame[cy-R:cy+R, cx-R:cx+R]
    v = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2]  # 명도 채널
    return v.max() > THRESH

for f in sorted(glob.glob("frames/*.jpg")):
    frame = cv2.imread(f)
    H, W = frame.shape[:2]
    lines = []
    for (mid, color), (cx, cy) in LED_POS.items():
        if is_on(frame, cx, cy):
            lines.append(f"{CLASSES[color]} {cx/W:.6f} {cy/H:.6f} {BOX/W:.6f} {BOX/H:.6f}")
    out = f.replace("frames", "labels").replace(".jpg", ".txt")
    open(out, "w").write("\n".join(lines))
    
# 전체 프레임에서 12개 위치의 max 밝기를 수집해 히스토그램
vals = []
for f in glob.glob("frames/*.jpg")[::10]:
    frame = cv2.imread(f)
    for (_, _), (cx, cy) in LED_POS.items():
        v = cv2.cvtColor(frame[cy-R:cy+R, cx-R:cx+R], cv2.COLOR_BGR2HSV)[:,:,2]
        vals.append(v.max())
        
# 검수용 오버레이
for (mid, color), (cx, cy) in LED_POS.items():
    if is_on(frame, cx, cy):
        cv2.rectangle(frame, (cx-20, cy-20), (cx+20, cy+20), (0,255,0), 2)
        cv2.putText(frame, f"M{mid} {color}", (cx-20, cy-30), 0, 0.5, (0,255,0), 1)