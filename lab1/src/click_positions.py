# click_positions.py — 기계별 LED 위치 클릭 (로컬 맥에서 실행)
# 사용법: python click_positions.py <프레임이미지>
# 클릭 순서: 기계1 LED → 기계2 LED → 기계3 LED (각 1회, LED 불빛 중심)
# ※ 기계당 색별 LED가 따로 있으면 기계1의 blue→yellow→red ... 순으로 9회 클릭하고
#   출력 좌표를 config.MACHINE_LED에 기계별 리스트로 묶어 넣으면 됨.
import sys
import cv2

frame = cv2.imread(sys.argv[1])
assert frame is not None, "이미지 로드 실패"
points = []

def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"기계{len(points)}: [({x}, {y})],")
        cv2.circle(frame, (x, y), 8, (0, 255, 0), 2)
        cv2.imshow("frame", frame)

cv2.imshow("frame", frame)
cv2.setMouseCallback("frame", on_click)
print("LED 중심을 순서대로 클릭 (기계1 → 2 → 3). 끝나면 아무 키나 누르세요.")
cv2.waitKey(0)

print("\n--- config.py의 MACHINE_LED에 붙여넣기 ---")
print("MACHINE_LED = {")
for i, p in enumerate(points, 1):
    print(f"    {i}: [{p}],")
print("}")
