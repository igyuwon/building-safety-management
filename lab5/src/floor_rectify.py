import cv2, numpy as np

def _homog(s):
    return np.cross([s[0], s[1], 1.0], [s[2], s[3], 1.0])

def detect_grid(img, min_len=80):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV).detect(gray)[0]
    if segs is None: return None
    segs = segs.reshape(-1, 4)
    segs = segs[np.hypot(segs[:,2]-segs[:,0], segs[:,3]-segs[:,1]) > min_len]

    ang = np.arctan2(segs[:,3]-segs[:,1], segs[:,2]-segs[:,0])
    # 촬영 가이드선(프레임 전폭 + 완전 수평/수직) 제거 — 업로드 이미지에 있음
    span = (np.abs(segs[:,2]-segs[:,0]) > img.shape[1]*0.9) | \
           (np.abs(segs[:,3]-segs[:,1]) > img.shape[0]*0.9)
    keep = ~(span & ((np.abs(np.sin(ang)) < .02) | (np.abs(np.cos(ang)) < .02)))
    segs, ang = segs[keep], ang[keep]

    # 180° 주기 처리 위해 각도 2배 후 2군집
    feat = np.stack([np.cos(2*ang), np.sin(2*ang)], 1).astype(np.float32)
    _, lab, _ = cv2.kmeans(feat, 2, None,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, .01),
        10, cv2.KMEANS_PP_CENTERS)
    return segs, lab.ravel()

def rectify_H(segs, lab, tile_cm=45.0):
    v = []
    for k in (0, 1):
        L = np.array([_homog(s) for s in segs[lab == k]])
        L /= np.linalg.norm(L, axis=1, keepdims=True)
        vk = np.linalg.svd(L)[2][-1]                    # l·v=0 의 영공간
        v.append(vk / vk[2] if abs(vk[2]) > 1e-9 else vk)

    l_inf = np.cross(v[0], v[1]); l_inf = l_inf / l_inf[2]
    Ha = np.array([[1,0,0], [0,1,0], l_inf])            # 아핀 정류

    d = []
    for vv in v:                                        # 소실점 → 방향벡터
        p = Ha @ vv
        d.append(p[:2] / np.linalg.norm(p[:2]))
    A = np.linalg.inv(np.stack(d, 1))                   # 두 방향을 X/Y축으로
    H = np.vstack([np.hstack([A, np.zeros((2,1))]), [0,0,1]]) @ Ha

    sc = {}
    for k in (0, 1):
        mid = (segs[lab==k][:, :2] + segs[lab==k][:, 2:]) * .5
        q = cv2.perspectiveTransform(
            mid.reshape(-1,1,2).astype(np.float32), H).reshape(-1,2)
        gaps = np.diff(np.sort(q[:, 1-k]))               # 선에 수직인 축
        gaps = gaps[gaps > np.median(gaps[gaps > 1]) * .5]   # 중복선 제거
        sc[1-k] = tile_cm / np.median(gaps)
    return np.diag([sc[0], sc[1], 1.0]) @ H, gaps

MAX_ROOM_CM = 2000.0     # 정류된 바닥의 한 변이 이보다 크면 소실점 추정 실패로 간주
MIN_ROOM_CM = 50.0
MAX_GAP_CV = 0.5         # 타일 간격의 변동계수(표준편차/중앙값) 상한 — 클수록 격자가 불규칙(오검출)
MAX_OUT_PIXELS = 8000 * 8000   # 출력 캔버스 픽셀 수 상한 (--force로도 우회 불가, 메모리 보호용)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

def _parse_roi(spec, w, h):
    x0, y0, x1, y1 = (float(v) for v in spec.split(","))
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)

class RectifyError(Exception):
    pass

class Rectification:
    """원본 픽셀 -> 정류된 출력 캔버스 픽셀 변환. M을 색상 이미지뿐 아니라
    같은 원본 해상도의 마스크 등 다른 래스터에도 그대로 재사용할 수 있다."""
    def __init__(self, M, out_w, out_h, px_per_cm, problems):
        self.M = M                  # 3x3, 원본 픽셀 -> 출력 캔버스 픽셀(px_per_cm 스케일)
        self.out_w = out_w
        self.out_h = out_h
        self.px_per_cm = px_per_cm
        self.problems = problems

    def warp(self, img, interpolation=cv2.INTER_LINEAR):
        return cv2.warpPerspective(img, self.M, (self.out_w, self.out_h), flags=interpolation)

    def area_cm2(self, mask):
        """원본 해상도의 boolean/0-1 마스크를 넘기면 실제 면적(cm^2)을 반환한다."""
        warped = self.warp(mask.astype(np.uint8), interpolation=cv2.INTER_NEAREST)
        return float(np.count_nonzero(warped)) / (self.px_per_cm ** 2)

def compute_rectification(img, roi=None, points=None, tiles=None, tile_cm=45.0,
                           px_per_cm=5.0, force=False):
    """points/tiles가 주어지면 자동 소실점 추정을 건너뛰고, 사용자가 지정한
    사각형(4점, 시계방향 TL->TR->BR->BL)이 tiles=(nx,ny)칸의 타일 그리드라고 보고
    호모그래피를 직접 계산한다 (가구 등으로 자동 검출이 실패하는 사진용)."""
    h, w = img.shape[:2]

    if points is not None:
        if tiles is None:
            raise RectifyError("--points를 쓰려면 --tile-grid nx,ny도 지정해야 합니다.")
        nx, ny = tiles
        src = np.array(points, dtype=np.float32)
        if src.shape != (4, 2):
            raise RectifyError("--points는 정확히 4개의 'x,y' 좌표가 필요합니다.")
        dst = np.array([[0, 0], [nx * tile_cm, 0],
                         [nx * tile_cm, ny * tile_cm], [0, ny * tile_cm]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        problems = []
    else:
        if roi:
            rx0, ry0, rx1, ry1 = _parse_roi(roi, w, h)
            det_img, off = img[ry0:ry1, rx0:rx1], np.array([rx0, ry0])
        else:
            det_img, off = img, np.array([0, 0])

        segs, lab = detect_grid(det_img)
        if segs is None or len(segs) < 8:
            raise RectifyError("그리드 선을 충분히 찾지 못했습니다. --roi로 바닥 영역을 좁혀서 다시 시도해보세요.")
        segs = segs + np.tile(off, 2)   # ROI 좌표 -> 원본 이미지 좌표

        H, gaps = rectify_H(segs, lab, tile_cm=tile_cm)
        gap_cv = np.std(gaps) / np.median(gaps)

        problems = []
        if gap_cv > MAX_GAP_CV:
            problems.append(f"타일 간격이 불규칙합니다 (변동계수 {gap_cv:.2f} > {MAX_GAP_CV})")

    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    min_xy = warped_corners.min(axis=0)
    max_xy = warped_corners.max(axis=0)
    extent = max_xy - min_xy

    if not np.all((MIN_ROOM_CM <= extent) & (extent <= MAX_ROOM_CM)):
        problems.append(f"추정 바닥 크기가 비정상적입니다 ({extent[0]:.0f} x {extent[1]:.0f} cm)")
    if problems and not force:
        msg = "정류 결과 검증 실패:\n  - " + "\n  - ".join(problems) + \
              "\n가구 등 바닥이 아닌 엣지가 섞였을 가능성이 높습니다. --roi 옵션으로 바닥 영역만 지정해보세요."
        raise RectifyError(msg)

    out_w = int(np.ceil(extent[0] * px_per_cm))
    out_h = int(np.ceil(extent[1] * px_per_cm))
    if out_w * out_h > MAX_OUT_PIXELS:
        raise RectifyError(
            f"출력 캔버스가 너무 큽니다 ({out_w}x{out_h}). --roi로 바닥 영역을 좁히거나 "
            f"--px-per-cm 값을 낮춰보세요.")

    S = np.diag([px_per_cm, px_per_cm, 1.0])
    T = np.array([[1, 0, -min_xy[0]], [0, 1, -min_xy[1]], [0, 0, 1]])
    return Rectification(S @ T @ H, out_w, out_h, px_per_cm, problems)

def rectify_image(path, out_path, roi=None, px_per_cm=5.0, tile_cm=45.0, force=False,
                   points=None, tiles=None):
    img = cv2.imread(path)
    if img is None:
        raise RectifyError(f"이미지를 열 수 없습니다: {path}")
    rect = compute_rectification(img, roi=roi, points=points, tiles=tiles, tile_cm=tile_cm,
                                  px_per_cm=px_per_cm, force=force)
    cv2.imwrite(out_path, rect.warp(img))
    return rect.out_w, rect.out_h, rect.problems

if __name__ == "__main__":
    import argparse, os, sys, glob

    ap = argparse.ArgumentParser(description="바닥 타일 그리드 기준 정류(rectify)")
    ap.add_argument("image", help="입력 이미지 경로 또는 이미지가 담긴 폴더 경로 (일괄 처리)")
    ap.add_argument("-o", "--out", default=None,
                     help="출력 경로. 단일 이미지: 출력 파일 경로 (기본 <입력파일명>_rectified.jpg). "
                          "폴더 입력: 출력 폴더 경로 (기본 입력 폴더와 동일)")
    ap.add_argument("--px-per-cm", type=float, default=5.0, help="출력 이미지 해상도 (cm당 픽셀 수)")
    ap.add_argument("--tile-cm", type=float, default=45.0, help="타일 한 변의 실제 길이 (cm)")
    ap.add_argument("--roi", default=None,
                     help="분석에 사용할 영역 'x0,y0,x1,y1' (이미지 폭/높이 대비 0~1 비율). "
                          "가구 등 그리드가 아닌 엣지가 많은 사진에서 바닥만 지정할 때 사용")
    ap.add_argument("--force", action="store_true", help="정류 결과 검증에 실패해도 강제로 저장")
    ap.add_argument("--points", default=None,
                     help="자동 검출 대신 수동 지정: 타일 격자 사각형의 4꼭짓점 픽셀 좌표 "
                          "'x1,y1 x2,y2 x3,y3 x4,y4' (TL->TR->BR->BL 시계방향). "
                          "--tile-grid와 함께 사용, 단일 이미지에만 적용")
    ap.add_argument("--tile-grid", default=None,
                     help="--points 사각형이 덮는 타일 개수 'nx,ny' (예: 1,1)")
    ap.add_argument("--points-file", default=None,
                     help="폴더 일괄 처리용 JSON 파일. "
                          '{"파일명": {"points": [[x,y],[x,y],[x,y],[x,y]], "tiles": [nx,ny]}, ...} 형식')
    args = ap.parse_args()

    def _parse_points_arg(spec):
        pts = [tuple(float(v) for v in pair.split(",")) for pair in spec.split()]
        return pts

    def _parse_tiles_arg(spec):
        nx, ny = (float(v) for v in spec.split(","))
        return nx, ny

    if os.path.isdir(args.image):
        out_dir = args.out or args.image
        os.makedirs(out_dir, exist_ok=True)
        ok, fail = 0, 0

        if args.points_file:
            import json
            with open(args.points_file, encoding="utf-8") as f:
                manifest = json.load(f)
            items = [(os.path.join(args.image, name), entry) for name, entry in manifest.items()]
        else:
            items = [(p, None) for p in sorted(
                q for q in glob.glob(os.path.join(args.image, "*")) if q.lower().endswith(IMG_EXTS))]
        if not items:
            raise SystemExit("처리할 이미지가 없습니다.")

        for p, entry in items:
            out_path = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(p))[0]}_rectified.jpg")
            points = entry["points"] if entry else None
            tiles = entry["tiles"] if entry else None
            tile_cm = entry.get("tile_cm", args.tile_cm) if entry else args.tile_cm
            try:
                out_w, out_h, problems = rectify_image(
                    p, out_path, roi=args.roi, px_per_cm=args.px_per_cm,
                    tile_cm=tile_cm, force=args.force, points=points, tiles=tiles)
                tag = "[강제]" if problems else "OK"
                print(f"{tag}   {p} -> {out_path} ({out_w}x{out_h})")
                ok += 1
            except RectifyError as e:
                print(f"FAIL {p} : {str(e).splitlines()[0]}", file=sys.stderr)
                fail += 1
            except Exception as e:
                print(f"FAIL {p} : 예상치 못한 오류 - {e}", file=sys.stderr)
                fail += 1
        print(f"\n완료: 성공 {ok} / 실패 {fail} (총 {len(items)}장)")
    else:
        out_path = args.out or f"{os.path.splitext(args.image)[0]}_rectified.jpg"
        points = _parse_points_arg(args.points) if args.points else None
        tiles = _parse_tiles_arg(args.tile_grid) if args.tile_grid else None
        try:
            out_w, out_h, _ = rectify_image(
                args.image, out_path, roi=args.roi, px_per_cm=args.px_per_cm,
                tile_cm=args.tile_cm, force=args.force, points=points, tiles=tiles)
            print(f"저장 완료: {out_path} ({out_w}x{out_h})")
        except RectifyError as e:
            raise SystemExit(str(e))