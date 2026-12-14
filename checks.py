"""만화 캐릭터 검수: SAM2로 캐릭터를 하나씩 찾아 잘라 원본과 비교하고, 영상에서는 따라가며 모양이 갑자기 바뀌는지 본다.

사람 얼굴·골격 모델(RetinaFace·ArcFace·포즈 추정)은 사람 사진으로 학습돼서 병아리·강아지·공룡 같은 2D 동물 캐릭터는
얼굴·뼈대를 거의 못 찾는다. 그래서 어떤 모양이든 잘라 내는 SAM2와 그림 유사도(DINOv2)로 같은 일을 한다.
- 컷 전환(키프레임): 캐릭터마다 가장 닮은 덩어리를 찾아 원본과 비교, 두 캐릭터가 한 덩어리로 합쳐졌는지,
  같은 캐릭터가 다른 자리에 또 있는지.
- 클립: 시작 이미지에서 찾은 캐릭터 자리로 SAM2 영상 추적을 시작해 프레임마다 캐릭터 영역을 얻고,
  원본 유사도, 면적 급변, 윤곽이 꽉 찬 정도(팔다리가 새로 뻗으면 줄어든다), 몸이 여러 조각으로 나뉨, 캐릭터끼리 겹침을 본다.
torch를 쓰므로 pipeline.py의 별도 프로세스(kfscore, score)에서만 부른다. 아래 순수 함수들은 모델 없이 시험한다 (test_pipeline.py).
"""

import numpy as np
from PIL import Image

MASK_MIN, MASK_MAX = 0.003, 0.6  # 화면 대비 덩어리 크기: 너무 작은 조각, 배경 같은 큰 덩어리는 캐릭터 후보에서 뺀다
SAME = 0.5  # 작은 쪽의 이 비율 넘게 겹치면 같은 자리 (부분과 전체, 같은 캐릭터)
APART = 0.2  # 이보다 덜 겹쳐야 다른 자리 (같은 캐릭터가 두 번 나왔는지 볼 때)
PART_MIN = 0.1  # 캐릭터 영역에서 이 비율 이상인 조각만 '몸 조각'으로 센다 (떨어진 작은 점·소품은 빼고)
GROW_TRY = 3  # 못 찾은 캐릭터마다 SAM2에 다시 물어 몸 전체로 키워 볼 가장 닮은 조각 수 (Checker.find)
GROW_MAX = 2.5  # 몸 전체 윤곽(Checker.wholes)이 추적 영역의 이 배를 넘으면 배경까지 번진 것으로 보고 쓰지 않는다


# ── 모델 없이 도는 계산 ─────────────────────────────────────────


def content_box(img, thresh=235):
    """흰 배경 원본에서 캐릭터가 있는 상자 (x0, y0, x1, y1). 모두 흰색이면 그림 전체. 생성한 원본은 배경이 미색(243~248)이라 여유를 둔다."""
    ys, xs = np.nonzero((np.asarray(img.convert("RGB")) < thresh).any(-1))
    if not len(xs):
        return 0, 0, img.width, img.height
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def square_on_white(img):
    """정사각형 흰 판 가운데에 놓는다 (DINOv2 전처리가 가운데를 잘라 머리·발이 잘리지 않게)."""
    side = max(img.size)
    out = Image.new("RGB", (side, side), "white")
    out.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return out


def ref_crop(img):
    return square_on_white(img.convert("RGB").crop(content_box(img)))


def crop_on_white(frame, mask):
    """프레임(H×W×3 uint8)에서 mask 부분만 흰 배경에 남겨 그 상자로 자른 정사각형."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return Image.new("RGB", (32, 32), "white")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    part = np.where(mask[y0:y1, x0:x1, None], frame[y0:y1, x0:x1], 255).astype(np.uint8)
    return square_on_white(Image.fromarray(part))


def interior_points(mask, n=3):
    """mask 안쪽 점 n개 (가장자리에서 먼 곳부터, 서로 떨어지게). SAM2에 '이 물체'라고 알려 줄 때 쓴다."""
    from scipy import ndimage

    dist = ndimage.distance_transform_edt(mask)
    pts = []
    for _ in range(n):
        if dist.max() <= 0:
            break
        y, x = np.unravel_index(dist.argmax(), dist.shape)
        pts.append([int(x), int(y)])
        r = max(int(dist[y, x]) // 2, 2)  # 고른 점 둘레는 지워 다음 점이 떨어지게 (몸 전체를 지우지 않게 반만)
        dist[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = 0
    return pts


def box_of(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def overlap(a, b):
    """작은 쪽 기준 겹친 비율 (한쪽이 다른 쪽 안에 들어 있으면 1)."""
    small = min(a.sum(), b.sum())
    return float(np.logical_and(a, b).sum() / small) if small else 0.0


def mask_stats(mask):
    """면적(화면 대비), 꽉 찬 정도(면적 / 볼록 껍질 면적), 몸 조각 수.
    팔다리가 새로 뻗거나 늘어나면 볼록 껍질만 커져서 꽉 찬 정도가 떨어진다. 작은 부스러기(PART_MIN 미만)는 껍질에서 뺀다."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull, QhullError

    area = int(mask.sum())
    if area == 0:
        return {"area": 0.0, "solidity": 0.0, "parts": 0}
    labels, n = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())[1:]
    big = np.isin(labels, 1 + np.nonzero(sizes >= PART_MIN * area)[0])
    ys, xs = np.nonzero(big)
    # 픽셀 네 모서리로 껍질을 잡아야 한 줄짜리 영역도 넓이가 생긴다
    pts = np.concatenate([np.stack([xs + dx, ys + dy], 1) for dx in (0, 1) for dy in (0, 1)])
    try:
        hull = ConvexHull(pts).volume
    except QhullError:
        hull = big.sum()
    return {"area": area / mask.size, "solidity": float(min(big.sum() / hull, 1.0)),
            "parts": int((sizes >= PART_MIN * area).sum())}


def attached(cand, mask):
    """cand에서 mask와 닿아 있는 조각만 남긴다 (멀리 떨어진 다른 물체 조각은 뺀다)."""
    from scipy import ndimage

    labels, _ = ndimage.label(cand | ndimage.binary_dilation(mask, iterations=2))
    keep = np.unique(labels[mask])
    return np.isin(labels, keep[keep > 0]) & cand


def assign(sims, masks, names, sim_min, dup_margin):
    """캐릭터마다 덩어리 하나씩 고른다 (서로 겹치지 않게, 닮은 순서대로). sims: [캐릭터, 덩어리] 원본 유사도.
    → (캐릭터별 고른 덩어리 번호, 캐릭터별 유사도, 문제 목록)"""
    n, m = sims.shape
    if m == 0:
        return [None] * n, [0.0] * n, [f"{x}: 화면에서 찾지 못함" for x in names]
    chosen = [None] * n
    for k, j in sorted(((k, j) for k in range(n) for j in range(m)), key=lambda kj: -sims[kj]):
        if chosen[k] is None and all(c is None or overlap(masks[j], masks[c]) <= SAME for c in chosen):
            chosen[k] = j
    best = sims.argmax(1)
    problems = []
    for k in range(n):
        if chosen[k] is None:  # 겹치지 않는 덩어리가 없다: 가장 닮은 덩어리를 다른 캐릭터와 같이 쓴다
            chosen[k] = int(best[k])
    got = [float(sims[k, chosen[k]]) for k in range(n)]
    for k in range(n):
        if got[k] >= sim_min:
            continue
        fused = [names[o] for o in range(n) if o != k and overlap(masks[best[k]], masks[chosen[o]]) > SAME]
        problems.append(f"{names[k]}·{fused[0]}: 섞이거나 합쳐짐 (따로 찾은 유사도 {got[k]:.2f})" if fused
                        else f"{names[k]}: 원본과 다름 (유사도 {got[k]:.2f})")
    for k in range(n):  # 같은 캐릭터가 다른 자리에 또 있는지
        if got[k] < sim_min:
            continue
        area = masks[chosen[k]].sum()
        for j in range(m):
            if (sims[k, j] >= max(sim_min, got[k] - dup_margin) and masks[j].sum() >= 0.3 * area
                    and all(overlap(masks[j], masks[c]) < APART for c in chosen)):
                problems.append(f"{names[k]}: 두 번 나옴 (다른 자리 유사도 {sims[k, j]:.2f})")
                break
    return chosen, got, problems


def shape_problems(name, stats, limits):
    """한 캐릭터를 따라간 프레임별 mask_stats로 모양 급변을 찾는다. 첫 프레임(시작 이미지)이 기준이다."""
    first, out = stats[0], []
    if first["area"] == 0:
        return out
    areas = [s["area"] for s in stats]
    if min(areas) < limits["vanish"] * first["area"]:
        out.append(f"{name}: 사라지거나 크게 작아짐 (첫 프레임의 {min(areas) / first['area']:.0%})")
    jumps = [abs(b - a) / max(a, b) for a, b in zip(areas, areas[1:]) if max(a, b) > 0]
    if jumps and max(jumps) > limits["area_jump"]:
        out.append(f"{name}: 크기가 갑자기 바뀜 (이웃 프레임 사이 {max(jumps):.0%})")
    drop = first["solidity"] - min(s["solidity"] for s in stats if s["area"] > 0)
    if drop > limits["solidity_drop"]:
        out.append(f"{name}: 윤곽이 크게 바뀜, 팔다리가 생기거나 늘어났을 수 있음 (꽉 찬 정도 -{drop:.2f})")
    if max(s["parts"] for s in stats) > first["parts"]:
        out.append(f"{name}: 몸이 여러 조각으로 나뉨")
    return out



# ── 귀·무늬 좌우 색 검사 ─────────────────────────────────────────
# 그림 모델이 캐릭터의 좌우가 다른 무늬(퐁퐁이: 화면 왼쪽 귀 복숭아, 오른쪽 귀 보라)를 뒤집거나 양쪽에 묻혀 그린다 (몸을 돌릴 때 특히).
# DINOv2·VLM은 이걸 못 가렸다 (VLM은 뒤집힌 그림도 '맞음'). 기준 그림에서 머리 한쪽에만 있는 색이 후보 머리의 어느 쪽에 있는지 센다.
# 2026-12 시험(그림 116장, 눈 판정): 틀림 29장 중 24장 거름·통과 1장(귀 모양이 바뀐 그림, VLM 귀 모양 질문이 잡는다), 맞음 56장 중 2장 거름
LR_BAND = 0.35  # 캐릭터 영역 윗부분 이만큼을 머리로 본다
LR_K = 8  # 기준 그림 색 묶음 수
LR_FAR = 30.0  # 색 묶음과 이보다 먼 색(Lab 거리)은 세지 않는다 (배경이 섞인 가장자리 등)
LR_ONE_SIDE = (0.02, 0.6)  # 기준 머리에서 '한쪽 색': 양이 머리의 2% 넘고, 좌우 차이가 그 색 양의 60% 넘는 색
LR_BLOB = 0.004  # 한쪽 색은 머리 넓이의 0.4% 넘는 덩어리만 센다 (눈동자 반사 같은 점 빼기)
LR_WRONG = 0.05  # 반대쪽에 한쪽 색이 머리의 5% 넘게 있으면 뒤집힘
LR_SEEN = 0.01  # 한쪽 색이 머리의 1%도 안 보이면 판단 불가 (SAM2 영역에 귀가 안 들어온 경우)


def lab(rgb):
    """sRGB 배열(0~255) → CIE Lab."""
    c = np.asarray(rgb, float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / [0.9505, 1.0, 1.089]
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def head_of(mask, band=LR_BAND):
    """캐릭터 영역의 윗부분 band만 (머리)."""
    ys = np.nonzero(mask)[0]
    return mask & (np.arange(mask.shape[0])[:, None] <= ys.min() + band * (ys.max() - ys.min()))


def _lr_counts(arr, mask, pal, sides):
    """머리를 무게중심 x로 좌우로 나눠 색 묶음별 비율(왼쪽, 오른쪽)과 한쪽 색의 (반대쪽, 맞는 쪽) 양 (머리 넓이 대비)."""
    from scipy import ndimage

    head = head_of(mask)
    hy, hx = np.nonzero(head)
    n, cx = len(hx), hx.mean()
    d = np.linalg.norm(lab(arr[hy, hx])[:, None] - pal[None], axis=-1)
    k, ok = d.argmin(1), d.min(1) < LR_FAR
    left, right = (np.bincount(k[ok & side], minlength=len(pal)) / n for side in (hx < cx, hx >= cx))
    wrong = good = 0.0
    for c, major in sides.items():
        img = np.zeros(mask.shape, bool)
        img[hy[ok & (k == c)], hx[ok & (k == c)]] = True
        lb, nb = ndimage.label(img, structure=np.ones((3, 3)))
        sizes = ndimage.sum(img, lb, range(1, nb + 1))
        kx = np.nonzero(np.isin(lb, 1 + np.nonzero(sizes >= LR_BLOB * n)[0]))[1]
        on_left, on_right = (kx < cx).sum() / n, (kx >= cx).sum() / n
        wrong, good = (wrong + on_left, good + on_right) if major == "R" else (wrong + on_right, good + on_left)
    return left, right, wrong, good


def lr_reference(ref):
    """흰 배경 기준 그림 → 좌우 색 검사 기준 (색 묶음, 한쪽 색 {번호: 많은 쪽 'L'/'R'}, 좌우 차이). 한쪽 색이 없으면 None (검사 안 함)."""
    from scipy.cluster.vq import kmeans2

    a = np.asarray(ref.convert("RGB"))
    mask = (a < 235).any(-1)
    pal, _ = kmeans2(lab(a[mask]), LR_K, minit="++", seed=0)
    left, right, _, _ = _lr_counts(a, mask, pal, {})
    lo, ratio = LR_ONE_SIDE
    sides = {c: "L" if left[c] > right[c] else "R" for c in range(len(pal))
             if left[c] + right[c] > lo and abs(left[c] - right[c]) / (left[c] + right[c]) > ratio}
    return (pal, sides, left - right) if sides else None


def lr_verdict(arr, mask, ref):
    """후보(캐릭터 영역 mask, arr는 mask와 같은 크기 RGB 배열)의 좌우 색 판정: 'ok' / 'flip'(뒤집힘·반대쪽에 묻음) / 'unknown'(머리에 그 색이
    거의 안 보임). ref: lr_reference. 한쪽 색이 반대쪽에 LR_WRONG 넘게 있거나, 반대쪽이 맞는 쪽 이상이면서 머리 전체 색의 좌우 차이가
    기준 그림과 반대 방향이면 뒤집힘. 한쪽 색이 맞는 쪽에 더 많으면 방향만으로는 거르지 않는다 (작은 머리핀은 자세에 따라 방향이 흔들렸다)."""
    pal, sides, dref = ref
    left, right, wrong, good = _lr_counts(arr, mask, pal, sides)
    if wrong + good < LR_SEEN:
        return "unknown"
    d = left - right
    cos = float(d @ dref / (np.linalg.norm(d) * np.linalg.norm(dref) + 1e-9))
    return "flip" if wrong > LR_WRONG or (cos < 0 and wrong >= good) else "ok"


def lr_clip_problems(name, frames, masks, ref):
    """영상 클립 프레임들에서 비대칭 귀·무늬 색이 뒤집히거나(flip·양쪽 같은 색) 사라졌는지 검사한다.
    ref: 기준 그림(PIL) 또는 lr_reference 결과. 좌우가 같은 캐릭터(None)는 건너뛴다."""
    lr = lr_reference(ref) if hasattr(ref, "convert") else ref
    if not lr or not frames or not masks or not masks[0].any():
        return []
    v0, a0 = lr_verdict(frames[0], masks[0], lr), int(masks[0].sum())
    for i, (fr, mk) in enumerate(zip(frames, masks)):
        if not mk.any():
            continue
        v = lr_verdict(fr, mk, lr)
        if v == "flip":
            return [f"{name}: 영상 중 좌우 귀·무늬 색이 바뀜 ({i + 1}번째 검사 프레임)"]
        if i > 0 and v0 == "ok" and v == "unknown" and int(mk.sum()) >= 0.7 * a0:
            return [f"{name}: 영상 중 한쪽 귀·무늬 색이 사라짐 ({i + 1}번째 검사 프레임)"]
    return []


def head_box(mask, band=0.45, pad=0.08):
    """귀 모양 질문에 보낼 머리 상자 (x0, y0, x1, y1), mask 좌표. 윗부분 band, 너비의 pad만큼 여백."""
    hy, hx = np.nonzero(head_of(mask, band))
    p = pad * (hx.max() - hx.min())
    return (max(0, hx.min() - p), max(0, hy.min() - p), min(mask.shape[1], hx.max() + p), min(mask.shape[0], hy.max() + p))

# ── 모델 (SAM2 + DINOv2) ────────────────────────────────────────


class Checker:
    def __init__(self, embed, sam_model, limits):
        """embed: 그림 목록 → 정규화된 DINOv2 임베딩 (pipeline._dino). sam_model: SAM2 체크포인트 (transformers)."""
        import torch
        from transformers import Sam2Processor, pipeline

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.embed, self.limits, self.sam_model = embed, limits, sam_model
        self.amg = pipeline("mask-generation", model=sam_model, device=self.device)
        # 점으로 묻는 그림 모델은 마스크 생성 파이프라인의 것(같은 Sam2Model)을 같이 쓰고, 영상 모델은 영상 검수(track)에서 처음 쓸 때 올린다.
        # 키프레임 검수는 영상 모델을 안 쓰는데 매번 세 모델을 올려 5.6초 걸렸다 (이렇게 하면 2.4초)
        self.image = self.amg.model
        # 마스크 거르기(filter_masks)부터는 CPU에서: 그림마다 남는 마스크 수가 달라 MPS가 텐서 크기마다 따로 잡아 두는 메모리가 쌓여
        # 그림 8~12장째에 47GB로 멈췄다 (텐서는 0.7GB로 일정, 같은 그림을 되풀이하면 늘지 않음, empty_cache로 안 비워짐).
        # CPU로 옮기니 16장 내내 4GB, 결과는 같고 한 장 5.5초 → 3.7초 (2026-12)
        proc, filter_masks = self.amg.image_processor, self.amg.image_processor.filter_masks
        proc.filter_masks = lambda *a, **k: filter_masks(*(x.cpu() if torch.is_tensor(x) else x for x in a),
                                                         **{n: v.cpu() if torch.is_tensor(v) else v for n, v in k.items()})
        self.iproc = Sam2Processor.from_pretrained(sam_model)
        self.video = self.vproc = None

    def _point_masks(self, frame, masks):
        """영역마다 안쪽 점으로 SAM2(그림 모드)에 물어 세 가지 크기 답을 받는다 → [(영역 번호, 답 3개)] (점을 못 찍은 영역은 뺀다).
        그림 인코딩은 한 번 (영역들을 한 번에 묻는다)."""
        pts = [interior_points(mk) for mk in masks]
        todo = [k for k, p in enumerate(pts) if p]
        if not todo:
            return []
        n = max(len(pts[k]) for k in todo)
        points = [pts[k] + [pts[k][-1]] * (n - len(pts[k])) for k in todo]  # 점 수를 맞춘다 (같은 점을 되풀이)
        inputs = self.iproc(images=Image.fromarray(frame), input_points=[points], input_labels=[[[1] * n] * len(todo)],
                            return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.image(**inputs, multimask_output=True)
        cands = self.iproc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0].numpy().astype(bool)
        return list(zip(todo, cands))

    def wholes(self, frame, masks):
        """추적한 영역마다 안쪽 점으로 SAM2(그림 모드)에 다시 물어, 붙어 있는 부위까지 포함한 몸 전체 윤곽을 얻는다.
        SAM2 영상 추적은 처음 모양을 기억해서 새로 뻗어 나온 팔다리를 영역에 넣지 않는다 (시험해 보니 빠졌다).
        세 가지 크기 답 중, 추적 영역을 거의 다 품으면서 너무 크지 않은(배경까지 번지지 않은) 가장 큰 것을 추적 영역과 합친다."""
        result = list(masks)
        for k, cands in self._point_masks(frame, masks):
            mask = masks[k]
            area, best = mask.sum(), mask
            for c in cands:
                c = attached(c, mask)
                if c.sum() <= GROW_MAX * area and np.logical_and(c, mask).sum() >= 0.9 * area and c.sum() > best.sum():
                    best = c
            result[k] = best | mask
        return result

    def _emb(self, images):
        return self.embed(images).float().cpu().numpy()

    def _ref_embs(self, refs):
        return self._emb([ref_crop(im) for _, im in refs])

    def find(self, image, refs, sim_min, work=768):
        """그림에서 캐릭터를 하나씩 찾는다. refs: [(이름, 흰 배경 원본)]. 시간을 줄이려고 가로 work px로 줄여서 찾는다.
        512에서 768로 올렸다: 가려진 캐릭터를 하나 더 잡았고 멀쩡한 그림은 걸지 않았다 (결함 9장 2 → 3, 한 장 4.2 → 4.8초, 2026-12 시험).
        → {"sims": {이름: 유사도}, "boxes": {이름: 원래 그림 좌표 상자}, "problems": [...], "masks": [캐릭터별 mask(줄인 크기)],
           "frame": 줄인 그림 배열, "ratio": 원래 그림 / 줄인 그림}"""
        ratio = image.width / work
        image = image.convert("RGB").resize((work, round(image.height / ratio)), Image.LANCZOS)
        frame = np.asarray(image)
        h, w = frame.shape[:2]
        with self.torch.no_grad():
            # 기본 기준(0.88/0.95)은 여러 색이 섞인 만화 캐릭터의 몸 전체 덩어리를 버리고 눈·코 조각만 남긴다.
            # 그러면 멀쩡한 그림도 '원본과 다름'이 된다 (응가송 후보 30장 중 26장 → 낮춘 뒤 0장)
            out = self.amg(image, points_per_batch=64, pred_iou_thresh=0.5, stability_score_thresh=0.7)
        masks = []
        for mk in out["masks"]:
            mk = np.asarray(mk, bool)
            frac, box = mk.mean(), box_of(mk)
            # 화면 가장자리 셋 이상에 닿는 덩어리는 배경 (하늘·땅)
            if not (MASK_MIN <= frac <= MASK_MAX) or sum((box[0] == 0, box[1] == 0, box[2] == w, box[3] == h)) >= 3:
                continue
            masks.append(mk)
        names, embs = [n for n, _ in refs], self._ref_embs(refs)
        sims = embs @ self._emb([crop_on_white(frame, mk) for mk in masks]).T if masks else np.zeros((len(refs), 0))
        # 작은 캐릭터는 몸 전체가 한 덩어리로 안 잡히고 조각만 잡힌다 (퐁퐁이 옆 절반 크기 황금응가: 소용돌이 일부, 유사도 0.30).
        # 기준에 못 미친 캐릭터는 가장 닮은 조각 몇 개의 안쪽 점으로 SAM2에 다시 물어 얻은 큰 윤곽도 후보로 넣는다 (→ 0.85)
        if masks:
            parts = [masks[j] for k in range(len(refs)) if sims[k].max() < sim_min for j in np.argsort(sims[k])[::-1][:GROW_TRY]]
            grown = [g for k, cands in self._point_masks(frame, parts) for c in cands
                     if MASK_MIN <= (g := attached(c, parts[k])).mean() <= MASK_MAX] if parts else []
            if grown:
                masks += grown
                sims = np.hstack([sims, embs @ self._emb([crop_on_white(frame, g) for g in grown]).T])
        chosen, got, problems = assign(sims, masks, names, sim_min, self.limits["dup_margin"])
        return {"sims": {n: round(g, 3) for n, g in zip(names, got)},
                "boxes": {n: [round(v * ratio) for v in box_of(masks[c])] for n, c, g in zip(names, chosen, got)
                          if c is not None and g >= sim_min},
                "problems": problems, "masks": [masks[c] if c is not None else None for c in chosen], "frame": frame, "ratio": ratio}

    def track(self, frames, refs, found, scale, sim_min):
        """클립 프레임(같은 간격으로 고른 H×W×3 목록)에서 시작 이미지의 캐릭터 자리(found["boxes"], 시작 이미지 좌표 × scale)로
        SAM2 추적을 시작해 캐릭터별로 따라간다. 시작 이미지에서 못 찾은 캐릭터는 건너뛴다 (키프레임 검수에서 이미 걸렀다).
        → {"chars": {이름: 가장 낮은 유사도}, "problems": [...]}"""
        names = [n for n, _ in refs if n in found.get("boxes", {})]
        if not names:
            return {"chars": {}, "problems": []}
        embs = self._ref_embs([r for r in refs if r[0] in names])
        h, w = frames[0].shape[:2]
        if self.video is None:
            from transformers import Sam2VideoModel, Sam2VideoProcessor

            # 영상 추적은 CPU: MPS에서는 마스크가 비거나 엉뚱하게 나와 멀쩡한 클립을 떨어뜨렸다 (응가송 39씬 중 29씬 대체, CPU로는 0.80~0.92 통과)
            self.video = Sam2VideoModel.from_pretrained(self.sam_model).eval()
            self.vproc = Sam2VideoProcessor.from_pretrained(self.sam_model)
        with self.torch.no_grad():
            session = self.vproc.init_video_session(video=[Image.fromarray(f) for f in frames], inference_device="cpu")
            self.vproc.add_inputs_to_inference_session(
                inference_session=session, frame_idx=0, obj_ids=list(range(1, len(names) + 1)),
                input_boxes=[[[c * scale for c in found["boxes"][n]] for n in names]])
            self.video(inference_session=session, frame_idx=0)  # 상자를 준 첫 프레임을 먼저 계산해야 뒤로 따라간다
            per_frame = {}
            for o in self.video.propagate_in_video_iterator(session):
                mk = self.vproc.post_process_masks([o.pred_masks], original_sizes=[[h, w]], binarize=True)[0]
                per_frame[o.frame_idx] = mk[:, 0].cpu().numpy().astype(bool)
        seq = [per_frame.get(i, np.zeros((len(names), h, w), bool)) for i in range(len(frames))]
        seq = [self.wholes(f, list(mk)) for f, mk in zip(frames, seq)]
        problems, chars, ref_by_name = [], {}, dict(refs)
        for k, name in enumerate(names):
            masks = [f[k] for f in seq]
            if not masks[0].any():  # 첫 프레임부터 못 잡았으면 추적 실패: 클립 탓이 아니므로 이 캐릭터는 건너뛴다
                continue
            crops = [crop_on_white(f, mk) for f, mk in zip(frames, masks) if mk.any()]
            low = float((self._emb(crops) @ embs[k]).min()) if crops else 0.0
            chars[name] = round(low, 3)
            if low < sim_min:
                problems.append(f"{name}: 원본과 달라짐 (가장 낮은 프레임 유사도 {low:.2f})")
            problems += shape_problems(name, [mask_stats(mk) for mk in masks], self.limits)
            problems += lr_clip_problems(name, frames, masks, ref_by_name[name])
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                worst = max(iou(f[a], f[b]) for f in seq)
                if worst > self.limits["overlap"]:
                    problems.append(f"{names[a]}·{names[b]}: 겹치거나 합쳐짐 (IoU {worst:.2f})")
        return {"chars": chars, "problems": problems}
