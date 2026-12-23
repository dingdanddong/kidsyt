"""어린이 노래·동화 2D 애니메이션 파이프라인.

보컬 분리(Demucs) → 가사 정렬(WhisperX) → 씬 분할 → 기획(Ollama: 곡 전체 콘티 → 씬별 프롬프트)
→ 키프레임(ComfyUI, 새 컷마다, 둘 이상이면 캐릭터별 영역 분할) → 영상 생성(ComfyUI I2V + 참조 패널, 뼈대 영상 씬은 Wan Animate 2,
씬당 3개) → 검수(DINOv2·깜빡임 + SAM2 캐릭터별 검수(checks.py) + Qwen3-VL) → 합성(FFmpeg).

결과는 projects/<이름>/ 에 파일로 남기고, 이미 있는 파일은 건너뛴다 (중단 후 이어하기).
메모리: torch를 쓰는 단계(분리, 정렬, 수치 검수)는 별도 프로세스로 돌려 끝나면 반환된다.
Ollama 모델은 LLM 구간이 어떻게 끝나든(정상·에러·중지) 내리고 내려갈 때까지 확인한다. ComfyUI는 /free를 부른다.

실행: python pipeline.py run projects/<이름> [--until clips|final]
"""

import fcntl
import hashlib
import inspect
import itertools
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import ollama
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

# ffmpeg는 .venv/bin에만 있다 (setup.sh가 imageio-ffmpeg 바이너리를 연결). 앱(run.sh)은 PATH에 넣고 띄우지만 다른 데서 띄운 실행은
# 못 찾아 첫 영상 후보를 받다 멈췄다 (응가송 다시 기획). 이 파이썬의 bin을 PATH 앞에 둔다 (실행·자식 프로세스가 물려받는다)
os.environ["PATH"] = os.pathsep.join([str(Path(sys.prefix) / "bin"), os.environ.get("PATH", "")])

import grade
import overlays
ROOT = Path(__file__).parent
PROJECTS = ROOT / "projects"
FONTS = ROOT / "assets/fonts"  # Pretendard (OFL)
WORKFLOWS = ROOT / "workflows"  # ComfyUI에서 API 형식으로 내보낸 keyframe.json, i2v.json
LIBRARY = ROOT / "library"  # 캐릭터 저장소: 여러 프로젝트가 같이 쓰는 캐릭터·학습 이미지·LoRA (library.py)
COMFY_LORAS = ROOT.parent / "ComfyUI/models/loras"  # setup.sh가 ComfyUI를 이 폴더 옆에 설치한다
# 키프레임 후보: 컷마다 KF_N장(시드만 다르게) 만들어 검수하고, 모두 미달이면 KF_ROUNDS번까지 다시 만든다.
# 학습을 마친 캐릭터는 LoRA(KF_LORA) + 원본 참조로 그린다. FLUX 3 Image Klein은 Base에서 학습한 LoRA를 Distilled(16스텝)에 얹어 쓰며,
# BFL 공식 권장 세기(0.75, 범위 0.5~1.0)를 기본값으로 둔다.
KF_LORA, KF_N = 0.75, 3
KF_ROUNDS = 3
# 컷마다 다른 모델·조합이 뽑히면 같은 장소인데 색감·선이 달라지고 소품(들고 있는 별)이 생겼다 사라졌다 했다. 그래서 나머지 컷은
# 첫 컷에서 고른 후보의 시드에서 이어 간다 (kf_lock). 후보끼리는 시드를 1씩 달리한다 (모두 같으면 똑같은 그림이 된다)
KF_SIM_MIN = 0.45  # 키프레임과 등장 캐릭터 원본의 DINOv2 유사도 기준 (클립 검수 DINO_MIN과 같은 값)
COMFY = "http://127.0.0.1:8188"
COMFY_TIMEOUT_SEC = 3600  # 작업 하나가 이보다 오래 걸리면 멈춘 것으로 본다
# ComfyUI에 묻는 요청 하나의 응답 제한. httpx 기본 5초는 메모리가 모자라 ComfyUI가 잠깐 늦게 답할 때 실행 전체를 멈췄다 (응가송 13번 씬)
COMFY_HTTP_SEC = 30
PLAN_MODEL = "qwen3:14b"
# 생각 모드가 없는 판. 기본 qwen3-vl:8b는 think=False를 줘도 생각을 수천 자 써서, 답이 비어 실행이 멈추거나 한 번에 20분 넘게 걸렸다.
# 검수는 30B-A3B(전문가 혼합, 한 번에 3B만 계산해 8B와 속도가 비슷하다, 4비트 약 20GB)를 쓴다. 8B는 눈코입송 실측에서 6개 중 4개만
# 맞혔다 (소품 바뀜·글자를 놓침). 큰 모델을 아직 받지 않았으면 8B로 한다 (vlm_model). 검수 때는 ComfyUI를 내려서 메모리가 남는다
VLM_MODEL = "qwen3-vl:30b-a3b-instruct"
VLM_FALLBACK = "qwen3-vl:8b-instruct"
LLM_KEEP_ALIVE = "30s"  # 실행이 강제로 끊겨 unload를 못 해도 Ollama가 이 시간 뒤에 모델을 내린다
DINO_MODEL = "facebook/dinov2-base"

# 생성 해상도: Wan 2.2 5B 기본 1280×704 (32의 배수라 720이 아니라 704). 1024×576에서 올렸다: 1080p로 키울 때 덜 흐리다.
# 화면비가 16:9보다 조금 넓어(1.82) 합성 때 1080p를 채우고 양옆을 조금(약 2%) 자른다
W, H = 1280, 704
OUT_W, OUT_H = 1920, 1080  # 최종 영상
FPS = 24
FRAME_STEP = 4  # 영상 모델의 프레임 수 규칙: Wan 4n+1 (LTX로 바꾸면 8n+1)
# 영상 모델에 한 번에 만들게 하는 최대 프레임 수 (4n+1). 1280×704 + 참조 패널 + 여백 + 끝 프레임 고정에서 101·105프레임은
# 190~210초, 109프레임은 RAM 36GB를 넘겨 스왑으로 한 단계가 7분 넘게 걸렸다 (2026-11 실측, 예전 설정에서는 109까지 됐다).
# 넘는 씬(2D도 24fps라 4.2초 넘는 씬)은 이만큼 만들고, 그 마지막 프레임에서 나머지를 한 번 더 만들어 이어 붙인다 (_clip)
CLIP_FRAMES_MAX = 101
# 동화 씬 상한: 12fps로 한 번에 53프레임 이하 (5초는 최대 61~65프레임). 메모리 여유를 두려고 (36GB, 분석서 수정 1). 씬은 늘어난다
# (충치 42 → 46씬, 4.2~5초 문장이 두 씬으로)
TALE_SCENE_MAX = 4.2
# 화풍은 2D 하나: 윤곽선 있는 단색 면이라 작은 영상 모델(5B)이 프레임마다 다시 그려도 덜 무너졌다 (충치 괴물 씬 30·36: 키프레임
# 유사도 2D 0.81·0.92, 3D 0.72·0.73). 3D 화풍은 지웠다 (2026-11). 키프레임·Animate 프롬프트, 기획 지시, 캐릭터 기준 그림·학습
# 이미지가 이 문장을 쓴다. 2D 학습은 library/<이름>/2d/에 둔다
# 동화책 수채화·과슈 회화풍 (2026-12-11 비교 시험: 수채화·과슈 / 유화·아크릴 / 색연필·파스텔 × 기준·LoRA 4케이스).
# 기존 2D 학습 LoRA(0.75)를 그대로 쓰고 기준 그림만 수채화·과슈로 바꾸면 캐릭터 고정력과 회화 질감, _cutout 호환, 영상 깜빡임이 가장 좋았다
STYLE = ("Children's picture book illustration, soft hand-painted watercolor and gouache painting, "
         "delicate visible brushstrokes, gentle hand-drawn colored-pencil edges, subtle warm cream "
         "watercolor paper texture, cozy storybook fine art.")
OLD_2D_FLAT = ("2D cartoon, flat solid colors, simple cel shading, clean uniform outlines, even soft lighting, minimal texture, "
               "children's animation style.")  # 그 전 평면 셀 2D 화풍 문장 (restyle이 바꾼다)
OLD_2D = "2D cartoon, flat colors, clean outlines, children's animation style."  # 그 전 2D 화풍 문장 (restyle이 바꾼다)
# 3D 화풍 시절 기획이 프롬프트에 써 넣은 화풍 문장 (restyle이 2D 문장으로 바꾼다)
OLD_3D = ("3D animated movie style, soft rounded shapes, smooth detailed materials, soft cinematic lighting with gentle "
          "shadows, children's animation.")
# 영상 모델이 만드는 초당 프레임. 12fps(On Twos: 한 그림을 두 프레임씩, 합성 때 24fps로 늘림)로 만든다 (2026-11 2차 시험, 사용자 선택).
# 24fps로 만들면 팔다리가 젤리처럼 흐느적거렸고, 12장은 생성 시간이 절반이다. 영상 모델은 fps를 모르고 장 사이를 비슷하게 움직여서
# 초당 움직임은 조금 줄어든다 (달리는 씬은 예전 시험에서 절반). 8fps는 소품이 사라지고 손이 번진다.
# 24fps로 만든 예전 클립도 합성은 된다 (clip_fps가 클립의 초당 프레임을 읽는다)
GEN_FPS = 12
# 씬당 후보 수와 시도 횟수: 후보 1개를 만들어 검수하고, 미달이면 시드를 바꿔 1개 더 (시도마다 후보 SEEDS개). 다 쓰고도 통과한
# 후보가 없으면 움직임만 모자란 후보(구제), 그것도 없으면 대체 화면(줌·서서히 바뀜)으로 간다. 고칠 씬은 편집기 메모로.
# 예전에는 후보 3개 × 1번 (셋 중 검수가 고름)
SEEDS = 1
CLIP_TRIES = 2
# 한 컷에서 앞 씬의 마지막 프레임으로 이어 붙이는 최대 씬 수. 넘으면 새 키프레임으로 다시 시작해 변형이 쌓이지 않게 한다.
# 3이었을 때 입·눈이 뭉개진 마지막 프레임을 다음 씬이 물려받아 얼굴이 점점 무섭게 바뀌어서 동요는 2로 줄였다.
# 동화는 그림책처럼 한 페이지(컷)에 문장 여러 개: 같은 장소·같은 캐릭터면 4씬(12~15초)까지 같은 그림에서 표정·작은 몸짓만 바꾼다.
# 30컷/2분 29초(5초마다 새 그림)는 유아에게 빨랐다. 컷 안 키프레임은 컷 첫 그림을 고쳐 그려서 길어도 변형이 쌓이지 않는다
TALE_SHOT_MAX = 4
# 씬마다 키프레임 + 끝 프레임 고정 (FLF). 컷 안의 이어지는 씬도 컷 첫 키프레임을 고쳐 그린 자기 키프레임에서 시작하고, 각 씬 영상은
# 다음 씬의 키프레임에서 끝나게 마지막 프레임을 고정한다 (comfy_nodes의 end_image). 앞 씬 영상의 마지막 프레임에서 이으면 입·눈이
# 뭉개진 프레임을 물려받아 컷 안에서 변형이 쌓였다. 끝을 고정하면 움직임이 그 사이를 채우게 돼 관절이 꺾이는 일도 줄 것으로 본다
# (Wan 2.2 5B는 끝 프레임 조건으로 학습되지 않아 효과는 샘플 곡으로 확인한다). False면 예전처럼 마지막 프레임에서 잇는다
ANCHORS = True
# 끝 프레임 고정(FLF)은 끈다 (2026-11 2차 시험): 켜면 끝 몇 프레임이 다음 키프레임으로 겹쳐 미끄러졌다(끝 몰림 18~39%).
# 대신 컷 안 이어지는 씬은 구도를 번갈아 바꿔 그리고(anchor_text) 합성 때 씬 경계를 0.2초 겹쳐(SOFT_LAP) 튐을 가린다
END_ANCHOR = False
# 영상 생성: Wan 2.2 5B + FastWan 3스텝 가속 (lcm, cfg 1, workflows/i2v*.json). 정식 단계(가속 없이 uni_pc 20스텝, cfg 5)도
# 시험했다 (충치 괴물 씬 1·30·36, 2D·3D): 가만히 있는 씬은 색이 키프레임과 비슷하게 남아 더 좋았지만, 달리기·두 캐릭터 씬은
# 프롬프트를 곧이곧대로 따라 뒤돌아 달려가거나('욕실 쪽으로') 띠 효과를 그리고('힘차게') 화면이 뿌옇거나 소품이 손에서 떨어졌다.
# 가속은 프롬프트를 약하게 따라 첫 장면을 살짝 움직여 형태를 지켰다. 클립당 시간도 5~6배(약 14분)라 가속을 쓴다.
# 가속이 진하게 바꾸는 색(1초 안에 어두워지고 채도·대비가 오름)은 합성 때 후보정(grade.py)이 키프레임에 맞춰 되돌린다
# 가속을 약하게 (2026-11 2차 시험, 사용자 선택 B2): LoRA 0.6 + 8단계 + cfg 2 + 부정 프롬프트에 젤리 낱말. LoRA 0.8 + 4단계 + cfg 1보다
# 깜빡임이 줄었다 (S30 1.4→0.8). 시간은 S19 1.8배, S30 4.5배
CLIP_CFG = 2.0  # FastWan은 cfg 1로 증류됐지만 LoRA를 약하게 걸면 cfg 2가 부정 프롬프트를 살린다 (cfg 1이면 부정 프롬프트는 계산하지 않는다)
# Wan 공식 부정 프롬프트 (워크플로의 {{NEGATIVE}}) + 젤리처럼 흐느적거리는 움직임 낱말. cfg가 1보다 클 때만 걸린다
WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
                "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，"
                "背景人很多，倒着走，rubbery, jelly-like, morphing, melting limbs, elastic stretching, fast motion")
# 클립 하나 생성 시간 (M5 Max, LoRA 0.6 + 8단계 + cfg 2, 1280×704, 12fps, 패널 없음). 실측 37프레임 115초, 53프레임 162초,
# 65프레임 464~489초(스왑). 예전 LoRA 0.8 + 4단계 + cfg 1(24fps)은 81프레임 134초. 예상 시간 안내에 쓴다
CLIP_SEC = 135
# 참조 패널: 영상 화면 오른쪽에 캐릭터 원본을 PANEL_W px 붙여 모든 프레임에서 고정하고 끝나면 잘라낸다 (workflows/i2v_ref.json,
# comfy_nodes). 학습 없는 in-context 방식. 꺼 둔다 (2026-11): 같은 시드로 짧은 씬 3 + 긴(두 조각) 씬 3을 비교하니 끈 쪽이 6씬 모두
# 24~66% 빠르고 깜빡임이 적고 밝기가 키프레임에 가까웠다. 캐릭터 유사도도 9번 중 8번 같거나 높았고, 켠 쪽은 두 캐릭터 겹침이 한 번 나왔다
REF_PANEL = False
PANEL_W = 320
GUTTER_W = 32  # 화면과 참조 패널 사이 여백 (comfy_nodes의 gutter_width). 모델이 경계에 그리는 칸막이 선(정식 단계는 거의 매 프레임, 3스텝 가속도 가끔)을 여기로 보낸다
# 특수 동작: 씬에 뼈대(막대기 인간 등) 영상을 올리면 그 씬만 Wan Animate 2로 뼈대의 움직임을 캐릭터에 입힌다 (workflows/animate.json)
DRIVE = "drive"  # 프로젝트 안 뼈대 영상 폴더: drive/<씬 번호 3자리>.<확장자>
# 동작 라이브러리: 사람(아이)이 동작 하나를 하는 짧은 영상. 모든 프로젝트·캐릭터가 같이 쓴다 (motions/<이름>.mp4). 씬에서 고르면 그 씬의
# 뼈대 영상으로 복사되고, Wan Animate 2가 시작 이미지의 캐릭터에 그 움직임을 입힌다 (학습 없이 잠깐 나오는 캐릭터에도)
MOTIONS = ROOT / "motions"
# 만화 캐릭터 검수 (checks.py): SAM2로 캐릭터를 하나씩 찾아 잘라 원본과 비교하고, 영상에서는 따라가며 모양이 갑자기 바뀌는지 본다.
# 사람 얼굴·골격 모델(ArcFace·포즈)은 동물 캐릭터를 못 잡아 쓰지 않는다. 기준값은 임시: 화면의 후보 점수를 보고 정한다
CHAR_CHECK = True
SAM_MODEL = "facebook/sam2.1-hiera-base-plus"
SAM_FRAMES = 12  # 클립에서 캐릭터를 따라갈 프레임 수 (같은 간격)
CUT_CHAR_SIM_MIN = 0.55  # 키프레임(컷 전환): 캐릭터별로 잘라 본 원본 유사도. 컷이 바뀔 때 생김새가 튀지 않게 클립보다 엄격하게
CHAR_SIM_MIN = 0.45  # 클립: 따라간 프레임 중 가장 낮은 캐릭터별 유사도
CHAR_LIMITS = {
    "area_jump": 0.6,  # 이웃한 두 프레임 사이 캐릭터 면적이 이 비율 넘게 바뀌면 급변 (몸 일부가 갑자기 생기거나 사라짐)
    "solidity_drop": 0.2,  # 윤곽의 꽉 찬 정도(면적/볼록 껍질)가 첫 프레임보다 이만큼 줄면 (팔다리가 생기거나 늘어남)
    "vanish": 0.3,  # 첫 프레임 면적의 이 비율보다 작아지면 사라짐
    "overlap": 0.3,  # 두 캐릭터 영역이 이만큼 겹치면 (IoU) 섞이거나 합쳐짐
    "dup_margin": 0.05,  # 다른 자리에 원본과 이만큼 비슷한 덩어리가 또 있으면 같은 캐릭터가 두 번 나옴
}

# 검수 기준값. 샘플 몇 곡을 돌려 화면에 나오는 점수를 보고 정한다.
DINO_MIN = 0.45  # 캐릭터 원본과 프레임 유사도(가장 낮은 프레임 기준) 이상
FLICKER_MAX = 4.0  # 프레임 간 변화량 최대치 / 중앙값 이하 (깜빡임·급변)
# 움직임: 캐릭터 자리(시작 그림에서 찾은 상자)가 1초에 상자 폭의 몇 %만큼 움직이는지 (motion_amount). 이보다 작으면 거의 안 움직인
# 후보로 미달. 원본과 닮은 순으로 고르면 안 움직인 후보가 뽑혀(안 움직일수록 원본과 닮다) 4초 내내 가만히 있는 씬이 생겼다.
# 합성 시험(단색 캐릭터): 정지 0, 숨쉬듯 들썩 1.3, 걷기 4.9, 좌우 흔들기 6.5, 깡충 7.6. 동요 기준은 2.0이었다
# 동화(그림책)는 표정·작은 몸짓이라 숨쉬듯 들썩(1.3) 정도도 통과시킨다. 정지(0)만 거른다. 2.0이면 차분한 후보를 버리고 더 움직이는
# 후보를 골랐다 (충치 괴물 동화: 42씬 중 3씬이 '움직임 적음', 2씬은 줌으로 대체)
# 2026-11 2차 시험: 동화는 한 부위만 아주 작게 움직이게 해서(TALE_MOTION_FIELD) 움직임 기준을 끈다 (값은 scores에 기록만)
TALE_MOTION_MIN = 0
# 이보다 크면 유아가 보기에 너무 빠른 후보: 버리지는 않고 느린 후보를 먼저 고른다 (judge). 편집 화면 타임라인에 '빠름'으로 표시.
# 응가송 실측(캐릭터별 상자): 폴짝 뛰고 한 바퀴 도는 씬 5.1~8.4, 심호흡·가리키기처럼 차분한 씬 3.0~3.8
MOTION_MAX = 5.0
# 화면의 '검수 기준 자동 보정'이 적용한 기준값 (calibrate.py). 있으면 위 값 대신 쓴다 (다음 실행부터)
THRESHOLDS = ROOT / "thresholds.json"
TUNABLE = ("MOTION_MAX", "CHAR_SIM_MIN", "DINO_MIN", "CUT_CHAR_SIM_MIN", "KF_SIM_MIN")
DEFAULTS = {k: globals()[k] for k in TUNABLE}  # 보정 전 기본값 (화면 표시·기본값으로 되돌리기)


def load_thresholds(path=None):
    """보정한 기준값을 이 모듈 값에 얹는다 (가져올 때 한 번, 실행은 프로세스마다 새로 가져온다). → 바꾼 값"""
    try:
        got = {k: float(v) for k, v in json.loads(Path(path or THRESHOLDS).read_text()).items() if k in TUNABLE}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}
    globals().update(got)
    return got


load_thresholds()
CALIB_LOG = ROOT / "calibration.jsonl"  # 보정 기록: 사람이 고친 씬(나쁨)·받아들인 씬(좋음)의 검수 점수
VLM_TOP = 2  # 수치 통과 후보 중 VLM에 보낼 개수
VLM_FRAMES = 6  # 클립에서 VLM에 보여 줄 프레임 수 (같은 간격, 첫·마지막 포함)
VLM_TRIES = 3  # VLM 답이 비거나 형식이 틀리면 다시 묻는 횟수. 끝내 못 읽으면 미달로 본다


def _save(path, data):
    # 임시 파일에 다 쓰고 바꿔 넣는다: 화면이나 다른 스레드가 쓰는 도중에 읽으면 반쪽 JSON이 읽혔다 (5초에 338번 읽어 22번)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(path)


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


RUN_START = ("== 전체 실행합니다", "== 컷별 영상까지 실행합니다",
             "== 최종 영상을 만듭니다", "== 키프레임까지 실행합니다", "== 배경 그림까지 실행합니다")  # 화면 로그는 마지막 시작 줄부터
RUN_UNTIL = {None: RUN_START[0], "clips": RUN_START[1], "final": RUN_START[2], "keyframes": RUN_START[3],
             "backgrounds": RUN_START[4]}


def working(proj, scene=None, stage=None):
    """지금 만드는 씬과 단계를 current.json에 적는다 (화면의 씬별 진행 표시용). 인자 없이 부르면 지운다."""
    if scene is None:
        (proj / "current.json").unlink(missing_ok=True)
    else:
        _save(proj / "current.json", {"scene": scene, "stage": stage})


def _ffmpeg(*args, cwd=None):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True, cwd=cwd)


def _sub(stage, proj):
    """torch를 쓰는 단계는 별도 프로세스로 돌린다. 끝나면 메모리가 운영체제로 돌아간다."""
    subprocess.run([sys.executable, __file__, stage, str(proj)], check=True)


def song(proj):
    return next(proj.glob("song.*"))


def scene_dir(proj, i):
    return proj / "scenes" / f"{i:03d}"


def scene_frames(s, fps=FPS):
    """씬 경계를 전체 타임라인의 프레임 번호로 반올림해서, 씬이 많아도 오디오와 어긋나지 않는다. fps: 영상 모델이 만드는 초당 프레임
    (GEN_FPS). 합성은 늘 FPS(24)로 한다."""
    return round(s["end"] * fps) - round(s["start"] * fps)


def gen_frames(n):
    """영상 모델이 받는 프레임 수(FRAME_STEP·k+1) 중 n 이상인 가장 작은 값."""
    return FRAME_STEP * math.ceil((n - 1) / FRAME_STEP) + 1


# ── 2. 가사 정렬 ─────────────────────────────────────────────────


def lyric_lines(proj):
    """내레이션 문장 (문장 앞에 적은 [말투] 표시를 뗀다, script_lines)."""
    return [t for _, _, t in script_lines(proj)]


def align(proj):
    """받아쓰기가 아니라, 가진 가사를 보컬 트랙에 강제 정렬해 글자(음절)마다 시간을 붙인다."""
    import whisperx

    lines = lyric_lines(proj)
    audio = whisperx.load_audio(str(proj / "vocals.wav"))
    duration = len(audio) / whisperx.audio.SAMPLE_RATE
    model, meta = whisperx.load_align_model("ko", "cpu")
    # 가사 전체를 한 구간으로 정렬한다. 줄별 대략적인 시간이 없어서다.
    # ponytail: 3분 곡 약 23초·최대 9GB (길이 제곱으로 늘어남). 5분 넘는 곡에서 메모리가 모자라면 구간을 나눠 정렬
    res = whisperx.align(
        [{"start": 0.0, "end": duration, "text": " ".join(lines)}],
        model, meta, audio, "cpu", return_char_alignments=True,
    )
    timed = iter(c for seg in res["segments"] for c in seg["chars"] if c["char"].strip())
    out, last = [], 0.0
    for text in lines:
        chars = []
        for ch in text:
            if not ch.strip():
                chars.append({"char": ch})
                continue
            c = next(timed)
            assert c["char"] == ch, f"정렬 결과의 글자 순서가 가사와 다릅니다: {c['char']!r} != {ch!r}"
            # 정렬 못 한 글자(숫자·기호 등)는 앞 글자 끝에 붙인다
            start, end = c.get("start", last), c.get("end", last)
            chars.append({"char": ch, "start": start, "end": end})
            last = end
        timed_chars = [c for c in chars if "start" in c]
        out.append({"text": text, "start": timed_chars[0]["start"], "end": timed_chars[-1]["end"], "chars": chars})
    _save(proj / "align.json", {"duration": duration, "lines": out})


# ── 자막 (.ass / .srt) ──────────────────────────────────────────────

# 기본은 흰 글자 + 검은 테두리 (참고 영상 방식). True면 노래방 효과: 아직 안 부른 글자는 흰색(Secondary), 부르는 순간 노란색(Primary)
SUB_KARAOKE = False
SUB_LEAD_SEC = 0.3  # 부르기 직전에 미리 띄우는 시간
SUB_HOLD_SEC = 1.0  # 다 부른 뒤 남겨 두는 시간


def sub_karaoke(proj=None):
    return bool(settings(proj).get("karaoke", SUB_KARAOKE)) if proj else SUB_KARAOKE


def ass_header(karaoke_on=SUB_KARAOKE):
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyric,Pretendard-ExtraBold,84,{"&H0000E5FF" if karaoke_on else "&H00FFFFFF"},&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,6,2,2,80,80,70,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


# 폰트 이름은 PostScript 이름으로 쓴다 ("Pretendard ExtraBold"는 libass가 못 찾는다).
ASS_HEADER = ass_header(SUB_KARAOKE)


def _ass_time(t):
    t = max(t, 0)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def _srt_time(t):
    ms = round(max(t, 0) * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ass_text(s):
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def karaoke(line, shown):
    """{\\k}는 쉬는 시간, {\\kf}는 글자를 채우는 시간(1/100초). 줄 시작 기준 누적값으로 반올림해 오차가 쌓이지 않는다."""
    def cs(t):
        return round((t - shown) * 100)

    out, pos = "", 0
    for c in line["chars"]:
        if "start" not in c:
            out += _ass_text(c["char"])
            continue
        if cs(c["start"]) > pos:
            out += f"{{\\k{cs(c['start']) - pos}}}"
        out += f"{{\\kf{max(cs(c['end']) - cs(c['start']), 1)}}}{_ass_text(c['char'])}"
        pos = max(cs(c["end"]), pos + 1)
    return out


def subtitle_lines(proj, m=None):
    """자막 줄 [{"k", "text", "start", "end", "edited"}]: 가사 정렬 시간에 편집기에서 고친 시간(manifest의 lyric_times)을 얹는다."""
    lines = (_load(proj / "align.json") or {}).get("lines", [])
    fix = ((m if m is not None else _load(proj / "manifest.json")) or {}).get("lyric_times", {})
    out = []
    for k, line in enumerate(lines):
        st, en = fix.get(str(k), (line["start"], line["end"]))
        out.append({"k": k, "text": line["text"], "start": st, "end": en, "edited": str(k) in fix})
    return out


def _retime(line, start, end):
    """줄 시간을 바꾸면 글자 시간(노래방 효과용)도 같은 비율로 옮긴다."""
    if (start, end) == (line["start"], line["end"]):
        return line
    span = (line["end"] - line["start"]) or 1e-6
    f = lambda t: start + (t - line["start"]) * (end - start) / span  # noqa: E731
    chars = [{**c, "start": f(c["start"]), "end": f(c["end"])} if "start" in c else c for c in line.get("chars", [])]
    return {**line, "start": start, "end": end, "chars": chars}


SUB_MAX_CHARS = 28  # 한 자막 덩어리 최대 글자 수 (넘으면 문장부호·띄어쓰기 기준으로 자연스럽게 나눈다)


def _split_sub_line(line, max_chars=SUB_MAX_CHARS):
    """긴 자막 줄을 자연스러운 호흡 단위(구두점·어절 경계)로 균등 분할하고, 글자 시간(chars)을 맞춰 자른다."""
    text = line.get("text") or ""
    if len(text) <= max_chars:
        return [line]
    n = math.ceil(len(text) / max_chars)
    cuts, prev = [], 0
    for k in range(1, n):
        rem = n - k
        lo = prev + max(6, int((len(text) - prev) / (rem + 1) * 0.55))
        hi = min(len(text) - 5 * rem, prev + max_chars + 4)
        target = prev + (len(text) - prev) / (rem + 1)
        cands = []
        for idx in range(max(prev + 1, lo), min(len(text) - 1, hi) + 1):
            if text[idx] == " ":
                ch = text[idx - 1]
                punc = ch in ".!?~,"
                clause = ch in "고며서자니는은을를에"
                score = abs(idx - target) - (9.0 if punc else 3.5 if clause else 0.0)
                cands.append((score, idx))
        if cands:
            best = min(cands)[1]
            cuts.append(best)
            prev = best + 1
    bounds = [0] + cuts + [len(text)]
    chars = line.get("chars") or []
    has_chars = len(chars) == len(text)
    st0, en0 = line["start"], line["end"]
    span = max(en0 - st0, 1e-6)
    out = []
    for a, b in zip(bounds, bounds[1:]):
        while a < b and text[a] == " ":
            a += 1
        while b > a and text[b - 1] == " ":
            b -= 1
        if a >= b:
            continue
        sub_txt = text[a:b]
        if has_chars:
            sub_chars = chars[a:b]
            timed = [c for c in sub_chars if "start" in c]
            s_t = timed[0]["start"] if timed else st0 + span * a / len(text)
            e_t = timed[-1]["end"] if timed else st0 + span * b / len(text)
        else:
            s_t = st0 + span * a / len(text)
            e_t = st0 + span * b / len(text)
            sub_chars = []
        out.append({**line, "text": sub_txt, "start": round(s_t, 3), "end": round(e_t, 3), "chars": sub_chars})
    return out or [line]


def _subtitle_spans(proj):
    fixed = {x["k"]: x for x in subtitle_lines(proj)}
    raw = [_retime(line, fixed[k]["start"], fixed[k]["end"]) for k, line in enumerate(_load(proj / "align.json")["lines"])]
    lines = [chunk for line in raw for chunk in _split_sub_line(line)]
    spans, hidden = [], 0.0
    for i, line in enumerate(lines):
        nxt = lines[i + 1]["start"] if i + 1 < len(lines) else math.inf
        shown = max(line["start"] - SUB_LEAD_SEC, hidden)  # 앞 줄과 겹쳐 두 줄이 동시에 뜨지 않게
        hidden = max(min(line["end"] + SUB_HOLD_SEC, nxt - SUB_LEAD_SEC), line["end"])
        spans.append((shown, hidden, line))
    return spans


def write_srt(proj):
    """유튜브 업로드용 .srt 자막 파일 (편집기 자막 시간 반영)."""
    blocks = [f"{i}\n{_srt_time(sh)} --> {_srt_time(hd)}\n{ln['text']}"
              for i, (sh, hd, ln) in enumerate(_subtitle_spans(proj), 1)]
    out = proj / "lyrics.srt"
    out.write_text("\n\n".join(blocks) + ("\n" if blocks else ""))
    return out


def write_ass(proj):
    """자막 파일 (.ass 및 .srt). 편집기에서 고친 줄 시간과 프로젝트 노래방 자막 설정을 반영한다."""
    kara = sub_karaoke(proj)
    events = [f"Dialogue: 0,{_ass_time(sh)},{_ass_time(hd)},Lyric,,0,0,0,,{karaoke(ln, sh) if kara else _ass_text(ln['text'])}"
              for sh, hd, ln in _subtitle_spans(proj)]
    (proj / "lyrics.ass").write_text(ass_header(kara) + "\n".join(events) + "\n")
    write_srt(proj)


# ── 동화 모드 (settings.json의 mode가 "tale") ────────────────────
# 노래 대신 내레이터가 읽는 동화. lyrics.txt가 내레이션 대본(한 줄에 한 문장)이다. 음원(song.*)이 없으면 문장마다 TTS로 읽어
# song.wav를 만들고 문장 시간도 그때 정해진다 (정렬 없음). 녹음한 내레이션을 넣으면 말소리라 보컬 분리 없이 그대로 정렬한다.
# 박자·노래 분석은 없고, 씬은 문장마다 하나(길면 나눔). 뒷단(키프레임·영상·검수·합성)은 노래와 같다.
# TTS 엔진 (settings.json "tts"): elevenlabs(기본) | say(macOS 기계음, 키 없이 시험용). ElevenLabs 목소리는 settings.json "voice"
# {"id", "name", "owner"(공유 라이브러리 목소리면 올린 사람 id)}. 키는 환경 변수 ELEVENLABS_API_KEY 또는 macOS 키체인
# (security add-generic-password -a kidsyt -s elevenlabs -w). 키는 저장소·로그·설정 파일에 남기지 않는다
TALE_TTS = "elevenlabs"
TALE_VOICE, TALE_RATE = "Yuna", 155  # say 엔진: macOS 한국어 목소리·빠르기(분당 낱말)
TALE_LEAD, TALE_GAP, TALE_TAIL = 0.8, 0.7, 1.2  # 첫 문장 전·문장 사이·끝 무음 (초)
TALE_SILENCE = 0.005  # TTS 앞뒤 무음 임계값 (낮춰 여린 자음·어미 잘림 방지)
TALE_TRIM_PAD = 0.05  # 앞뒤 무음 자를 때 남기는 여유(초): 유아 인지용 자연스러운 여운·틱 노이즈 방지
TALE_SR = 44100  # 내레이션 song.wav 표본율 (엔진마다 다른 소리를 이 값으로 맞춘다)
# 문장마다 이 음량(LUFS)으로 맞춘다. 화자(목소리)·말투마다 크기가 달랐다: Danbi -23.1, Park Hyun-mi -16.9, Anna Kim -19.9 LUFS, 이웃 문장
# 사이 최대 9.4 LU, [화남]·[분노]는 3~7 LU 크게 읽었다 (2026-12 시험). 영상 전체 음량은 합성의 마지막 음량 맞추기가 정한다
TALE_LUFS = -20.0
TALE_GAIN_MAX = 12.0  # 문장 음량을 맞출 때 올리고 내리는 최대 dB (잘못 잰 값으로 크게 바뀌지 않게)
ELEVEN = "https://api.elevenlabs.io/v1"
ELEVEN_KEYCHAIN = ("kidsyt", "elevenlabs")  # (계정, 서비스) 키체인 항목
# eleven_v4: 한국어, 감정 태그([excited] 등)로 문장마다 말투를 연기하고 앞뒤 문장 이어 읽기(previous_text·next_text)도 된다.
# 같은 동화 8문장(Anna Kim) 실측: multilingual_v2 기본보다 문장마다 크기 차 1.46→3.43dB, 높이 차 1.79→2.62반음, 문장 안 억양 폭
# 13.6→17.8반음, 빠르기 5.6→4.6음절/초 (유아용으로 느긋하게). v2에서 설정만 바꾸면 거의 차이 없었고, v3는 이어 읽기가 안 된다
ELEVEN_MODEL = "eleven_v4"
ELEVEN_SETTINGS = None  # 목소리에 저장된 설정 그대로 (v4는 style을 쓰지 않는다)
TAGGED_MODELS = ("eleven_v3", "eleven_v4", "eleven_v4_turbo")  # 감정 태그를 알아듣는 모델
# 내레이션 말투 (유아 동화): 한국어 이름 → v4 감정 태그. 대본 문장 앞에 [신나게]처럼 적으면 그대로, 없으면 기획 LLM이 고른다.
# 속삭임([whispers])은 빼 두었다: 유아에게 덜 또렷하다 (실측: 속삭인 문장의 '커다란'을 '거발한'으로 받아썼다)
NARRATION_TONES = {"밝게": "[cheerfully]", "신나게": "[excited]", "기쁘게": "[delighted]", "궁금하게": "[curious]",
                   "놀라서": "[surprised]", "다정하게": "[warmly]", "장난스럽게": "[playfully]", "차분하게": "[calmly]",
                   "부드럽게": "[softly]", "아쉽게": "[a little sadly]", "킥킥": "[giggles]",
                   "단호하게": "[firmly]", "삐져서": "[pouting]",
                   # 캐릭터 대사용 (대본에 적을 때만: SCRIPT_ONLY_TONES). '화남'은 한국어 [화남] 태그가 공간 울림(리버브)을 유발해
                   # [pouting]으로 매핑한다 (2026-12 S17 실측)
                   "화남": "[pouting]", "분노": "[분노]"}
SCRIPT_ONLY_TONES = ("화남", "분노", "삐져서")  # 기획 LLM은 고르지 않는다: 말투를 안 적은 내레이션이 화난 말투가 되지 않게 (유아용)
LLM_TONES = [t for t in NARRATION_TONES if t not in SCRIPT_ONLY_TONES]
TONE_DEFAULT = "다정하게"
# 문장에 기분을 말하는 낱말이 있으면 그 말투로 정한다 (위에서부터 처음 맞는 것). 기획 LLM은 규칙을 줘도 '신나게 뛰어놀았어요'에
# 차분하게를 골랐다 (qwen3:14b). 낱말이 없는 문장만 LLM이 고른다
TONE_HINTS = [(r"짠|깜짝|앗|어머나|어라", "놀라서"), (r"신나|즐겁|즐거|재미있", "신나게"), (r"반갑|기뻐|기쁘", "기쁘게"),
              (r"궁금|누굴까|무엇일까|뭘까|살금", "궁금하게"), (r"쿨쿨|졸려|자장|잠이 들|잠들", "차분하게"), (r"아쉬|슬퍼|훌쩍", "아쉽게"),
              (r"킥킥|깔깔", "킥킥")]


def tone_hint(text):
    """문장 속 기분 낱말이 정하는 말투 (TONE_HINTS), 없으면 None."""
    return next((tone for rx, tone in TONE_HINTS if re.search(rx, text)), None)
TONE_MARK = re.compile(r"^\s*\[([^\]\n]{1,30})\]\s*")  # 대본 문장 앞 말투 표시
ELEVEN_FORMAT = "mp3_44100_128"  # 모든 요금제에서 되는 형식 (44.1kHz PCM·WAV는 Pro부터)
# 기본 내레이터 (settings.json에 voice가 없을 때): 계정에 있는 한국어 라이브러리 목소리 (유료 요금제에서 API로 쓴다)
ELEVEN_VOICE = {"id": "uyVNoMrnUku1dZyVEXwD", "name": "Anna Kim - Tender, Calm and Clear", "owner": None}
RETIME_SLACK = 0.5  # 목소리만 바꿔 씬이 길어질 때 지금 영상을 마지막 화면으로 늘려 쓰는 한도 (초). 넘으면 그 씬 영상만 다시 만든다
TTS_DIR = "tts"  # 프로젝트 안 문장별 음성. 같은 문장·앞뒤 문장·목소리·설정이면 다시 만들지 않는다 (크레딧)
NARRATION_META = "narration.json"  # song.wav를 TTS로 만들었다는 표시. 없는데 song.*이 있으면 사람이 녹음한 내레이션


def tale(proj):
    return settings(proj).get("mode") == "tale"


def script_lines(proj):
    """동화 대본 [(화자 캐릭터 번호 또는 None, 대본에 적은 말투 또는 None, 문장)]. 문장 앞 표시는 떼어 낸다 (자막·씬에는 문장만):
    [신나게]·[excited]는 말투, [엄마 | 다정하게]·[퐁퐁이|신나게]·[엄마]는 화자(캐릭터 이름 또는 그 일부)와 말투.
    화자가 있는 줄은 그 캐릭터의 대사: 그 캐릭터 목소리(char_voice)로 읽고, 그 씬에는 그 캐릭터 한 명이 나온다 (fix_story)."""
    nicks = {k: n for k in range(1, len(list((proj / "characters").glob("*.png"))) + 1) if (n := char_nick(proj, k))}
    out = []
    for line in (proj / "lyrics.txt").read_text().splitlines():
        mt = TONE_MARK.match(line)
        text = (line[mt.end():] if mt else line).strip()
        if not text:
            continue
        who, tone = None, mt[1].strip() if mt else None
        if tone:
            head, bar, rest = tone.partition("|")
            k = speaker_of(head.strip(), nicks)
            if bar and not k:
                raise RuntimeError(f"대본의 화자 '{head.strip()}'에 맞는 캐릭터가 없거나 여럿입니다: {text} "
                                   f"(캐릭터 이름: {', '.join(nicks.values()) or '없음'})")
            if k:
                who, tone = k, rest.strip() or None
        out.append((who, tone, text))
    return out


def speaker_of(label, nicks):
    """대본의 화자 이름 → 캐릭터 번호. 이름이 같은 캐릭터, 없으면 이름에 그 말이 든 캐릭터가 하나일 때 ('엄마' → '퐁퐁이 엄마').
    nicks: {번호: 한국어 이름}. 못 찾거나 여럿이면 None."""
    for found in ([k for k, n in nicks.items() if n == label], [k for k, n in nicks.items() if label and label in n]):
        if found:
            return found[0] if len(found) == 1 else None
    return None


def tone_tag(tone):
    """말투 → v4 감정 태그. 목록의 한국어 이름이면 그 태그, 아니면 적은 그대로 ([happily]처럼 영어로 적어도 된다)."""
    return NARRATION_TONES.get(tone) or (f"[{tone}]" if tone else "")


NARRATION_PROMPT = """너는 유아(만 1~5세) 동화 구연가다. 아래 동화를 화면 밖 내레이터가 한 문장씩 읽는다. 아이가 이야기에 빠져들도록
문장마다 읽는 말투를 하나씩 정하고, 이 동화의 배경음악 설명도 쓴다.

줄거리
{scenario}

대본 (번호. 문장)
{lines}

필드
- tones: 문장마다(1번부터 {n}번까지, 같은 순서로 {n}개) 말투 하나. 고를 수 있는 값: {tones}
  문장에 기분을 말하는 낱말이 있으면 그 기분을 먼저 따른다 (신나게·즐겁게 → 신나게, 반갑게·기뻐 → 기쁘게, 짠!·깜짝·앗 → 놀라서,
  살금살금·쉿 → 궁금하게, 아쉽게 → 아쉽게). 없으면 문장이 말하는 일과 마음에 맞게 고른다 (무엇일까·누굴까·들려요 → 궁금하게,
  함께 놀기·공 주고받기 → 신나게·장난스럽게, 인사·마무리 → 다정하게·부드럽게). 차분하게는 잠·쉬기·조용한 장면에만.
  이야기 흐름이 말투로 들리게, 같은 말투가 세 문장 넘게 이어지지 않게 한다.
  첫 문장은 밝게나 다정하게, 마지막 문장은 다정하게나 부드럽게. 킥킥(웃음소리)은 정말 웃긴 장면에만, 동화 전체에 한 번까지.
  무섭거나 슬픈 말투로 과장하지 않는다.
- music: 이 동화의 배경음악 설명, 영어 한두 문장. 어린이 동화에 맞게 밝고 경쾌한 악기·빠르기·느낌
  (예: bright and cheerful, bouncy pizzicato strings, glockenspiel, ukulele, light piano, playful, medium tempo). 노래·가사·드럼은 넣지 않는다.
  기본 배경음악이므로 동화 전체에 어울리게 밝고 따뜻하게 쓴다.
- bgm_segments: 동화 중간에 분위기가 뚜렷하게 바뀌는 구간(무섭거나 긴장되는 꿈·밤·위기 장면 등)이 있을 때만 그 구간 목록.
  전체가 한 분위기면 빈 목록 []. 각 항목은 from_line(시작 문장 번호, 1부터), to_line(끝 문장 번호, 포함), prompt(영어 배경음악 설명,
  가사·드럼·과도한 공포 없음, 예: gently suspenseful dark fairytale music box, soft pizzicato strings, slow tempo)."""


def narration_plan(proj, texts):
    """문장마다 말투와 배경음악 설명 {"tones", "music", ("bgm_segments")} (기획 LLM, 기분 낱말이 있는 문장은 tone_hint가 먼저).
    대본·줄거리가 같으면 narration_plan.json을 다시 쓴다. 이미 읽은 문장(narration_plan.json "read")은 그때 말투를 그대로 쓴다:
    대본의 다른 문장을 고치거나 줄거리를 바꿔 다시 기획해도, 고치지 않은 문장은 같은 말투라 저장한 음성을 그대로 쓴다 (다시 읽지 않는다).
    LLM이 답을 못 하면 모두 TONE_DEFAULT, 음악은 BGM_DEFAULT (실행은 멈추지 않는다)."""
    scenario = (proj / "scenario.txt").read_text().strip() if (proj / "scenario.txt").exists() else ""
    key = hashlib.sha1(json.dumps([texts, scenario, NARRATION_PROMPT, LLM_TONES, TONE_HINTS],
                                  ensure_ascii=False).encode()).hexdigest()
    cached = _load(proj / "narration_plan.json") or {}
    if cached.get("key") == key:
        return cached
    prompt = NARRATION_PROMPT.format(scenario=scenario or "-", n=len(texts), tones=", ".join(LLM_TONES),
                                     lines="\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1)))
    seg_schema = {"type": "array", "items": {"type": "object",
                  "properties": {"from_line": {"type": "integer"}, "to_line": {"type": "integer"}, "prompt": {"type": "string"}},
                  "required": ["from_line", "to_line", "prompt"]}}
    schema = {"type": "object", "properties": {"tones": {"type": "array", "items": {"type": "string", "enum": LLM_TONES}},
                                               "music": {"type": "string"}, "bgm_segments": seg_schema},
              "required": ["tones", "music"]}
    plan = None
    try:
        with llm(PLAN_MODEL):
            for _ in range(3):
                raw = _ask(prompt, schema, 8192)
                if len(raw.get("tones", [])) == len(texts):
                    segs = [
                        {"from_line": int(g["from_line"]), "to_line": int(g["to_line"]), "prompt": g["prompt"].strip()}
                        for g in (raw.get("bgm_segments") or [])
                        if isinstance(g, dict) and str(g.get("prompt", "")).strip()
                        and 1 <= int(g.get("from_line", 0)) <= int(g.get("to_line", 0)) <= len(texts)
                        and not (int(g["from_line"]) == 1 and int(g["to_line"]) == len(texts))
                    ]
                    plan = {"tones": raw["tones"], "music": raw.get("music", "").strip() or BGM_DEFAULT}
                    if segs:
                        plan["bgm_segments"] = segs
                    break
    except Exception as e:  # noqa: BLE001  Ollama가 꺼져 있어도 내레이션은 만든다
        print(f"내레이션 말투를 정하지 못해 모두 '{TONE_DEFAULT}'로 읽습니다: {e}", flush=True)
    plan = plan or {"tones": [TONE_DEFAULT] * len(texts), "music": BGM_DEFAULT}
    read = cached.get("read") or {}
    plan["tones"] = [read.get(t) or tone_hint(t) or tone for t, tone in zip(texts, plan["tones"])]
    _save(proj / "narration_plan.json", {"key": key, **plan, "read": read})
    return {"key": key, **plan}


def remember_tones(proj, read):
    """읽은 문장의 말투 {문장: 말투}(기획 LLM이 고른 것)를 narration_plan.json "read"에 더한다. 대본에 직접 적은 말투는 넣지 않는다
    (표시를 지우면 LLM이 다시 고르게)."""
    if read:
        cur = _load(proj / "narration_plan.json") or {}
        _save(proj / "narration_plan.json", {**cur, "read": {**cur.get("read", {}), **read}})


def tts_engine(proj):
    return settings(proj).get("tts", TALE_TTS)


def tale_voice(proj):
    """프로젝트의 ElevenLabs 목소리 (고르지 않았으면 기본 내레이터 ELEVEN_VOICE)."""
    v = settings(proj).get("voice") or {}
    return v if v.get("id") else ELEVEN_VOICE


def char_voice(proj, k):
    """캐릭터 k의 대사 목소리 {"id", "name", "owner"} (characters/<k>.voice, 없으면 저장소 캐릭터 meta.json 'voice'). 없으면 None: 내레이터 목소리."""
    if v := _load(proj / "characters" / f"{k}.voice"):
        return v
    name = char_name(proj, k)
    return (_load(LIBRARY / name / "meta.json") or {}).get("voice") if name else None


def eleven_key():
    """ElevenLabs API 키: 환경 변수, 없으면 macOS 키체인. 없으면 저장 방법을 알려 주며 멈춘다."""
    if key := os.environ.get("ELEVENLABS_API_KEY", "").strip():
        return key
    r = subprocess.run(["security", "find-generic-password", "-a", ELEVEN_KEYCHAIN[0], "-s", ELEVEN_KEYCHAIN[1], "-w"],
                       capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.strip()
    raise RuntimeError("ElevenLabs API 키가 없습니다. 터미널에서 `security add-generic-password -a kidsyt -s elevenlabs -w`를 "
                       "실행해 키를 저장하세요 (또는 환경 변수 ELEVENLABS_API_KEY).")


def eleven(method, path, **kw):
    """ElevenLabs API 요청. 실패하면 상태 코드와 이유로 멈춘다 (키는 메시지에 넣지 않는다)."""
    r = httpx.request(method, ELEVEN + path, headers={"xi-api-key": eleven_key()}, timeout=120, **kw)
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
            detail = detail.get("message", detail) if isinstance(detail, dict) else detail
        except ValueError:
            detail = r.text[:200]
        hint = " (무료 요금제는 API로 라이브러리 목소리를 쓸 수 없다: Starter 이상으로 올리거나 기본 목소리를 고른다)" \
            if r.status_code == 402 else ""
        raise RuntimeError(f"ElevenLabs {r.status_code}: {detail}{hint}")
    return r


VOICE_TAGS = {"female": "여성", "male": "남성", "neutral": "중성", "young": "젊은", "middle_aged": "중년", "old": "노년"}


def eleven_voices(language="ko", limit=40, search=""):
    """고를 수 있는 목소리 [{"id", "name", "owner", "label", "preview"}]. 순서: 그 언어의 내 계정 목소리(바로 쓴다) → 공유 라이브러리의
    그 언어 목소리(많이 쓰인 순. 처음 쓸 때 계정에 추가되어 목소리 슬롯을 하나 쓴다) → 다른 언어 기본 목소리(억양이 섞일 수 있다).
    search: 공유 라이브러리를 이름으로 찾는다 (많이 쓰인 limit개 밖의 목소리: 퐁퐁이 대사 목소리 Danbi는 앱에서 못 골랐다).
    같은 목소리는 한 번만 (계정에 이미 있는 공유 목소리는 계정 쪽으로). 무료 요금제면 API로 못 쓰는 라이브러리 목소리에 표시한다."""
    try:
        free = eleven("GET", "/user/subscription").json().get("tier") == "free"
    except RuntimeError:  # 키에 계정 읽기 권한이 없으면 모른다
        free = False
    paid = " · 유료 요금제 필요" if free else ""

    def label(name, *tags):
        return " · ".join(x for x in (name.strip(), *(VOICE_TAGS.get(t, t) for t in tags if t)) if x)

    mine, others, seen = [], [], set()
    for v in eleven("GET", "/voices").json().get("voices", []):
        lb = v.get("labels") or {}
        item = {"id": v["voice_id"], "name": v["name"].strip(), "owner": None, "preview": v.get("preview_url")}
        if lb.get("language") == language or (v.get("category") in ("cloned", "generated") and not lb.get("language")):
            mine.append({**item, "label": label(v["name"], lb.get("gender"), lb.get("use_case"), "바로 사용")
                         + (paid if v.get("category") == "professional" else "")})
        else:
            others.append({**item, "label": label(v["name"], lb.get("language"), "다른 언어 목소리")})
        seen.add(v["voice_id"])
    shared = eleven("GET", "/shared-voices", params={"language": language, "page_size": limit, "sort": "usage_character_count_1y"}
                    | ({"search": search} if search else {})).json().get("voices", [])
    shared = [{"id": v["voice_id"], "name": v["name"].strip(), "owner": v.get("public_owner_id"), "preview": v.get("preview_url"),
               "label": label(v["name"], v.get("gender"), v.get("age"), v.get("use_case"), v.get("descriptive"), "계정에 추가") + paid}
              for v in shared if v["voice_id"] not in seen]
    return mine + shared + others


def eleven_tts(voice, text, prev="", nxt=""):
    """한 문장을 ElevenLabs로 읽은 mp3. 앞뒤 문장을 함께 보내 이어지는 억양으로 읽게 한다. 공유 라이브러리 목소리가 계정에
    없어서 못 찾으면 한 번 계정에 추가하고 다시 부른다."""
    body = {"text": text, "model_id": ELEVEN_MODEL} | ({"voice_settings": ELEVEN_SETTINGS} if ELEVEN_SETTINGS else {})
    if ELEVEN_MODEL != "eleven_v3":  # v3는 앞뒤 문장 이어 읽기를 받지 않는다 (400)
        body.update({k: v for k, v in (("previous_text", prev), ("next_text", nxt)) if v})
    path = f"/text-to-speech/{voice['id']}"
    try:
        return eleven("POST", path, params={"output_format": ELEVEN_FORMAT}, json=body).content
    except RuntimeError as e:
        if not voice.get("owner") or not re.search(r"\b(?:400|404)\b", str(e)):
            raise
        eleven("POST", f"/voices/add/{voice['owner']}/{voice['id']}", json={"new_name": voice.get("name") or voice["id"]})
        return eleven("POST", path, params={"output_format": ELEVEN_FORMAT}, json=body).content


TTS_RETRIES = 2  # TTS 이상(무음·잘림·반복 할루시네이션) 시 재시도 횟수


def tts_bad(pcm, text, sr=TALE_SR):
    """TTS 결과 음성의 명백한 결함(무음·잘림·반복 할루시네이션)을 파형·길이로 감지한다. 정상은 ''."""
    loud = np.flatnonzero(np.abs(pcm) > TALE_SILENCE)
    if not len(loud):
        return "무음"
    y = pcm[loud[0]:loud[-1] + 1]
    dur = len(y) / sr
    n_syl = max(len(re.sub(r"[\s.,!?~…\"'()\[\]\-—·]+", "", text or "")), 1)
    if dur < max(0.25, n_syl * 0.045):
        return f"너무 짧음({dur:.2f}초/{n_syl}자)"
    if dur > max(3.5, n_syl * 0.42):
        return f"너무 김({dur:.2f}초/{n_syl}자)"
    # 문장 중간 긴 무음(>=0.70초) 뒤에 또 긴 발화(>=0.45초)가 이어지고 전체가 길면 중복 낭독(할루시네이션) 의심
    win = max(1, round(sr * 0.02))
    if dur > max(2.8, n_syl * 0.28) and len(y) >= win * 4:
        rms = np.sqrt(np.mean(y[:len(y) - len(y) % win].reshape(-1, win) ** 2, axis=1))
        silent = rms < TALE_SILENCE
        run, gap_end = 0, None
        for i, is_s in enumerate(silent):
            run = run + 1 if is_s else 0
            if run >= 35:  # 0.70초 이상 중간 무음
                gap_end = i + 1
            elif gap_end and not is_s:
                if int((~silent[i:]).sum()) >= 22:  # 뒤 발화 0.44초 이상
                    return f"중간 무음 뒤 반복 의심({dur:.2f}초/{n_syl}자)"
                gap_end = None
    return ""


def tts_line(proj, text, prev="", nxt="", tag="", voice=None):
    """한 문장 음성 파일 (tts/<해시>.mp3|aiff)과 새로 만들었는지. 같은 문장·말투(감정 태그)·앞뒤 문장·목소리·설정이면 저장한 것을 쓴다.
    tag: v4 감정 태그 ([excited] 등). 문장 앞에 붙여 보내고, 앞뒤 문장은 태그 없이 보낸다. say 엔진은 태그를 쓰지 않는다.
    voice: 캐릭터 대사 목소리 (char_voice). 없으면 내레이터 목소리. ElevenLabs 결과가 무음·잘림·중복 할루시네이션이면 자동 재시도한다."""
    engine = tts_engine(proj)
    if engine == "say":
        key, ext = [engine, TALE_VOICE, TALE_RATE, text], ".aiff"
    else:
        voice = voice or tale_voice(proj)
        key, ext = [engine, ELEVEN_MODEL, voice["id"], ELEVEN_SETTINGS, text, prev, nxt] + ([tag] if tag else []), ".mp3"
    f = proj / TTS_DIR / (hashlib.sha1(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:16] + ext)
    if f.exists():
        return f, False
    f.parent.mkdir(exist_ok=True)
    part = f.with_name("part_" + f.name)
    if engine == "say":
        subprocess.run(["say", "-v", TALE_VOICE, "-r", str(TALE_RATE), "-o", str(part), text], check=True)
    else:
        for attempt in range(TTS_RETRIES + 1):
            part.write_bytes(eleven_tts(voice, f"{tag} {text}" if tag else text, prev, nxt))
            bad = tts_bad(_pcm(part), text)
            if not bad or attempt == TTS_RETRIES:
                if bad:
                    print(f"TTS 경고 ({bad}, 재시도 후 그대로 사용): {text[:30]}", flush=True)
                break
            print(f"TTS 이상 감지({bad}), 다시 생성 ({attempt + 1}/{TTS_RETRIES}): {text[:30]}", flush=True)
    part.rename(f)
    return f, True


def _pcm(path, sr=TALE_SR):
    """음성 파일 → 모노 float32 (sr). 엔진마다 형식·표본율이 달라 ffmpeg로 맞춘다."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def narrate(proj):
    """내레이션 대본을 문장마다 TTS로 읽어 이어 붙인 song.wav와, 문장·글자 시간(align.json)을 만든다. 글자 시간은 문장 안에서 고르게.
    문장마다 음량을 TALE_LUFS로 맞춘다 (화자·말투마다 크기가 달랐다).
    문장마다 말투(감정 태그)를 붙여 읽는다: 대본에 적은 말투가 먼저, 없으면 기획 LLM이 고른 말투 (narration_plan, 감정 태그를 아는 모델만).
    문장별 음성은 tts/에 두고 다시 쓴다 (대본을 고치면 바뀐 문장과 그 앞뒤 문장만 새로 만든다)."""
    import soundfile as sf

    script = script_lines(proj)
    lines, parts, out, t, made, chars_sent = [x for _, _, x in script], [], [], TALE_LEAD, 0, 0
    who = [k for k, _, _ in script]  # 대사 주인 (내레이션은 None)
    tagged = tts_engine(proj) != "say" and ELEVEN_MODEL in TAGGED_MODELS
    planned = narration_plan(proj, lines)["tones"] if tagged and any(tone is None for _, tone, _ in script) else [None] * len(lines)
    tones = [(tone or plan) if tagged else None for (_, tone, _), plan in zip(script, planned)]
    remember_tones(proj, {text: t for (_, tone, text), t in zip(script, tones) if tone is None and t})
    used = set()
    for i, text in enumerate(lines):
        # 앞뒤 문장 이어 읽기는 같은 화자끼리만 (다른 화자의 억양이 섞이지 않게)
        prev = lines[i - 1] if i and who[i - 1] == who[i] else ""
        nxt = lines[i + 1] if i + 1 < len(lines) and who[i + 1] == who[i] else ""
        f, new = tts_line(proj, text, prev, nxt, tone_tag(tones[i]), who[i] and char_voice(proj, who[i]))
        used.add(f.name)
        made, chars_sent = made + new, chars_sent + (len(text) if new else 0)
        y = _pcm(f)
        if (lufs := _lufs(proj, f)) is not None and math.isfinite(lufs):  # 화자·말투마다 다른 크기를 맞춘다 (짧아서 못 재면 그대로)
            y = level(y, lufs).astype(y.dtype)
        loud = np.flatnonzero(np.abs(y) > TALE_SILENCE)
        if len(loud):
            pad = round(TALE_TRIM_PAD * TALE_SR)
            y = y[max(0, loud[0] - pad):min(len(y), loud[-1] + 1 + pad)]
            fade = min(len(y) // 2, round(0.005 * TALE_SR))
            if fade > 1:
                ramp = np.linspace(0.0, 1.0, fade, dtype=y.dtype)
                y = y.copy()
                y[:fade] *= ramp
                y[-fade:] *= ramp[::-1]
        dur = len(y) / TALE_SR
        spoken = [c for c in text if c.strip()]
        step_t, k, chars = dur / max(len(spoken), 1), 0, []
        for c in text:
            if c.strip():
                chars.append({"char": c, "start": round(t + k * step_t, 3), "end": round(t + (k + 1) * step_t, 3)})
                k += 1
            else:
                chars.append({"char": c})
        parts.append((t, y))
        out.append({"text": text, "start": round(t, 3), "end": round(t + dur, 3), "chars": chars}
                   | ({"tone": tones[i], "planned": script[i][1] is None} if tones[i] else {}))  # planned: 기획 LLM이 고른 말투
        t += dur + TALE_GAP
    total = t - TALE_GAP + TALE_TAIL
    audio = np.zeros(math.ceil(total * TALE_SR), dtype="float32")
    for start, y in parts:
        i = round(start * TALE_SR)
        audio[i:i + len(y)] = y
    for f in proj.glob("song.*"):  # TTS 결과가 song의 유일한 파일이어야 한다 (song()은 첫 파일을 쓴다)
        f.unlink()
    sf.write(proj / "song.wav", audio, TALE_SR)
    for f in (proj / TTS_DIR).glob("*"):  # 대본에서 빠진 문장의 음성
        if f.name not in used:
            f.unlink()
    engine = tts_engine(proj)
    voice = tale_voice(proj)["name"] if engine != "say" else TALE_VOICE
    _save(proj / NARRATION_META, {"engine": engine, "voice": voice, "model": ELEVEN_MODEL if engine != "say" else None}
          | ({"tones": tones} if tagged else {}))
    _save(proj / "align.json", {"duration": round(total, 3), "lines": out})
    print(f"내레이션: {len(lines)}문장, {total:.1f}초 ({'ElevenLabs' if engine != 'say' else 'macOS say'} {voice}). "
          f"새로 만든 문장 {made}개" + (f", {chars_sent}자" if engine != "say" else ""), flush=True)


def level(y, lufs, target=TALE_LUFS):
    """문장 소리 y(잰 음량 lufs)를 target 음량으로. 소리가 깨지지 않게 최대 크기는 0.98을 넘기지 않는다."""
    g = 10 ** (float(np.clip(target - lufs, -TALE_GAIN_MAX, TALE_GAIN_MAX)) / 20)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    return y * min(g, 0.98 / peak) if peak else y


def narration(proj):
    """동화의 소리와 문장 시간: 사람이 녹음한 내레이션(TTS 표시 없는 song.*)이 있으면 보컬 분리 없이 정렬하고, 아니면 TTS로 만든다."""
    if any(proj.glob("song.*")) and not (proj / NARRATION_META).exists():
        _ffmpeg("-i", song(proj).name, "-ac", "1", "vocals.wav", cwd=proj)
        _sub("align", proj)
    else:
        narrate(proj)


def tale_scenes(a):
    """동화 씬 목록: 내레이션 문장마다 씬 하나 (문장 시작부터 다음 문장 시작까지, 첫 씬은 0초부터, 마지막 씬은 끝까지).
    TALE_SCENE_MAX보다 길면 같은 길이로 나눈다. 나뉜 씬은 part [몇 번째, 몇 개]로 표시해 기획이 행동과 반응·가까이 본 모습으로 나눈다."""
    lines = a["lines"]
    bounds = [0.0] + [ln["start"] for ln in lines[1:]] + [a["duration"]]
    scenes = []
    for k, ln in enumerate(lines):
        st, en = bounds[k], bounds[k + 1]
        n = math.ceil((en - st) / TALE_SCENE_MAX - 1e-9)
        for j in range(n):
            scenes.append({"id": len(scenes), "start": round(st + (en - st) * j / n, 3),
                           "end": round(st + (en - st) * (j + 1) / n, 3), "lyrics": ln["text"], "part": [j + 1, n]}
                          | ({"speaker": ln["speaker"]} if ln.get("speaker") else {}))
    return scenes


# ── 동화 배경음악 ──
# ElevenLabs 음악 생성으로 내레이션 길이 + 3초 연주곡을 만들고(force_instrumental), 합성할 때 내레이션 문장 시간(align.json)에 맞춰
# 문장 동안만 음악을 낮춘다 (소리를 감지해 줄이는 사이드체인 압축과 달리 출렁이지 않는다). 크기는 settings.json "bgm" (편집 화면).
# 문장 사이 쉼(TALE_GAP 0.7초)이 짧아 내레이션이 이어지는 동안은 음악이 거의 올라오지 않고 낮게 깔린다 (방송 내레이션처럼).
# 처음·끝과 1.2초 넘게 쉬는 곳에서만 BGM_LEVELS 크기가 된다. 테스트 동화: 문장 중간 음악 −40dB RMS, 받아쓰기 오류 1.4% 그대로
BGM_LEVELS = {"off": None, "tiny": -20.0, "small": -16.0, "normal": -12.0, "big": -8.0, "huge": -4.0}  # 쉬는 곳 음악 크기 (내레이션 대비 dB)
BGM_DUCK_DB = -4.0  # 문장 동안 더 낮추는 양. -12에서 줄였다: 내레이션 동안 음악이 너무 작다는 사용자 요청 (충치 동화, 2026-12).
# 위 '문장 중간 −40dB RMS, 받아쓰기 1.4%'는 -12일 때 잰 값
BGM_PRE, BGM_POST, BGM_RAMP = 0.25, 0.35, 0.3  # 문장 시작 전·끝난 뒤 여유, 내려가고 올라오는 시간 (초)
BGM_FADE_IN, BGM_FADE_OUT, BGM_XFADE = 1.0, 2.5, 2.0  # 시작·끝, 곡이 모자라 반복할 때 이음매 겹침 (초)
BGM_MODEL = "music_v2"
BGM_DIR = "bgm"
# 밝고 경쾌하게: 'warm and cozy, medium-slow'로 쓰니 차분한 곡이 나왔다 (충치 동화, 2026-12 사용자 요청)
BGM_DEFAULT = ("Bright, cheerful children's picture-book background music. Bouncy pizzicato strings, glockenspiel, ukulele and light piano, "
               "playful and happy, simple sweet melody, medium tempo around 105 BPM.")


def bgm_level(proj):
    """배경음악 크기 (BGM_LEVELS의 키). 기본 작게(-16 dB)."""
    return settings(proj).get("bgm", "small")


def bgm_prompt(proj):
    """배경음악 설명: 사람이 적은 것(settings bgm_prompt) → 내레이션 말투를 정할 때 기획 LLM이 쓴 것 → 기본."""
    return (settings(proj).get("bgm_prompt") or (_load(proj / "narration_plan.json") or {}).get("music") or BGM_DEFAULT).strip()


def _bgm_key(prompt, take):
    return hashlib.sha1(json.dumps([prompt.strip(), take, BGM_MODEL]).encode()).hexdigest()[:12]


def bgm_music(proj, need, prompt=None, take=None):
    """need초 이상인 배경음악 파일 (bgm/<설명·회차 해시>_<초>.mp3). 같은 설명·회차(다른 곡으로: settings bgm_take)로 만든 곡이 충분히 길면
    다시 쓰고, 아니면 need + 3초로 새로 만든다 (내레이션을 조금 고쳐도 크레딧을 다시 쓰지 않게). prompt를 넘기면 구간별 배경음악을 만든다."""
    pr = bgm_prompt(proj) if prompt is None else prompt.strip()
    tk = settings(proj).get("bgm_take", 0) if take is None else take
    key = _bgm_key(pr, tk)
    d = proj / BGM_DIR
    have = sorted(d.glob(f"{key}_*.mp3"), key=lambda f: int(f.stem.split("_")[1])) if d.exists() else []
    if have and int(have[-1].stem.split("_")[1]) >= need:
        return have[-1]
    sec = min(max(math.ceil(need + 3), 10), 600)
    print(f"배경음악 만드는 중 ({sec}초): {pr[:80]}", flush=True)
    r = eleven("POST", "/music", json={"prompt": pr, "music_length_ms": sec * 1000, "force_instrumental": True,
                                       "model_id": BGM_MODEL})
    d.mkdir(exist_ok=True)
    out = d / f"{key}_{sec}.mp3"
    out.write_bytes(r.content)
    if prompt is None:  # 기본 곡을 바꿀 때만 예전 곡 정리 (구간별 곡은 남긴다)
        keep = {key} | {_bgm_key(g["prompt"], g.get("take", 0)) for g in settings(proj).get("bgm_segments") or [] if g.get("prompt")}
        for f in d.glob("*.mp3"):
            if f.stem.split("_")[0] not in keep:
                f.unlink()
    return out


def _bgm_decode(path, n, sr):
    """오디오 파일 → 스테레오 float32 (n샘플). 짧으면 BGM_XFADE만큼 겹쳐 반복한다."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32).reshape(-1, 2)
    x = min(round(BGM_XFADE * sr), len(y) // 2)
    while len(y) < n:
        w = np.linspace(0, 1, x)[:, None]
        y = np.concatenate([y[:len(y) - x], y[len(y) - x:] * (1 - w) + y[:x] * w, y[x:]])
    return y[:n]


def _bgm_segments(proj, dur):
    """settings.json의 bgm_segments → [(시작 초, 끝 초, prompt, take, xfade, gain_db), ...].
    씬 번호(from·to, 0부터 포함)를 적으면 manifest의 씬 시간으로 옮겨 내레이션 재정렬 뒤에도 맞는다."""
    raw = settings(proj).get("bgm_segments") or []
    if not raw:
        return []
    scenes = (_load(proj / "manifest.json") or {}).get("scenes") or []
    out = []
    for g in raw:
        if not g.get("prompt"):
            continue
        if "from" in g and "to" in g and 0 <= g["from"] <= g["to"] < len(scenes):
            a, b = float(scenes[g["from"]]["start"]), float(scenes[g["to"]]["end"])
        elif "start" in g and "end" in g:
            a, b = float(g["start"]), float(g["end"])
        else:
            continue
        a, b = max(0.0, a), min(dur, b)
        if b > a:
            out.append((a, b, g["prompt"].strip(), g.get("take", 0), float(g.get("xfade", 1.5)), float(g.get("gain_db", 0.0))))
    return out


def _lufs(proj, path):
    got = measure_loudness(proj, ["-i", str(Path(path).resolve())], "[0:a]anull")
    try:
        return float(got["input_i"]) if got else None
    except ValueError:
        return None


def bgm_envelope(lines, dur, sr):
    """배경음악 크기 곡선 (배수): 문장 동안 BGM_DUCK_DB만큼 내려가고(앞뒤 여유·경사), 처음은 서서히 커지고 끝은 서서히 작아진다."""
    t = np.arange(round(dur * sr)) / sr
    db = np.zeros(len(t))
    for ln in lines:
        a, b = ln["start"] - BGM_PRE, ln["end"] + BGM_POST
        down = np.clip((t - (a - BGM_RAMP)) / BGM_RAMP, 0, 1) * np.clip(((b + BGM_RAMP) - t) / BGM_RAMP, 0, 1)
        db = np.minimum(db, BGM_DUCK_DB * down)
    return 10 ** (db / 20) * np.clip(t / BGM_FADE_IN, 0, 1) * np.clip((dur - t) / BGM_FADE_OUT, 0, 1)


def bgm_track(proj, fx_dir, sr=48000):
    """합성에 까는 배경음악 트랙 (fx/<높이>p/bgm_<해시>.wav, 스테레오, 영상 길이) 또는 None (노래 프로젝트·끔). 음악을 내레이션 대비
    BGM_LEVELS 크기로 맞추고, 구간별 배경음악(settings bgm_segments)이 있으면 부드럽게 겹쳐 바꾸고, 문장 시간대로 낮춘다."""
    level = BGM_LEVELS.get(bgm_level(proj))
    if level is None or not (proj / "align.json").exists():
        return None
    al = _load(proj / "align.json")
    dur = al["duration"]
    music = bgm_music(proj, dur)
    l_narr, l_music = _lufs(proj, song(proj)), _lufs(proj, music)
    gain_db = (l_narr + level - l_music) if l_narr is not None and l_music is not None else level
    segs = []
    for a, b, pr, tk, xf, g_off in _bgm_segments(proj, dur):
        sm = bgm_music(proj, b - a, prompt=pr, take=tk)
        lm = _lufs(proj, sm)
        sg = ((l_narr + level - lm) if l_narr is not None and lm is not None else level) + g_off
        segs.append((a, b, sm, sg, xf))
    times = [[ln["start"], ln["end"]] for ln in al["lines"]]
    seg_key = [[round(a, 3), round(b, 3), sm.name, round(sg, 2), xf] for a, b, sm, sg, xf in segs]
    key = hashlib.sha1(json.dumps([music.name, seg_key, times, dur, round(gain_db, 2), BGM_DUCK_DB, BGM_PRE, BGM_POST,
                                   BGM_RAMP, BGM_FADE_IN, BGM_FADE_OUT, BGM_XFADE, sr]).encode()).hexdigest()[:12]
    out = fx_dir / f"bgm_{key}.wav"
    if out.exists():
        return out
    n = round(dur * sr)
    base = _bgm_decode(music, n, sr) * (10 ** (gain_db / 20))
    for a, b, sm, sg, xf in segs:
        i0, i1 = round(a * sr), round(b * sr)
        m_len = i1 - i0
        if m_len <= 0:
            continue
        seg_y = _bgm_decode(sm, m_len, sr) * (10 ** (sg / 20))
        fade = min(round(xf * sr), m_len // 2)
        w = np.ones(m_len, np.float32)
        if fade > 1:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            w[:fade] *= ramp
            w[-fade:] *= ramp[::-1]
        base[i0:i1] = base[i0:i1] * (1 - w[:, None]) + seg_y * w[:, None]
    bed = base * bgm_envelope(al["lines"], dur, sr)[:, None]
    fx_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-", str(out)],
                   input=bed.astype(np.float32).tobytes(), check=True)
    return out


def sync_bgm_segments(proj, m=None):
    """narration_plan.json의 bgm_segments(문장 번호 구간) → settings.json의 bgm_segments(씬 번호 from/to).
    이미 settings.json에 bgm_segments가 있으면(사람이 직접 설정함) 덮어쓰지 않는다."""
    if "bgm_segments" in settings(proj):
        return False
    raw = (_load(proj / "narration_plan.json") or {}).get("bgm_segments") or []
    al = _load(proj / "align.json") or {}
    scenes = (m or _load(proj / "manifest.json") or {}).get("scenes") or []
    lines = al.get("lines") or []
    if not raw or not lines or not scenes:
        return False
    mapped = []
    for g in raw:
        a, b, pr = int(g.get("from_line", 0)), int(g.get("to_line", 0)), str(g.get("prompt", "")).strip()
        if not pr or not (1 <= a <= b <= len(lines)):
            continue
        t0, t1 = float(lines[a - 1]["start"]), float(lines[b - 1]["end"])
        ids = [s["id"] for s in scenes if t0 - 0.05 <= (s["start"] + s["end"]) / 2 <= t1 + 0.05]
        if ids:
            mapped.append({"from": min(ids), "to": max(ids), "prompt": pr})
    if not mapped:
        return False
    set_setting(proj, "bgm_segments", mapped)
    return True


def attach_auto_sfx(proj, m):
    """동화 씬의 의성어에 맞춰 효과음(s['sfx'])을 자동 배치한다 (파형 피크 싱크). 이미 sfx가 지정된 씬은 건드리지 않는다."""
    import sfx

    if m.get("mode") != "tale":
        return False
    al = (_load(proj / "align.json") or {}).get("lines") or []
    pcm = None
    try:
        if (sf_path := song(proj)) and sf_path.exists():
            pcm = _pcm(sf_path, sr=sfx.SR)
    except Exception:  # noqa: BLE001
        pcm = None
    changed = False
    for s in m["scenes"]:
        if "sfx" in s:
            continue
        text = (s.get("lyrics") or "").strip()
        if not text:
            continue
        line = max((ln for ln in al if ln.get("text", "").strip() == text
                    and min(ln["end"], s["end"]) > max(ln["start"], s["start"])),
                   key=lambda ln: min(ln["end"], s["end"]) - max(ln["start"], s["start"]), default=None)
        if evts := sfx.auto_sfx(text, s["start"], s["end"], pcm, sfx.SR, line.get("chars") if line else None):
            s["sfx"] = evts
            changed = True
    return changed


def split_tale(proj):
    """동화 씬 분할 (tale_scenes) → manifest.json. 대사 주인(speaker)은 대본에서 붙인다 (녹음한 내레이션도 같은 대본 줄)."""
    a = _load(proj / "align.json")
    for ln, (k, _, _) in zip(a["lines"], script_lines(proj) if (proj / "lyrics.txt").exists() else []):
        ln["speaker"] = k
    m = {"scenes": tale_scenes(a), "mode": "tale"}
    _save(proj / "manifest.json", m)
    sync_bgm_segments(proj, m)


def retime_tale(proj):
    """목소리만 바꾼 동화(manifest의 retime 표시): 기획·키프레임·영상은 두고 씬 시간만 새 내레이션에 맞춘다. 문장·나누기가 같아야 한다
    (다르면 씬 분할부터 다시). 씬이 지금 영상보다 RETIME_SLACK 넘게 길어지면 그 씬 영상만 다시 만든다 (짧아지면 잘라 쓰고, 조금 길면
    마지막 화면을 늘린다). 편집기에서 고친 자막 시간은 새 내레이션과 맞지 않아 지운다."""
    m = _load(proj / "manifest.json")
    new = tale_scenes(_load(proj / "align.json"))
    if [(s["lyrics"], s.get("part")) for s in new] != [(s["lyrics"], s.get("part")) for s in m["scenes"]]:
        print("새 내레이션으로 문장 나누기가 달라져 씬 분할부터 다시 합니다", flush=True)
        reset_keyframes(proj)
        split_tale(proj)
        return
    redo, fps = [], GEN_FPS
    for s, t in zip(m["scenes"], new):
        cap = CLIP_FRAMES_MAX if drive_video(proj, s["id"]) else math.inf  # 동작 영상 씬만 한 번에 이만큼 (그 밖은 두 조각으로 끝까지)
        had = min(gen_frames(scene_frames(s, fps)), cap)  # 지금 영상이 가진 프레임 수
        s["start"], s["end"] = t["start"], t["end"]
        if min(scene_frames(s, fps), cap) > had + round(RETIME_SLACK * fps) and (scene_dir(proj, s["id"]) / "clip.mp4").exists():
            _clear(proj, s["id"])
            redo.append(s["id"] + 1)
    m.pop("retime", None)
    m.pop("lyric_times", None)
    _save(proj / "manifest.json", m)
    print(f"씬 시간을 새 내레이션에 맞췄습니다. 다시 만들 영상: {', '.join(map(str, redo)) or '없음'}", flush=True)


def sync_tale_script(proj):
    """대본 문구를 수정했을 때 전체 줄 수가 같으면 기존 씬 분할·기획·키프레임(keyframe.png)을 그대로 유지한 채
    대사·화자·씬 시간·효과음·자막(.ass/.srt)·자막 키프레임(kfsub.png)만 새 내레이션에 맞춘다.
    기존 영상 중 길이가 RETIME_SLACK 넘게 늘어난 씬만 영상(clip.mp4)을 비운다. 바뀐 씬 번호(0부터) 목록을 돌려준다."""
    m = _load(proj / "manifest.json")
    al = _load(proj / "align.json")
    lines = al["lines"]
    scenes = m["scenes"]
    groups = []
    for s in scenes:
        if not groups or (s.get("part") or [1, 1])[0] == 1:
            groups.append([s])
        else:
            groups[-1].append(s)
    if len(groups) != len(lines):
        raise ValueError(f"대본 줄 수({len(lines)})가 기존 씬 묶음 수({len(groups)})와 달라 키프레임을 유지할 수 없습니다.")
    script = script_lines(proj) if (proj / "lyrics.txt").exists() else []
    bounds = [0.0] + [ln["start"] for ln in lines[1:]] + [al["duration"]]
    changed, redo, fps = [], [], GEN_FPS
    for k, (grp, ln) in enumerate(zip(groups, lines)):
        st, en = bounds[k], bounds[k + 1]
        n = len(grp)
        spk = script[k][0] if k < len(script) else None
        old_span = grp[-1]["end"] - grp[0]["start"]
        line_changed = any(s.get("lyrics") != ln["text"] or s.get("speaker") != spk for s in grp)
        span_changed = abs((en - st) - old_span) > 0.05
        for j, s in enumerate(grp):
            cap = CLIP_FRAMES_MAX if drive_video(proj, s["id"]) else math.inf
            had = min(gen_frames(scene_frames(s, fps)), cap)
            old_dur = max(float(s["end"]) - float(s["start"]), 0.05)
            s["start"] = round(st + (en - st) * j / n, 3)
            s["end"] = round(st + (en - st) * (j + 1) / n, 3)
            new_dur = max(s["end"] - s["start"], 0.05)
            s["lyrics"] = ln["text"]
            s["part"] = [j + 1, n]
            if spk:
                s["speaker"] = spk
            else:
                s.pop("speaker", None)
            if line_changed:
                changed.append(s["id"])
            if s.get("sfx") and (line_changed or span_changed):
                ratio = new_dur / old_dur
                s["sfx"] = [{**e, "at": round(min(max(float(e["at"]) * ratio, 0.0), max(new_dur - 0.05, 0.0)), 2)}
                            for e in s["sfx"]]
            if min(scene_frames(s, fps), cap) > had + round(RETIME_SLACK * fps) and (scene_dir(proj, s["id"]) / "clip.mp4").exists():
                _clear(proj, s["id"])
                redo.append(s["id"] + 1)
    m.pop("retime", None)
    m.pop("lyric_times", None)
    attach_auto_sfx(proj, m)
    _save(proj / "manifest.json", m)
    write_ass(proj)
    subtitle_keyframes(proj)
    print(f"대본 변경 반영 완료 (키프레임 유지): 변경 씬 {len(changed)}개, 다시 만들 영상: {', '.join(map(str, redo)) or '없음'}", flush=True)
    return changed


# ── 4. 기획 (LLM) ────────────────────────────────────────────────
# 두 번에 나눠 쓴다.
# ① 콘티 (곡 전체를 한 번에): 캐릭터 영어 이름, 장소 목록, 씬마다 장소·등장 캐릭터·장면 설명. 컷은 코드가 나눈다 (fix_story).
# ② 씬마다 영상 프롬프트: 콘티 전체를 보고 이번 씬의 키프레임(새 컷만)·움직임 프롬프트를 쓴다.
# 같은 장소는 콘티의 배경 문장을 글자 그대로 같이 쓰고, 캐릭터는 늘 번호순으로 화면 왼쪽부터 서서 컷이 바뀌어도 자리가 같다.

# 씬 그래프의 카메라·자리 값. 정해진 낱말 중에서만 고르게 해(JSON enum) 키프레임 프롬프트에 그대로 넣는다
CAMERA_SHOTS = ["wide shot", "full shot", "medium shot", "close-up", "extreme close-up"]
# 부분 클로즈업: 캐릭터 몸 한 부분(이빨·발톱·등판)만 화면 가득. 캐릭터 전체와 비교하는 검수(유사도·SAM2)는 맞지 않아 빼고,
# VLM이 보이는 부위의 색·무늬만 원본과 비교한다 (detail)
DETAIL_SHOT = "extreme close-up"
CAMERA_ANGLES = ["eye level", "low angle", "high angle"]
POSITIONS = {"left": 0.2, "center": 0.5, "right": 0.8}  # 화면 가로 위치 → 가운데 x (영역 분할 띠 경계를 정한다)
POSITION_WORDS = {"left": "on the left side", "center": "in the middle", "right": "on the right side"}
# 동화 장면 문장에서 지우는 좌우·몸 돌림 구절. 몸을 3/4 돌려 마주 보게 하는 문장을 넣었더니 퐁퐁이 귀 색(왼쪽 복숭아, 오른쪽 보라)이
# 6장 모두 뒤집혔다. 빼니 6/6, 기획 LLM에게 쓰지 말라고 해도 남는 구절이 있어 지운다 (2026-12 시험). 왼발·오른손 같은 말은 두고 방향만
SIDE_WORDS = re.compile(r",?\s*[^,.]*\b(?:(?:to|toward|towards|on|in|at)\s+(?:the\s+)?(?:left|right)\b|three-quarters?|turned\s+(?:to|toward))"
                        r"[^,.]*", re.I)
# 동화에서 이동·사건이 시작되는 내레이션 (화장실로 달려갔어요, 그러던 어느 날, 갑자기): 앞 컷에 묶지 않고 새 컷 (fix_story)
MOVE_KO = re.compile(r"갔|왔|달려|뛰어|도망|나타|숨었|숨어|갑자기|어느 날")
# 두 캐릭터가 직접 닿는 상호작용 (안기·토닥임·손잡기): 1인 컷 기본 규칙의 예외로 2인 컷 허용 (fix_story)
DUO_KO = re.compile(r"안기|안아|안겼|품에|토닥|쓰다듬|손을 ?잡|마주|서로")

# 연기 (표정·빠르기). 유아(만 1~5세)가 보는 영상이라 ① 화면의 행동이 노랫말과 같고 ② 한 씬에 동작 하나를 천천히 크게 하고
# ③ 표정이 또렷해야 알아듣고 따라 한다. 예전 기획은 씬마다 대표 동작(깡충·빙글)을 섞게 해서 가사와 상관없이 폴짝 뛰고 한 바퀴
# 도는 영상만 나왔고(응가송 39씬 중 34씬), 표정은 정하지 않아 모든 씬이 웃는 얼굴이었다.
# 표정은 콘티에서 씬·캐릭터마다 아래 목록에서 고르게 하고(JSON enum), 얼굴 묘사 문장은 코드가 키프레임 프롬프트에 붙인다
# (LLM에 맡기면 씬마다 big happy smile을 썼다). 입은 다물거나 작게만 쓴다: 영상 모델이 벌린 입을 움직이면 이빨·혀를 지어 그린다.
# 무서운 표정(화남·겁먹음·우는 얼굴)은 목록에 없다. ko: 이름, when: 언제 고르는지(콘티 프롬프트), face: 얼굴 묘사(키프레임 프롬프트),
# look: 한국어 묘사(검수 VLM에 '의도한 표정'으로 알려 준다), mood: 영상 프롬프트에 붙이는 짧은 말
EMOTIONS = {
    "happy": {"ko": "기쁨", "when": "평소의 밝은 얼굴 (다른 것이 맞지 않을 때)", "look": "살짝 웃는 밝은 얼굴",
              "face": "a gentle happy smile and bright wide-open eyes", "mood": "smiling gently"},
    "excited": {"ko": "신남", "when": "신날 때: 춤·축하·만세·우와", "look": "눈을 반짝이며 활짝 웃는 얼굴",
                "face": "a big delighted smile, sparkling wide-open eyes and raised eyebrows", "mood": "beaming with delight"},
    "surprised": {"ko": "놀람", "when": "놀랐을 때: 어라?·깜짝·앗", "look": "눈이 동그래지고 눈썹이 올라간 놀란 얼굴",
                  "face": "a surprised look: big round wide-open eyes, raised eyebrows and a tiny round mouth",
                  "mood": "looking surprised with wide round eyes"},
    "curious": {"ko": "궁금함", "when": "궁금할 때: 뭘까·어디 있나·살펴보기·물어보기", "look": "고개를 갸웃하며 눈을 크게 뜬 궁금한 얼굴",
                "face": "a curious look: head tilted to one side, big eyes looking closely and a small closed mouth",
                "mood": "looking curious with its head tilted"},
    "worried": {"ko": "조마조마", "when": "걱정되거나 망설이거나 겁먹었을 때", "look": "눈썹이 여덟 팔 자로 올라가고 입꼬리가 처진 조마조마한 얼굴",
                "face": "a worried anxious look: eyebrows slanted steeply upward in the middle, wide worried eyes and a small downturned frowning closed mouth",
                "mood": "looking worried and uneasy"},
    "effort": {"ko": "힘주기", "when": "힘을 쓸 때: 끙차·영차·으랏차차, 밀기·당기기·들기", "look": "눈을 꼭 감고 볼이 빨갛게 부푼 힘주는 얼굴",
               "face": "a look of straining effort: eyes squeezed tightly shut, eyebrows pressed together, puffed-out rosy red cheeks "
                       "and a small tightly closed mouth", "mood": "straining with its eyes squeezed shut and cheeks puffed"},
    "relieved": {"ko": "시원함", "when": "힘든 일이 끝나 시원하고 편할 때: 후~·다 했다", "look": "눈을 살며시 감고 편안하게 웃는 얼굴",
                 "face": "a relieved look: eyes gently closed in happy curves, relaxed eyebrows and a soft contented smile",
                 "mood": "looking relieved with its eyes softly closed"},
    "proud": {"ko": "뿌듯함", "when": "해내서 뿌듯할 때: 성공·잘했어·칭찬", "look": "턱을 들고 가슴을 편 뿌듯한 얼굴",
              "face": "a proud look: chin lifted, chest puffed out, bright shining eyes and a confident smile", "mood": "looking proud"},
    "shy": {"ko": "수줍음", "when": "수줍거나 부끄러울 때", "look": "볼이 발그레하고 눈을 살짝 내리깐 수줍은 얼굴",
            "face": "a shy look: rosy blushing cheeks, eyes glancing down to one side and a small bashful smile", "mood": "looking shy"},
    "determined": {"ko": "다짐", "when": "용기를 내거나 마음먹을 때: 해 보자·할 수 있어", "look": "눈을 또렷하게 뜬 씩씩한 얼굴",
                   "face": "a brave, determined look: bright focused eyes and a small firm smile", "mood": "looking brave and determined"},
    "calm": {"ko": "편안함", "when": "편안할 때: 쉬기·심호흡 (잠들거나 졸리면 sleepy)", "look": "눈을 반쯤 감은 편안한 얼굴",
             "face": "a calm, peaceful look: softly half-closed eyes and a gentle little smile", "mood": "looking calm and peaceful"},
    "sad": {"ko": "시무룩", "when": "가사가 슬픔·아쉬움을 말할 때만 (눈물은 없다)", "look": "눈과 눈썹이 처진 시무룩한 얼굴",
            "face": "a little sad look: droopy eyes, eyebrows slanted upward and a small downturned closed mouth, no tears",
            "mood": "looking a little sad"},
    # 퐁퐁이 LoRA가 학습한 표정 4종 (2026-11 학습 이미지 22~25, 캡션 낱말을 face에 그대로 써서 LoRA가 알아보게)
    "grumpy": {"ko": "뾰로통", "when": "뾰로통하거나 화났을 때: 싫어·안 해·흥 (무섭게 화내지 않는다)", "look": "눈썹을 찌푸리고 볼을 부풀린 뾰로통한 얼굴",
               "face": "a grumpy pouting look: furrowed brows, slightly puffed cheeks and a small downturned pouting closed mouth",
               "mood": "pouting grumpily"},
    "neutral": {"ko": "무표정", "when": "시큰둥하거나 멍할 때: 정색·시큰둥·아무렇지 않은 척", "look": "눈을 반쯤 내리뜨고 입을 일자로 다문 무표정한 얼굴",
                "face": "a blank neutral deadpan look: half-lidded flat eyes and a straight horizontal closed mouth",
                "mood": "looking blank and expressionless"},
    "sleepy": {"ko": "졸림", "when": "졸리거나 잠잘 때: 하품·쿨쿨·잠들기·자장가", "look": "눈을 완전히 감은 졸린 얼굴",
               "face": "a sleepy look: eyes gently and completely closed in soft downward curves, a peaceful calm expression and a "
                       "closed mouth", "mood": "looking sleepy with its eyes closed"},
    # 입을 크게 벌린 얼굴이라 영상 모델이 입을 움직이면 이를 그릴 수 있다: 움직임 문장(mood)에는 입 말을 쓰지 않는다
    "beaming": {"ko": "활짝 웃음", "when": "크게 웃을 때: 깔깔·하하·웃음이 터질 때", "look": "입을 크게 벌리고 활짝 웃는 얼굴",
                "face": "a big beaming smile: bright sparkling eyes and a wide open smiling mouth", "mood": "beaming happily"},
    # 동화에서 훈육·반성 장면에 쓰이는 표정 (유아용이라 공포·울부짖음 없이 절제된 표현만)
    "stern": {"ko": "엄함", "when": "엄하게 타이를 때: 안 돼·안 들으면·혼난다·단호하게", "look": "눈썹을 내리고 입을 굳게 다문 엄한 얼굴",
              "face": "a stern serious look: lowered serious eyebrows, firm focused eyes and a firm downturned closed mouth",
              "mood": "looking stern and serious"},
    "tearful": {"ko": "글썽임", "when": "눈물이 글썽이거나 죄송해할 때: 눈물·글썽·죄송해요·잘못했어요", "look": "눈에 눈물이 고이고 입꼬리가 처진 글썽이는 얼굴",
                "face": "a tearful apologetic look: big glossy eyes glistening with tears, slanted upward worried eyebrows and a small downturned closed mouth",
                "mood": "looking tearful with glossy eyes"},
}
# 빠르기: 동작은 유아가 따라갈 만큼 느리게. 기획이 쓴 움직임 프롬프트 끝에 코드가 붙인다 (뒤 문장). 카메라는 고정: 화면이 같이 움직이면 유아가 캐릭터 동작을 따라가기 어렵고,
# 끝 프레임 고정(FLF)이 같은 구도에서 끝나므로 카메라를 움직이라는 말과도 맞지 않는다
PACE = {"동화": ("아주 천천히, 작게", "Very slow, subtle, minimal movement with gentle pauses.")}  # 박자 없이 이야기 속도대로
CAMERA_STILL = "Static camera, the camera does not move."
LYRIC_MIN = 0.4  # 씬에 이보다 짧게 걸친 가사 줄은 그 씬 가사로 보지 않는다 (정렬 오차로 앞뒤 씬에 살짝 걸친 줄)
# 낱말 표정 힌트: 내레이션 문장의 낱말 → 권하는 표정. 콘티 프롬프트의 문장 옆에 붙인다 (emotion_hint, 위에서부터 처음 맞는 것).
# 기획 LLM(qwen3:14b)이 글만 보고는 끙차·으랏차차에 신남, 배가 살살 어라에 편안함을 골랐다 (응가송 시험). 힌트일 뿐이라
# 이야기에 더 맞는 게 있으면 LLM이 바꿔도 된다
LYRIC_HINTS = [
    (r"아파|아야|살살|꾸르륵|부글", "worried"),
    (r"어라|깜짝|앗|어머", "surprised"),
    (r"끙|영차|으랏차|읏차|힘을 ?주|힘을 ?내", "effort"),
    (r"심호흡|후후|숨을", "calm"),
    (r"똑똑|노크|두드려", "curious"),
    (r"안녕|반가워|바이바이", "happy"),
    (r"깔깔|하하|호호|까르르|낄낄|웃음이 터", "beaming"),  # 깔깔 웃음에 신남을 골랐다 (2026-12 시험)
    (r"축하", "excited"),
    (r"잘했|성공|최고|멋쟁이|해냈", "proud"),
    (r"빨개|부끄|수줍", "shy"),
    (r"용기|할 수 있|해낼|해볼까|해 보자|시작", "determined"),
    (r"가벼워|시원|개운", "relieved"),
    (r"쿨쿨|졸려|잠들|잠을|자장", "sleepy"),
    (r"궁금|뭘까|어디|찾아", "curious"),
    (r"엄하게|단호하게|안 돼|혼을 ?내|이른다", "stern"),
    (r"눈물|글썽|울먹|죄송|잘못했", "tearful"),
    (r"슬퍼|울어|우는|아쉬", "sad"),
    (r"부르자|노래|랄랄라|룰루|춤", "excited"),
]

STORY_SCHEMA = {
    "type": "object",
    "properties": {
        "characters": {"type": "array", "items": {"type": "string"}},
        # 캐릭터마다 그 몸으로 할 수 있는 쉬운 몸동작 (씬 기획이 참고한다)
        "moves": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        # 씬 그래프: 장소마다 장소·빛·색감을 따로 받아 한 문장으로 고정한다 (같은 장소는 영상 내내 글자 그대로 같은 문장)
        "locations": {"type": "array", "items": {
            "type": "object",
            "properties": {"place": {"type": "string"}, "lighting": {"type": "string"}, "colors": {"type": "string"},
                           "props": {"type": "array", "items": {"type": "string"}}},
            "required": ["place", "lighting", "colors", "props"],
        }},
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scene": {"type": "integer"},
                    "location": {"type": "integer"},
                    "characters": {"type": "array", "items": {"type": "integer"}},
                    # 주 동작(description) → 표정 → 카메라 순서로 쓰게 한다 (JSON은 이 순서대로 만들어진다): 표정이 중요한 씬은 가까이 잡는다
                    "description": {"type": "string"},
                    "emotions": {"type": "array", "items": {"type": "string", "enum": list(EMOTIONS)}},
                    "camera_shot": {"type": "string", "enum": CAMERA_SHOTS},
                    "camera_angle": {"type": "string", "enum": CAMERA_ANGLES},
                    "positions": {"type": "array", "items": {"type": "string", "enum": list(POSITIONS)}},
                },
                "required": ["scene", "location", "characters", "description", "emotions", "camera_shot", "camera_angle",
                             "positions"],
            },
        },
    },
    "required": ["characters", "locations", "scenes", "moves"],
}

# 표정을 콘티에서 정한 씬은 얼굴 묘사를 코드가 붙인다 (expression_text). LLM이 또 쓰면 big happy smile과 부딪힌다
FACE_FIELD = {True: "얼굴 표정은 쓰지 않는다 (위 '표정'의 얼굴 묘사가 따로 붙는다).", False: "표정도 쓴다."}
DETAIL_FIELD = """  카메라가 extreme close-up이다: {name}의 어느 부위(예: 이빨, 발톱, 등판, 꼬리)를 화면 가득 크게 보여 주는지
  첫 문장에 쓴다 (예: An extreme close-up of {name}'s big round teeth). 몸 전체나 다른 캐릭터는 그리지 않는다."""
TALE_ANCHOR_FIELD = """- keyframe_prompt: 이 씬이 시작할 때의 장면 이미지 프롬프트, 영어 1~2문장. 그림책 한 페이지 안이라 컷 첫 장면과
  같은 장소·같은 캐릭터·같은 구도·같은 자리에서 표정과 작은 몸짓만 달라진 모습이다 (두 앞발로 볼을 감싼 모습, 고개를 살짝 숙인 모습,
  앞발 하나를 든 모습). 자리를 옮기거나 몸 전체 자세를 크게 바꾸지 않는다. {face}"""

# 동화 모드 기획 프롬프트. 노래와 달리 박자·후렴이 없고, 내레이션 문장이 말하는 장면을 그대로 보여 준다. 화면 밖 내레이터가 읽으므로
# 캐릭터는 말하지 않는다 (입 동작 금지는 노래와 같다). 컷 나누기·장소·표정·카메라 값·검수는 노래와 같은 코드를 쓴다
TALE_STORY_PROMPT = """너는 어린이(만 3~7세)용 2D 애니메이션 동화 연출가다. 화면 밖 내레이터가 읽는 동화 한 편을 {total}개의 짧은 씬(2~4초)으로
나눴다. 씬마다 그때 읽는 내레이션 문장이 있다. 동화 전체의 콘티를 짠다.
아이는 내레이션이 말하는 장면이 화면에 그대로 보일 때 이야기를 따라온다. 그래서 씬마다 '그 문장이 말하는 장면·행동 하나'와
'그때의 마음(표정)'을 정하는 것이 가장 중요하다.

줄거리
{scenario}

캐릭터 (번호. 설명)
{characters}

씬 (번호. 길이: 내레이션 문장. 긴 문장은 여러 씬으로 나뉘어 [1/2], [2/2]처럼 표시된다. 캐릭터 대사는 (대사: N번 캐릭터))
{scene_list}

필드
- characters: 캐릭터마다 짧은 영어 이름 (예: the fluffball, the t-rex). 위 번호 순서대로 {n_chars}개. 생김새·색은 넣지 않는다.
- moves: 캐릭터마다(같은 순서로 {n_chars}개) 그 캐릭터가 할 수 있는 몸동작 3~5개, 영어 짧은 구절. 캐릭터 설명에 있는 몸 부위로만
  (꼬리 흔들기, 고개 끄덕이기, 앞발 들기, 몸을 좌우로 흔들기 같은 것).
- locations: 이야기에 나오는 장소마다 하나씩, 줄거리에 꼭 필요한 만큼만 (보통 1~3개). 같은 장소는 영상 내내 이 값을 그대로 쓴다.
  - place: 장소의 배경 설명, 영어. 구체적인 장소·풍경. 흰 배경, 단색 배경, 배경 없음은 안 된다.
  - lighting: 시간대와 빛, 영어. 늘 은은하고 부드러운 빛으로 쓴다 (예: soft diffused morning light with very gentle shadows).
    강한 햇빛·햇살 줄기·눈부신 창문 빛·반짝이는 하이라이트(bright sunlight, sunny, sun rays, glare)는 쓰지 않는다 (화면이 눈부시다).
  - colors: 그 장소의 색감, 영어. 연한 파스텔 색으로 (진한 원색·빨강이 화면을 채우면 아이 눈에 자극이 크다).
  - props: 그 장소에 늘 있는 물건 2~3개, 영어. 그 장소의 모든 컷에 같은 물건이 나온다. 물건은 적고 단순하게: 원색 물건이 가득
    쌓이거나 천장에 매달린 장식은 쓰지 않는다. 캐릭터와 캐릭터가 손에 드는 물건(칫솔, 포크 등)은 넣지 않는다 (배경에도 그려져 둘이 된다).
    이야기가 집에서 일어나면 집 안 장소로 쓴다 (가게·놀이공원으로 바꾸지 않는다).
- scenes: 씬마다 하나씩, 1번부터 {total}번까지 빠짐없이.
  - scene: 씬 번호
  - location: 장소 번호 (locations의 몇 번째인지, 1부터). 시간이 흘러 빛이 바뀌면(낮 → 노을) 같은 곳이라도 장소를 따로 둔다.
  - characters: 기본은 이 씬에 나오는 캐릭터 번호 하나만 담은 목록 ([N], 1인 컷). 그 문장에서 내레이션이 가장 중심으로
    말하는 캐릭터 (행동하는 쪽). 내레이션이 아직 소개하지 않은 캐릭터는 넣지 않는다. (대사: N번 캐릭터) 씬은 그 캐릭터 [N]
    (대사는 목소리로만 들린다: 화면에서는 입을 움직이지 않고 몸짓으로 그 말의 마음을 보여 준다).
    단, 두 캐릭터가 직접 닿는 상호작용 장면(안아 주기·품에 안김·등 토닥임·쓰다듬기·손잡기)일 때만 두 명 [1, 2]을 함께 넣는다.{inserts}
  - description: 한국어 한 줄. 이 씬의 표정·작은 몸짓 하나: 내레이션이 말하는 장면을 캐릭터가 몸으로 보여 준다 (놀러 왔어요 →
    마을 입구에서 앞발을 들어 반갑게 흔든다 / 이가 아팠어요 → 두 앞발로 볼을 감싼다 / 공을 굴려 주었어요 → 머리로 공을 살짝 민다).
    한 씬에 몸짓 하나만, 누가 무엇을 어떻게 하는지 눈에 보이게 쓴다.
    그림책처럼 보여 준다: 같은 장소에 같은 캐릭터가 이어지는 동안은 한 페이지(같은 그림)이고, 문장마다 표정과 작은 몸짓만 바뀐다.
    한 문장이 여러 씬으로 나뉘어도 같은 그림에서 표정·몸짓으로 나눈다. 달려가기·도망가기·넘어지기·숨기·뛰어오르기처럼 몸 전체가
    크게 움직이는 일은 그 과정을 그리지 않고, 시작(몸을 그쪽으로 돌린다)과 결과(다음 씬에 이미 식탁 밑에 숨어 있다, 이미 욕실에 와
    있다)로 보여 준다. 그 문장에서 내레이션이 부르는 물건은 그 씬 화면에 보이게 한다. 1인 컷에서는 혼자 하는 몸짓으로 쓰고,
    2인 컷(안기·토닥임·손잡기)에서는 두 캐릭터가 자연스럽게 맞닿는 자세로 쓴다.
  - emotions: characters의 캐릭터마다(같은 순서로) 이 씬의 표정 하나. 고를 수 있는 값:
{emotions}
    내레이션이 말하는 마음·상황에 맞는 표정을 고른다. 이야기 흐름(설렘 → 궁금함 → 반가움 → 신남 → 아쉬움)이 표정으로 보이게 한다.
  - camera_shot: 샷 크기 (wide shot: 장소가 넓게, full shot: 캐릭터 전신, medium shot: 허리 위, close-up: 얼굴,
    extreme close-up: 몸 한 부분만 화면 가득). 새 장소가 처음 나오면 wide shot으로 장소를 보여 준다. 표정·반응은 medium shot이나
    close-up, 함께 노는 장면은 full shot. 같은 장소에 같은 캐릭터가 이어지는 동안(한 페이지)은 샷 크기를 바꾸지 않는다.
    extreme close-up은 쓰지 않는다.
  - camera_angle: eye level, low angle(아래에서 올려다봄: 커다란 공룡을 크게 보일 때), high angle(위에서 내려다봄). 대부분 eye level.
  - positions: ["center"] (자리와 시선은 앞뒤 컷을 보고 따로 정한다).

조건
- 줄거리와 내레이션 순서를 그대로 따르고, 내레이션에 없는 사건이나 인물을 지어내지 않는다.
- description에 말하기·노래하기·웃음소리·하품 같은 입 동작과 따옴표 대사를 쓰지 않는다. 인사·대답·부르기는 손 흔들기·고개 끄덕이기
  같은 몸짓으로 쓴다 (내레이터가 대신 읽는다). 하품은 두 팔을 위로 뻗으며 눈을 감는 몸짓, 웃음은 어깨를 들썩이며 눈웃음 짓는 몸짓으로 쓴다.
- 빙글 돌기·뒤돌기는 쓰지 않는다 (아이가 캐릭터 얼굴을 계속 볼 수 있어야 한다).
- 아이에게 무섭거나 위험한 장면은 넣지 않는다. 공룡도 다정하고 귀엽게 보인다.
- 캐릭터 설명에 있는 배경 표현(흰 배경, 배경 없음 등)은 원본 사진에 대한 설명일 뿐이니 무시한다."""

TALE_SCENE_PROMPT = """너는 어린이(만 3~7세)용 2D 애니메이션 동화 연출가다. 동화 전체 콘티는 정해졌고, 지금은 그중 한 씬의 영상 프롬프트를 쓴다.
아이는 내레이션이 말하는 장면이 화면에 또렷하게 보일 때 이야기를 따라온다. 캐릭터는 말하지 않는다 (화면 밖 내레이터가 읽는다).

줄거리
{scenario}

전체 콘티 (번호. [새 컷] 장소 · 등장 캐릭터 · 장면)
{outline}

이번 씬: {n}/{total}번째, {dur:.1f}초, {link}
이번 씬 내레이션: {scene_lyrics}
장면 (이 씬의 행동): {description}
표정: {emotions}
배경: {background}
등장 캐릭터 (화면 왼쪽부터): {cast}
카메라: {camera}
캐릭터가 할 수 있는 몸동작 (참고): {moves}
앞 씬 움직임: {prev}

필드
{fields}

조건
- 캐릭터는 위 영어 이름으로만 부르고 색·옷 같은 생김새는 쓰지 않는다. 생김새는 참조 이미지가 정한다.
- 등장 캐릭터 말고 다른 인물·동물은 넣지 않는다.
- 대사·글자를 따옴표로 넣지 않는다 (이미지·영상 모델이 그 글자를 화면에 그린다).
- 노래하기·말하기·소리 내어 웃기처럼 입을 움직이는 동작과 입·입술은 쓰지 않는다 (영상 모델이 입을 움직이면 이빨·혀를 지어 그려
  얼굴이 무섭게 바뀐다). 마음은 몸짓으로 쓴다 (놀람: 몸을 살짝 뒤로 젖힌다, 반가움: 앞발을 들어 흔든다, 신남: 몸을 들썩인다).
- 아이에게 무섭거나 위험한 장면은 넣지 않는다.
- 동작은 캐릭터 몸에 있는 부위로만 한다. 팔·손이 없는 캐릭터에게 "arms", "hands"를 쓰면 영상 모델이 사람 팔을 새로 그려
  캐릭터가 바뀐다."""

TALE_KEYFRAME_FIELD = f"""- keyframe_prompt: 이 컷 첫 장면 이미지 프롬프트, 영어 2~3문장. 등장 캐릭터가 배경 속에서 이 씬의 행동을 막 시작한
  자세: 내레이션이 말하는 장면이 그림 한 장으로도 보이게 팔다리·머리 위치, 닿아 있는 물건을 쓴다.
  캐릭터 얼굴이 화면 쪽으로 보이게 한다. 왼쪽·오른쪽 방향과 몸을 돌리는 말(left, right, turned, facing)은 쓰지 않는다.
  {{face}} {{style}}"""
# 인서트 컷을 켠 동화 (settings.json "insert_cuts"): 캐릭터 없이 물건·장소만 보여 주는 컷도 받는다 (TALE_STORY_PROMPT의 characters)
TALE_INSERT = " 캐릭터 없이 물건·장소만 보여 주는 인서트 컷은 빈 목록 [] (내레이션이 물건·장소를 말할 때만, 드물게)."
TALE_MOTION_FIELD = """- motion_prompt: 이 씬 {dur:.0f}초 동안의 움직임 프롬프트, 영어 1~2문장. {start}
  그림책을 넘기듯 차분하게: 위 '장면'에 맞는 작은 동작 하나를 캐릭터 한 명의 몸 한 부위로만 천천히 한다 (고개를 살짝 기울인다,
  귀가 천천히 처진다, 앞발 하나를 천천히 든다). 나머지는 멈춰 있다고 함께 적는다: 그 캐릭터의 다른 부위는 keeping its body still,
  다른 캐릭터는 stays still 또는 remain still in place.
  예: The fluffball slowly perks up its ears, keeping its paws and body still.
  몸은 제자리에 있고 자리를 옮기지 않는다. 동작을 여러 개 늘어놓지 않는다.
  걷기·달리기·뛰어오르기·넘어지기·춤처럼 몸 전체가 크게 움직이는 동작은 쓰지 않는다 (영상에서 캐릭터가 뭉개지고 아이에게 자극이
  크다). 손에 든 물건은 크게 휘두르지 않는다.
  quickly, rapidly, fast, energetic 같은 빠른 말은 쓰지 않는다 (빠를수록 영상에서 캐릭터가 뭉개진다). 빙글 돌기·뒤돌기는 쓰지 않는다.
  표정·기분을 나타내는 말(smile, happy, joyful 등)과 카메라 움직임, 컷·장면 전환·새 인물 등장은 쓰지 않는다 (카메라는 고정이다)."""
# 입을 움직이는 동작. 영상 모델이 납작한 만화 입을 움직이면 이빨·혀를 지어 그려 얼굴이 무섭게 바뀐다.
# 기획 LLM이 조건을 어기고 쓰는 일이 있어(arms 금지를 어긴 것처럼) 코드에서 확인하고 다시 요청한다 (_plan_scene)
MOUTH = re.compile(r"\b(?:sing|sings|singing|sang|hum|hums|humming|talk|talks|talking|speak|speaks|speaking|chant|chants|"
                   r"chanting|shout|shouts|shouting|yell|yells|yelling|laugh|laughs|laughing|giggle|giggles|giggling|"
                   r"say|says|saying|said|whisper|whispers|whispering|mouths?|lips?|tongues?|"
                   # 이를 드러낸 웃음·씹기·물기·하품·비명 (계획서 1-5). 'bit'(a bit)·'wide open'(wide open meadow)은 다른 뜻으로 더 많이 쓴다
                   r"grin|grins|grinning|grinned|chew|chews|chewing|chewed|bite|bites|biting|yawn|yawns|yawning|yawned|"
                   r"scream|screams|screaming|screamed)\b", re.I)
# 따옴표로 감싼 글 (says 'hello', a 'popping' sound, 'pushing' motion). 이미지 모델이 그 글자를 화면에 그린다.
# LLM은 다시 물어도 강조 따옴표('pushing')를 놓지 않아서, 다시 묻지 않고 따옴표 표시만 지운다 (unquote). 대사는 says 등 입 동작으로 걸린다.
# 소유격(fluffball's ... children's)은 따옴표 바로 앞뒤가 글자라 빠진다
QUOTE = re.compile(r"(?<![A-Za-z])['\"“”‘’]([^'\"“”‘’]{2,40})['\"“”‘’](?![A-Za-z])")
# 빠른 동작 말: 움직임 프롬프트에 나오면 다시 요청한다 (유아는 빠른 동작을 따라가지 못하고, 빨리 움직일수록 영상에서 캐릭터가 뭉개진다)
FAST = re.compile(r"\b(?:quick(?:ly)?|rapid(?:ly)?|fast(?:er)?|swift(?:ly)?|speedy|speedily|hurried(?:ly)?|frantic(?:ally)?|"
                  r"energetic(?:ally)?|vigorous(?:ly)?|wild(?:ly)?|exaggerated|dash(?:es|ing)?|sprint(?:s|ing)?|"
                  r"rac(?:es|ing))\b", re.I)
# 다시 물어도 빠른 말이 남으면 코드가 부드러운 말로 바꾼다 (soften): 형용사 → gentle, 부사 → gently. 동사(dash 등)는 그대로
SOFT = {"quick": "gentle", "quickly": "gently", "rapid": "gentle", "rapidly": "gently", "fast": "gentle", "faster": "gentler",
        "swift": "gentle", "swiftly": "gently", "speedy": "gentle", "speedily": "gently", "hurried": "gentle", "hurriedly": "gently",
        "frantic": "gentle", "frantically": "gently", "energetic": "gentle", "energetically": "gently", "vigorous": "gentle",
        "vigorously": "gently", "wild": "gentle", "wildly": "gently", "exaggerated": "big, slow"}


def soften(text):
    """움직임 프롬프트의 빠른 말(SOFT에 있는 것)을 느린 말로 바꾼다 (첫 글자 대문자는 지킨다)."""
    def sub(mt):
        w = SOFT.get(mt[0].lower())
        return (w[:1].upper() + w[1:] if mt[0][:1].isupper() else w) if w else mt[0]
    return FAST.sub(sub, text)


# 도는 동작: 캐릭터가 등을 돌리면 영상 모델이 본 적 없는 뒷모습을 지어 그려 뭉개지고(응가송 검수 미달 이유의 대부분) 얼굴이 사라진다.
# 가사가 도는 것을 말할 때(SPIN_OK)만 둔다
SPIN = re.compile(r"\b(?:spin(?:s|ning)?|twirl(?:s|ing)?|whirl(?:s|ing)?|pirouett\w*|turn(?:s|ing)?\s+around)\b", re.I)
SPIN_OK = re.compile(r"돌|빙글|뱅글|뱅뱅")
JUMP = re.compile(r"\b(?:hop(?:s|ping)?|jump(?:s|ing)?|leap(?:s|ing)?)\b", re.I)  # 몸동작 목록에서 뺀다 (fix_moves). 가사가 말하면 LLM이 쓴다
# 카메라 문장: 카메라는 고정이라(CAMERA_STILL) LLM이 쓴 카메라 움직임 문장은 지운다 (다시 묻지 않는다)
CAMERA_SENT = re.compile(r"(?:^|(?<=[.!?])\s+)[^.!?]*\bcamera\b[^.!?]*[.!?]?", re.I)
PLAN_TRIES = 3  # 금지 표현이 든 씬 프롬프트를 다시 요청하는 횟수. 끝내 들어 있으면 그대로 쓰고 로그에 남긴다
# 하품·웃음 장면은 '몸동작으로'만 말하면 yawns·laughs·grin을 3번 다시 써서 5씬이 남았다 (2026-12 시험). 바꿔 쓸 몸짓을 예로 든다
RETRY_NOTE = ("\n\n앞 답에 {why}이 있었다. 그 낱말 없이 다시 써라 (입 동작은 몸동작으로: yawn → stretches both arms up with eyes "
              "closed, laugh·grin → shoulders shake with joy and eyes curve into happy crescents. 빠른·도는 동작은 얼굴이 보이는 느린 "
              "동작으로. 캐릭터 설명에 없는 몸 부위는 빼라).")
STORY_RETRY = ("\n\n앞 답의 description에 쓰면 안 되는 표현이 있었다: {bad}. 이 씬들의 description을 가사가 말하는 몸동작 하나로 "
               "다시 써라 (노래·말·소리 → 몸 흔들기·손 흔들기 같은 몸동작, 하품 → stretches both arms up with eyes closed, 웃음 → shoulders "
               "shake with joy and eyes curve into happy crescents, 가만히 서서 둘러보기 → 무언가를 하는 동작, 빠른 동작 → "
               "천천히 하는 동작, 돌기 → 얼굴이 보이는 동작).")


def unquote(text):
    """따옴표 표시만 지운다 ('pushing' → pushing)."""
    return QUOTE.sub(r"\1", text)


def prompt_problems(texts, motion="", lyric=None, still_ok=False):
    """기획 답의 금지 표현 → 다시 물을 때 알려 줄 문장 (없으면 ""). texts: 입 동작을 볼 글, motion: 정지 동작을 볼 글
    (still_ok: 동화처럼 '나머지는 멈춤' 문장을 쓰라고 한 씬은 정지 동작을 보지 않는다).
    lyric(그 씬 가사·장면 설명)을 주면 빠른 동작·도는 동작도 본다: 자동 기획 씬만 (메모는 사람이 정한 빠르기를 따른다).
    같은 질문을 되풀이하면 LLM이 같은 답을 냈다 (응가송: 3번 모두 같아 그대로 쓴 씬 여럿). 무엇이 틀렸는지 알려 주며 다시 묻는다."""
    def words(rx, text):
        return sorted({w.lower() for w in rx.findall(text)})

    found = [("입 동작", words(MOUTH, " ".join(texts))), ("정지 동작", [] if still_ok else words(STATIC, motion))]
    if lyric is not None:
        found += [("빠른 동작", words(FAST, motion)), ("도는 동작", [] if SPIN_OK.search(lyric) else words(SPIN, motion))]
    return ", ".join(f"{kind}({', '.join(ws)})" for kind, ws in found if ws)


def scene_lines(s, lines):
    """씬에서 불리는 가사 줄 [(가사, 이 씬에서 불리는 초, 이 씬에서 시작하는지)], 시간순. lines: subtitle_lines()
    (가사 정렬 시간에 편집기에서 고친 자막 시간을 얹은 것). LYRIC_MIN보다 짧게 걸친 줄은 뺀다."""
    out = []
    for ln in lines:
        sec = min(ln["end"], s["end"]) - max(ln["start"], s["start"])
        if sec >= LYRIC_MIN:
            out.append((ln["text"].strip(), sec, ln["start"] >= s["start"] - 0.05))
    return out


def emotion_hint(text):
    """동화 내레이션 한 줄의 표정 힌트 (LYRIC_HINTS, 처음 맞는 것): 'beaming(활짝 웃음)'. 없으면 ""."""
    emo = next((e for pattern, e in LYRIC_HINTS if re.search(pattern, text or "")), None)
    return f"{emo}({EMOTIONS[emo]['ko']})" if emo else ""


def lyric_views(scenes, lines):
    """기획에 보여 줄 씬별 가사 {씬 id: {"text", "main"}}. 씬의 lyrics는 조금이라도 걸친 줄을 모두 이어 붙인 것이라
    (응가송 7번 씬: 0.04초 걸친 '달려가자'와 '앉아볼까') 어느 가사에 맞춰 움직일지 LLM이 헷갈렸다. 줄마다 그 씬에서 불리는 시간을
    적고, 가장 길게 불리는 줄을 주 가사(★, main)로 한다. 비슷하면 이 씬에서 시작하는 줄 (앞 씬에서 넘어온 끝자락보다 새 가사가 먼저다).
    가사 정렬 시간이 없으면(lines가 빔) 씬에 적힌 가사 그대로."""
    out = {}
    for s in scenes:
        if not lines:
            text = s.get("lyrics") or ""
            out[s["id"]] = {"text": text, "main": text.split(" / ")[0]}
            continue
        sung = scene_lines(s, lines)
        main = max(sung, key=lambda x: x[1] + (0.5 if x[2] else 0))[0] if sung else ""
        text = " / ".join(("★" if t == main and len(sung) > 1 else "") + f"{t} ({sec:.1f}초)" for t, sec, _ in sung)
        out[s["id"]] = {"text": text, "main": main}
    return out


# 콘티 장면 설명(한국어로 쓰라고 해도 영어로 올 때가 많다)의 입 동작·정지·돌기 낱말. 다음 단계가 설명을 보고 움직임을 써서
# 설명에 '노래한다', 'stands still and looks around'가 있으면 움직임 프롬프트도 그렇게 나왔다 (응가송 시험: 39씬 중 12씬)
# 한글은 받침이 글자에 붙어 '말하'가 '말한다'에 안 맞는다 (하≠한): 활용형 글자를 같이 쓴다
DESC_MOUTH_KO = re.compile(r"노래(?:하|한|합|해|를 ?부|부)|말(?:하|한|합|해)|외(?:치|친|쳐)|소리를? ?(?:내|낸|냅)|소리(?:치|친|쳐)|"
                           r"웃음소리|입으로|입을")
DESC_STILL_KO = re.compile(r"가만히|멈(?:추|춘|춰|춥)|둘러\s?(?:보|본|봅|봐)|바라(?:보|본|봅|봐)")
DESC_SPIN_KO = re.compile(r"빙글|한 ?바퀴|뒤돌")
DESC_FAST_KO = re.compile(r"빠르게|빨리|재빨리|후다닥|쌩쌩")


def desc_found(description, lyric=""):
    """장면 설명 하나의 금지 표현 [(종류, [낱말, ...]), ...] (입 동작·정지·빠른 동작, 돌기는 가사가 말하지 않을 때만). 없으면 []."""
    d = description
    def words(en, ko):
        return sorted({w.lower() for w in en.findall(d)} | set(ko.findall(d)))
    found = [("입 동작", words(MOUTH, DESC_MOUTH_KO)), ("정지 동작", words(STATIC, DESC_STILL_KO)),
             ("빠른 동작", words(FAST, DESC_FAST_KO)), ("도는 동작", [] if SPIN_OK.search(lyric) else words(SPIN, DESC_SPIN_KO))]
    return [(kind, ws) for kind, ws in found if ws]


def story_problems(per_scene, views):
    """콘티 장면 설명의 금지 표현 → 다시 물을 때 알려 줄 문장 목록 ['14번(입 동작: says)', ...]."""
    out = []
    for i, f in enumerate(per_scene):
        if found := desc_found(f["description"], views.get(i, {}).get("text", "")):
            out.append(f"{i + 1}번(" + ", ".join(f"{k}: {', '.join(ws)}" for k, ws in found) + ")")
    return out


def emotion_names(s, names):
    """씬의 캐릭터별 표정을 한국어로 (기획 프롬프트·화면용): 'the fluffball 힘주기, the golden poop 신남'. 없으면 ""."""
    em = s.get("emotions") or []
    if not names or len(em) != len(s.get("cast") or []):
        return ""
    return ", ".join(f"{names[k - 1]} {EMOTIONS[e]['ko']}" for k, e in zip(s["cast"], em) if e in EMOTIONS and k <= len(names))


def characters(proj):
    """[(캐릭터 그림, 설명), ...]. 캐릭터 번호는 1부터: characters/1.png(올린 그림), characters/1.txt. 그림은 2D 기준 그림
    characters/flat/1.png (아직 안 골랐으면 원본). 키프레임 참조·참조 패널·검수가 쓴다.
    캐릭터 저장소에서 가져온 캐릭터는 characters/1.name에 저장소 이름이 있다."""
    pngs = sorted((proj / "characters").glob("*.png"), key=lambda f: int(f.stem))
    return [(char_ref(proj, int(f.stem)), char_desc(proj, int(f.stem))) for f in pngs]


def char_desc(proj, k):
    """캐릭터 설명: 저장소 캐릭터는 캐릭터 화면의 설명(meta.json)을 늘 따라가고, 사진으로 넣은 캐릭터는 characters/<k>.txt."""
    name = char_name(proj, k)
    meta = _load(LIBRARY / name / "meta.json") if name else None
    return (meta or {}).get("desc") or (proj / "characters" / f"{k}.txt").read_text().strip()


def char_main(proj, k):
    """캐릭터 k의 그림 파일 characters/<k>.png (올린 그림. 예전에 3D 기준 그림을 고른 프로젝트는 그 그림)."""
    return proj / "characters" / f"{k}.png"


def char_original(proj, k):
    """캐릭터 k의 원본: characters/2d/<k>.png (예전에 3D 기준 그림을 고르며 옮겨 둔 원본), 없으면 지금 그림."""
    return f if (f := char_2d(proj, k)).exists() else char_main(proj, k)


def char_ref(proj, k):
    """캐릭터 그림: 고른 2D 기준 그림(flat/<k>.png), 아직이면 원본."""
    return f if (f := char_flat(proj, k)).exists() else char_original(proj, k)


def char_name(proj, k):
    """프로젝트 캐릭터 k의 캐릭터 저장소 이름 (저장소와 연결 안 된 캐릭터는 None)."""
    f = proj / "characters" / f"{k}.name"
    return f.read_text().strip() if f.exists() else None


# 걷는 방식: 캐릭터마다 두 발(two)·네 발(four). 영상 모델은 캐릭터 설명을 받지 않고 움직임 프롬프트와 첫 프레임만 본다. 퐁퐁이는
# 학습 이미지에서 두 발로 걷는데, 설명('puppy-like', 'front paws')과 기획 LLM이 쓴 프롬프트('paws', 'tail wagging', 'runs')가
# 강아지 낱말뿐이라 영상에서 강아지처럼 몸을 숙이고 네 발로 달렸다. 정해 두면 기획 LLM이 읽는 캐릭터 설명과, 걷기·서기·달리기가 나오는
# 키프레임·영상 프롬프트에 문장을 붙이고, 두 발 캐릭터만 나오는 씬은 부정 프롬프트에 네 발 걷기를 넣는다 (네 발 공룡이 섞이면 안 넣는다.
# 부정 프롬프트는 cfg가 1보다 클 때만 걸린다: 3스텝 가속(cfg 1)에서는 문장만 효과가 있다).
# 프로젝트 characters/<번호>.gait (none: 정하지 않음), 없으면 저장소 캐릭터의 meta.json "gait"
GAITS = {"two": "두 발", "four": "네 발"}
GAIT_TEXT = {"two": "{name} stands, walks and runs upright on its two legs like a person, never on all fours.",
             "four": "{name} walks and runs on all four legs."}
GAIT_NEGATIVE = "四足行走，四肢着地奔跑，像狗一样趴着跑"
MOVE_WORDS = re.compile(r"\b(walk|run|step|jump|hop|stand|rush|dash|chase|march|skip|leap|stride|scurr|trot|gallop|bounc|crouch|"
                        r"approach|move[sd]? (forward|toward|away|back|closer))", re.I)


def char_height(proj, k):
    """캐릭터 k의 키 (기준 1, 예: 퐁퐁이 엄마 1.3 = 퐁퐁이의 1.3배). 둘 이상 나오는 컷에서 이 비율로 붙인다 (따로 그려 붙이기).
    프로젝트 characters/<k>.height, 없으면 저장소 캐릭터의 meta.json "height", 없으면 1."""
    f, name = proj / "characters" / f"{k}.height", char_name(proj, k)
    v = f.read_text() if f.exists() else (_load(LIBRARY / name / "meta.json") or {}).get("height") if name else None
    try:
        return min(max(float(v), 0.2), 3.0)
    except (TypeError, ValueError):
        return 1.0


def set_height(proj, k, h):
    (proj / "characters" / f"{k}.height").write_text(str(h))


def char_gait(proj, k):
    """캐릭터 k의 걷는 방식 (two·four) 또는 None (정하지 않음)."""
    f = proj / "characters" / f"{k}.gait"
    if f.exists():
        g = f.read_text().strip()
    else:
        name = char_name(proj, k)
        g = (_load(LIBRARY / name / "meta.json") or {}).get("gait") if name else None
    return g if g in GAITS else None


def set_gait(proj, k, gait):
    """프로젝트 캐릭터 k의 걷는 방식 (None: 정하지 않음 — 저장소 캐릭터의 값도 쓰지 않는다)."""
    (proj / "characters" / f"{k}.gait").write_text(gait if gait in GAITS else "none")


def gaits(proj):
    """{캐릭터 번호: 걷는 방식} (정한 캐릭터만)."""
    return {k: g for k in range(1, len(characters(proj)) + 1) if (g := char_gait(proj, k))}


def gait_text(s, names, gaits, text):
    """text(키프레임·움직임 프롬프트)에 걷기·서기·달리기가 나오면 등장 캐릭터마다 걷는 방식 문장. 앉아 있는 장면에 붙이면 일으켜
    세울 수 있어서 움직임 낱말이 있을 때만."""
    if not gaits or not names or not MOVE_WORDS.search(text or ""):
        return ""
    return " ".join(GAIT_TEXT[g].format(name=f"{names[k - 1][:1].upper()}{names[k - 1][1:]}")
                    for k in s.get("cast") or [] if (g := gaits.get(k)) and k <= len(names))


def gait_negative(s, gaits):
    """두 발 캐릭터만 나오고 움직이는 씬이면 영상 부정 프롬프트에 붙일 네 발 걷기."""
    who = s.get("cast") or []
    return GAIT_NEGATIVE if who and all(gaits.get(k) == "two" for k in who) and MOVE_WORDS.search(s.get("motion_prompt") or "") else ""


def char_anatomy(proj, k):
    """캐릭터 k의 신체 규칙 (예: 'two rounded paws without human fingers, no tail'). 프로젝트 characters/<k>.anatomy,
    없으면 저장소 캐릭터 meta.json 'anatomy', 없으면 ''."""
    f = proj / "characters" / f"{k}.anatomy"
    if f.exists():
        return f.read_text().strip()
    name = char_name(proj, k)
    return str((_load(LIBRARY / name / "meta.json") or {}).get("anatomy") or "").strip() if name else ""


def set_anatomy(proj, k, text):
    (proj / "characters" / f"{k}.anatomy").write_text((text or "").strip())


def anatomies(proj):
    """{캐릭터 번호: 신체 규칙} (정한 캐릭터만)."""
    return {k: a for k in range(1, len(characters(proj)) + 1) if (a := char_anatomy(proj, k))}


def anatomy_text(s, names, anats):
    """신체 규칙이 정해진 등장 캐릭터의 규칙 문장 (사람 손·꼬리 생성 방지)."""
    if not anats or not names:
        return ""
    return " ".join(f"{names[k - 1][:1].upper()}{names[k - 1][1:]} has {a.rstrip('.')}."
                    for k in s.get("cast") or [] if (a := anats.get(k)) and k <= len(names))


def with_gait(proj, chars):
    """기획 LLM에 줄 캐릭터 설명에 걷는 방식·신체 규칙 문장을 붙인다 (프롬프트에 네 발 걸음·사람 손·꼬리를 쓰지 않게)."""
    return [(f, desc + (" " + GAIT_TEXT[g].format(name="It") if (g := char_gait(proj, k)) else "")
             + (" It has " + a.rstrip(".") + "." if (a := char_anatomy(proj, k)) else ""))
            for k, (f, desc) in enumerate(chars, 1)]


LORA_MODEL = "flux3"  # FLUX 3 Image Klein LoRA만 적용 (예전 FLUX.2-4B LoRA는 아키텍처가 달라 호환 불가)


def lib_lora(name):
    """저장소 캐릭터의 현재 모델(FLUX 3) 2D 학습 기록 (없으면 {}): library/<이름>/2d/lora.json.
    예전 FLUX.2-4B 학습(model 표시 없음)이나 3D 학습은 호환되지 않아 쓰지 않는다."""
    info = _load(LIBRARY / name / "2d" / "lora.json") or {}
    return info if info.get("model") == LORA_MODEL else {}


def char_lora(proj, k):
    """캐릭터 k가 현재 모델(FLUX 3) 2D 학습을 마친 저장소 캐릭터면 (LoRA 파일 이름, 트리거 단어), 아니면 None (참조 그림만으로 그린다)."""
    name = char_name(proj, k)
    info = lib_lora(name) if name else {}
    return (info["file"], info["trigger"]) if info.get("state") == "done" else None


def is_shot(s):
    """새 컷의 첫 씬인지. 새 컷은 캐릭터 원본으로 만든 키프레임에서, 나머지는 앞 씬의 마지막 프레임에서 시작한다.
    예전 기획(콘티 없음)은 첫 씬만 새 컷이다."""
    return s.get("shot", s["id"] == 0)


def cast(s, n_chars):
    """씬에 나오는 캐릭터 번호 (1부터). 예전 기획(cast 없음)은 전원. []면 캐릭터 없는 장면 (상황 프롬프트에 이름을 안 쓴 씬)."""
    return s["cast"] if "cast" in s else list(range(1, n_chars + 1))


def mentioned(text, names):
    """text에 영어 이름이 나온 캐릭터 번호, 처음 나온 차례대로 (영역 분할은 이 차례로 왼쪽부터 선다). 아무도 없으면 []."""
    low = (text or "").lower()
    return [k for _, k in sorted((low.find(n.lower()), k) for k, n in enumerate(names, 1) if n.lower() in low)]


def drop_clauses(text, clause):
    """clause(구절 정규식)에 맞는 구절을 지운다. 문장이 통째로 지워져 남는 마침표·쉼표와 그 앞 공백도 정리한다."""
    text = re.sub(r"(^|[.!?])\s*[.,]", r"\1", clause.sub("", text))
    return re.sub(r"\s+([.,])", r"\1", text).strip()


def strip_sides(text):
    """장면 문장에서 좌우·몸 돌림 구절을 지운다 (SIDE_WORDS)."""
    return drop_clauses(text, SIDE_WORDS)


# 캐릭터 설명에 없는데 기획 LLM이 쓰는 몸 부위. 'tail wagging'을 쓰자 꼬리 없는 퐁퐁이에게 꼬리가 생겼다 (S7 6장 모두, 2026-12 시험).
# 퐁퐁이 설명은 'it has no visible tail'이라 낱말만 보면 안 되고, 바로 앞 세 낱말의 부정(no·without·not)을 본다.
# 발(paws) 캐릭터에게 fingers·hands를 쓰면 사람 손가락이 생겨(S04/06/07/16/20) 발 캐릭터만 있을 때는 fingers·hands도 걸러낸다
BODY_PARTS = {"tail": r"tails?", "wings": r"wings?", "horns": r"horns?", "antennae": r"antenna[es]?",
              "fingers": r"fingers?|fingertips?", "hands": r"hands?"}
NEGATION = re.compile(r"\b(?:no|not|without|never|lacks?|lacking)\b", re.I)
PAW_RX = re.compile(r"\bpaws?\b", re.I)
# 팔 모순(팔짱 낀 채 손가락질·팔 들기 → 여분 3번째 팔 생성), 클로즈업 화면 밖 팔 들기(무채색 손 생성)
ARMS_CROSSED = re.compile(r"\b(?:arms?\s+crossed|crossed\s+arms?|folds?\s+(?:its|her|his)\s+arms?|arms?\s+folded)\b", re.I)
ARM_ACTION = re.compile(r"\b(?:point(?:s|ing)?|rais(?:e|es|ing)|lift(?:s|ing)?|wav(?:e|es|ing)|hold(?:s|ing)?|reach(?:es|ing)?)\b", re.I)
RAISE_PAW = re.compile(r"\b(?:rais(?:e|es|ing)|lift(?:s|ing)?|wav(?:e|es|ing))\s+(?:(?:both|one|its|her|his|a|the)\s+){0,2}(?:paws?|hands?|arms?)\b", re.I)


def missing_parts(text, descs):
    """text에 나오는데 등장 캐릭터 설명(descs) 어디에도 있다고 하지 않은 몸 부위 이름들.
    hands·fingers는 모든 등장 캐릭터가 발(paws) 캐릭터이거나 명시적으로 부정(no/without)할 때만 금지 (사람 캐릭터 오탐 방지)."""
    def has(desc, rx):
        return any(not NEGATION.search(" ".join(desc[:mt.start()].split()[-3:])) for mt in re.finditer(rf"\b(?:{rx})\b", desc, re.I))

    def denied(desc, rx):
        return any(NEGATION.search(" ".join(desc[:mt.start()].split()[-3:])) for mt in re.finditer(rf"\b(?:{rx})\b", desc, re.I))

    out = []
    for name, rx in BODY_PARTS.items():
        if not re.search(rf"\b(?:{rx})\b", text, re.I):
            continue
        if name in ("fingers", "hands"):
            if descs and all(not has(d, rx) and (denied(d, rx) or PAW_RX.search(d)) for d in descs):
                out.append(name)
        elif not any(has(d, rx) for d in descs):
            out.append(name)
    return out


def off_cast_names(text, names, who):
    """등장하지 않는 캐릭터 이름이 프롬프트에 섞여 있는지 (유령 캐릭터·여분 팔 방지)."""
    if not names or not who:
        return []
    in_cast = [names[k - 1].lower() for k in who if 1 <= k <= len(names)]
    return [nm for k, nm in enumerate(names, 1)
            if k not in who and not any(nm.lower() in c for c in in_cast) and re.search(rf"\b{re.escape(nm)}\b", text, re.I)]


def scene_prompt_guards(s, out, keys, names):
    """씬 프롬프트의 구조적 결함(팔 모순, 클로즈업 화면 밖 팔 들기, 미등장 캐릭터 언급) → 다시 물을 이유 목록."""
    joined = " ".join(out.get(k, "") for k in keys)
    kf, mo = out.get("keyframe_prompt") or s.get("keyframe_prompt") or "", out.get("motion_prompt", "")
    bad = []
    if len(s.get("cast") or []) == 1 and ARMS_CROSSED.search(joined) and ARM_ACTION.search(joined):
        bad.append("모순된 팔 동작(팔짱+팔 쓰기)")
    if str(s.get("camera", "")).startswith("close-up") and RAISE_PAW.search(mo) and not re.search(r"\b(?:paws?|hands?)\b", kf, re.I):
        bad.append("클로즈업 화면 밖 팔 들기(머리·귀·어깨 동작으로)")
    if extra := off_cast_names(joined, names, s.get("cast")):
        bad.append(f"미등장 캐릭터 언급({', '.join(extra)})")
    return bad


def drop_parts(text, parts):
    """몸 부위(missing_parts) 낱말이 든 구절을 지운다 (다시 물어도 남을 때)."""
    rx = "|".join(BODY_PARTS[p] for p in parts)
    return drop_clauses(text, re.compile(rf",?\s*[^,.]*\b(?:{rx})\b[^,.]*", re.I))


def layout(names, who, positions=None):
    """캐릭터는 늘 번호순으로 화면 왼쪽부터 선다. 컷이 바뀌어도 자리가 같아야 아이가 헷갈리지 않는다 (180도 규칙).
    positions(씬 그래프, who 순서의 left·center·right)가 있으면 자리도 적는다. 혼자면 자리만."""
    if positions and len(positions) == len(who):
        spots = [f"{names[k - 1]} {POSITION_WORDS[pos]}" for k, pos in zip(who, positions)]
        return (f"{spots[0][0].upper()}{spots[0][1:]} of the picture." if len(who) == 1
                else "From left to right: " + ", ".join(spots) + ".")
    return "From left to right: " + ", ".join(names[k - 1] for k in who) + "." if len(who) > 1 else ""


def fix_positions(raw_chars, raw_pos, who):
    """LLM이 준 자리(그 씬 characters 순서의 left·center·right)를 who(번호순) 순서로 맞춘다. 번호가 작은 캐릭터가 더 왼쪽이어야
    하므로, 받은 자리를 왼쪽부터 정렬해 번호순으로 나눠 준다. 같은 자리가 겹치거나 모자라면 기본 배치 (혼자 center, 둘 left·right,
    셋 left·center·right). 넷 이상은 자리 없이 (왼쪽부터 순서만)."""
    if len(who) > len(POSITIONS):
        return None
    got = {k: p for k, p in zip(raw_chars or [], raw_pos or []) if p in POSITIONS}
    spots = sorted((got[k] for k in who if k in got), key=POSITIONS.get)
    if len(spots) == len(who) and len(set(spots)) == len(spots):
        return spots
    return {1: ["center"], 2: ["left", "right"], 3: ["left", "center", "right"]}[len(who)]


def fix_emotions(raw_chars, raw_emotions, who):
    """LLM이 준 표정(그 씬 characters 순서)을 who(번호순) 순서로 맞춘다. 표정을 못 받은 캐릭터는 같은 씬의 다른 캐릭터 표정을
    따른다. 하나도 못 받았으면(예전 콘티) None: 표정 문장을 붙이지 않고 키프레임 프롬프트의 표정을 그대로 쓴다."""
    got = {k: e for k, e in zip(raw_chars or [], raw_emotions or []) if e in EMOTIONS}
    if not got:
        return None
    first = next(iter(got.values()))
    return [got.get(k, first) for k in who]


# 샷 크기만 적으면(Camera: medium shot) 그림 모델이 전신을 그렸다. 화면에 무엇이 들어오고 나가는지 적으니 캐릭터가 조금 커졌지만
# 6장 중 대부분은 아직 발까지 보였다 (2026-12 시험. 배경 판을 50%로 더 가깝게 잘라 넣어도 방을 다시 넓게 그렸다, 학습 그림이 대부분 전신).
# FLUX 3 Klein은 이 문장으로 미디엄 9/9 허리 위를 그려서, 고른 키프레임을 다시 허리 위로 자르던 단계는 지웠다 (FLUX 2 시절엔
# 전신을 그려 잘랐는데, FLUX 3 그림을 또 자르니 1.5~2배 확대돼 얼굴만 남고 손·소품이 잘렸다. 2026-12 시험)
FRAMING = {"medium shot": "framed from the waist up: the head and upper body fill most of the frame, and the legs and feet are out of "
                          "the frame"}


def camera_text(s):
    """씬 그래프의 카메라 → 키프레임 프롬프트 문장 (예전 기획은 없음)."""
    if detail(s):
        return f"Camera: {s['camera']}, only one part of the character's body fills the whole frame."
    frame = FRAMING.get(str(s.get("camera", "")).split(",")[0].strip())
    return f"Camera: {s['camera']}" + (f", {frame}." if frame else ".") if s.get("camera") else ""


def detail(s):
    """부분 클로즈업 씬인지 (캐릭터 몸 한 부분만 화면 가득)."""
    return bool(s) and str(s.get("camera", "")).startswith(DETAIL_SHOT)


def location_text(loc):
    """씬 그래프의 장소 하나 → 배경 문장 "장소, with 소품, 빛, 색감" (키프레임·영역·Animate 프롬프트에 글자 그대로 들어간다).
    예전 콘티(장소가 문장 하나)도 그대로 받는다. 센 빛 표현(bright sunlight, sunny)은 부드러운 말로 (soft_light: 눈부심)."""
    if isinstance(loc, str):
        return soft_light(loc.strip())
    if not isinstance(loc, dict) or not str(loc.get("place", "")).strip():
        return ""  # 장소가 비면 빛·색감만으로는 쓰지 않는다
    props = [str(x).strip().rstrip(".") for x in loc.get("props") or [] if str(x).strip()]
    parts = [str(loc.get("place", "")).strip().rstrip("."),
             "with " + (", ".join(props[:-1]) + " and " + props[-1] if len(props) > 1 else props[0]) if props else "",
             str(loc.get("lighting", "")).strip().rstrip("."), str(loc.get("colors", "")).strip().rstrip(".")]
    return soft_light(", ".join(x for x in parts if x))


def fix_story(raw, n_scenes, n_chars, shot_max, lines, inserts=False, speakers=None):
    """LLM 콘티를 규칙에 맞게 고쳐 (story, 씬별 값 목록)을 돌려준다. 빠진 씬이 있으면 None (다시 요청한다).
    새 컷: 첫 씬, 장소나 등장 캐릭터가 바뀌는 씬, 이어진 씬이 shot_max개가 된 다음 씬 (TALE_SHOT_MAX). 키프레임이 많을수록 컷마다 그림이 튀므로
    LLM에 컷을 맡기지 않는다 (씬이 가사 줄마다 나뉘어 거의 모든 씬을 새 컷으로 불렀다: 응가송 11씬 10컷 → 6컷).
    컷 중간에 캐릭터가 새로 들어오면 영상 모델이 참조 없이 지어내 그리므로 등장 캐릭터가 바뀌면 컷을 나눈다.
    lines: 씬별 내레이션 문장. 1인 컷: 씬마다 한 명(장면 설명에 먼저 나온 캐릭터)만 나와 자기 LoRA만 걸린다 (둘을 함께 그리면
    생김새가 섞였다: 0069044 S07 머리핀·귀 색). inserts면 빈 목록(캐릭터 없는 인서트 컷)도 받는다. 이동·사건 문장(MOVE_KO)이
    시작되는 씬은 새 컷, 자리·시선은 face_off가 정한다. speakers: 씬별 대사 주인(캐릭터 번호 또는 None). 대사 씬은 그 캐릭터로
    정한다 (목소리 주인 = 화면 속 캐릭터. LLM은 주인공 위주로 골라 엄마 대사에도 퐁퐁이를 넣었다)."""
    by_id = {s.get("scene"): s for s in raw.get("scenes", [])}
    if any(i not in by_id for i in range(1, n_scenes + 1)):
        return None
    names = [n.strip() for n in raw.get("characters", []) if n.strip()][:n_chars]
    names += [f"character {k}" for k in range(len(names) + 1, n_chars + 1)]
    locs = [x for x in map(location_text, raw.get("locations", [])) if x] or ["a sunny green meadow with flowers and a blue sky"]
    out, run = [], 0
    for i in range(1, n_scenes + 1):
        s, prev = by_id[i], out[-1] if out else None
        loc = s.get("location") if 1 <= s.get("location", 0) <= len(locs) else prev["location"] if prev else 1
        ks = [k for k in s.get("characters") or [] if 1 <= k <= n_chars]
        uniq_ks = list(dict.fromkeys(ks))
        if speakers and 1 <= (speakers[i - 1] or 0) <= n_chars:  # 동화 대사 씬: 목소리 주인 한 명
            who = [speakers[i - 1]]
        elif inserts and s.get("characters") == []:  # 동화 인서트 컷 (캐릭터 없음)
            who = []
        elif len(uniq_ks) >= 2 and DUO_KO.search(f"{lines[i - 1]} {s.get('description', '')}"):
            who = sorted(uniq_ks[:2])  # 직접 닿는 2인 상호작용 컷(안기·토닥임·손잡기)만 2인 허용
        else:  # 동화: 한 명. 장면 설명에 먼저 나온 캐릭터 (LLM이 번호를 0부터 세어 설명과 다른 캐릭터가 25씬 들어갔다),
            # 이름이 없으면 먼저 적은 번호, 그것도 없으면 앞 씬 캐릭터 (인서트가 꺼져 있으면 빈 목록도 못 받은 것)
            who = mentioned(s.get("description", ""), names)[:1] or ks[:1] or (prev["cast"] if prev and prev["cast"] else [1])
        cam_shot = s.get("camera_shot") if s.get("camera_shot") in CAMERA_SHOTS else "full shot"
        if cam_shot == DETAIL_SHOT and len(who) != 1:  # 부분 클로즈업은 한 캐릭터만 (누구의 어느 부위인지 분명하게)
            cam_shot = "close-up"
        # 이동·사건 문장의 첫 씬 (한 문장이 여러 씬으로 나뉘면 첫 씬만): 앞 컷에 묶였다 (0069044 S28 화장실로 달려갔어요)
        moved = bool(MOVE_KO.search(lines[i - 1])) and (i == 1 or lines[i - 1] != lines[i - 2])
        # 부분 클로즈업으로 들어가거나 나올 때도 새 컷: 이어지는 씬은 앞 씬 키프레임의 구도를 그대로 지킨다 (anchor_text)
        shot = (not prev or loc != prev["location"] or who != prev["cast"] or run >= shot_max
                or (cam_shot == DETAIL_SHOT) != detail(prev) or moved)
        run = 1 if shot else run + 1
        cam_angle = s.get("camera_angle") if s.get("camera_angle") in CAMERA_ANGLES else "eye level"
        out.append({"shot": bool(shot), "location": loc, "cast": who, "description": s.get("description", "").strip(),
                    "emotions": fix_emotions(s.get("characters"), s.get("emotions"), who),
                    "camera": f"{cam_shot}, {cam_angle}",
                    "positions": fix_positions(s.get("characters"), s.get("positions"), who)})
    face_off(out)
    return {"characters": names, "locations": locs, **fix_moves(raw, names)}, out


def face_off(out):
    """동화 1인 컷의 자리 (180도 규칙). 같은 장소에서 바로 앞 1인 컷(없으면 뒤 컷)에 다른 캐릭터가 나오면 대화로 보고,
    번호가 작은 쪽은 왼쪽, 큰 쪽은 오른쪽에 선다. 그 밖은 가운데. 시선(몸 돌림) 문장은 귀 색을 뒤집어 넣지 않는다 (SIDE_WORDS).
    컷 안 씬은 컷 첫 씬과 같은 자리 (컷 첫 그림을 고쳐 그린다). 인서트 컷(캐릭터 없음)은 건너뛰고 그 앞뒤를 잇는다."""
    starts = [i for i, f in enumerate(out) if f["shot"]]
    cuts = [out[a:b] for a, b in zip(starts, starts[1:] + [len(out)])]
    solo = [c for c in cuts if len(c[0]["cast"]) == 1]
    for j, c in enumerate(solo):
        k, loc = c[0]["cast"][0], c[0]["location"]
        # ponytail: 바로 앞(없으면 뒤) 1인 컷 하나만 본다. 셋이 번갈아 나오면 두 명이 같은 쪽에 설 수 있다 (그때는 대화 상대를 콘티에서 받는다)
        mate = next((d[0]["cast"][0] for d in solo[max(j - 1, 0):j] + solo[j + 1:j + 2]
                     if d[0]["location"] == loc and d[0]["cast"][0] != k), None)
        pos = "center" if mate is None else "left" if k < mate else "right"
        for f in c:
            f["positions"] = [pos]


# 어떤 몸에도 있는 부위(몸통·머리)로 하는 느린 동작. 예전 기본값(hops, spins around once)은 모든 씬이 뛰고 도는 원인이 됐다
DEFAULT_MOVES = ["sways gently from side to side", "nods its head slowly", "bobs softly up and down",
                 "tilts its head from side to side"]


def fix_moves(raw, names):
    """캐릭터별 몸동작(3~5개)을 정리한다. 입 동작·빠른 동작·뛰기·돌기는 빼고, 모자라면 기본 동작으로 채운다.
    앞 캐릭터와 똑같은 목록은 기본 동작으로 바꾼다 (응가송: 응가에게 퐁퐁이의 꼬리·귀 동작을 그대로 줬다)."""
    banned = (MOUTH, FAST, SPIN, JUMP)
    got = raw.get("moves") if isinstance(raw.get("moves"), list) else []
    moves, raws = [], []
    for k in range(len(names)):
        mv = [str(x).strip().rstrip(".") for x in (got[k] if k < len(got) and isinstance(got[k], list) else [])
              if str(x).strip() and not any(rx.search(str(x)) for rx in banned)][:5]
        if mv and any(len({x.lower() for x in mv} & r) * 2 > len(mv) for r in raws):  # 앞 캐릭터 목록을 거의 복사함
            mv = []
        raws.append({x.lower() for x in mv})
        moves.append(mv + [x for x in DEFAULT_MOVES if x not in mv][:max(0, 3 - len(mv))])
    return {"moves": moves}


def plan(proj):
    """곡 전체 콘티를 한 번 짜고, 씬마다 영상 프롬프트를 쓴다. 시간 값은 LLM에 출력시키지 않고 코드가 그대로 둔다.
    예전 방식으로 기획이 끝난 프로젝트(콘티 없음)는 그대로 둔다. 화면의 '기획부터 다시'로 새 방식으로 바꾼다."""
    m = _load(proj / "manifest.json")
    scenes = m["scenes"]
    if "story" not in m and all(s.get("motion_prompt") for s in scenes):
        return
    chars = with_gait(proj, characters(proj))  # 설명에 걷는 방식 문장을 붙여 기획 LLM이 네 발 걸음을 쓰지 않게
    scenario = (proj / "scenario.txt").read_text().strip()
    views = lyric_views(scenes, subtitle_lines(proj, m))  # 씬마다 실제로 불리는 가사와 주 가사
    with llm(PLAN_MODEL):
        if "story" not in m:
            _plan_story(m, chars, scenario, views, settings(proj).get("insert_cuts", False))
            _save(proj / "manifest.json", m)
            print(f"콘티: 컷 {sum(s['shot'] for s in scenes)}개, 장소 {len(m['story']['locations'])}개, 표정 "
                  + (", ".join(f"{EMOTIONS[e]['ko']} {n}" for e, n in emotion_counts(scenes).items()) or "없음"), flush=True)
        if "moves" not in m["story"] and any(not s.get("motion_prompt") for s in scenes):
            _plan_moves(m, chars, scenario)  # 몸동작 전에 짠 콘티, 움직임 다시 기획(replan_motion)
            _save(proj / "manifest.json", m)
        for s in scenes:  # 편집기 메모 구간: 메모를 영어 프롬프트로 (구간 씬들을 한 번에)
            if (s.get("memo") or {}).get("id") and not s["memo"].get("planned"):
                _plan_memo(s, m, scenario)
                _save(proj / "manifest.json", m)
        if sync_backgrounds(proj, m, translate=True):  # 배경 목록: 씬 번역보다 먼저 (같은 배경 글은 한 번만 옮긴다)
            _save(proj / "manifest.json", m)
        for s in scenes:
            if needs_plan(s):  # 빠진 프롬프트만 받는다 (이 기능 전에 기획한 이어지는 씬은 시작 장면만)
                _plan_scene(s, m, scenario, views, STYLE, [desc for _, desc in chars])
                _save(proj / "manifest.json", m)
                print(f"기획 {s['id'] + 1}/{len(scenes)}: {s['description']}"
                      + (f" [{emotion_names(s, m['story']['characters'])}]" if s.get("emotions") else ""), flush=True)
            if needs_translate(s):  # 사람이 한국어로 고친 프롬프트
                _translate(s, m)
                _save(proj / "manifest.json", m)
            if needs_cast(s):  # 영역 분할용 캐릭터별 장면 설명. 이 기능 전에 기획한 프로젝트도 여기서 채운다
                _plan_cast(s, m)
                _save(proj / "manifest.json", m)
        if needs_fx(m):
            _plan_fx(m, scenario)
            _save(proj / "manifest.json", m)
            print(f"화면 그래픽: 글자 {sum(bool(s['overlay_text']) for s in scenes)}개, "
                  f"효과 {sum(s['effect'] != 'none' for s in scenes)}개, "
                  f"전환 {sum(s['transition'] != 'cut' for s in scenes)}개", flush=True)
    sync_bgm_segments(proj, m)
    if attach_auto_sfx(proj, m):
        _save(proj / "manifest.json", m)


def _ask(prompt, schema, num_ctx):
    resp = ollama.chat(
        model=PLAN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=schema,
        options={"num_ctx": num_ctx, "num_predict": -1, "temperature": 0.7},
        think=False,
        keep_alive=LLM_KEEP_ALIVE,
    )
    return json.loads(resp.message.content)


MOVES_PROMPT = """너는 유아(만 1~5세)용 동화 2D 애니메이션 안무가다. 캐릭터마다 할 수 있는 쉬운 몸동작을 정한다.

시나리오
{scenario}

캐릭터 (영어 이름: 설명)
{characters}

- moves: 캐릭터마다(같은 순서로 {n}개) 쉬운 몸동작 3~5개, 영어 짧은 구절. 캐릭터 설명에 있는 몸 부위마다 하나씩, 아이가 앉아서도
  따라 할 수 있는 느리고 큰 동작 (꼬리를 살랑살랑 흔들기, 귀를 까딱이기, 두 손을 번갈아 들기, 고개를 끄덕이기 같은 것).
  뛰기·빙글 돌기는 넣지 않는다. 팔이 없는 캐릭터에게 arms, hands를 쓰지 않는다. 노래·말하기처럼 입을 움직이는 동작은 쓰지 않는다."""


def emotion_counts(scenes):
    """콘티가 고른 표정별 씬 수 (로그·화면용, 많은 순). 한 가지 표정만 나왔는지 본다."""
    count = {}
    for s in scenes:
        for e in s.get("emotions") or []:
            if e in EMOTIONS:
                count[e] = count.get(e, 0) + 1
    return dict(sorted(count.items(), key=lambda kv: -kv[1]))


def _plan_moves(m, chars, scenario):
    """몸동작이 없는 콘티(이 기능 전에 짠 것, 움직임 다시 기획)에 채운다."""
    names = m["story"]["characters"]
    prompt = MOVES_PROMPT.format(scenario=scenario, n=len(names),
                                 characters="\n".join(f"{n}: {d}" for n, (_, d) in zip(names, chars)))
    schema = {"type": "object", "properties": {"moves": STORY_SCHEMA["properties"]["moves"]}, "required": ["moves"]}
    try:
        raw = _ask(prompt, schema, 4096)
    except ValueError:
        raw = {}
    m["story"].update(fix_moves(raw, names))


def replan_motion(proj):
    """움직임만 다시 기획한다 (가사가 말하는 주 동작 하나를 천천히: MOTION_FIELD). 콘티(장면·표정)와 새 컷의 첫 장면 키프레임은
    그대로 두고, 움직임 프롬프트와 이어지는 씬의 시작 장면(키프레임)·모든 영상을 지운다. 몸동작도 다시 받는다 (예전 콘티의
    hops·spins가 다시 섞이지 않게). 메모로 다시 만든 구간도 메모로 다시 쓴다. 다음 실행이 기획부터 이어 한다.
    표정까지 바꾸려면 콘티부터 다시 짜야 한다 (invalidate의 plan): 표정은 콘티가 정하고 키프레임이 그린다."""
    m = _load(proj / "manifest.json")
    m.get("story", {}).pop("moves", None)
    for s in m["scenes"]:
        for k in ("motion_prompt", "motion_prompt_ko", "pace"):
            s.pop(k, None)
        if (s.get("memo") or {}).get("planned"):
            s["memo"]["planned"] = False
        if is_shot(s):
            if scene_dir(proj, s["id"]).exists():
                _clear(proj, s["id"])  # 키프레임과 그 후보 기록은 남긴다
        else:
            for k in ("keyframe_prompt", "keyframe_prompt_ko"):
                s.pop(k, None)
            shutil.rmtree(scene_dir(proj, s["id"]), ignore_errors=True)
    _save(proj / "manifest.json", m)
    drop_videos(proj)


def _plan_story(m, chars, scenario, views=None, inserts=False):
    """동화 전체 콘티를 받아 m["story"]와 씬마다 새 컷 여부·장소·등장 캐릭터·장면 설명(주 동작)·표정·배경·배치를 넣는다.
    views: 씬별 내레이션 (lyric_views). 없으면 씬에 적힌 문장 그대로. inserts: 인서트 컷 허용 (settings.json "insert_cuts")."""
    scenes = m["scenes"]
    views = views or lyric_views(scenes, [])

    def tale_line(s):  # 5. 2.6초: 트리케라톱스는 뿔로 커다란 공을 굴려 주었어요. [1/2]
        part = s.get("part") or [1, 1]
        hint = emotion_hint(s.get("lyrics"))
        return (f"{s['id'] + 1}. {s['end'] - s['start']:.1f}초: {s.get('lyrics') or '(내레이션 없음)'}"
                + (f" [{part[0]}/{part[1]}]" if part[1] > 1 else "") + (f" (대사: {s['speaker']}번 캐릭터)" if s.get("speaker") else "")
                + (f" → 표정 힌트: {hint}" if hint else ""))

    prompt = TALE_STORY_PROMPT.format(
        scenario=scenario,
        total=len(scenes),
        n_chars=len(chars),
        characters="\n".join(f"{k}. {desc}" for k, (_, desc) in enumerate(chars, 1)),
        scene_list="\n".join(map(tale_line, scenes)),
        emotions="\n".join(f"    {e}({v['ko']}): {v['when']}" for e, v in EMOTIONS.items()),
        inserts=TALE_INSERT if inserts else "",
    )
    lines = [s.get("lyrics") or "" for s in scenes]  # 1인 컷 (fix_story)
    speakers = [s.get("speaker") for s in scenes]
    # 빠진 씬·깨진 JSON이면 다시, 장면 설명에 입 동작·정지·돌기가 있으면 어느 씬인지 알려 주며 다시 (3번까지). 끝내 남으면 가장 적은 답
    best, ask = None, prompt
    for t in range(3):
        try:
            fixed = fix_story(_ask(ask, STORY_SCHEMA, 16384), len(scenes), len(chars), TALE_SHOT_MAX, lines, inserts, speakers)
        except ValueError:  # 출력이 잘려 JSON이 깨진 경우
            fixed = None
        if not fixed:
            print("콘티에 빠진 씬이 있어 다시 요청합니다", flush=True)
            continue
        bad = story_problems(fixed[1], views)
        if best is None or len(bad) < len(best[1]):
            best = fixed, bad
        if not bad:
            break
        print("콘티 장면 설명에 금지 표현이 있어 " + ("다시 요청합니다" if t < 2 else "가장 적은 답을 씁니다")
              + f": {', '.join(bad[:8])}" + (f" 외 {len(bad) - 8}씬" if len(bad) > 8 else ""), flush=True)
        ask = prompt + STORY_RETRY.format(bad=", ".join(bad))
    if best is None:
        raise RuntimeError("기획 LLM이 3번 모두 콘티를 끝까지 쓰지 못했습니다. 다시 실행하세요.")
    fixed = best[0]
    story, per_scene = fixed
    m["story"] = story
    for s, f in zip(scenes, per_scene):
        for k in ("keyframe_prompt", "keyframe_cast", "spots", "motion_prompt", "pace"):  # 콘티가 바뀌었으니 프롬프트는 새로 쓴다
            s.pop(k, None)
        s.update(f, background=story["locations"][f["location"] - 1],
                 layout=layout(story["characters"], f["cast"], f["positions"]))
        if s.get("static") is not True:  # 사람이 편집기에서 고른 정지 컷(True)은 그대로 둔다
            if auto_flipbook(s):
                s["static"] = "flipbook"
            elif auto_still(f, per_scene[s["id"] - 1] if s["id"] else None):
                s["static"] = "auto"
            else:
                s.pop("static", None)


def _plan_scene(s, m, scenario, views=None, style=STYLE, descs=None):
    """한 씬의 키프레임 프롬프트(새 컷만)·움직임 프롬프트를 받아 s에 넣는다. views: 씬별 내레이션 (lyric_views).
    descs: 캐릭터 설명 (번호순). 주면 설명에 없는 몸 부위(missing_parts)를 다시 묻고, 그래도 남으면 그 구절을 지운다."""
    scenes, names = m["scenes"], m["story"]["characters"]
    views = views or lyric_views(scenes, [])
    view = views[s["id"]]
    shot, dur = s["shot"], s["end"] - s["start"]
    outline = "\n".join(
        f"{t['id'] + 1}. {'[새 컷] ' if t['shot'] else ''}장소{t['location']} · "
        f"{', '.join(names[k - 1] for k in t['cast'])} · {t['description']}"
        for t in scenes
    )
    anchor = ANCHORS and not shot  # 이어지는 씬도 자기 키프레임(시작 장면)을 받는다 (FLF)
    start = ("컷의 첫 장면(키프레임)에서 시작한다." if shot else "이 씬의 시작 장면(keyframe_prompt)에서 시작한다." if anchor
             else "앞 씬의 마지막 장면에서 끊김 없이 이어진다.")
    # 이미 있는 값은 다시 받지 않는다 (예전 기획에 이어지는 씬의 시작 장면만 채울 때 움직임은 그대로 둔다)
    keys = [k for k in (["keyframe_prompt"] if shot or anchor else []) + ["motion_prompt"] if not s.get(k)]
    face = FACE_FIELD[bool(expression_text(s, names))]
    kf_field, an_field, mo_field = TALE_KEYFRAME_FIELD, TALE_ANCHOR_FIELD, TALE_MOTION_FIELD
    fields = ([(kf_field if shot else an_field).format(face=face, style=style)] if "keyframe_prompt" in keys else []) + (
        [DETAIL_FIELD.format(name=names[s["cast"][0] - 1])] if "keyframe_prompt" in keys and detail(s) else []) + (
        [mo_field.format(dur=dur, start=start)] if "motion_prompt" in keys else [])
    prompt = TALE_SCENE_PROMPT.format(
        scenario=scenario,
        outline=outline,
        n=s["id"] + 1,
        total=len(scenes),
        dur=dur,
        link="새 컷의 첫 씬" if shot else "앞 씬에서 이어지는 씬",
        scene_lyrics=view["text"] or "(간주, 가사 없음)",
        description=s["description"] + (f" (이 설명의 {', '.join(bad)} 표현은 따르지 말고, 가사가 말하는 몸동작을 천천히 하는 것으로 "
                                         "바꿔 쓴다)" if (bad := [k for k, _ in desc_found(s["description"], view["text"])]) else ""),
        emotions=emotion_names(s, names) or "-",
        background=s["background"],
        cast=", ".join(names[k - 1] + (f" ({pos})" if pos else "") for k, pos in
                       zip(s["cast"], s.get("positions") or [None] * len(s["cast"]))),
        camera=s.get("camera") or "-",
        moves=moves_text(m, s["cast"]) or "-",
        prev="없음 (새 컷)" if shot else scenes[s["id"] - 1].get("motion_prompt", "-"),
        fields="\n".join(fields),
    )
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in keys}, "required": keys}
    ask, lyric = prompt, f"{view['text']} {s['description']}"
    for t in range(PLAN_TRIES):
        out = _ask(ask, schema, 8192)
        if "motion_prompt" in out:  # 카메라는 고정이라 LLM이 쓴 카메라 문장은 지운다 (지우고 남는 게 없으면 그대로 둔다)
            out["motion_prompt"] = CAMERA_SENT.sub("", out["motion_prompt"]).strip() or out["motion_prompt"]
        if "keyframe_prompt" in out:
            out["keyframe_prompt"] = strip_sides(out["keyframe_prompt"])
        parts = missing_parts(" ".join(out.get(k, "") for k in keys), [descs[k - 1] for k in s["cast"]]) if descs and s.get("cast") else []
        guards = scene_prompt_guards(s, out, keys, names)
        why = ", ".join(x for x in (prompt_problems([out.get(k, "") for k in keys], out.get("motion_prompt", ""), lyric, True),
                                    f"캐릭터 설명에 없는 몸 부위({', '.join(parts)})" if parts else "", *guards) if x)
        if not why:
            break
        print(f"씬 {s['id'] + 1} 프롬프트에 {why}이 있어 "
              + ("다시 요청합니다" if t + 1 < PLAN_TRIES else f"{PLAN_TRIES}번 모두 남아 그대로 씁니다 (없는 몸 부위 구절은 지웁니다). 확인하세요"),
              flush=True)
        ask = prompt + RETRY_NOTE.format(why=why)
    if parts:
        out = {k: drop_parts(v, parts) if k in keys else v for k, v in out.items()}
    if "motion_prompt" in out:
        out["motion_prompt"] = soften(out["motion_prompt"])  # 다시 물어도 남은 빠른 말
    s.update({k: unquote(v) for k, v in out.items()})
    if "motion_prompt" in out:
        # 이 규칙으로 쓴 움직임이라는 표시: 영상 프롬프트에 표정·빠르기·고정 카메라 문장을 붙인다 (motion_text)
        s["pace"] = "동화"


# 정지 동작: 움직임 프롬프트에 이것만 쓰면 영상에서 캐릭터가 4초 내내 가만히 있다. 나오면 다시 요청한다 (_plan_scene, _plan_memo)
STATIC = re.compile(r"\b(?:stands?\s+still|standing\s+still|stays?\s+still|remains?\s+still|sits?\s+still|motionless|stationary|"
                    r"(?:remains?|stays?)\s+in\s+(?:this|that|the\s+same)\s+position|"
                    r"freez(?:e|es|ing)|frozen|paus(?:e|es|ing)|wait(?:s|ing)?|idl(?:e|es|ing)|rest(?:s|ing)?|"
                    r"star(?:e|es|ing)|gaz(?:e|es|ing)|look(?:s|ing)?\s+around|watch(?:es|ing)?|observ(?:e|es|ing))\b", re.I)


def moves_text(m, cast):
    """씬에 나오는 캐릭터들의 대표 동작 (기획 프롬프트용)."""
    story = m.get("story", {})
    names, moves = story.get("characters") or [], story.get("moves") or []
    return "; ".join(f"{names[k - 1]}: {', '.join(moves[k - 1])}" for k in cast if k <= len(names) and k <= len(moves))


CAST_PROMPT = """어린이 애니메이션 한 장면을, 캐릭터를 한 명씩 따로 그려 배경 위에 붙이려고 캐릭터별로 나눈다.

장면 프롬프트: {prompt}
배경: {background}
등장 캐릭터: {cast}

- cast: 위 캐릭터마다 하나씩, 같은 순서로 {n}개
  - text: 그 캐릭터 혼자의 동작·표정·자세를 영어 한 문장으로, 그 캐릭터 이름으로 시작한다.
    다른 캐릭터 이름은 넣지 않는다 (예: 서로 손을 잡는다 → 옆을 보며 손을 내민다).
    색·옷 같은 생김새와 배경, 화면 속 자리는 쓰지 않는다. 입을 움직이는 동작(노래·말·웃음)과 따옴표 대사는 쓰지 않는다.
  - x: 그 캐릭터 몸 가운데의 화면 가로 자리, 0(왼쪽 끝)~1(오른쪽 끝). 장면 프롬프트가 말한 자리(화면 왼쪽·가운데·오른쪽,
    무엇의 왼쪽·오른쪽)를 그대로 따른다. 배경 속 물건 기준이면 배경 설명에서 그 물건 자리를 보고 정한다.
    자리를 말하지 않았으면 서로 겹치지 않게 고르게 둔다."""


MEMO_PROMPT = """너는 유아용 동화 2D 애니메이션 연출가다. 완성 영상을 본 사람이 아래 구간을 고쳐 달라고 메모를 남겼다.
메모대로 이 구간의 이미지·영상 프롬프트를 다시 쓴다.

시나리오
{scenario}

고칠 구간: 씬 {n}개, {dur:.1f}초
가사: {lyrics}
지금 장면: {description}
지금 배경: {background}
지금 첫 장면 프롬프트: {keyframe}
등장 캐릭터 (화면 왼쪽부터): {cast}
메모 방식: {mode}
메모: {memo}
캐릭터가 할 수 있는 몸동작 (참고): {moves}

필드
- background: 메모가 장소·배경을 바꾸면 새 배경 한 문장, 영어 (장소, 빛, 색감, 늘 있는 물건). 바꾸지 않으면 빈 문자열.
- scenes: 씬마다 하나씩 {n}개, 시간 순서대로.
  - keyframe_prompt: 영어. 첫 씬은 {first}
    다음 씬부터는 그 씬이 시작할 때의 모습(앞 씬 움직임이 끝난 뒤, 같은 장소·구도에서 자세가 한눈에 다르게. 천천히 한 동작으로
    닿을 만큼만 달라지게). 표정은 메모가 말하면 그대로, 아니면 가사·장면에 맞는 표정을 눈·눈썹·볼 모양으로 쓴다.
  - motion_prompt: 영어. 그 씬({each:.0f}초쯤) 동안 캐릭터가 하는 주 동작 하나를 처음부터 끝까지 이어 간다 (작은 곁동작은 하나까지만).
    유아가 보고 따라 할 수 있게 느리고 또렷하게 쓰고 카메라는 움직이지 않는다. 메모가 빠르기나 카메라 움직임을 말하면 메모대로 쓴다.
    가만히 서 있기·바라보기·둘러보기·기다리기 같은 정지 동작은 쓰지 않는다. 컷·장면 전환·새 인물 등장은 넣지 않는다.

조건
- 메모에 쓴 것을 빠짐없이 반영하고, 메모에 없는 것은 지금 장면대로 둔다.
- 캐릭터는 위 영어 이름으로만 부르고 색·옷 같은 생김새는 쓰지 않는다. 등장 캐릭터 말고 다른 인물·동물은 넣지 않는다.
- 대사·가사·글자를 따옴표로 넣지 않는다. 노래·말하기·웃기처럼 입을 움직이는 동작과 입·입술은 쓰지 않는다.
- 동작은 캐릭터 몸에 있는 부위로만 한다 (팔이 없는 캐릭터에게 arms, hands를 쓰지 않는다). 아이에게 무섭거나 위험한 장면은 넣지 않는다."""
MEMO_FIRST = {
    "edit": "지금 화면을 메모대로 고쳐 그리는 지시 (예: Change the background to a starry night sky; the puppy now sits on a rock). "
            "바꿀 것만 쓴다.",
    "new": "메모대로 새로 그릴 첫 장면 (배경 속 캐릭터, 동작·표정, 구도).",
}


def _plan_memo(s, m, scenario):
    """편집기 메모 구간(s부터 같은 memo_id인 씬들)의 키프레임·움직임 프롬프트를 메모로 다시 쓴다. 메모가 배경을 바꾸면
    구간 씬의 배경 문장도 바꾼다. 입 동작이 나오면 다시 묻고, 끝내 형식이 틀리면 메모 원문을 그대로 쓴다 (한국어면 번역 단계가 옮긴다)."""
    memo, scenes, names = s["memo"], m["scenes"], m.get("story", {}).get("characters") or []
    group = [t for t in scenes if t.get("memo_id") == memo["id"]]
    n, dur = len(group), group[-1]["end"] - group[0]["start"]
    prompt = MEMO_PROMPT.format(
        scenario=scenario, n=n, dur=dur, each=dur / n, lyrics=" / ".join(t["lyrics"] for t in group if t.get("lyrics")) or "(간주)",
        description=memo.get("description") or "-", background=s.get("background") or "-",
        keyframe=memo.get("keyframe") or "-", cast=", ".join(names[k - 1] for k in s.get("cast", []) if k <= len(names)) or "-",
        mode="지금 화면 고치기" if memo["mode"] == "edit" else "새 장면 그리기", first=MEMO_FIRST[memo["mode"]],
        memo=memo["text"] + (" (배경·장소는 지금 그대로 둔다)" if memo.get("keep_bg") else ""),
        moves=moves_text(m, s.get("cast", [])) or "-")
    schema = {"type": "object", "properties": {
        "background": {"type": "string"},
        "scenes": {"type": "array", "items": {"type": "object", "properties": {
            "keyframe_prompt": {"type": "string"}, "motion_prompt": {"type": "string"}},
            "required": ["keyframe_prompt", "motion_prompt"]}}}, "required": ["background", "scenes"]}
    out, ask = None, prompt
    for t in range(PLAN_TRIES):
        try:
            got = _ask(ask, schema, 8192)
        except ValueError:
            continue
        got_scenes = got.get("scenes") or []
        if len(got_scenes) != n or not all(x.get("keyframe_prompt", "").strip() and x.get("motion_prompt", "").strip()
                                           for x in got_scenes):
            continue
        out = got
        if not (why := prompt_problems([x["keyframe_prompt"] + " " + x["motion_prompt"] for x in got_scenes],
                                       " ".join(x["motion_prompt"] for x in got_scenes))):
            break
        ask = prompt + RETRY_NOTE.format(why=why)
    for i, t in enumerate(group):
        # 메모가 장면을 바꾸므로 콘티의 표정과 자동 기획 표시는 지운다 (영상 프롬프트에 빠르기·표정 문장을 붙이지 않고 메모대로)
        for k in ("emotions", "pace", "keyframe_cast", "spots"):  # 캐릭터별 문장·자리도 새 프롬프트로 다시 받는다
            t.pop(k, None)
        if out:
            t["keyframe_prompt"] = unquote(out["scenes"][i]["keyframe_prompt"].strip())
            t["motion_prompt"] = unquote(out["scenes"][i]["motion_prompt"].strip())
            if (bg := out.get("background", "").strip()) and not memo.get("keep_bg"):
                t["background"] = bg
                t.pop("bg", None)  # 새 배경 글: 기획 단계가 배경 목록에 넣는다 (sync_backgrounds)
        else:  # 메모 원문 그대로 (번역 단계가 영어로 옮긴다)
            t["keyframe_prompt"], t["motion_prompt"] = memo["text"], memo["text"]
            print(f"씬 {t['id'] + 1}: 메모를 프롬프트로 바꾸지 못해 메모 원문을 그대로 씁니다", flush=True)
        t["description"] = f"(메모) {memo['text']}"
    memo["planned"] = True
    print(f"메모 반영 씬 {group[0]['id'] + 1}~{group[-1]['id'] + 1}: {memo['text']}", flush=True)


HANGUL = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
TRANSLATE_PROMPT = """어린이 애니메이션의 {kind} 프롬프트를 사람이 한국어로 고쳐 썼다. 이미지·영상 모델은 영어를 가장 잘 알아들으므로 영어로 옮긴다.

고친 프롬프트: {text}
등장 캐릭터 영어 이름: {cast}

- prompt: 영어로 옮긴 프롬프트. 뜻을 더하거나 빼지 않는다. 이미 영어인 부분은 그대로 둔다.
  캐릭터는 위 영어 이름으로 부른다 (예: 병아리 → the chick). 고친 프롬프트에 없는 캐릭터 이름이나 생김새 설명은 덧붙이지 않는다.
  따옴표 대사는 넣지 않는다."""
TRANSLATE_KINDS = {"keyframe_prompt": "장면 이미지(키프레임)", "motion_prompt": "영상 움직임", "background": "배경 장소"}


def needs_translate(s):
    """사람이 한국어로 고친 프롬프트가 있는지."""
    return any(HANGUL.search(s.get(k) or "") for k in TRANSLATE_KINDS)


def _translate(s, m):
    """한국어가 섞인 프롬프트를 영어로 옮긴다. 고친 원문은 <필드>_ko에 남긴다 (화면에 보여 준다).
    캐릭터 설명은 넘기지 않는다: 넘기면 LLM이 설명(흰 배경에 정면으로 서서 웃으며 앞발로 별을 든 모습)을 프롬프트에 통째로 붙여
    배경이 흰 칸으로 비고, 줌인·표정·달리기가 묻히고, 다른 동작을 시키면 팔이 하나 더 생겼다."""
    names = m.get("story", {}).get("characters") or []
    cast_text = ", ".join(names[k - 1] for k in s.get("cast", []) if k <= len(names))
    for k, kind in TRANSLATE_KINDS.items():
        if not HANGUL.search(s.get(k) or ""):
            continue
        # 배경에는 캐릭터 이름을 넘기지 않는다: 넘기면 'blue background, the cavity devil'처럼 붙여 배경 그림에 캐릭터가 그려졌다
        if not (out := _to_english(s[k], kind, "" if k == "background" else cast_text)):
            print(f"씬 {s['id'] + 1}: 고친 {kind} 프롬프트를 영어로 옮기지 못해 그대로 씁니다", flush=True)
            continue
        s[f"{k}_ko"], s[k] = s[k], out
        print(f"씬 {s['id'] + 1}: 고친 {kind} 프롬프트를 영어로 옮겼습니다: {out}", flush=True)
        if found := sorted({w.lower() for w in MOUTH.findall(out)}):
            print(f"씬 {s['id'] + 1}: 고친 프롬프트에 입 동작({', '.join(found)})이 있습니다. 얼굴이 무섭게 바뀔 수 있어요", flush=True)


def _to_english(text, kind, cast_text=""):
    """한국어가 섞인 프롬프트 한 덩어리를 영어로. 한국어가 남으면 다시 묻고, 끝내 못 옮기면 ""."""
    schema = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
    out = ""
    for _ in range(PLAN_TRIES):
        out = _ask(TRANSLATE_PROMPT.format(kind=kind, text=text, cast=cast_text or "-"), schema, 4096).get("prompt", "").strip()
        if out and not HANGUL.search(out):
            return out
    return out if out and not HANGUL.search(out) else ""


def needs_anchor(s):
    """이어지는 씬인데 시작 장면(keyframe_prompt)이 없는지 (FLF를 쓰기 전에 기획한 프로젝트)."""
    return ANCHORS and s.get("shot") is False and not s.get("keyframe_prompt")


def needs_plan(s):
    """기획 단계가 이 씬 프롬프트를 (다시) 받아야 하는지: 움직임이 없거나, 시작 장면이 필요한데 없을 때 (이어지는 씬, 또는 배경이
    바뀌어 키프레임 프롬프트를 지운 컷 첫 씬: rebg)."""
    return not s.get("motion_prompt") or needs_anchor(s) or (is_shot(s) and not s.get("keyframe_prompt"))


def needs_cast(s):
    """둘 이상 나오는 새 컷인데 캐릭터별 문장(keyframe_cast)·가로 자리(spots)가 없는지 (따로 그려 붙이기)."""
    n = len(s.get("cast") or [])
    return (is_shot(s) and n > 1 and bool(s.get("keyframe_prompt"))
            and (len(s.get("keyframe_cast") or []) != n or len(s.get("spots") or []) != n))


def _plan_cast(s, m):
    """따로 그려 붙이기용: 키프레임 프롬프트를 등장 캐릭터별 한 문장(keyframe_cast)과 화면 가로 자리(spots, 0~1)로 나눠 받는다.
    자리는 상황 프롬프트에 쓴 대로 (화면 왼쪽, 무엇의 오른쪽). 캐릭터마다 혼자 그리므로 다른 캐릭터 이름이 섞이면 안 된다.
    끝내 못 받으면 한 번에 그린다."""
    names = [m["story"]["characters"][k - 1] for k in s["cast"]]
    prompt = CAST_PROMPT.format(prompt=s["keyframe_prompt"], background=s.get("background") or "-", cast=", ".join(names),
                                n=len(names))
    item = {"type": "object", "properties": {"text": {"type": "string"}, "x": {"type": "number"}}, "required": ["text", "x"]}
    schema = {"type": "object", "properties": {"cast": {"type": "array", "items": item}}, "required": ["cast"]}
    for _ in range(PLAN_TRIES):
        got = [c for c in _ask(prompt, schema, 4096).get("cast", []) if isinstance(c, dict)]
        out = [str(c.get("text", "")).strip() for c in got]
        xs = [c.get("x") for c in got]
        if len(out) != len(names) or not all(out) or not all(isinstance(x, (int, float)) for x in xs):
            continue
        # 다른 캐릭터 이름은 그 캐릭터가 선 쪽으로 바꾼다 (혼자 그리는 그림에 이름이 있으면 그 캐릭터까지 그린다). 건네주기처럼
        # 서로를 향한 동작은 LLM이 이름을 빼지 못해 세 번 다 거절됐다 (충치 괴물과 칫솔 용사 씬 20: 엄마가 퐁퐁이에게 칫솔을 건넨다)
        for i in range(len(out)):
            for j, n in enumerate(names):
                if j != i:
                    out[i] = re.sub(re.escape(n), "the left side" if xs[j] < xs[i] else "the right side", out[i], flags=re.I)
        if not any(MOUTH.search(x) for x in out):
            s["keyframe_cast"], s["spots"] = out, [round(min(max(float(x), 0.08), 0.92), 3) for x in xs]
            return
    print(f"씬 {s['id'] + 1}: 캐릭터별 장면 설명을 받지 못해 따로 그려 붙이지 않고 한 번에 그립니다", flush=True)


# 화면 위에 얹는 그래픽 (overlays.py). 콘티 전체를 보고 정해야 아껴 쓴다 (씬마다 따로 물으면 거의 모든 씬에 넣었다).
# 화면 글자는 기본으로 넣지 않는다 (사용자 요청, 2026-11). 필요하면 편집기 '화면 그래픽' 탭이나 메모로 사람이 넣는다
FX_SCHEMA = {
    "type": "object",
    "properties": {"scenes": {"type": "array", "items": {
        "type": "object",
        "properties": {"scene": {"type": "integer"},
                       "transition": {"type": "string", "enum": list(overlays.TRANSITIONS)}},
        "required": ["scene", "transition"],
    }}},
    "required": ["scenes"],
}

FX_PROMPT = """너는 유아용 2D 애니메이션 편집자다. 콘티가 정해졌고, 컷이 바뀔 때의 전환을 정한다.

시나리오
{scenario}

씬 (번호. [새 컷] 길이 · 가사 · 장면)
{outline}

필드: scenes — 씬마다 하나씩, 1번부터 {total}번까지 빠짐없이.
- scene: 씬 번호
- transition: [새 컷]으로 시작하는 씬에 들어올 때의 전환. 대부분 cut(바로 바뀜). 장소가 바뀔 때 cloud(구름 펑),
  시간이 흐르거나 분위기가 바뀔 때 flash(흰 빛)나 rainbow(무지개 쓸기), 이야기가 끝날 때 iris(동그랗게 닫힘).
  잔잔한 대목에서 부드럽게 넘어갈 때 fade(겹쳐 바뀜), 밤이 되거나 잠들 때·한 이야기가 끝나고 새 이야기가 시작될 때
  fadeblack(까맣게 사라졌다 나타남). 옆 장소로 가거나 다음 친구·다음 차례로 넘어갈 때 push_left(왼쪽으로 밀어내기:
  앞 장면이 왼쪽으로 밀려나고 새 장면이 오른쪽에서 들어온다)나 push_right, 하늘로 올라갈 때 push_down(새 장면이 위에서
  내려온다), 물속·땅속으로 내려갈 때 push_up(새 장면이 아래에서 올라온다).
  [새 컷]이 아닌 씬과 1번 씬은 cut."""


def needs_fx(m):
    """화면 글자·효과·전환을 아직 안 정했는지 (콘티가 있는 프로젝트만. 이 기능 전에 기획한 프로젝트도 여기서 채운다)."""
    return "story" in m and any("effect" not in s for s in m["scenes"])


def fix_fx(raw, scenes):
    """LLM이 정한 전환을 규칙에 맞게: 정해진 값만, 새 컷의 첫 씬에만 (1번 씬 제외). 화면 글자와 효과(하트·느낌표·별·반짝이 등)는
    비운다: 자동으로 넣으면 장면과 상관없이 떠다녀서 사람이 편집 화면(화면 그래픽)에서 넣는다. 빠진 씬은 없음으로 둔다."""
    by_id = {x.get("scene"): x for x in (raw or {}).get("scenes", []) if isinstance(x, dict)}
    out = []
    for s in scenes:
        x = by_id.get(s["id"] + 1, {})
        trans = x.get("transition") if x.get("transition") in overlays.TRANSITIONS else "cut"
        out.append({"overlay_text": "", "effect": "none",
                    "transition": trans if is_shot(s) and s["id"] > 0 else "cut"})
    return out


def _plan_fx(m, scenario):
    scenes = m["scenes"]
    outline = "\n".join(f"{s['id'] + 1}. {'[새 컷] ' if is_shot(s) else ''}{s['end'] - s['start']:.1f}초 · "
                        f"{s['lyrics'] or '(간주)'} · {s.get('description', '')}" for s in scenes)
    prompt = FX_PROMPT.format(scenario=scenario, outline=outline, total=len(scenes))
    try:
        raw = _ask(prompt, FX_SCHEMA, 8192)
    except ValueError:  # 출력이 잘려 JSON이 깨진 경우: 그래픽 없이
        raw = None
    for s, fx in zip(scenes, fix_fx(raw, scenes)):
        s.update(fx)


_vlm_cache = []


def vlm_model():
    """검수에 쓸 VLM: 큰 모델(VLM_MODEL)을 받아 두었으면 그것, 아니면 8B(VLM_FALLBACK). Ollama에 물어 한 번만 정한다."""
    if not _vlm_cache:
        try:
            have = {m.model for m in ollama.list().models}
        except Exception:
            have = set()
        _vlm_cache.append(VLM_MODEL if VLM_MODEL in have or VLM_FALLBACK not in have else VLM_FALLBACK)
    return _vlm_cache[0]


@contextmanager
def llm(model):
    """LLM을 쓰는 구간. 정상 종료든 에러든 중지(SIGTERM)든 빠져나가면 반드시 모델을 내린다."""
    try:
        yield
    finally:
        unload(model)


def unload(model):
    """Ollama는 모델을 별도 프로세스(llama-server)에 올려 둔다. 내리면 그 프로세스가 끝나 메모리가 풀린다.
    실제로 내려갈 때까지 기다린다: 바로 다음 단계(ComfyUI)가 그 메모리를 쓴다.
    올라가 있지 않은 모델은 건드리지 않는다 (내리라는 호출만으로도 모델이 한 번 올라간다)."""
    for _ in range(60):
        if model not in [m.model for m in ollama.ps().models]:
            return
        ollama.generate(model=model, keep_alive=0)
        time.sleep(0.5)
    raise RuntimeError(f"Ollama 모델 {model}이(가) 30초 안에 내려가지 않았습니다. Ollama를 재시작하세요.")


# ── ComfyUI ──────────────────────────────────────────────────────


def _fill(node, values):
    """워크플로 JSON의 {{PROMPT}} 같은 자리표시자를 채운다. 값 전체가 자리표시자면 숫자도 그대로 넣는다."""
    if isinstance(node, dict):
        return {k: _fill(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [_fill(v, values) for v in node]
    if isinstance(node, str):
        if node in values:
            return values[node]
        for k, v in values.items():
            node = node.replace(k, str(v))
    return node


def _users(wf, k):
    """노드 k의 출력을 입력으로 쓰는 노드들."""
    return [j for j, v in wf.items() if any(isinstance(x, list) and x[:1] == [k] for x in v["inputs"].values())]


def _ref_branch(wf):
    """{{IMAGE}}를 읽는 노드, 그 노드부터 ReferenceMultiLatent 앞까지 노드들, 그 ReferenceMultiLatent 노드."""
    load = next(k for k, v in wf.items() if v["inputs"].get("image") == "{{IMAGE}}")
    branch, refs, todo = [], [], [load]
    while todo:
        k = todo.pop()
        branch.append(k)
        for j in _users(wf, k):
            if wf[j]["class_type"] == "ReferenceMultiLatent":
                if j not in refs:
                    refs.append(j)
            elif j not in branch and j not in todo:
                todo.append(j)
    return load, branch, refs


def _new_ids(wf):
    return (str(i) for i in itertools.count(max((int(k) for k in wf if k.isdigit()), default=0) + 1))


def _clone(src, dst, nodes, ids, load, image):
    """src의 nodes(불러오기~인코딩)를 새 번호로 dst에 복제하고, 불러오기 노드가 image를 읽게 한다. → {옛 번호: 새 번호}"""
    new = {k: next(ids) for k in nodes}
    for k in nodes:
        node = json.loads(json.dumps(src[k]))
        node["inputs"] = {a: [new[x[0]], x[1]] if isinstance(x, list) and x[0] in new else x for a, x in node["inputs"].items()}
        if k == load:
            node["inputs"]["image"] = image
        dst[new[k]] = node
    return new


def _add_refs(wf, n):
    """참조 이미지를 n장 받게 워크플로를 바꾼다 (FLUX 3 다중 참조: ReferenceMultiLatent의 images.image0, image1…에 연결).
    n=0이면 LoadImage~ReferenceMultiLatent를 빼고 긍정·부정 조건을 바로 샘플러에 잇는다."""
    load, branch, refs = _ref_branch(wf)
    r = refs[0]
    if n == 0:
        pos, neg = wf[r]["inputs"]["positive"], wf[r]["inputs"].get("negative") or wf[r]["inputs"]["positive"]
        for j in _users(wf, r):
            wf[j]["inputs"] = {a: (pos if x[1] == 0 else neg) if isinstance(x, list) and x[0] == r else x
                               for a, x in wf[j]["inputs"].items()}
        for k in branch + refs:
            del wf[k]
        return wf
    src, out = wf[r]["inputs"]["images.image0"]
    ids = _new_ids(wf)
    for i in range(2, n + 1):
        new = _clone(wf, wf, branch, ids, load, f"{{{{IMAGE{i}}}}}")
        wf[r]["inputs"][f"images.image{i - 1}"] = [new[src], out]
    return wf


def _add_loras(wf, loras):
    """모델을 불러오는 노드 바로 뒤에 LoRA를 이어 붙인다. loras: [(LoRA 파일 이름, 세기), ...] (ComfyUI models/loras 안)."""
    loader = next(k for k, v in wf.items() if v["class_type"] in ("UNETLoader", "UnetLoaderGGUF", "CheckpointLoaderSimple"))
    users = _users(wf, loader)
    nid, tail = max((int(k) for k in wf if k.isdigit()), default=0), loader
    for lora, strength in loras:
        nid += 1
        wf[str(nid)] = {"class_type": "LoraLoaderModelOnly",
                        "inputs": {"model": [tail, 0], "lora_name": lora, "strength_model": strength}}
        tail = str(nid)
    for j in users:  # 모델(출력 0)을 쓰던 노드가 마지막 LoRA를 쓰게 한다
        wf[j]["inputs"] = {a: [tail, 0] if x == [loader, 0] else x for a, x in wf[j]["inputs"].items()}
    return wf


def _drop_image(wf, placeholder):
    """선택 입력 그림 없이 돌릴 때: 그 자리표시자를 읽는 LoadImage와, 그 출력을 쓰던 입력(선택 입력이어야 한다)을 지운다."""
    for k in [k for k, v in wf.items() if v["inputs"].get("image") == placeholder]:
        del wf[k]
        for v in wf.values():
            v["inputs"] = {a: x for a, x in v["inputs"].items() if not (isinstance(x, list) and x[:1] == [k])}
    return wf


def _upload(x):
    """PIL 그림은 PNG로, 파일 경로(뼈대 영상 등)는 그대로 ComfyUI input 폴더에 올리고 그 이름을 돌려준다.
    이름은 내용의 해시: 같은 그림(캐릭터 참조 등)은 후보마다 다시 올려도 파일 하나를 덮어쓴다. 시각으로 이름을 지었더니
    input 폴더에 8601장 11GB가 쌓였고 그중 838장만 서로 달랐다."""
    if isinstance(x, Path):
        suffix, data = x.suffix, x.read_bytes()
    else:
        buf = BytesIO()
        x.save(buf, "PNG")
        suffix, data = ".png", buf.getvalue()
    name = f"kidsyt_{hashlib.sha1(data).hexdigest()[:16]}{suffix}"
    return httpx.post(f"{COMFY}/upload/image", files={"image": (name, data)}, data={"overwrite": "true"},
                      timeout=120).raise_for_status().json()["name"]


_nodes = {}


def comfy_has(node, *inputs):
    """ComfyUI에 그 노드가 있는지 (커스텀 노드를 안 깔았거나 ComfyUI가 오래돼 없는 경우를 미리 알아 다른 방법으로 돌린다).
    inputs: 그 노드에 이 입력들도 있는지 (노드를 고친 뒤 ComfyUI를 다시 시작하지 않았으면 예전 입력만 있다)."""
    if node not in _nodes:
        _nodes[node] = httpx.get(f"{COMFY}/object_info/{node}", timeout=30).json().get(node, {})
    info = _nodes[node]
    have = {name for part in info.get("input", {}).values() for name in part}
    return bool(info) and all(i in have for i in inputs)


def comfy(workflow, images, out, loras=(), files=None, also=(), **values):
    """images(PIL 한 장 또는 목록)를 올리고 워크플로를 실행해 첫 번째 out 확장자 출력 파일을 out에 저장한다.
    여러 장이면 모두 참조 이미지로 넣고, 빈 목록이면 참조 없이 만든다 (_add_refs).
    loras: 모델에 걸 [(LoRA 파일 이름, 세기), ...] (_add_loras).
    files: {"REF": PIL 또는 파일 경로} → 올린 파일 이름을 {{REF}} 자리에 넣는다. None이면 그 그림을 읽는 노드를 뺀다.
    also: 함께 받을 다른 출력 파일 경로들 (확장자로 찾는다. 예: 영상과 같이 저장한 마지막 프레임 png)."""
    images = images if isinstance(images, list) else [images]
    names = [_upload(image) for image in images]
    values = {f"{{{{{k.upper()}}}}}": v for k, v in values.items()}
    values.update({f"{{{{{k.upper()}}}}}": _upload(v) for k, v in (files or {}).items() if v is not None})
    wf = json.loads((WORKFLOWS / workflow).read_text())
    for k in [k for k, v in (files or {}).items() if v is None]:  # 선택 입력을 빼고 돌린다 (예: 끝 프레임 없이)
        wf = _drop_image(wf, f"{{{{{k.upper()}}}}}")
    values.update({"{{IMAGE}}" if i == 1 else f"{{{{IMAGE{i}}}}}": name for i, name in enumerate(names, 1)})
    if len(names) != 1:
        wf = _add_refs(wf, len(names))
    if loras:
        wf = _add_loras(wf, loras)
    wf = _fill(wf, values)
    for ph in {v["inputs"]["image"] for v in wf.values() if str(v["inputs"].get("image", "")).startswith("{{")}:
        wf = _drop_image(wf, ph)  # 주지 않은 선택 그림(예: 끝 프레임)은 그 불러오기 노드를 뺀다
    r = httpx.post(f"{COMFY}/prompt", json={"prompt": wf}, timeout=COMFY_HTTP_SEC)
    if r.status_code != 200:
        raise RuntimeError(f"ComfyUI가 워크플로를 거부했습니다: {r.text[:1000]}")
    pid = r.json()["prompt_id"]
    deadline, h = time.time() + COMFY_TIMEOUT_SEC, None
    try:
        while not h:
            try:
                h = httpx.get(f"{COMFY}/history/{pid}", timeout=COMFY_HTTP_SEC).json().get(pid)
            except httpx.TimeoutException:  # 늦게 답해도 작업은 돌고 있다: 멈추지 않고 다시 묻는다 (1시간이 넘으면 멈춘다)
                pass
            if not h:
                if time.time() > deadline:
                    raise TimeoutError(f"ComfyUI 작업이 {COMFY_TIMEOUT_SEC}초 안에 끝나지 않았습니다.")
                time.sleep(2)
    finally:
        if not h:  # 끝나기 전에 빠져나가면(타임아웃·중지·오류) ComfyUI의 이 작업도 멈춘다: 대기 중이면 지우고 도는 중이면 이 작업만
            # 중단 (작업 번호로, 다른 작업은 그대로). 버려진 작업이 1시간 45분 넘게(응가송 13번 씬), 중지 뒤에도 5분 GPU를 썼다
            try:
                for path, data in (("queue", {"delete": [pid]}), ("interrupt", {"prompt_id": pid})):
                    httpx.post(f"{COMFY}/{path}", json=data, timeout=COMFY_HTTP_SEC)
            except httpx.HTTPError:
                pass
    if h["status"]["status_str"] != "success":
        raise RuntimeError(f"ComfyUI 실행 실패: {json.dumps(h['status']['messages'], ensure_ascii=False)[:1000]}")
    made = [f for o in h["outputs"].values() for v in o.values() if isinstance(v, list) for f in v if isinstance(f, dict)]
    # 함께 받을 파일을 먼저 받고 본 출력(out)을 마지막에 이름 바꾼다: out이 있으면 다 받은 것으로 본다 (중단 후 이어하기)
    for path in (*also, out):
        f = next((f for f in made if f.get("filename", "").endswith(path.suffix)), None)
        if not f:
            raise RuntimeError(f"{workflow} 출력에 {path.suffix} 파일이 없습니다: {made}")
        params = {k: f.get(k, "") for k in ("filename", "subfolder", "type")}
        # 받는 도중 중단돼도 반쪽 파일이 완성본으로 보이지 않게 다 받은 뒤 이름을 바꾼다
        part = path.with_suffix(".part")
        part.write_bytes(httpx.get(f"{COMFY}/view", params=params, timeout=120).raise_for_status().content)
        if path.suffix == ".mp4":  # 영상 모델이 만든 소리는 쓰지 않는다 (최종 영상에는 원곡만). 영상 트랙만 남긴다
            _ffmpeg("-i", str(part), "-map", "0:v", "-c", "copy", "-f", "mp4", str(path.with_suffix(".video")))
            part.unlink()
            part = path.with_suffix(".video")
        part.rename(path)


def comfy_free():
    try:
        httpx.post(f"{COMFY}/free", json={"unload_models": True, "free_memory": True}, timeout=COMFY_HTTP_SEC)
    except httpx.HTTPError:  # ComfyUI가 꺼져 있으면 내릴 것도 없다 (합성만 다시 할 때)
        pass


# ── 5. 키프레임 ──────────────────────────────────────────────────


def ref_image(proj, who=None):
    """캐릭터 원본을 번호순으로 왼쪽부터 나란히 붙인 한 장 (검수 때 비교 기준). who: 캐릭터 번호 목록, 없으면 전원.
    2인 이상이면 총 픽셀이 1인 기준(768×768)을 넘지 않게 줄여 FLUX 참조 토큰·메모리 급증을 막는다."""
    chars = characters(proj)
    ims = [_on_white(chars[k - 1][0]) for k in (who or range(1, len(chars) + 1))]
    h = 768 if len(ims) <= 1 else max(384, round(768 / (len(ims) ** 0.5) / 16) * 16)
    ims = [im.resize((round(im.width * h / im.height), h)) for im in ims]
    sheet = Image.new("RGB", (sum(im.width for im in ims), h), "white")
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0))
        x += im.width
    return sheet


# 캐릭터 설명(사진 설명문)의 "plain white background" 같은 표현을 기획 LLM이 그대로 옮겨 적어 배경이 비는 일이 있다
NO_BG = re.compile(r"\b(?:an?\s+)?(?:(?:plain|pure|solid|simple|blank|clean|empty|white)\s+)+background\b", re.I)
NONE_BG = re.compile(r",?\s*\b(?:with\s+no|without(?:\s+any)?)\s+(?:background|environment)(?:\s+elements)?\b", re.I)
# 기획 LLM이 대사·가사를 따옴표로 넣으면(saying 'To see the skies.') 키프레임 모델이 그 글자를 그림에 그린다
SPEECH = re.compile(r",?\s*\b(?:say|says|saying|shout|shouts|shouting|sing|sings|singing|ask|asks|asking|call|calls|calling)"
                    r"\s+['\"“‘][^'\"”’]*['\"”’]", re.I)
NO_TEXT = "No text, letters or speech bubbles anywhere in the image."
# 조명: 키프레임부터 화면의 12~15%가 거의 흰색이라 눈부셨다 (참고 영상 1.4%). 같은 시드로 이 문장과 아래 바꾸기를 넣으니
# 실내(욕실)는 2~4%로 줄었다. 야외는 하늘·크림색 털 자체가 밝아 거의 그대로라 합성 때 후보정(grade.py)이 마저 누른다
# 수채화·과슈 회화풍(2026-12): 평평한 빛·단색 그림자 문장('Even flat lighting, simple flat shadows')은 회화 질감을 억눌러 뺐다
SOFT_LIGHT = ("Soft warm diffused lighting, gentle natural shading, low harsh contrast, "
              "no glare, no bright sun rays, no light beams and no glow.")
HARSH_LIGHT = [  # LLM이 쓴 센 빛 표현 → 부드러운 말 (밝은 색·눈은 그대로: 뒤 두 낱말 안에 빛 낱말이 있을 때만)
    (re.compile(r"\b(?:bright|brilliant|strong|harsh|direct|dazzling|glaring|intense|blazing)\s+(?=(?:[\w-]+\s+){0,2}"
                r"(?:sun|sunlight|sunshine|light|lighting|daylight|glow|rays?)\b)", re.I), "soft "),
    (re.compile(r"\bsunny\b", re.I), "softly lit"),
    (re.compile(r"\b(?:sun ?rays?|sunbeams?|light rays|god rays)\b", re.I), "soft light"),
]


def soft_light(text):
    for rx, sub in HARSH_LIGHT:
        text = rx.sub(lambda mt, sub=sub: sub[:1].upper() + sub[1:] if mt[0][:1].isupper() else sub, text)
    return text


# ── 5-0. 캐릭터 2D 기준 그림 ─────────────────────────────────────
# 원본을 컷마다 따로 2D로 옮기면 컷마다 모양이 달라진다. 그래서 캐릭터마다 2D 기준 그림(정면 전신) 하나를 사람이 후보 중에서
# 골라 두고, 키프레임 참조·참조 패널·검수·학습 이미지가 모두 그 그림을 쓴다. 원본이 2D 그림이면 원본을 그대로 고를 수 있고, 원본이
# 3D 그림·사진(사진으로 넣은 충치괴물 등)이면 2D로 옮긴 후보 중에서 고른다. characters/flat/<k>.png, 후보는
# characters/flat_cands/<k>_<n>.png. 저장소 캐릭터는 저장소에서 고른 2D 기준 그림(library/<이름>/2d/base.png)을 가져온다.
BASE_CANDS = 4  # 후보 수 (시드만 다르게)
BASE_W, BASE_H = 1024, 1024
FLAT_PROMPT = (f"Repaint the character in <ref_image_0> in this exact style: {STYLE} "
               "Clear gentle hand-drawn dark brown colored-pencil outlines, flat 2D storybook illustration look. "
               "Keep its design strictly identical: body shape, proportions (head, body and leg size), colors, patterns "
               "and every item it wears or holds. Do not add anything it does not have. "
               "Front view, standing upright on two legs, calm gentle smile, full body, centered. "
               "Plain pure white background, no floor and no shadow on the ground. Only this one character.")


def make_flats(src, out_dir, prefix, n=BASE_CANDS):
    """캐릭터 그림 한 장 → 2D 기준 그림 후보 n장 (<prefix>_<번호>.png). 이미 있는 후보는 건너뛴다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = _on_white(src)
    for i in range(n):
        if not (f := out_dir / f"{prefix}_{i}.png").exists():
            comfy("keyframe.json", ref, f, prompt=FLAT_PROMPT, seed=random.randrange(2**31), width=BASE_W, height=BASE_H)


def char_flat(proj, k):
    """캐릭터 k의 2D 기준 그림 (고르면 생긴다)."""
    return proj / "characters" / "flat" / f"{k}.png"


def flat_candidates(proj, k):
    return sorted((proj / "characters" / "flat_cands").glob(f"{k}_*.png"))


def pick_flat(proj, k, cand=None, data=None):
    """후보(cand)나 직접 올린 그림(data)을 캐릭터 k의 2D 기준 그림으로. 둘 다 없으면 원본 그대로 (원본이 2D 그림일 때).
    참조 그림이 바뀌었으니 키프레임부터 다시 만든다."""
    src = (proj / "characters" / "flat_cands" / cand if cand else BytesIO(data) if data is not None else char_original(proj, k))
    char_flat(proj, k).parent.mkdir(exist_ok=True)
    ImageOps.exif_transpose(Image.open(src)).convert("RGBA").save(char_flat(proj, k))
    reset_keyframes(proj)


def unpick_flat(proj, k):
    """2D 기준 그림을 다시 고른다 (후보는 남는다)."""
    if char_flat(proj, k).exists():
        char_flat(proj, k).unlink()
        reset_keyframes(proj)


def sync_flats(proj):
    """저장소 캐릭터가 저장소에서 2D 기준 그림을 골라 두었으면 그 그림을 쓴다."""
    for k in range(1, len(characters(proj)) + 1):
        name = char_name(proj, k)
        if name and not char_flat(proj, k).exists() and (f := LIBRARY / name / "2d" / "base.png").exists():
            char_flat(proj, k).parent.mkdir(exist_ok=True)
            shutil.copy(f, char_flat(proj, k))


def char_2d(proj, k):
    """예전에 3D 기준 그림을 고르며 옮겨 둔 원본 그림 (char_original이 쓴다)."""
    return proj / "characters" / "2d" / f"{k}.png"


def bases_ready(proj):
    """캐릭터마다 2D 기준 그림을 골랐는지."""
    return all(char_flat(proj, k).exists() for k in range(1, len(characters(proj)) + 1))


def redo_flats(proj, k):
    """캐릭터 k의 2D 기준 그림 후보를 지운다. 다음 실행에서 새로 만든다."""
    for f in flat_candidates(proj, k):
        f.unlink()


def char_bases(proj):
    """2D 기준 그림이 없는 캐릭터마다 후보를 만든다 (저장소에서 고른 그림이 있으면 그것을 쓴다). 사람이 화면에서 고를 때까지
    기획·키프레임으로 넘어가지 않는다 (run). 후보는 원본으로 만든다."""
    sync_flats(proj)
    try:
        for k in range(1, len(characters(proj)) + 1):
            if not char_flat(proj, k).exists() and not flat_candidates(proj, k):
                make_flats(char_original(proj, k), proj / "characters" / "flat_cands", str(k))
                print(f"캐릭터 {k}: 2D 기준 그림 후보 {BASE_CANDS}장", flush=True)
    finally:
        comfy_free()


def _clean_kf(text, bg):
    """흰·단색 배경 표현은 씬 배경으로 바꾸고 따옴표 대사는 지우고, 센 빛 표현은 부드러운 말로 바꾼다 (soft_light)."""
    return soft_light(NONE_BG.sub("", NO_BG.sub(f"{bg} background", SPEECH.sub("", text)))).rstrip()


def expression_text(s, names):
    """콘티가 정한 표정(emotions)의 얼굴 묘사 문장, 캐릭터마다 하나 (EMOTIONS의 face). 키프레임 프롬프트에 붙인다.
    표정을 안 정한 씬(예전 콘티·메모 구간), 부분 클로즈업(얼굴이 안 보인다), 이름을 모르면 ""."""
    em, who = s.get("emotions") or [], s.get("cast") or []
    if not names or detail(s) or len(em) != len(who):
        return ""
    return " ".join(f"{names[k - 1][:1].upper()}{names[k - 1][1:]} has {EMOTIONS[e]['face']}."
                    for k, e in zip(who, em) if e in EMOTIONS and k <= len(names))


def motion_text(s, names=None, gaits=None):
    """영상 모델에 넣는 움직임 프롬프트. 자동 기획한 씬(pace 표시)은 주 동작 뒤에 표정 유지·빠르기·고정 카메라 문장을 붙인다:
    기획 LLM에 맡기면 씬마다 rapidly·energetic과 카메라 움직임을 썼다. 표정은 시작 그림(키프레임)이 정하고, 말로도 알려 줘야
    영상 모델이 움직이며 입을 벌린 웃는 얼굴로 바꾸지 않는다. 예전 기획과 메모로 쓴 씬(사람이 정한 빠르기·카메라)은 그대로.
    걷거나 달리는 씬은 캐릭터의 걷는 방식(gaits) 문장을 주 동작 바로 뒤에 붙인다."""
    walk = gait_text(s, names, gaits, s["motion_prompt"])
    if s.get("pace") not in PACE:
        return " ".join(x for x in (s["motion_prompt"].strip(), walk) if x)
    em, who = s.get("emotions") or [], s.get("cast") or []
    mood = " ".join(f"{names[k - 1][:1].upper()}{names[k - 1][1:]} is {EMOTIONS[e]['mood']}."
                    for k, e in zip(who, em) if e in EMOTIONS and k <= len(names)) if names and len(em) == len(who) else ""
    return " ".join(x for x in (s["motion_prompt"].strip(), walk, "" if detail(s) else mood, PACE[s["pace"]][1], CAMERA_STILL)
                    if x)


def keyframe_text(s, names=None, gaits=None):
    """컷 첫 장면 프롬프트에 표정·배경·캐릭터 배치를 확실히 넣는다.
    흰·단색 배경 표현은 씬 배경으로 바꾸고, 따옴표 대사는 지우고, 표정(콘티의 emotions, names를 알 때)·배치(왼쪽부터 누구)·배경·
    부드러운 조명·글자 없음 문장을 끝에 붙인다. 센 빛 표현은 부드러운 말로 바꾼다 (예전 콘티의 배경 문장도).
    서거나 걷는 장면이면 캐릭터의 걷는 방식(gaits) 문장도 붙인다."""
    bg = soft_light(s.get("background", "").strip().rstrip("."))
    walk = gait_text(s, names, gaits, s["keyframe_prompt"])
    if not bg:
        return " ".join(x for x in (s["keyframe_prompt"], walk) if x)
    return " ".join(x for x in (_clean_kf(s["keyframe_prompt"], bg), walk, expression_text(s, names), camera_text(s),
                                None if detail(s) else s.get("layout"),
                                f"The background is {bg}, filling the whole frame.", SOFT_LIGHT, NO_TEXT) if x)


def anchored(proj, s, scenes=None):
    """컷 안 이어지는 씬이 자기 키프레임(컷 첫 키프레임을 고쳐 그린 것)에서 시작하는지 (ANCHORS, FLF).
    앞 씬이 뼈대 영상(Animate)이면 끝을 고정할 수 없어 예전처럼 앞 씬 마지막 프레임에서 잇고, 그 뒤 씬도 따라 잇는다."""
    if not ANCHORS or is_shot(s) or not s.get("keyframe_prompt"):
        return False
    scenes = scenes or _load(proj / "manifest.json")["scenes"]
    prev = scenes[s["id"] - 1]
    if drive_video(proj, prev["id"]):
        return False
    return is_shot(prev) or anchored(proj, prev, scenes)


def start_image(proj, s, scenes=None):
    """씬의 시작 이미지. 새 컷은 캐릭터 원본으로 만든 키프레임, 컷 안 이어지는 씬은 자기 키프레임(anchored),
    예전 방식이면 앞 씬 확정 클립의 마지막 프레임."""
    return scene_dir(proj, s["id"]) / ("keyframe.png" if is_shot(s) or anchored(proj, s, scenes) else "start.png")


def end_image(proj, s, scenes=None):
    """씬 영상의 끝 프레임 (FLF): 같은 컷의 다음 씬이 자기 키프레임에서 시작하면 그 키프레임(END_ANCHOR일 때), 아니면 None (끝은 자유)."""
    if s.get("end_override") and (proj / s["end_override"]).exists():  # 편집기 메모의 끝 그림
        return proj / s["end_override"]
    if not END_ANCHOR:
        return None
    scenes = scenes or _load(proj / "manifest.json")["scenes"]
    nxt = scenes[s["id"] + 1] if s["id"] + 1 < len(scenes) else None
    return start_image(proj, nxt, scenes) if nxt and anchored(proj, nxt, scenes) else None


SIZE = re.compile(r"\bsize:\s*([^.]+)", re.I)  # 캐릭터 설명의 크기 (예: Size: about half as tall as character 1)
CHAR_REF_RX = re.compile(r"\bcharacter (\d+)")


def size_text(s, chars, names):
    """둘 이상 나오는 컷의 키프레임 프롬프트에 붙일 크기 문장. 캐릭터 설명의 'Size: …'를 그대로 쓰고 'character N'은 영어 이름으로.
    참조 이미지는 캐릭터마다 따로 들어가 서로의 크기를 모르고, 기획 LLM에 맡기면 크기 문장을 빼먹었다 (황금응가 시험)."""
    if not names or len(s.get("cast") or []) < 2:
        return ""
    name = lambda g: names[int(g[1]) - 1] if 0 < int(g[1]) <= len(names) else g[0]  # noqa: E731
    return "".join(f" {names[k - 1][:1].upper()}{names[k - 1][1:]} is {CHAR_REF_RX.sub(name, m[1].strip())}."
                   for k in s["cast"] if k <= len(chars) and k <= len(names) and (m := SIZE.search(chars[k - 1][1])))


def kf_variant_label(strength, lora_ref):
    return "참조만" if strength is None else f"LoRA {strength}" + (" + 참조" if lora_ref else ", 참조 없음")


def kf_lock(proj, scenes):
    """첫 컷에서 고른 후보의 [모델, LoRA 세기, LoRA 캐릭터 참조 여부, 시드]. 첫 컷이 아직 없거나 이 기록 전에 만들었으면 None."""
    qa = _load(scene_dir(proj, next(filter(is_shot, scenes))["id"]) / "kf_qa.json") or {}
    return qa.get("recipes", {}).get(qa.get("selected"))


def closer(s, scenes):
    """컷 안 이어지는 씬 중 컷 첫 씬에서 홀수 번째인지: 카메라를 가까이 그린다 (anchor_text). 끝 프레임을 고정하지 않아 이웃 씬 구도가
    같으면 씬 경계에서 화면 전체가 튀었는데, 구도를 바꾸면 컷으로 보인다 (2026-11 2차 시험, 0.2초 겹침과 함께)."""
    head = next(t for t in reversed(scenes[:s["id"] + 1]) if is_shot(t))
    return (s["id"] - head["id"]) % 2 == 1


def close_text(s, names):
    """closer 씬의 카메라 문장 (컷 첫 키프레임보다 훨씬 가까이). 둘 이상이면 모두 가슴 위까지."""
    who = [names[k - 1] for k in s["cast"]] if names and "cast" in s else names or []
    near = "eye level. The camera is much closer than in <ref_image_0>"
    if len(who) == 1:
        return f"Camera: close-up shot, {near}: {who[0]}'s head and upper body fill most of the frame."
    if who:
        return (f"Camera: medium close-up shot, {near}: {'both' if len(who) == 2 else 'all'} characters are seen from the chest up "
                "and fill most of the frame.")
    return f"Camera: close-up shot, {near}."


def _keep_chars_ref(s, names, face=False, sheet=False):
    who = [names[k - 1] for k in s["cast"]] if names and "cast" in s else names or []
    tail = " (only the pose and the facial expression change)." if face else "."
    if sheet:
        return f"Keep every character exactly as in <ref_image_1>: same shape, colors, outfit and accessories{tail}"
    if who:
        refs = ", ".join(f"{w} exactly as in <ref_image_{i}>" for i, w in enumerate(who, 1))
        return f"Keep {refs}: same shape, colors, outfit and accessories{tail}"
    return f"Keep every character exactly as in its reference image: same shape, colors, outfit and accessories{tail}"


def anchor_text(s, names=None, gaits=None, close=False, sheet=False):
    """이어지는 씬의 키프레임 프롬프트: 컷 첫 키프레임(<ref_image_0>)을 고쳐 그린다. 장소·빛·색감·구도·화풍은 그대로,
    자세·표정(콘티의 emotions)·위치만 바꾼다. 캐릭터 생김새는 캐릭터 원본(<ref_image_1>…)대로: 원본은 웃는 얼굴이라, 표정이 정해진 씬은
    자세와 표정만은 원본을 따르지 말라고 적는다 (그러지 않으면 원본의 웃는 얼굴로 되돌아간다). close(closer)면 구도는 그대로 두지 않고
    카메라를 가까이 한다."""
    bg = s.get("background", "").strip().rstrip(".")
    face = expression_text(s, names)
    return " ".join(x for x in (
        "Edit <ref_image_0>.", _clean_kf(s["keyframe_prompt"], bg) if bg else s["keyframe_prompt"],
        gait_text(s, names, gaits, s["keyframe_prompt"]), face,
        "Keep the same place, background, lighting, colors and art style as <ref_image_0>. " + close_text(s, names)
        if close else
        "Keep the same place, background, lighting, colors, camera framing and art style as <ref_image_0>.",
        _keep_chars_ref(s, names, bool(face), sheet=sheet),
        s.get("layout"), NO_TEXT) if x)


def memo_text(s, names=None, gaits=None):
    """편집기 메모 구간 첫 씬의 키프레임 프롬프트. 지금 장면 고치기: 원래 시작 그림(<ref_image_0>)을 메모대로 고친다 (나머지는 그대로).
    새 장면 그리기: 메모로 쓴 장면을 처음부터 그린다 (keyframe_text, 새 컷처럼 표정·걷는 방식 문장도)."""
    if (s.get("memo") or {}).get("mode") != "edit":
        return keyframe_text(s, names, gaits)
    bg = s.get("background", "").strip().rstrip(".")
    return " ".join(x for x in (
        "Edit <ref_image_0>.", _clean_kf(s["keyframe_prompt"], bg) if bg else s["keyframe_prompt"],
        "Keep everything else the same as in <ref_image_0>.",
        _keep_chars_ref(s, names),
        NO_TEXT) if x)


KF_BATCH = 6  # 한 번에 묶어 만들 키프레임 씬 수 (40씬 넘게 한꺼번에 돌리면 ComfyUI MPS 메모리가 49GB까지 쌓여 스왑 지연)


def keyframes(proj, max_batches=None):
    """새 컷마다 첫 장면을 만든다. ANCHORS면 컷 안 이어지는 씬도 컷 첫 키프레임을 고쳐 그려 자기 키프레임을 만든다 (FLF). 그 컷에 나오는 캐릭터 원본을 한 장씩 따로 참조로 넣는다 (한 장에 붙이면 서로 섞이기 쉽다).
    새 컷에는 배경 목록에서 고른 배경 그림(캐릭터 없는 배경 판)을 배경 참조로 넣는다 (uses_plate).
    한 장만 만들면 깨진 장면이 그대로 쓰이므로 후보를 만들어 검수한다 (_keyframe).
    학습을 마친 저장소 캐릭터는 LoRA를 걸고 프롬프트에 트리거 단어를 넣는다.
    여러 씬을 묶어 만든다: 준비된 씬의 후보를 모두 만든 뒤 이미지 모델을 한 번 내리고 한 번에 검수한다. 씬마다 내렸다 다시 올리면 씬마다
    약 24초 더 걸렸다 (순서·시드가 같아 그림·점수·VLM 답은 같다, 2026-11 시험). 뒤 컷은 첫 컷이(시드를 잇는다, kf_lock),
    컷 안 씬은 컷 첫 씬이 정해진 뒤에 시작한다."""
    m = _load(proj / "manifest.json")
    scenes, names = m["scenes"], m.get("story", {}).get("characters")
    chars = characters(proj)
    todo = []
    for s in scenes:
        if not (is_shot(s) or anchored(proj, s, scenes)):
            continue
        out = start_image(proj, s, scenes)
        if not out.exists() and s.get("start_override") and (proj / s["start_override"]).exists():
            out.parent.mkdir(parents=True, exist_ok=True)  # 메모의 시작 그림을 그대로 키프레임으로
            shutil.copy(proj / s["start_override"], out)
            _save(out.parent / "kf_qa.json", {"selected": "memo", "manual": True, "variants": {"memo": "메모의 시작 그림"}})
            subtitle_keyframe(proj, s)
        if not out.exists():
            todo.append(s)
    first = next(filter(is_shot, scenes), None)
    jobs, batches = {}, 0  # 씬 id → 만드는 중인 _keyframe
    try:
        while todo or jobs:
            busy = {t["id"] for t in todo} | set(jobs)
            if max_batches is None or batches < max_batches:
                for s in [s for s in todo if (first if is_shot(s) else next(t for t in reversed(scenes[:s["id"] + 1]) if is_shot(t)))["id"]
                          not in busy - {s["id"]}]:
                    if len(jobs) >= KF_BATCH:
                        break
                    todo.remove(s)
                    shot, memo = is_shot(s), s.get("memo") or {}  # 편집기 메모로 다시 만드는 구간의 첫 씬
                    scene_dir(proj, s["id"]).mkdir(parents=True, exist_ok=True)
                    # 바로 앞 씬 그림을 고쳐 그리면 고친 그림을 또 고쳐 컷이 길수록 변형이 쌓인다. 컷 첫 그림 하나를 기준으로
                    head = next(t for t in reversed(scenes[:s["id"] + 1]) if is_shot(t))
                    prev = None if shot else start_image(proj, head, scenes)
                    if memo.get("mode") == "edit" and memo.get("base") and (proj / memo["base"]).exists():
                        prev = proj / memo["base"]  # 지금 장면 고치기: 원래 시작 그림을 고쳐 그린다
                    bg = bg_image(proj, s["bg"]) if uses_plate(s) and s.get("bg") and bg_image(proj, s["bg"]).exists() else None
                    if bg and "cast" in s and len(s["cast"]) <= 1:  # 1인 컷: 구도에 맞게 자른 배경 판
                        bg = crop_plate(bg, scene_dir(proj, s["id"]) / "plate.png", s.get("camera", ""),
                                        (s.get("positions") or ["center"])[0], insert=not s["cast"])
                    job = _keyframe(proj, s, chars, names, bg, kf_lock(proj, scenes), prev=prev, close=not shot and closer(s, scenes))
                    if inspect.isgenerator(job):
                        jobs[s["id"]] = job
                if jobs:
                    batches += 1
            if not jobs:
                if max_batches is not None and batches >= max_batches:
                    break
                continue
            for job in jobs.values():
                next(job)  # 후보를 만들고 검수를 기다린다
            if jobs:
                comfy_free()  # 검수(DINOv2·VLM) 전에 이미지 모델을 내린다 (영상 검수와 같이). 다음 묶음에서 다시 올린다
                _sub("kfscore", proj)
                with llm(vlm_model()):
                    for k, job in list(jobs.items()):
                        try:
                            next(job)  # VLM으로 고르고, 모두 미달이면 다음 차례를 기다린다
                        except StopIteration:
                            del jobs[k]
    finally:
        comfy_free()  # 에러·중지로 끝나도 ComfyUI 모델을 내린다
    keyframe_review_sheets(proj)


_KF_FONTS = {}


def _kf_font(size):
    """검수용 키프레임 자막 폰트 (Pretendard-ExtraBold, 크기별 캐시)."""
    size = max(10, int(size))
    if size not in _KF_FONTS:
        f = FONTS / "Pretendard-ExtraBold.otf"
        _KF_FONTS[size] = ImageFont.truetype(str(f), size) if f.exists() else ImageFont.load_default()
    return _KF_FONTS[size]


def _wrap_sub(text, font, max_w):
    """한글 대사를 max_w(px) 안에 들어가게 어절 단위로 줄바꿈한다 (긴 낱말은 글자 단위)."""
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if font.getlength(cand) <= max_w:
            cur = cand
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if font.getlength(word) <= max_w:
            cur = word
        else:
            for ch in word:
                if cur and font.getlength(cur + ch) > max_w:
                    lines.append(cur)
                    cur = ch
                else:
                    cur += ch
    if cur:
        lines.append(cur)
    return lines or [text]


def _scene_sub_text(proj, s, spans=None):
    """씬 검수용 자막 문구: align.json이 있으면 분할된 자막 중 해당 씬 구간과 가장 잘 맞는 조각을 고른다."""
    text = (s.get("lyrics") or "").strip()
    if not text:
        return ""
    if spans is None and (proj / "align.json").exists():
        spans = _subtitle_spans(proj)
    if spans and "start" in s and "end" in s:
        st, en = s["start"], s["end"]
        same = [(sh, hd, ln) for sh, hd, ln in spans if ln["text"] in text and min(hd, en) > max(sh, st)]
        if same:
            mids = [ln["text"] for sh, hd, ln in same if st <= (sh + hd) / 2 <= en]
            if mids:
                return "\n".join(mids)
            return max(same, key=lambda x: min(x[1], en) - max(x[0], st))[2]["text"]
    return text


def subtitle_keyframe(proj, s, nicks=None, spans=None):
    """원본 키프레임(keyframe.png)은 건드리지 않고, 씬 번호·화자 배지와 하단 대사 자막을 얹은 검수용 사본(kfsub.png)을 만든다.
    대사가 비어 있으면 kfsub.png를 만들지 않는다 (있던 파일은 정리)."""
    d = scene_dir(proj, s["id"])
    src, out = d / "keyframe.png", d / "kfsub.png"
    if not src.exists():
        return None
    text = _scene_sub_text(proj, s, spans)
    if not text:
        out.unlink(missing_ok=True)
        return None
    img = Image.open(src).convert("RGBA")
    w, h = img.size
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # 좌상단 배지: S01 (1/2) · 화자
    part = s.get("part") or [1, 1]
    spk = s.get("speaker")
    nick = ((nicks or {}).get(spk) or char_nick(proj, spk)) if spk else ""
    badge = f"S{s['id'] + 1:02d}" + (f" ({part[0]}/{part[1]})" if len(part) == 2 and part[1] > 1 else "") + (f" · {nick}" if nick else "")
    bf = _kf_font(round(h * 0.044))
    bb = draw.textbbox((0, 0), badge, font=bf)
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y, mgn = max(2, round(h * 0.022)), max(2, round(h * 0.012)), max(2, round(h * 0.022))
    bx1, by1 = min(w - 1, mgn + bw + pad_x * 2), min(h - 1, mgn + bh + pad_y * 2)
    br = min(max(4, round(h * 0.015)), max(0, (bx1 - mgn) // 2), max(0, (by1 - mgn) // 2))
    if bx1 > mgn and by1 > mgn:
        draw.rounded_rectangle([mgn, mgn, bx1, by1], radius=br, fill=(15, 18, 24, 185))
    draw.text((mgn + pad_x - bb[0], mgn + pad_y - bb[1]), badge, font=bf, fill=(255, 244, 170, 255))

    # 하단 중앙 자막 (최종 영상 자막 위치·테두리 스타일과 통일)
    sz = max(14, round(h * 0.062))
    sf = _kf_font(sz)
    stroke = max(2, round(sz * 0.09))
    wrapped = _wrap_sub(text, sf, max(40, int(w * 0.90)))
    boxes = [draw.textbbox((0, 0), ln, font=sf, stroke_width=stroke) for ln in wrapped]
    line_gap = max(4, round(sz * 0.22))
    total_h = sum(b[3] - b[1] for b in boxes) + line_gap * (len(boxes) - 1)
    max_lw = max(b[2] - b[0] for b in boxes)
    bx_pad, by_pad = max(2, round(h * 0.028)), max(2, round(h * 0.016))
    y0 = max(0, h - round(h * 0.042) - total_h - by_pad)
    x0 = max(round(w * 0.02), (w - max_lw) // 2 - bx_pad)
    x1 = min(w - round(w * 0.02), (w + max_lw) // 2 + bx_pad)
    ry0, ry1 = max(0, y0 - by_pad), min(h - 1, y0 + total_h + by_pad)
    sr = min(max(4, round(h * 0.018)), max(0, (x1 - x0) // 2), max(0, (ry1 - ry0) // 2))
    if x1 > x0 and ry1 > ry0:
        draw.rounded_rectangle([x0, ry0, x1, ry1], radius=sr, fill=(0, 0, 0, 150))
    y = y0
    for ln, b in zip(wrapped, boxes):
        lw, lh = b[2] - b[0], b[3] - b[1]
        draw.text(((w - lw) // 2 - b[0], y - b[1]), ln, font=sf, fill=(255, 255, 255, 255),
                  stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        y += lh + line_gap

    part_out = out.with_name("kfsub.part.png")
    Image.alpha_composite(img, ov).convert("RGB").save(part_out)
    part_out.rename(out)
    return out


def subtitle_keyframes(proj, scene_ids=None):
    """지정 씬(없으면 전체)의 자막 사본(kfsub.png)을 원본 키프레임(keyframe.png)에서 다시 만들고 컨택트 시트를 갱신한다."""
    m = _load(proj / "manifest.json") or {}
    scenes = m.get("scenes") or []
    nicks = {k: char_nick(proj, k) for k in range(1, len(list((proj / "characters").glob("*.png"))) + 1)}
    spans = _subtitle_spans(proj) if (proj / "align.json").exists() else None
    wanted = set(scene_ids) if scene_ids is not None else None
    for s in scenes:
        if wanted is None or s["id"] in wanted:
            subtitle_keyframe(proj, s, nicks, spans)
    return keyframe_review_sheets(proj)


def keyframe_review_sheets(proj, out_dir=None, cols=3, per_sheet=18):
    """자막이 얹힌 키프레임(kfsub.png, 무대사 씬은 keyframe.png)을 읽기 쉬운 컨택트 시트(keyframes_review_*.png)로 묶는다.
    원본 keyframe.png가 kfsub.png보다 새로워졌으면 자동으로 kfsub.png를 먼저 갱신한다."""
    m = _load(proj / "manifest.json") or {}
    scenes = m.get("scenes") or []
    ready = [s for s in scenes if (scene_dir(proj, s["id"]) / "keyframe.png").exists()]
    if not ready or (out_dir is None and not any((s.get("lyrics") or "").strip() for s in ready)):
        return []
    nicks = {k: char_nick(proj, k) for k in range(1, len(list((proj / "characters").glob("*.png"))) + 1)}
    tw, th, gap = W // 2, H // 2, 8
    dst_dir = Path(out_dir) if out_dir else proj
    dst_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for idx in range(0, len(ready), per_sheet):
        chunk = ready[idx:idx + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * tw + (cols + 1) * gap, rows * th + (rows + 1) * gap), (22, 24, 28))
        for j, s in enumerate(chunk):
            d = scene_dir(proj, s["id"])
            src, sub = d / "keyframe.png", d / "kfsub.png"
            if (s.get("lyrics") or "").strip() and (not sub.exists() or sub.stat().st_mtime < src.stat().st_mtime):
                subtitle_keyframe(proj, s, nicks)
            tile = Image.open(sub if sub.exists() else src).convert("RGB").resize((tw, th), Image.LANCZOS)
            r, c = divmod(j, cols)
            sheet.paste(tile, (gap + c * (tw + gap), gap + r * (th + gap)))
        out = dst_dir / f"keyframes_review_{idx // per_sheet + 1}.png"
        sheet.save(out)
        written.append(out)
    for stale in dst_dir.glob("keyframes_review_*.png"):
        if stale not in written:
            stale.unlink(missing_ok=True)
    return written


def _keyframe(proj, s, chars, names, bg, lock=None, prev=None, close=False):
    """한 컷의 키프레임: 후보를 만들어 SAM2+DINOv2 1차 필터를 통과한 상위 VLM_TOP개를 VLM 3항목 가중 채점해 최고 점수 PASS 후보를 고른다.
    모두 미달이면 KF_ROUNDS번(3차)까지 다시 만들고, 그래도 미달이면 가장 근접한 후보와 보정 가이드(fix_guide_ko)를 기록한다.
    lock: 첫 컷에서 고른 후보의 기록 (kf_lock). 있으면 그 시드에서 이어 간다.
    prev: 컷 안 이어지는 씬이면 컷 첫 씬 키프레임. 그 그림을 첫 참조로 넣고 자세·표정만 고쳐 그린다. close: 카메라를 가까이 (closer).
    기록(kf_qa.json): 후보별 조합·시드(recipes)·VLM 판정, 고른 후보, 대체 여부.
    keyframes가 여러 씬을 묶어 돌린다: 후보를 만든 뒤 멈추고(이미지 모델 내리기·검수는 keyframes가 한 번에), VLM 판정은 keyframes가 연
    VLM 안에서, 모두 미달이면 다음 차례를 만들기 전에 다시 멈춘다."""
    d = scene_dir(proj, s["id"])
    qa = _load(d / "kf_qa.json") or {"round": 0, "variants": {}, "vlm": {}}
    who = cast(s, len(chars))
    # 둘 이상 나오는 새 컷은 따로 그려 붙인다 (배경 그림과 캐릭터별 문장이 있을 때). 컷 안 씬은 앞 키프레임을 고쳐 그린다
    paste = bg is not None and prev is None and names and len(who) > 1 and len(s.get("keyframe_cast") or []) == len(who)
    loras = {k: char_lora(proj, k) for k in who}
    # 전역 LoRA는 화면에 캐릭터가 한 명일 때만: 둘 이상일 때 걸면 새 포즈(하이파이브 등)에서 한 캐릭터의 LoRA가 다른 캐릭터 손·몸에
    # 번졌다 (2026-12 시험: 퐁퐁이+파랑이 이어지는 컷에서 파랑이 올린 손이 퐁퐁이 보라색 손으로 변함, 끄면 원색 복구). 둘 이상 새 컷의
    # 따로 그리기는 캐릭터마다 혼자 그릴 때 자기 LoRA만 걸고, 이어지는 컷(prev)은 앞 컷과 캐릭터 참조 그림으로만 일관성을 유지한다
    on = [k for k in who if loras[k]] if len(who) == 1 else []
    has_lora = bool(on) or (paste and any(loras.values()))
    # lock 첫 칸은 모델 이름. 예전 FLUX.2(klein)·Qwen으로 고른 첫 컷의 시드는 이어 가지 않는다
    base = lock[3] if lock and lock[0] == LORA_MODEL else qa.setdefault("seed", random.randrange(2**31))
    # 학습한 캐릭터가 있으면 LoRA + 원본 참조, 없으면 참조만. 따로 그리기는 캐릭터마다 자기 LoRA(PASTE_LORA) + 자기 참조
    plan = [((PASTE_LORA if paste else KF_LORA) if has_lora else None, True)] * KF_N
    picked = None
    while True:
        r = qa["round"]
        working(proj, s["id"], f"키프레임 후보 만드는 중 ({r + 1}차)")
        for i, (strength, lora_ref) in enumerate(plan):
            c, seed = d / f"kf{r}_{i}.png", base + r * len(plan) + i
            qa["variants"][c.name] = "따로 그려 붙이기" if paste else kf_variant_label(strength, lora_ref)
            qa.setdefault("recipes", {})[c.name] = [LORA_MODEL, strength, lora_ref, seed]
            if c.exists():
                continue
            if paste:
                _keyframe_paste(proj, s, chars, names, bg, loras, c, seed)
                continue
            # 2인 이상에 앞 컷(prev)이나 배경(bg)까지 붙으면 참조가 3장 이상 돼 36GB RAM에서 42GB 스왑 정체 → 캐릭터 참조를 한 장(ref_image)으로 합쳐 2장 유지
            sheet = bool((prev or bg) and len(who) >= 2)
            refs = (([Image.open(prev).convert("RGB")] if prev else []) + [ref_image(proj, who)] if sheet
                    else ([Image.open(prev).convert("RGB")] if prev else []) + [_on_white(chars[k - 1][0]) for k in who])
            walk, anats = gaits(proj), anatomies(proj)
            anat = anatomy_text(s, names, anats)
            prompt = restyle((memo_text(s, names, walk) if s.get("memo") else anchor_text(s, names, walk, close, sheet=sheet) if prev else keyframe_text(s, names, walk))
                             + size_text(s, chars, names) + (f" {anat}" if anat else ""))
            if STYLE not in prompt:  # 기획 LLM이 화풍을 빠뜨리거나 사람이 고친 상황 프롬프트면 화풍이 없다
                prompt += " " + STYLE
            prompt += "".join(f" {names[k - 1] if names else 'The character'} is {loras[k][1]}." for k in on)
            if not prev and who:
                if sheet:
                    char_refs = ", ".join(names[k - 1] if names else f"character {k}" for k in who)
                    prompt += f" Draw {char_refs} (left to right in <ref_image_0>, same shape, colors, outfit and accessories)."
                else:
                    char_refs = ", ".join(f"{names[k - 1] if names else f'character {k}'} as in <ref_image_{idx}>"
                                          for idx, k in enumerate(who))
                    prompt += f" Draw {char_refs} (same shape, colors, outfit and accessories)."
            if bg:
                bg_idx = len(refs)
                refs.append(Image.open(bg).convert("RGB"))
                prompt += f" Use <ref_image_{bg_idx}> only for the place, background and art style."
            comfy("keyframe.json", refs, c, loras=[(loras[k][0], strength) for k in on], prompt=prompt,
                  seed=seed, width=W, height=H)
        _save(d / "kf_qa.json", qa)
        working(proj, s["id"], f"키프레임 검수 중 ({r + 1}차)")
        yield  # keyframes가 이미지 모델을 내리고 묶어서 검수한다 (kfscore)
        scores = _load(d / "kf_scores.json")
        found = _load(d / "kf_chars.json") or {}
        # 캐릭터별 검수 (SAM2·좌우 색, kfscore) + 귀 모양 (VLM, 아래에서 물은 것)
        problems = {c: v.get("problems", []) + qa.get("ears", {}).get(c, []) for c, v in found.items()}
        cands = sorted(d.glob(f"kf{r}_*.png"), key=lambda c: (-scores[c.name], c.name))  # 같은 점수면 후보 번호순
        # 기준을 넘은 후보 중 상위 VLM_TOP개. 부분 클로즈업은 캐릭터 전체 원본과의 유사도가 낮게 나오는 게 정상이라 기준 없이 줄 순서대로.
        # 귀 모양이 기준과 다른 후보는 빼고 다음 후보를 본다
        top = []
        for c in cands:
            if len(top) == VLM_TOP:
                break
            if not (detail(s) or scores[c.name] >= KF_SIM_MIN) or problems.get(c.name):
                continue
            if c.name not in qa.setdefault("ears", {}):
                qa["ears"][c.name] = ear_problems(proj, who, names, chars, c, (found.get(c.name) or {}).get("ears", {}))
            if qa["ears"][c.name]:
                problems[c.name] = qa["ears"][c.name]
                continue
            top.append(c)
        for c in top:  # VLM은 keyframes가 열어 둔다
            if c.name not in qa["vlm"]:
                qa["vlm"][c.name] = vlm_keyframe(proj, s, c)
        passing = [c for c in top if qa["vlm"][c.name].get("ok")]
        if passing:  # 좌우 색을 판단할 수 있었던 후보가 먼저 (귀가 SAM2 영역에 안 들어와 '판단 불가'면 뒤집혔어도 모른다)
            seen = lambda c: all(e.get("lr") != "unknown" for e in ((found.get(c.name) or {}).get("ears") or {}).values())
            picked = max(passing, key=lambda c: (seen(c), qa["vlm"][c.name].get("weighted_score", scores[c.name]), scores[c.name]))
        if picked or r + 1 >= KF_ROUNDS:
            break
        qa["round"] = r + 1
        _save(d / "kf_qa.json", qa)
        print(f"키프레임 씬 {s['id'] + 1}: 후보 모두 미달, 다시 만듭니다", flush=True)
        yield  # VLM을 내린 뒤 다음 묶음에서 다시 만든다
    if not picked:  # 캐릭터별 검수에 걸리지 않은 것 중 VLM 점수·원본 유사도가 가장 높은 것을 고른다
        picked = max(sorted(d.glob("kf*_*.png")),
                     key=lambda c: (not problems.get(c.name), (qa["vlm"].get(c.name) or {}).get("weighted_score", -1.0), scores[c.name]))
        qa["fallback"] = f"키프레임 후보 {len(scores)}개 모두 검수 미달 → 가장 근접한 후보를 썼습니다. 확인하세요."
        if guide := (qa["vlm"].get(picked.name) or {}).get("fix_guide_ko"):
            qa["fix_guide_ko"] = guide
    shutil.copy(picked, d / "keyframe.part.png")
    (d / "keyframe.part.png").rename(d / "keyframe.png")
    subtitle_keyframe(proj, s)
    qa["selected"] = picked.name
    _save(d / "kf_qa.json", qa)
    print(f"키프레임 씬 {s['id'] + 1}: {picked.name} ({qa['variants'][picked.name]}, 유사도 {scores[picked.name]})"
          + (" ⚠ 검수 미달" if qa.get("fallback") else ""), flush=True)


# 둘 이상 나오는 새 컷: 캐릭터마다 흰 배경에 혼자(자기 LoRA + 자기 참조) 그려 오려서 배경 그림 위 자리(spots)·키(char_height)대로
# 붙이고, LoRA 없이 그림 고치기로 그림자·빛만 다듬는다. 한 번에 그리면 LoRA를 한 캐릭터 것만 걸 수 있는데 그림 전체에 걸려 생김새가
# 비슷한 다른 캐릭터에 번졌다 (퐁퐁이 엄마 목도리에 퐁퐁이 별, 씬 8 후보 3장 모두). 따로 그려 붙이니 3장 모두 맞고 크기도 정확했다.
# 서로 닿는 장면(안기·건네기)은 따로 그려서 약하다
PASTE_LORA = 0.75
PASTE_H = {"close": 1.1, "medium": 0.8, "full": 0.55}  # 키 1 캐릭터의 크기 (화면 높이 대비, 카메라별). ponytail: 어림값, 어긋나면 고친다
PASTE_MAX, PASTE_FOOT = 0.85, 0.95  # full shot에서 가장 큰 캐릭터의 최대 크기, 발 높이
PASTE_TOP = 0.02  # 머리 위 최소 여백 (화면 높이 대비)
SOLO_PROMPT = ("{text} Full body, the whole character visible. Draw {name} exactly as in <ref_image_0>: same shape, colors, outfit "
               "and accessories. Plain pure white background, no floor and no shadow on the ground. Only this one character. {style} "
               "{no_text}")
# 다듬기에 그 씬의 상황 문장을 넣는다: 캐릭터마다 혼자 그리면 서로를 몰라 건네기·안기 같은 닿는 동작이 없다. 상황을 알려 주니 다듬기가
# 둘 사이에 칫솔을 그려 넣었다 (엄마가 퐁퐁이에게 칫솔 건네기: 알려 주지 않으면 0/3, 알려 주면 6/6, 캐릭터는 그대로)
HARMONIZE_PROMPT = ("Edit <ref_image_0>. Make it one natural picture of this scene: {scene} The characters stand in the "
                    "place with soft contact shadows under their feet and the same light as the background. Keep every character "
                    "exactly as it is: same shape, size, position, face, colors, outfit and accessories; only the paws may move a little "
                    "to hold or touch what the scene says. Keep the background the same. {style} {no_text}")
HARMONIZE_AIR_PROMPT = ("Edit <ref_image_0>. Make it one natural picture of this scene: {scene} Blend the lighting softly with "
                        "the background without adding any ground shadows or extra legs or feet. Keep every character exactly as it is: "
                        "same shape, size, position, face, colors, outfit and accessories. Keep the background the same. {style} {no_text}")
AIR_RX = re.compile(r"\b(?:fly|flies|flying|float|floats|floating|hover|hovers|hovering|soar|soars|soaring|mid-air)\b", re.I)


def paste_layout(s, heights):
    """따로 그려 붙일 자리: 캐릭터마다 (가운데 x, 발 y, 크기) 화면 대비. 크기는 카메라 크기 × 키. full shot은 가장 큰 캐릭터가
    PASTE_MAX를 넘으면 모두 같은 비율로 줄이고, 가까운 카메라는 발이 화면 아래로 나가 몸 위쪽이 보인다. 자리(spots)가 없으면 고르게.
    s['feet'](캐릭터별 높이 비율)가 있으면 비행·공중 부유 높이를 따로 지정한다."""
    cam = (s.get("camera") or "").lower()
    kind = "close" if "close" in cam else "medium" if "medium" in cam else "full"
    unit = min(PASTE_H["full"], PASTE_MAX / max(heights)) if kind == "full" else PASTE_H[kind]
    foot = PASTE_FOOT + 0.35 * (unit - PASTE_H["full"])  # ponytail: 가까울수록 발을 화면 밖으로, 어림값
    n = len(heights)
    xs = s["spots"] if len(s.get("spots") or []) == n else [(i + 1) / (n + 1) for i in range(n)]
    if n > 1 and min(abs(u - v) for u, v in itertools.combinations(xs, 2)) < 0.05:
        # 같은 자리(둘 다 'at the center')면 겹쳐 붙어 다듬기가 두 캐릭터를 한 몸으로 합쳤다 (충치 동화 씬 29): 콘티 위치 순서로 고르게
        rank, pos = {"left": 0, "center": 1, "right": 2}, s.get("positions") or []
        order = sorted(range(n), key=lambda i: (xs[i], rank.get(pos[i] if i < len(pos) else "", 1), i))
        xs = [(order.index(i) + 1) / (n + 1) for i in range(n)]
    feet = s["feet"] if len(s.get("feet") or []) == n else [foot] * n
    return [(x, f, unit * h) for x, f, h in zip(xs, feet, heights)]


def _cutout(img):
    """흰 배경에 혼자 그린 캐릭터 → 캐릭터만 남긴 RGBA, 캐릭터 상자로 자른다. 가장자리와 이어진 흰색을 지운다 (윤곽선에서 멈춘다).
    ponytail: 윤곽선 있는 2D에 맞춘 방법. 3D는 흰 몸과 흰 배경이 이어지면 몸까지 지워질 수 있다 (그러면 SAM2로)."""
    from scipy import ndimage

    a = np.asarray(img.convert("RGB")).astype(int)
    lab, _ = ndimage.label(a.min(-1) > 235)
    edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    alpha = Image.fromarray(((~np.isin(lab, list(edge))) * 255).astype(np.uint8))
    out = img.convert("RGBA")
    out.putalpha(alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1)))
    return out.crop(out.getbbox())


def _keyframe_paste(proj, s, chars, names, bg, loras, out, seed):
    """따로 그려 붙이기 후보 하나: 캐릭터마다 혼자 그린 그림(solo_<후보>_<번호>.png) → 오려 배경 그림에 붙인 그림(paste_<후보>) →
    LoRA 없이 다듬은 그림(out). 큰 캐릭터를 먼저(뒤에) 붙인다."""
    d, walk, anats = out.parent, gaits(proj), anatomies(proj)
    em, who = s.get("emotions") or [], s["cast"]
    layout = paste_layout(s, [char_height(proj, k) for k in who])
    canvas = ImageOps.fit(Image.open(bg).convert("RGB"), (W, H))
    cuts = []
    for i, k in enumerate(who):
        name, lora, text = names[k - 1], loras.get(k), s["keyframe_cast"][i]
        Name = f"{name[:1].upper()}{name[1:]}"
        face = f"{Name} has {EMOTIONS[em[i]]['face']}." if len(em) == len(who) and em[i] in EMOTIONS else ""
        text = " ".join(x for x in (text, gait_text({"cast": [k]}, names, walk, text), anatomy_text({"cast": [k]}, names, anats), face,
                                    f"{Name} is {lora[1]}." if lora else "") if x)
        solo = d / f"solo_{out.stem}_{k}.png"
        if not solo.exists():
            comfy("keyframe.json", [_on_white(chars[k - 1][0])], solo, loras=[(lora[0], PASTE_LORA)] if lora else [],
                  prompt=restyle(SOLO_PROMPT.format(text=text, name=name, style=STYLE, no_text=NO_TEXT)),
                  seed=seed, width=1024, height=1024)
        cuts.append(_cutout(Image.open(solo)))
    for i in sorted(range(len(who)), key=lambda i: -layout[i][2]):  # ponytail: 겹치면 큰 캐릭터가 뒤 (앞뒤를 정하는 칸은 아직 없다)
        x, foot, h = layout[i]
        c = cuts[i].resize((max(1, round(cuts[i].width * h * H / cuts[i].height)), round(h * H)), Image.LANCZOS)
        # 화면 안에 붙인다: 자리가 끝이면 옆으로 잘렸고(충치 씬 34, 0.08·0.92), 가까운 카메라에서 키 큰 캐릭터는 머리가 잘렸다 (1.3이면 29%).
        # 발은 아래로 나가도 된다 (가까운 카메라)
        left = min(max(round(x * W - c.width / 2), 0), max(W - c.width, 0))
        canvas.paste(c, (left, max(round(foot * H - c.height), round(PASTE_TOP * H))), c)
    canvas.save(d / f"paste_{out.name}")
    scene = _clean_kf(s["keyframe_prompt"], s.get("background", "").strip().rstrip(".")).strip()
    # LoRA 없는 캐릭터는 다듬기가 생김새를 바꿨다 (충치 괴물이 가늘고 비웃는 얼굴로): 그 원본만 함께 넣는다. LoRA 캐릭터까지 넣으면
    # 크기·자리가 더 바뀌고 한 캐릭터가 다른 캐릭터를 가렸다 (2026-11 시험: 최저 유사도 평균 합성 그림만 0.68, 모두 0.78, 이 방식 0.81)
    plain = [k for k in who if not loras.get(k)]
    if len(plain) >= 2:
        # 36GB RAM에서 참조 3장 이상이면 40GB 스왑 정체 → LoRA 없는 캐릭터 원본을 한 장(ref_image)으로 합쳐 2장 유지
        h_refs = [canvas, ref_image(proj, plain)]
        ref = (" <ref_image_1> shows the original look of " + ", ".join(names[k - 1] for k in plain)
               + " from left to right: keep each of them exactly as in <ref_image_1> (same shape, colors, outfit and accessories).")
    else:
        h_refs = [canvas] + [_on_white(chars[k - 1][0]) for k in plain]
        ref = (f" <ref_image_1> shows the original look of {names[plain[0] - 1]}: keep that character "
               "exactly as in its reference image (same shape, colors, outfit and accessories).") if plain else ""
    h_tpl = HARMONIZE_AIR_PROMPT if AIR_RX.search(scene) else HARMONIZE_PROMPT
    comfy("keyframe.json", h_refs, out,
          prompt=restyle(h_tpl.format(scene=scene, style=STYLE, no_text=NO_TEXT)) + ref, seed=seed, width=W, height=H)


def char_refs(proj, who):
    """캐릭터별 검수 기준: [(영어 이름, 흰 배경 원본), ...] (who 순서)."""
    m = _load(proj / "manifest.json")
    names, chars = m.get("story", {}).get("characters"), characters(proj)
    return [(names[k - 1] if names else f"character {k}", _on_white(chars[k - 1][0])) for k in who]


def _checker(embed):
    """SAM2 캐릭터 검수기 (checks.py). torch를 올리므로 별도 프로세스(_sub)에서만 쓴다. 처음 쓸 때 SAM2 모델을 받는다."""
    import checks

    return checks.Checker(embed, SAM_MODEL, CHAR_LIMITS)


# 귀 모양 질문 (VLM). 기준 그림이나 '기준은 늘어진 귀' 같은 설명을 같이 주면 VLM이 그 말을 따라 116장 모두 '늘어진 귀'라고 답했다.
# 머리 부분만 주고 모양만 물으면 고양이 귀로 바뀐 퐁퐁이를 잡았다. 머리핀(엄마)·돌아서 가려진 뒤쪽 귀를 '선 귀'로 착각해서 마지막 두 문장을
# 넣었다 (2026-12 시험: 116장 중 고양이 귀 1장과 곰 인형을 캐릭터로 잡은 1장만 걸림). 기준 그림에도 같은 질문을 해 기대 모양을 정한다.
# 그래도 FLUX 3 그림에서는 머리 위로 눕거나 넘어간 귀와 초승달 머리핀을 '선 귀'로 읽어 맞는 그림 12/174장을 걸렀다. 그래서 귀마다 나눈
# 모양은 쓰지 않고 이 질문에서는 귀 개수만 쓰고(귀 4개 오류), '고양이 귀가 있나'를 따로 묻는다 (CAT_EAR_PROMPT, 2026-12 시험 176장:
# 진짜 오류 2/2, 잘못 거름 0/174)
EAR_PROMPT = ("Look at the ears of this cartoon animal's head. How many ears can you see? For each visible ear, from the viewer's left to "
              "right, say whether it STANDS UP with a pointed triangular tip (like a cat) or HANGS DOWN softly beside the face (like a "
              "floppy-eared puppy). Hair clips, bows and other accessories are not ears. An ear that is partly hidden behind the head, with "
              "only its rounded top showing, is a floppy ear if what you see is soft and rounded; only call it STANDS UP if a pointed tip "
              "clearly sticks up.")
EAR_SCHEMA = {"type": "object", "properties": {"count": {"type": "integer"}, "ears": {"type": "array", "items": {
    "type": "string", "enum": ["stands_up_pointed", "hangs_down_floppy"]}}}, "required": ["count", "ears"]}
CAT_EAR_PROMPT = ("Look at this cartoon animal's head. Does it have any ear shaped like a cat's ear: a short triangle that stands straight up "
                  "from the top of the head and ends in a sharp pointed tip? Long soft ears that hang down, lie flat on the head or are swept "
                  "back do NOT count, and hair clips, crescent moons, stars, bows and other accessories are NOT ears.")
CAT_EAR_SCHEMA = {"type": "object", "properties": {"cat_ear": {"type": "boolean"}}, "required": ["cat_ear"]}
_ref_ears = {}


def _ask_vlm(images, prompt, schema, key, num_predict=256):
    """그림들(PIL)에 질문 하나 → 답의 key 값. 끝내 못 읽으면 None."""
    for t in range(VLM_TRIES):
        resp = ollama.chat(model=vlm_model(), messages=[{"role": "user", "content": prompt, "images": [_jpeg(x) for x in images]}],
                           format=schema, options={"temperature": 0 if t == 0 else 0.5, "num_predict": num_predict}, keep_alive=LLM_KEEP_ALIVE)
        try:
            return json.loads(resp.message.content)[key]
        except (ValueError, KeyError, TypeError):
            pass
    return None


def ear_look(img):
    """머리 그림 → {"count": 보이는 귀 개수, "cat": 고양이 귀가 있는지}. 끝내 못 읽으면 None (검사하지 않는다)."""
    count = _ask_vlm([img], EAR_PROMPT, EAR_SCHEMA, "count")
    cat = _ask_vlm([img], CAT_EAR_PROMPT, CAT_EAR_SCHEMA, "cat_ear")
    return None if count is None or cat is None else {"count": count, "cat": cat}


def ear_problems(proj, who, names, chars, cand, ears):
    """후보의 캐릭터별 귀가 기준 그림과 같은지 (ears: kf_chars.json의 머리 상자): 기준에 없는 고양이 귀가 있거나 귀가 기준보다 많으면 문제.
    귀가 적은 건 보지 않는다 (고개를 돌리면 가려진다). 기준 그림에 귀가 없으면 묻지 않는다. → 문제 목록"""
    import checks

    out = []
    for k in who:
        name = names[k - 1] if names else f"character {k}"
        if name not in ears:
            continue
        path = chars[k - 1][0]
        if (key := (str(path), path.stat().st_mtime)) not in _ref_ears:  # 기준 그림 머리(윗부분 절반)에 같은 질문
            ref = _on_white(path)
            x0, y0, x1, y1 = checks.content_box(ref)
            _ref_ears[key] = ear_look(ref.crop((x0, y0, x1, y0 + (y1 - y0) // 2)))
        want = _ref_ears[key]
        if not want or not want["count"]:  # 귀가 없는 캐릭터 (칫솔·괴물) 또는 답을 못 읽음
            continue
        got = ear_look(Image.open(cand).convert("RGB").crop(tuple(ears[name]["head"])))
        if got and got["cat"] and not want["cat"]:
            out.append(f"{name}: 귀 모양이 기준과 다름 (고양이처럼 선 뾰족한 귀)")
        elif got and got["count"] > want["count"]:
            out.append(f"{name}: 귀 모양이 기준과 다름 (귀 {got['count']}개, 기준 {want['count']}개)")
    return out


def ear_marks(checker, r, crefs, lr_refs):
    """캐릭터별 귀 검사 재료: SAM2에 다시 물어 귀까지 넣은 영역(Checker.wholes)으로 좌우 색 판정(checks.lr_verdict, 좌우가 같은
    캐릭터는 None)과 귀 모양 질문(_keyframe의 ear_problems)에 보낼 머리 상자(원래 그림 좌표). 못 찾은 캐릭터는 뺀다."""
    import checks

    out = {}
    for (name, _), mask in zip(crefs, r["masks"]):
        if mask is None or name not in r["boxes"]:
            continue
        whole = checker.wholes(r["frame"], [mask])[0]
        out[name] = {"lr": checks.lr_verdict(r["frame"], whole, lr_refs[name]) if lr_refs[name] else None,
                     "head": [round(v * r["ratio"]) for v in checks.head_box(whole)]}
    return out


def keyframe_score(proj):
    """키프레임 후보마다 등장 캐릭터 원본과의 DINOv2 유사도를 매긴다 (별도 프로세스에서 실행).
    CHAR_CHECK면 SAM2로 캐릭터를 하나씩 찾아 원본과 비교해 가장 낮은 값을 점수로 쓰고(컷 전환이라 CUT_CHAR_SIM_MIN으로 엄격하게),
    두 캐릭터가 합쳐졌는지·같은 캐릭터가 두 번 나왔는지 본다 (kf_chars.json)."""
    import checks

    embed, checker = _dino(), None
    n_chars, refs, lr_refs = len(characters(proj)), {}, {}
    for s in _load(proj / "manifest.json")["scenes"]:
        d = scene_dir(proj, s["id"])
        new = sorted(d.glob("kf*_*.png"))
        scores = _load(d / "kf_scores.json") or {}
        new = [c for c in new if c.name not in scores]
        if not new:
            continue
        who = tuple(cast(s, n_chars))
        if not who:  # 캐릭터 없는 장면: 비교할 원본이 없다
            _save(d / "kf_scores.json", scores | {c.name: 1.0 for c in new})
            continue
        if who not in refs:
            refs[who] = embed([ref_image(proj, who)])
        if CHAR_CHECK and not detail(s):  # 부분 클로즈업은 캐릭터 전체를 찾을 수 없다 (화면 전체 유사도로 줄만 세운다)
            checker = checker or _checker(embed)
            found = _load(d / "kf_chars.json") or {}
            crefs = char_refs(proj, who)
            for name, ref in crefs:
                if name not in lr_refs:
                    lr_refs[name] = checks.lr_reference(ref)
            for c in new:
                r = checker.find(Image.open(c).convert("RGB"), crefs, CUT_CHAR_SIM_MIN)
                marks = ear_marks(checker, r, crefs, lr_refs)
                found[c.name] = {"sims": r["sims"], "problems": r["problems"], "ears": marks}
                found[c.name]["problems"] += [f"{n}: 좌우 바뀜 (한쪽에만 있는 귀·무늬 색이 반대쪽에)" for n, e in found[c.name]["ears"].items()
                                              if e["lr"] == "flip"]
            _save(d / "kf_chars.json", found)
        for c in new:
            # 화면 전체 유사도는 배경이 좌우한다 (욕실 0.2, 풀밭 0.8). 캐릭터별 검수가 있으면 잘라 본 캐릭터 유사도로 줄 세운다
            scores[c.name] = (min(found[c.name]["sims"].values()) if CHAR_CHECK and not detail(s) else
                              round((embed([Image.open(c).convert("RGB")]) @ refs[who].T).item(), 3))
        _save(d / "kf_scores.json", scores)


# ── 6~7. 영상 생성 + 검수 ────────────────────────────────────────


def _frames(video, w=256, h=144):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _on_white(path):
    """투명 배경 캐릭터 원본은 흰 배경에 얹는다 (그냥 RGB로 바꾸면 검은 배경이 된다)."""
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, "white")
    return Image.alpha_composite(bg, img).convert("RGB")


def flicker(frames):
    """프레임 간 변화량의 최대치 / 중앙값. 움직임이 많아도 꾸준하면 낮고, 한 번 확 바뀌면 높다."""
    gray = frames.mean(-1)
    diffs = np.abs(np.diff(gray, axis=0)).mean((1, 2))
    return float(diffs.max() / (np.median(diffs) + 1))


DINO_BATCH = 16


def _dino():
    """DINOv2 이미지 임베딩 함수. torch를 올리므로 별도 프로세스(_sub)에서만 쓴다."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device).eval()

    def embed(images):  # 늘 DINO_BATCH장씩 (모자라면 마지막 그림으로 채운다): 묶음 크기가 매번 다르면 MPS 메모리가 크기마다 쌓였다
        outs = []
        for i in range(0, len(images), DINO_BATCH):
            chunk = list(images[i:i + DINO_BATCH])
            with torch.no_grad():
                out = model(**proc(images=chunk + chunk[-1:] * (DINO_BATCH - len(chunk)), return_tensors="pt").to(device)).pooler_output
            outs.append(out[:len(chunk)])
        return torch.nn.functional.normalize(torch.cat(outs), dim=-1)

    return embed


def score(proj):
    """점수가 없는 후보 클립 전부에 수치 지표를 매긴다 (별도 프로세스에서 실행).
    CHAR_CHECK면 시작 이미지에서 SAM2로 캐릭터를 하나씩 찾고(chars.json), 클립마다 SAM2_FRAMES 프레임 동안 따라가며
    캐릭터별 원본 유사도와 모양 급변(팔다리가 생기거나 몸이 쪼개짐·사라짐·두 캐릭터가 겹침)을 본다 → scores의 chars·problems."""
    embed, checker = _dino(), None
    # 그 씬에 나오는 캐릭터 원본과 비교한다. 클립을 이어 붙이며 캐릭터가 조금씩 변해 가는 것도 잡으려면
    # 시작 프레임이 아니라 원본이 기준이어야 한다
    n_chars, refs, m = len(characters(proj)), {}, _load(proj / "manifest.json")
    mo_min = TALE_MOTION_MIN
    for s in m["scenes"]:
        d = scene_dir(proj, s["id"])
        if not d.exists():
            continue
        who = tuple(cast(s, n_chars))
        if who not in refs:
            refs[who] = embed([ref_image(proj, who)]) if who else None
        ref = refs[who] if who else embed([_on_white(start_image(proj, s))])  # 캐릭터 없는 장면: 시작 그림이 기준
        path = d / "scores.json"
        scores = _load(path) or {}
        for c in sorted(d.glob("c*_*.mp4")):
            if c.name in scores:
                continue
            frames = _frames(c)
            idx = np.linspace(0, len(frames) - 1, 8).astype(int)
            sim = (embed([Image.fromarray(frames[i]) for i in idx]) @ ref.T).min().item()
            scores[c.name] = {"dino": round(sim, 3), "flicker": round(flicker(frames), 2)}
            if CHAR_CHECK and who and not detail(s):  # 부분 클로즈업은 캐릭터 전체를 따라갈 수 없다 (VLM이 부위를 본다)
                checker = checker or _checker(embed)
                found = _start_chars(proj, s, who, checker)
                small = _frames(c, W // 2, H // 2)
                pick = [small[i] for i in np.linspace(0, len(small) - 1, SAM_FRAMES).astype(int)]
                # 캐릭터 자리는 시작 그림 좌표다. 해상도를 올리기 전에 만든 시작 그림(1024×576)이면 배율이 다르다
                scores[c.name].update(checker.track(pick, char_refs(proj, who), found, scale=(W // 2) / start_size(proj, s)[0],
                                                    sim_min=CHAR_SIM_MIN))
            mo = clip_motion(frames, motion_boxes(proj, s, frames.shape[2] / start_size(proj, s)[0]), clip_fps(c))
            scores[c.name]["motion"] = mo
            if mo < mo_min:
                scores[c.name].setdefault("problems", []).append(f"{MOTION_LOW} (변화량 {mo} < {mo_min})")
        _save(path, scores)


MOTION_LOW = "움직임 적음"


def motion_amount(frames, box=None, fps=FPS):
    """클립이 얼마나 움직이는지: 1초에 box 폭의 몇 %만큼 움직이는지 (box가 없으면 화면 폭 대비).
    step 프레임(0.25초) 간격 밝기 변화를 밝기 기울기로 나눠 움직인 픽셀 수를 어림한다 (|∂I/∂t| ≈ |∇I|·속도). 그냥 밝기 변화량을 쓰면
    단색 캐릭터는 가장자리만 바뀌어 크게 뛰어도 작게 나온다. 장면이 서서히 바뀌는 순간에 흔들리지 않게 프레임 쌍의 가운뎃값을 쓴다.
    box(x0, y0, x1, y1, frames 좌표)가 있으면 그 안만 (캐릭터가 움직였는지를 보려고 나머지 배경은 뺀다)."""
    g, step = np.asarray(frames, np.float32).mean(-1), max(1, round(fps / 4))  # 0.25초 간격 (2D 12fps 클립은 3프레임)
    if box:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        g = g[:, max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    if len(g) < 2 or g.shape[1] < 2 or g.shape[2] < 2:
        return 0.0
    step = min(step, len(g) - 1)
    a, b = g[:-step], g[step:]
    gy, gx = np.gradient(a, axis=(1, 2))
    px = np.abs(b - a).sum((1, 2)) / (np.hypot(gx, gy).sum((1, 2)) + 1e-6)
    return round(float(np.median(px) / g.shape[2] * 100 * fps / step), 2)


def start_size(proj, s):
    """씬 시작 그림의 크기 (캐릭터 자리 chars.json이 이 좌표다). 없으면 생성 해상도."""
    f = start_image(proj, s)
    if f.exists():
        with Image.open(f) as im:
            return im.size
    return W, H


def motion_boxes(proj, s, scale):
    """움직임을 잴 자리: 시작 그림에서 찾은 캐릭터 상자(chars.json)마다 둘레를 넓힌 것 (뛰어오르거나 옆으로 가도 들어오게),
    프레임 크기 배율(scale)로. 부분 클로즈업(부위가 화면 가득)이거나 자리를 모르면 [] (화면 전체).
    캐릭터마다 따로 잰다: 둘을 한 상자로 감싸면 폭이 넓어져 같은 동작이 절반으로 나왔다 (응가송: 혼자 뛰는 씬 5~8, 둘이 뛰는 씬은
    2~3. 캐릭터별로 재니 둘 다 5~8). 기준값(MOTION_MIN·MOTION_MAX)을 캐릭터 수와 상관없이 쓰려면 같은 잣대여야 한다."""
    if detail(s):
        return []
    boxes = list(((_load(scene_dir(proj, s["id"]) / "chars.json") or {}).get("boxes") or {}).values())
    if not boxes and s.get("positions"):  # 캐릭터별 검수를 끈 경우: 기획의 가로 자리로 어림
        boxes = [[(POSITIONS[x] - 0.12) * W, 0.3 * H, (POSITIONS[x] + 0.12) * W, 0.95 * H] for x in s["positions"]]
    out = []
    for x0, y0, x1, y1 in boxes:
        px, py = (x1 - x0) * 0.25, (y1 - y0) * 0.25
        out.append([(x0 - px) * scale, (y0 - py) * scale, (x1 + px) * scale, (y1 + py) * scale])
    return out


def clip_motion(frames, boxes, fps=FPS):
    """클립의 움직임: 가장 많이 움직인 캐릭터 기준 (한 명이라도 움직이면 정지가 아니고, 한 명이라도 너무 빠르면 빠르다)."""
    return max(motion_amount(frames, b, fps) for b in boxes) if boxes else motion_amount(frames, fps=fps)


def scene_motion(proj, s):
    """확정한 씬 영상의 움직임 (편집 화면 '정지' 표시용). 정지 화면으로 대체한 씬은 0, 영상이 없으면 None.
    검수 점수에 없으면(이 기능 전 영상) 영상에서 재서 motion.json에 둔다."""
    d = scene_dir(proj, s["id"])
    clip, qa = d / "clip.mp4", _load(d / "qa.json") or {}
    if not clip.exists():
        return None
    if qa.get("fallback") and not qa.get("selected"):
        return 0.0
    if (mo := (_load(d / "scores.json") or {}).get(qa.get("selected"), {}).get("motion")) is not None:
        return mo
    cache = _load(d / "motion.json") or {}
    if cache.get("mtime") != clip.stat().st_mtime:
        try:
            frames = _frames(clip)
        except (subprocess.CalledProcessError, ValueError):  # 읽지 못하는 영상: 표시하지 않는다
            return None
        cache = {"mtime": clip.stat().st_mtime,
                 "motion": clip_motion(frames, motion_boxes(proj, s, frames.shape[2] / start_size(proj, s)[0]))}
        _save(d / "motion.json", cache)
    return cache["motion"]


def _start_chars(proj, s, who, checker):
    """씬 시작 이미지에서 찾은 캐릭터 자리 (클립마다 같은 시작 이미지라 한 번 찾아 chars.json에 둔다)."""
    path = scene_dir(proj, s["id"]) / "chars.json"
    if not (found := _load(path)):
        found = checker.find(Image.open(start_image(proj, s)).convert("RGB"), char_refs(proj, who), CHAR_SIM_MIN)
        for k in ("masks", "frame"):  # 배열은 저장하지 않는다 (track은 boxes만 쓴다)
            found.pop(k, None)
        _save(path, found)
    return found


VLM_SCHEMA = {
    "type": "object",
    # 원본의 옷·소품 → 이유 → 판정 순서로 쓰게 한다 (JSON은 이 순서대로 만들어진다).
    # 원본을 먼저 적게 하지 않으면 영상이 바꿔 그린 조끼를 원본에도 있다고 보고 통과시켰다
    "properties": {"original": {"type": "string"}, "reason": {"type": "string"}, "ok": {"type": "boolean"}},
    "required": ["original", "reason", "ok"],
}
# 영상 검수만: 깨짐(ok)과 따로, 의도한 동작을 실제로 하는지(action)도 받는다 (action_note). 깨짐 판정 뒤에 쓰게 해서 ok가 흔들리지 않게
CLIP_VLM_SCHEMA = {
    "type": "object",
    "properties": {**VLM_SCHEMA["properties"], "action_reason": {"type": "string"}, "action": {"type": "boolean"}},
    "required": [*VLM_SCHEMA["required"], "action_reason", "action"],
}
# 영상 모델은 형태를 뭉개기보다 옷·소품을 다른 것으로 바꿔 그리는 일이 많다 (목도리 → 주머니 조끼, 들고 있던 별 → 넥타이).
# 유사도(DINOv2)로는 이걸 못 가려서 VLM이 원본과 하나하나 비교하게 한다
VLM_PROMPT = f"""첫 번째 이미지는 캐릭터 원본이고(여러 명이면 왼쪽부터 나란히), 나머지 {VLM_FRAMES}장은 어린이 애니메이션 클립에서 시간 순서대로 뽑은 프레임이다.
클립 속 캐릭터가 원본과 달라졌거나 형태가 무너졌는지 판정하라.
먼저 원본 이미지만 보고 캐릭터의 옷·소품·특징을 색까지 빠짐없이 적은 뒤, 프레임마다 그것이 그대로인지 확인한다.
미달:
- 얼굴이나 몸이 녹거나 뭉개짐, 팔다리·눈·손가락 개수 이상, 몸 일부가 갑자기 사라지거나 생김
- 원본에 있는 옷·소품이 사라지거나 다른 것으로 바뀜 (예: 목도리가 조끼로, 들고 있던 물건이 다른 모양으로), 원본에 없는 옷·소품이 생김
- 몸 비율·색·무늬가 원본과 달라짐, 원본과 다른 캐릭터로 바뀜
- 원본에 없는 인물·동물이 나옴, 화면에 글자·말풍선이 있음
- 아이가 무서워할 모습: 이빨·혀가 드러나게 입을 크게 벌림, 찡그리거나 화난 험한 얼굴, 눈이 이상하게 크거나 비어 보임·핏발,
  몸이 비틀리거나 뒤틀림
- original: 원본 캐릭터의 옷·소품·특징 목록 (원본 이미지만 보고)
- reason: 판정 이유 한국어 한 줄 (달라진 것이 있으면 무엇이 어떻게 바뀌었는지)
- ok: 미달 항목이 하나도 없으면 true"""


def _jpeg(img, max_side=1024):
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


KF_VLM_MIN_ITEM = 7
KF_VLM_MIN_SCORE = 8.0
KF_VLM_WEIGHTS = {"character_consistency": 0.40, "anatomy_fingers": 0.35, "toddler_friendliness": 0.25}
KF_VLM_PROMPT = """You are a strict QA art director inspecting 2D children's storybook animation keyframes for toddlers (ages 2-5).

You will receive TWO images in order:
- Image 1: The OFFICIAL CHARACTER REFERENCE SHEET (ground truth for design, colors, proportions, outfit, and 2D line style).
- Image 2: A GENERATED KEYFRAME CANDIDATE to evaluate.

Evaluate Image 2 against Image 1 strictly across 3 criteria (integer scores 0 to 10):
1. character_consistency (0-10):
   - Does the character count match Image 1 without missing, duplicated, or blended characters, and match face shape, ear/hair shape, color palette, outfit/props, proportions, and 2D storybook line weight?
   - Deduct heavily if features bleed between characters, colors shift noticeably, or the art style turns 3D/photorealistic.
2. anatomy_fingers (0-10):
   - Check hands, fingers, paws, arms, legs, and joints carefully.
   - Score 6 or lower and set has_fatal_defect=true if there are extra/merged/missing fingers, twisted limbs, detached/misplaced body parts, or melted anatomy.
3. toddler_friendliness (0-10):
   - Is the facial expression warm, gentle, and reassuring for toddlers, with no unwanted text or speech bubbles?
   - Score 6 or lower and set has_fatal_defect=true if there are uncanny/creepy eyes, distorted mouth with bared teeth/tongue, angry/scary face, scary shadows, harsh neon contrast, or disturbing visual artifacts.

Rules:
- Be conservative. When in doubt about hand deformities or creepy faces, lower the score.
- Output ONLY a single valid JSON object. Do NOT wrap it in markdown fences or add extra commentary."""
KF_VLM_SCHEMA = {
    "type": "object",
    "properties": {
        "character_consistency": {"type": "integer"},
        "anatomy_fingers": {"type": "integer"},
        "toddler_friendliness": {"type": "integer"},
        "has_fatal_defect": {"type": "boolean"},
        "detected_defects": {"type": "array", "items": {"type": "string"}},
        "reason_ko": {"type": "string"},
        "fix_guide_ko": {"type": "string"},
    },
    "required": ["character_consistency", "anatomy_fingers", "toddler_friendliness", "has_fatal_defect",
                 "detected_defects", "reason_ko", "fix_guide_ko"],
}


# 부분 클로즈업: 몸 일부만 보이는 게 정상이다. 보이는 부위가 원본의 같은 부위와 맞는지만 본다
DETAIL_RULE = """이 장면은 캐릭터 몸의 한 부분(이빨·발톱·등판·꼬리 등)을 화면 가득 크게 보여 주는 클로즈업이다.
몸 전체가 안 보이고 일부만 크게 보이는 것은 정상이니 깨짐으로 보지 않는다. 보이는 부위가 원본의 같은 부위와 색·무늬·모양이 맞는지 본다.
깨짐: 보이는 부위의 색·무늬가 원본과 다름, 녹거나 뭉개짐, 원본에 없는 부위(사람 손 등)가 생김, 다른 캐릭터·동물이 나옴,
화면에 글자·말풍선이 있음, 아이가 무서워할 모습 (험하게 노려보는 눈, 피, 뒤틀린 모양. 보여 주려는 부위가 이빨이면 이빨이
보이는 것은 정상이고, 침·혀가 드러나 사납게 보이면 깨짐)."""
KF_VLM_DETAIL_NOTE = ("\n\nSpecial rule for extreme close-up: Image 2 intentionally fills the frame with one body part (e.g. teeth, paw, tail). "
                      "Do NOT penalize for missing the rest of the body; judge texture/color consistency, anatomy, and toddler-safe warmth.")
VLM_DETAIL = f"""첫 번째 이미지는 캐릭터 원본이고, 나머지 {VLM_FRAMES}장은 어린이 애니메이션 클립에서 시간 순서대로 뽑은 프레임이다.
클립 속 캐릭터가 원본과 달라졌거나 형태가 무너졌는지 판정하라.
""" + DETAIL_RULE + """
- original: 원본 캐릭터의 부위별 색·무늬 목록 (원본 이미지만 보고)
- reason: 판정 이유 한국어 한 줄 (달라진 것이 있으면 무엇이 어떻게 바뀌었는지)
- ok: 깨짐이 하나도 없으면 true"""


def expression_note(proj, s):
    """검수 VLM에 알려 줄 의도한 표정 (콘티의 emotions). 원본 그림은 웃는 얼굴이라 알려 주지 않으면 힘주는 얼굴(눈을 꼭 감음)을
    '찡그린 얼굴', 놀란 얼굴을 '원본과 다른 표정'으로 떨어뜨린다 (응가송: 표정이 원본과 다르다는 이유로 미달된 후보가 있었다).
    표정을 안 정한 씬·부분 클로즈업은 ""."""
    em, who = s.get("emotions") or [], s.get("cast") or []
    names = (_load(proj / "manifest.json") or {}).get("story", {}).get("characters") or []
    if detail(s) or not names or len(em) != len(who):
        return ""
    looks = ", ".join(f"{names[k - 1]}: {EMOTIONS[e]['look']}" for k, e in zip(who, em) if e in EMOTIONS and k <= len(names))
    return ("\n\n참고: 이 장면은 일부러 이 표정으로 연기한다 — " + looks + ". 이 표정과 자세가 원본 그림과 다른 것은 깨짐이 아니다. "
            "이빨·혀가 드러나게 입을 크게 벌림, 화난 얼굴, 이상한 눈은 그래도 미달이다.") if looks else ""


def action_note(s):
    """검수 VLM에 알려 줄 이 씬의 동작 (콘티의 장면 설명과 움직임 프롬프트). 움직임 기준만 넘으면 크게 움직인 후보부터 골라서
    가사 행동(배 문지르기, 노크, 손 흔들어 인사) 대신 깡충·돌기를 한 후보가 뽑혔다 (응가송). 동작이 없는 씬은 ""."""
    want = " / ".join(x for x in (s.get("description"), s.get("motion_prompt")) if x)
    return ("\n\n이 클립에서 캐릭터가 해야 하는 동작: " + want + "\n- action_reason: 프레임에서 그 동작(첫째 동작)이 보이는지 한국어 한 줄"
            "\n- action: 그 동작을 실제로 하면 true (다른 동작을 하거나 거의 움직이지 않으면 false). ok 판정과는 따로다") if want else ""


def _parse_kf_vlm(out):
    c = max(0, min(10, int(out["character_consistency"])))
    a = max(0, min(10, int(out["anatomy_fingers"])))
    t = max(0, min(10, int(out["toddler_friendliness"])))
    fatal = bool(out.get("has_fatal_defect", False))
    weighted = round(sum(s * w for s, w in zip((c, a, t), KF_VLM_WEIGHTS.values())), 2)
    passed = not fatal and min(c, a, t) >= KF_VLM_MIN_ITEM and weighted >= KF_VLM_MIN_SCORE
    reason_ko = str(out.get("reason_ko", "")).strip()
    return {
        "character_consistency": c, "anatomy_fingers": a, "toddler_friendliness": t,
        "weighted_score": weighted, "has_fatal_defect": fatal,
        "detected_defects": [str(x) for x in (out.get("detected_defects") or [])],
        "reason_ko": reason_ko, "fix_guide_ko": str(out.get("fix_guide_ko", "")).strip(),
        "ok": passed, "reason": reason_ko,
    }


def vlm_keyframe(proj, s, img):
    if not (who := cast(s, len(characters(proj)))):
        return {"character_consistency": 10, "anatomy_fingers": 10, "toddler_friendliness": 10, "weighted_score": 10.0,
                "has_fatal_defect": False, "detected_defects": [], "reason_ko": "캐릭터 없는 장면", "fix_guide_ko": "",
                "ok": True, "reason": "캐릭터 없는 장면"}
    images = [_jpeg(ref_image(proj, who)), _jpeg(Image.open(img).convert("RGB"))]
    prompt = KF_VLM_PROMPT + (KF_VLM_DETAIL_NOTE if detail(s) else expression_note(proj, s))
    return _vlm(prompt, images, KF_VLM_SCHEMA)


# 영상에 원본에 없는 꼬리가 생기는지: 영상 검수(VLM_PROMPT)는 6프레임을 한꺼번에 보고 꼬리 생긴 영상 4개를 모두 통과시켰다. 프레임마다
# 크게(1024×576) 캐릭터 원본과 함께 보여 주고 꼬리만 물으니 4/4, 꼬리 없는 영상 38개 중 잘못 거름 0 (2026-12 충치 프로젝트 42개).
# 이유를 먼저 쓰게 한다: 답 칸이 먼저면 '아니오'를 정해 놓고 이유엔 '네, 4번 프레임에 꼬리'라고 썼다.
# 답 칸 이름은 yes: has_tail로 바꾸니 꼬리가 한 프레임에만 보이는 영상(10번)을 놓쳤다
TAIL_PROMPT = ("Image 1 is the official reference of ONE cartoon character. Image 2 is one frame from an animation clip that contains this "
               "character (other characters, toys or props may also appear).\nLook only at THIS character in the frames. Does it have a tail "
               "(a body part sticking out from its back or bottom) in Image 2? The reference character has no tail. Toys, furniture, scarves "
               "and other characters are not its tail. First write reason_ko: one short Korean sentence about what you see, then answer yes.")
TAIL_SCHEMA = {"type": "object", "properties": {"reason_ko": {"type": "string"}, "yes": {"type": "boolean"}},
               "required": ["reason_ko", "yes"]}


def extra_tail(proj, s, clip):
    """설명에 꼬리가 없는 등장 캐릭터마다 영상 프레임(VLM_FRAMES장)을 한 장씩 물어 꼬리가 생긴 곳 → 문제 목록 (캐릭터마다 처음 걸린 프레임)."""
    chars = characters(proj)
    names = (_load(proj / "manifest.json") or {}).get("story", {}).get("characters") or []
    todo = [k for k in cast(s, len(chars)) if missing_parts("tail", [chars[k - 1][1]])]
    if not todo:
        return []
    frames = _frames(clip, 1024, 576)
    picks = [Image.fromarray(frames[i]) for i in np.linspace(0, len(frames) - 1, VLM_FRAMES).astype(int)]
    out = []
    for k in todo:
        ref = _on_white(chars[k - 1][0])
        for n, f in enumerate(picks, 1):
            if _ask_vlm([ref, f], TAIL_PROMPT, TAIL_SCHEMA, "yes", num_predict=768):
                out.append(f"{names[k - 1] if k <= len(names) else f'캐릭터 {k}'}: 원본에 없는 꼬리가 생김 ({n}번째 프레임)")
                break
    return out


def vlm_check(proj, s, clip):
    if not (who := cast(s, len(characters(proj)))):
        return {"ok": True, "reason": "캐릭터 없는 장면", "action": True}
    frames = _frames(clip, 640, 360)  # 작은 소품이 바뀐 것도 보이게
    idx = np.linspace(0, len(frames) - 1, VLM_FRAMES).astype(int)
    images = [_jpeg(ref_image(proj, who))] + [_jpeg(Image.fromarray(frames[i])) for i in idx]
    note = action_note(s)
    v = _vlm((VLM_DETAIL if detail(s) else VLM_PROMPT) + expression_note(proj, s) + note, images,
             CLIP_VLM_SCHEMA if note else VLM_SCHEMA)
    if tails := extra_tail(proj, s, clip):
        v = {**v, "ok": False, "reason": " / ".join(tails + [v.get("reason", "")]).rstrip(" /"), "tail": tails}
    return v


def _vlm(prompt, images, schema=VLM_SCHEMA):
    """VLM 판정. 답이 비거나 형식이 틀리면 VLM_TRIES번까지 다시 묻고(다시 물을 때는 온도를 조금 올린다),
    끝내 못 읽으면 미달로 본다. 판정 하나 때문에 밤새 돌던 실행이 멈추지 않게 한다."""
    for t in range(VLM_TRIES):
        resp = ollama.chat(
            model=vlm_model(),
            messages=[{"role": "user", "content": prompt, "images": images}],
            format=schema,
            options={"temperature": 0 if t == 0 else 0.5, "num_predict": 1024},  # 길게 늘어지는 답을 끊는다
            keep_alive=LLM_KEEP_ALIVE,
        )
        try:
            raw = resp.message.content.strip()
            a, b = raw.find("{"), raw.rfind("}")
            out = json.loads(raw[a:b + 1] if a != -1 and b > a else raw)
            if schema is KF_VLM_SCHEMA:
                return _parse_kf_vlm(out)
            if isinstance(out.get("ok"), bool):
                got = {"ok": out["ok"], "reason": str(out.get("reason", ""))}
                if isinstance(out.get("action"), bool):
                    got.update(action=out["action"], action_reason=str(out.get("action_reason", "")))
                return got
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        print(f"VLM 답을 읽지 못해 다시 묻습니다 ({t + 1}/{VLM_TRIES}): {resp.message.content[:80]!r}", flush=True)
    if schema is KF_VLM_SCHEMA:
        return {"character_consistency": 0, "anatomy_fingers": 0, "toddler_friendliness": 0, "weighted_score": 0.0,
                "has_fatal_defect": True, "detected_defects": ["json_parse_error"],
                "reason_ko": "VLM 답을 읽지 못했습니다 (미달로 처리)", "fix_guide_ko": "원본 이미지를 직접 육안 확인하세요.",
                "ok": False, "reason": "VLM 답을 읽지 못했습니다 (미달로 처리)"}
    return {"ok": False, "reason": "VLM 답을 읽지 못했습니다 (미달로 처리)"}


# 정지 컷 카메라 워크 (분석서 수정 5): (시작 배율, 끝 배율, 가로 자리 시작, 끝 — 0 왼쪽 끝·1 오른쪽 끝). 시작·끝을 부드럽게 (smoothstep)
STILL_MOVES = {"zoom_in": (1.0, 1.10, .5, .5), "zoom_in_slow": (1.0, 1.05, .5, .5), "zoom_out": (1.10, 1.0, .5, .5),
               "pan_right": (1.10, 1.10, 0.0, 1.0), "pan_left": (1.10, 1.10, 1.0, 0.0)}
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]  # 중간 파일도 표시 (없으면 BT.601로 읽혀 어둡고 푸르다)


def still_move(s, scenes=None):
    """정지 컷의 카메라 움직임 (구도 규칙): 클로즈업은 아주 천천히 줌인, 와이드·풀샷·인서트는 줌인, 미디엄은 캐릭터 자리 쪽에서
    반대쪽으로 이동 (왼쪽 자리 → 오른쪽으로), 가운데면 줌아웃.
    같은 컷의 AI 영상과 맞닿으면 그쪽 끝을 원래 크기로 맞춘다: 줌인한 채 끝나고 다음 AI 영상이 원래 크기로 시작하면 화면이 물러나 보였다
    (2026-12 시험 씬 0→1, 5→6). 다음이 이어지면 줌아웃, 앞에서 이어지면 원래 크기에서 시작하는 움직임, 둘 다면 미세 줌 왕복(None).
    ponytail: 같은 컷의 정지 컷끼리는 맞추지 않는다 (드물다)"""
    nxt = scenes[s["id"] + 1] if scenes and s["id"] + 1 < len(scenes) else None
    prv = scenes[s["id"] - 1] if scenes and s["id"] > 0 else None
    into = nxt is not None and not is_shot(nxt) and not nxt.get("static")
    after = prv is not None and not is_shot(s) and not prv.get("static")
    if into:
        return None if after else "zoom_out"
    shot = str(s.get("camera", "")).split(",")[0].strip()
    if shot == "close-up":
        return "zoom_in_slow"
    if shot in ("wide shot", "full shot") or not s.get("cast"):
        return "zoom_in"
    pos = (s.get("positions") or ["center"])[0] if len(s.get("cast") or []) == 1 else "center"
    move = {"left": "pan_right", "right": "pan_left"}.get(pos, "zoom_out")
    return "zoom_in" if after and STILL_MOVES[move][0] != 1.0 else move


FLIPBOOK_KO = re.compile(r"절레절레|도리도리|부들부들|덜덜")
FLIPBOOK_INTERVAL = 0.30  # 플립북 2장 교차 간격 (초)
FLIPBOOK_PROMPT = (
    "Edit <ref_image_0>. Tilt the character's head gently to the viewer's {side} with two small soft hand-drawn "
    "curved comic motion lines beside the head showing a playful shaking motion. Keep the exact same character "
    "shape, ear colors, outfit, expression, camera framing, background and art style as <ref_image_0>. {style} {no_text}"
)


def auto_flipbook(s):
    """반복 동작(절레절레·도리도리·부들부들·덜덜) 1인 컷: AI 영상 대신 만화 동작선 2장 교차 플립북."""
    return (len(s.get("cast") or []) == 1
            and bool(FLIPBOOK_KO.search(f"{s.get('lyrics', '')} {s.get('description', '')}")))


def auto_still(s, prev):
    """동화 정지 컷 자동 배정 (분석서 수정 5, 컷의 30% 안팎): AI 영상 대신 키프레임에 카메라 워크. 새 장소 첫 와이드·풀샷(도입),
    캐릭터 없는 인서트, 활짝 웃음·졸림 클로즈업 (입을 크게 벌린 얼굴은 영상 모델이 이를 그릴 수 있고, 잠든 얼굴은 움직일 것이 없다)."""
    shot = str(s.get("camera", "")).split(",")[0].strip()
    new_place = s.get("shot") and (prev is None or prev["location"] != s["location"])
    return bool(not s.get("cast") or (new_place and shot in ("wide shot", "full shot"))
                or (shot == "close-up" and {"beaming", "sleepy"} & set(s.get("emotions") or [])))


def flipbook_clip(proj, s, keyframe, out, frames, interval=FLIPBOOK_INTERVAL):
    """반복 동작 플립북(static='flipbook'): 시작 키프레임에서 좌·우 기울기 + 만화 동작선 2장(flip_a/b.png)을 만들어 interval초 간격으로 교차한다."""
    d = out.parent
    stills = [d / "flip_a.png", d / "flip_b.png"]
    who = s.get("cast") or []
    chars = characters(proj)
    made = False
    if any(not f.exists() for f in stills):
        base = Image.open(keyframe).convert("RGB")
        refs = [base] + ([_on_white(chars[who[0] - 1][0])] if len(who) == 1 and who[0] <= len(chars) else [])
        lora = char_lora(proj, who[0]) if len(who) == 1 else None
        loras = [(lora[0], KF_LORA)] if lora else []
        for idx, (dst, side) in enumerate(zip(stills, ("left", "right"))):
            if not dst.exists():
                pr = FLIPBOOK_PROMPT.format(side=side, style=STYLE, no_text=NO_TEXT)
                if lora:
                    pr += f" The character is {lora[1]}."
                comfy("keyframe.json", refs, dst, loras=loras, prompt=restyle(pr),
                      seed=1000 + s["id"] * 10 + idx, width=W, height=H)
                made = True
        if made:
            comfy_free()
    enc = ["-c:v", "h264_videotoolbox", "-b:v", "8M"] if _has_encoder("h264_videotoolbox") else ["-c:v", "libx264", "-preset", "medium", "-crf", "16"]
    to709 = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    n_segs = max(2, math.ceil((frames / FPS) / interval) + 1)
    lst = d / "flip.txt"
    q = lambda p_: str(p_.resolve()).replace("'", "'\\''")  # noqa: E731
    lst.write_text("".join(f"file '{q(stills[i % 2])}'\nduration {interval:.3f}\n" for i in range(n_segs))
                   + f"file '{q(stills[n_segs % 2])}'\n")
    try:
        _ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-vf", f"scale={W}:{H},fps={FPS},{to709}",
                "-frames:v", str(frames), *enc, *BT709, "-pix_fmt", "yuv420p", "-f", "mp4", str(out.with_suffix(".part")))
        out.with_suffix(".part").rename(out)
    finally:
        lst.unlink(missing_ok=True)


def still_clip(keyframe, out, frames, end=None, zoom=0.04, move=None):
    """정지 컷(STATIC) 및 대체 클립: 시작 이미지에 카메라 워크(move, STILL_MOVES)나 미세 줌(기본 4% 왕복)을 주거나 끝 그림으로 서서히 바꾼다."""
    enc = ["-c:v", "h264_videotoolbox", "-b:v", "8M"] if _has_encoder("h264_videotoolbox") else ["-c:v", "libx264", "-preset", "medium", "-crf", "16"]
    to709 = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    if end:
        sec = frames / FPS
        graph = (f"[0:v]scale={W}:{H},fps={FPS},format=yuv420p[a];[1:v]scale={W}:{H},fps={FPS},format=yuv420p[b];"
                 f"[a][b]xfade=transition=fade:duration={sec * 0.4:.3f}:offset={sec * 0.3:.3f},{to709}")
        _ffmpeg("-loop", "1", "-t", f"{sec:.3f}", "-i", str(keyframe), "-loop", "1", "-t", f"{sec:.3f}", "-i", str(end),
                "-filter_complex", graph, "-frames:v", str(frames), *enc, *BT709,
                "-pix_fmt", "yuv420p", "-f", "mp4", str(out.with_suffix(".part")))
        out.with_suffix(".part").rename(out)
        return
    if move in STILL_MOVES:
        z0, z1, x0, x1 = STILL_MOVES[move]
        e = f"(3*pow(on/{max(frames - 1, 1)},2)-2*pow(on/{max(frames - 1, 1)},3))"
        z, x = f"{z0}+({z1 - z0})*{e}", f"(iw-iw/zoom)*({x0}+({x1 - x0})*{e})"
    else:
        z, x = f"1+{zoom}*sin(PI*on/{frames})", "iw/2-(iw/zoom/2)"
    vf = (f"scale={W * 4}:{H * 4},zoompan=z='{z}':x='{x}':y='ih/2-(ih/zoom/2)'"
          f":d={frames}:s={W}x{H}:fps={FPS},{to709}")
    _ffmpeg("-i", str(keyframe), "-vf", vf, "-frames:v", str(frames), *enc, *BT709,
            "-pix_fmt", "yuv420p", "-f", "mp4", str(out.with_suffix(".part")))
    out.with_suffix(".part").rename(out)


def pace_rank(motion):
    """후보를 VLM에 보낼 순서 (작을수록 먼저). 알맞은 빠르기(MOTION_MAX 이하) 중에서는 많이 움직이는 것부터 (원본과 닮은 순으로 고르면
    안 움직인 후보가 뽑힌다), 너무 빠른 후보는 그 뒤에 느린 것부터 (유아가 따라가지 못하고, 빠를수록 캐릭터가 뭉개진다)."""
    return (0, -motion) if motion <= MOTION_MAX else (1, motion)


def judge(proj, s):
    """수치 기준 통과 후보 중 상위 VLM_TOP개를 VLM에 보내 처음 통과한 것을 고른다.
    모두 미달이면 시도가 남았으면(CLIP_TRIES) 시드를 바꿔 다시 만들고, 다 썼으면 움직임만 모자란 후보 중 VLM을 통과한 것,
    그것도 없으면 정지 이미지 + 줌으로 대체하고 기록한다."""
    d = scene_dir(proj, s["id"])
    qa = _load(d / "qa.json") or {"attempt": 0, "vlm": {}}
    scores = _load(d / "scores.json")
    cands = [c for c in sorted(d.glob("c*_*.mp4")) if c.name in scores and c.name not in qa["vlm"]  # 이미 만든 후보 전부 (다시 검수할 때도)
             # dino는 화면 전체 유사도라 배경이 좌우한다 (욕실 0.2). 캐릭터를 따라가 잰 점수(chars)가 있으면 그것으로 본다 (미달은 problems에)
             if (detail(s) or scores[c.name].get("chars") or scores[c.name]["dino"] >= DINO_MIN)
             and scores[c.name]["flicker"] <= FLICKER_MAX
             and not scores[c.name].get("problems")]  # 캐릭터별 검수(SAM2)에 걸린 후보는 VLM에 보내지 않고 버린다
    cands.sort(key=lambda c: (pace_rank(scores[c.name].get("motion", 0)), c.name))

    def pick(c):
        # 다음 씬의 시작 이미지: 생성할 때 디코드한 프레임을 그대로 저장한 무손실 PNG (없으면 clips가 mp4에서 뽑는다)
        if (last := c.with_name(c.stem + "_last.png")).exists():
            shutil.copy(last, d / "last.png")
        shutil.copy(c, d / "clip.part")
        (d / "clip.part").rename(d / "clip.mp4")
        qa["selected"] = c.name

    # 깨지지 않고 의도한 동작도 하는 후보를 먼저 고른다. 그런 후보가 없으면 깨지지 않은 첫 후보 (동작은 기록만)
    chosen = None
    for c in cands[:VLM_TOP]:
        v = qa["vlm"][c.name] = vlm_check(proj, s, c)
        if v["ok"] and (chosen is None or v.get("action", True)):
            chosen = c
            if v.get("action", True):
                break
    if chosen:
        pick(chosen)
        if (mo := scores[chosen.name].get("motion", 0)) > MOTION_MAX:
            qa["fast"] = f"동작이 빠른 후보를 썼습니다 (움직임 {mo} > {MOTION_MAX}). 메모로 다시 만들 수 있습니다."
        if not qa["vlm"][chosen.name].get("action", True):
            qa["no_action"] = ("의도한 동작을 하는 후보가 없어 깨지지 않은 후보를 썼습니다: "
                               + qa["vlm"][chosen.name].get("action_reason", "") + ". 메모로 다시 만들 수 있습니다.")
    else:
        if qa["attempt"] + 1 < CLIP_TRIES:
            qa["attempt"] += 1
            print(f"씬 {s['id'] + 1}: 후보 {SEEDS}개 모두 미달, 시드를 바꿔 다시 생성", flush=True)
            _save(d / "qa.json", qa)
            return
        made = len(list(d.glob("c*_*.mp4")))
        # 움직임만 모자란 후보(다른 검수는 통과)가 있으면 정지 화면 줌보다 낫다: 움직임이 큰 순으로 VLM에 보낸다
        weak = [c for c in sorted(d.glob("c*_*.mp4")) if c.name in scores and c.name not in qa["vlm"]
                and (detail(s) or scores[c.name].get("chars") or scores[c.name]["dino"] >= DINO_MIN)
                and scores[c.name]["flicker"] <= FLICKER_MAX and scores[c.name].get("problems")
                and all(x.startswith(MOTION_LOW) for x in scores[c.name]["problems"])]
        weak.sort(key=lambda c: (-scores[c.name].get("motion", 0), c.name))
        for c in weak[:VLM_TOP]:
            qa["vlm"][c.name] = vlm_check(proj, s, c)
            if qa["vlm"][c.name]["ok"]:
                pick(c)
                qa["fallback"] = (f"후보 {made}개 모두 움직임이 기준보다 적어 그중 가장 움직이는 후보를 썼습니다 "
                                  f"(변화량 {scores[c.name].get('motion')}). 편집 화면에서 메모로 다시 만들 수 있습니다.")
                print(f"씬 {s['id'] + 1}: {qa['fallback']}", flush=True)
                break
        else:
            end = end_image(proj, s)
            shutil.copy(end or start_image(proj, s), d / "last.png")  # 줌인·줌아웃은 시작 그림, 끝이 있으면 끝 그림으로 끝난다
            move = still_move(s, _load(proj / "manifest.json")["scenes"])
            still_clip(start_image(proj, s), d / "clip.mp4", gen_frames(scene_frames(s)), end, move=move)
            qa["fallback"] = (f"후보 {made}개 모두 기준 미달 → "
                              + ("시작 키프레임에서 다음 씬 키프레임으로 서서히 바뀌는 화면으로 대체" if end
                                 else f"시작 프레임 카메라 워크({move or '미세 줌'})로 대체"))
            print(f"씬 {s['id'] + 1}: {qa['fallback']}", flush=True)
    _save(d / "qa.json", qa)


def last_frame(video, out, n):
    """완성 영상에 실제로 나오는 마지막 프레임(n-1번째). 클립은 모델 규칙 때문에 씬보다 몇 프레임 길게 생성되고
    합성 때 n프레임으로 잘리므로, 클립의 진짜 마지막 프레임에서 이으면 그만큼 건너뛴다. 짧으면 합성처럼 마지막 프레임을 늘린다.
    무손실 PNG(last.png)가 없는 예전 클립에만 쓴다. mp4는 압축·YUV 변환을 거쳐 색이 조금씩 틀어진다."""
    _ffmpeg("-i", str(video), "-vf", f"tpad=stop_mode=clone:stop={n},select=eq(n\\,{n - 1})", "-frames:v", "1", str(out))


def panel_image(proj, who, w=PANEL_W, h=H):
    """참조 패널: 등장 캐릭터 원본을 위에서부터 칸마다 하나씩 (패널이 좁아서 옆이 아니라 위아래로 쌓는다)."""
    chars = characters(proj)
    panel = Image.new("RGB", (w, h), "white")
    cell = h // len(who)
    for i, k in enumerate(who):
        im = _on_white(chars[k - 1][0])
        im.thumbnail((w - 16, cell - 16))
        panel.paste(im, ((w - im.width) // 2, i * cell + (cell - im.height) // 2))
    return panel


def drive_video(proj, i):
    """씬 i의 뼈대(막대기 인간 등) 영상. 있으면 그 씬은 Wan Animate 2로 만든다."""
    return next((proj / DRIVE).glob(f"{i:03d}.*"), None) if (proj / DRIVE).exists() else None


def set_drive_video(proj, i, data=None, suffix=".mp4"):
    """씬 i의 뼈대 영상을 넣거나(data) 지운다(None). 그 씬부터 컷 끝까지 영상을 다시 만들게 결과를 지운다."""
    if old := drive_video(proj, i):
        old.unlink()
    if data is not None:
        (proj / DRIVE).mkdir(exist_ok=True)
        (proj / DRIVE / f"{i:03d}{suffix.lower()}").write_bytes(data)
    if scene_dir(proj, i).exists():
        reset_scene(proj, i)


def motions():
    """동작 라이브러리 영상들 (이름순)."""
    return sorted(MOTIONS.glob("*.mp4")) if MOTIONS.exists() else []


def add_motion(name, data, suffix=".mp4", start=None, end=None):
    """동작 영상을 라이브러리에 넣는다 (같은 이름이면 바꾼다). start·end(초)를 주면 그 구간만: 한 번에 찍은 영상에서 동작마다 잘라
    넣는다. 소리는 뺀다. 넣은 파일 경로."""
    name = re.sub(r'[\\/:*?"<>|]', "", name).strip(". ")
    if not name:
        raise ValueError("동작 이름을 넣으세요")
    MOTIONS.mkdir(exist_ok=True)
    src, out = MOTIONS / f".upload{suffix.lower()}", MOTIONS / f"{name}.mp4"
    src.write_bytes(data)
    cut = (["-ss", f"{start:.3f}"] if start else []) + (["-t", f"{end - (start or 0):.3f}"] if end else [])
    try:
        _ffmpeg(*cut, "-i", str(src), "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out))
    finally:
        src.unlink(missing_ok=True)
    return out


def delete_motion(name):
    (MOTIONS / f"{name}.mp4").unlink(missing_ok=True)


def _drive_clip(src, out, frames):
    """뼈대 영상을 생성 규격(W×H, FPS, frames 프레임)으로 맞춘다. 비율이 다르면 흰 여백, 짧으면 마지막 프레임을 늘린다."""
    vf = (f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:white,"
          f"tpad=stop_mode=clone:stop={frames}")
    _ffmpeg("-i", str(src), "-vf", vf, "-frames:v", str(frames), "-an", "-c:v", "libx264", "-crf", "12",
            "-pix_fmt", "yuv420p", str(out))


ANIMATE_PROMPT = ("Character appearance description: {cast}, exactly as in the reference image. {style} "
                  "Background description: {bg}")


_warned = set()


def _clip(proj, s, out, drive, names, n_chars, n, end=None):
    """후보 클립 하나. 뼈대 영상이 있으면 Wan Animate 2(시작 이미지의 캐릭터·배경에 뼈대의 움직임을 입힌다), 없으면 Wan 2.2 I2V
    (REF_PANEL이면 참조 패널을 붙인 i2v_ref.json). end: 끝 프레임 (FLF, 다음 씬 키프레임). 다음 씬 시작용 무손실 마지막
    프레임(<이름>_last.png: 완성 영상에 나오는 n-1번째 프레임)을 함께 받는다."""
    start, who = _on_white(start_image(proj, s)), cast(s, n_chars)
    frames = min(gen_frames(n), CLIP_FRAMES_MAX)  # 긴 씬은 모자란 끝을 합성 때 마지막 화면으로 채운다
    fps = FPS if drive else GEN_FPS  # n은 이 초당 프레임으로 센 씬 길이 (GEN_FPS). 뼈대 영상은 24fps로 맞춰 둔다
    common = dict(seed=random.randrange(2**31), width=W, height=H, frames=frames, fps=fps, last=min(n, frames) - 1,
                  also=[out.with_name(out.stem + "_last.png")])
    if drive:
        prep = scene_dir(proj, s["id"]) / "drive.mp4"
        if not prep.exists():
            _drive_clip(drive, prep, frames)
        prompt = ANIMATE_PROMPT.format(cast=", ".join(names[k - 1] for k in who) if names else "the characters", style=STYLE,
                                       bg=s.get("background") or "the same place as in the reference image")
        comfy("animate.json", start, out, files={"VIDEO": prep}, prompt=prompt, pose=s["motion_prompt"], **common)
        return  # 뼈대 영상은 끝 프레임을 고정할 수 없다 (다음 씬은 이 영상 마지막 프레임에서 잇는다, anchored)
    if end and not comfy_has("KidsytWanRefPanelLatent", "end_image"):
        if "end" not in _warned:
            _warned.add("end")
            print("ComfyUI의 kidsyt 노드가 예전 판이라 끝 프레임을 고정하지 않습니다. ./setup.sh 후 ComfyUI를 다시 시작하세요",
                  flush=True)
        end = None
    walk, anats = gaits(proj), anatomies(proj)
    anat = anatomy_text(s, names, anats)
    prompt = restyle(motion_text(s, names, walk) + (f" {anat}" if anat else ""))  # 주 동작 + 걷는 방식 + 신체 규칙 + 표정·빠르기·고정 카메라
    sampling = dict(cfg=CLIP_CFG, negative="，".join(x for x in (WAN_NEGATIVE, gait_negative(s, walk)) if x))
    panel = REF_PANEL and bool(who)  # 캐릭터 없는 장면은 패널을 붙이지 않는다

    def make(first, path, frames, last, end, seed):
        """영상 하나: first에서 시작해 frames 프레임 (end가 있으면 그 그림에서 끝난다), last번째 프레임을 <이름>_last.png로."""
        c = dict(common, seed=seed, frames=frames, last=last, also=[path.with_name(path.stem + "_last.png")])
        if (panel or end) and (WORKFLOWS / "i2v_ref.json").exists() and comfy_has("KidsytWanRefPanelLatent"):
            files = {"REF": panel_image(proj, who) if panel else None, "END": _on_white(end) if end else None}
            comfy("i2v_ref.json", first, path, files=files, prompt=prompt, panel=PANEL_W if panel else 0, gutter=GUTTER_W,
                  **c, **sampling)
        else:
            if REF_PANEL and "panel" not in _warned:
                _warned.add("panel")
                print("ComfyUI에 참조 패널 노드(comfy_nodes)가 없어 패널 없이 만듭니다. ./setup.sh 후 ComfyUI를 다시 시작하세요",
                      flush=True)
            comfy("i2v.json", first, path, prompt=prompt, **c, **sampling)

    if gen_frames(n) <= CLIP_FRAMES_MAX:
        make(start, out, gen_frames(n), n - 1, end, common["seed"])
        return
    # 긴 씬: 한 번에 CLIP_FRAMES_MAX 프레임까지만 (넘으면 메모리가 모자라 스왑). 앞 조각의 마지막 프레임에서 나머지를 한 번 더
    # 만들어(끝 프레임 고정은 뒤 조각에) 이어 붙인다. 이름이 c로 시작하지 않아 후보로 검수하지 않는다. 중단되면 만든 조각부터 잇는다
    head, tail, rest = out.with_name(f"parta_{out.name}"), out.with_name(f"partb_{out.name}"), n - CLIP_FRAMES_MAX + 1
    if not head.exists():
        make(start, head, CLIP_FRAMES_MAX, CLIP_FRAMES_MAX - 1, None, common["seed"])
    if not tail.exists():
        make(Image.open(head.with_name(head.stem + "_last.png")).convert("RGB"), tail, gen_frames(rest), rest - 1, end,
             common["seed"] + 1)
    part = out.with_name(f"join_{out.name}")  # 다 붙인 뒤 이름을 바꾼다 (out이 있으면 다 만든 것. c로 시작하면 후보로 센다)
    _ffmpeg("-i", str(head), "-i", str(tail), "-filter_complex",
            "[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[b];[0:v][b]concat=n=2:v=1:a=0,format=yuv420p[v]", "-map", "[v]",
            "-c:v", "libx264", "-crf", "12", str(part))
    tail.with_name(tail.stem + "_last.png").replace(out.with_name(out.stem + "_last.png"))
    part.replace(out)
    for f_ in (head, tail, head.with_name(head.stem + "_last.png")):
        f_.unlink(missing_ok=True)


CLIP_BATCH = 8  # 한 번에 묶어 생성·검수할 영상 씬 수 (60씬을 검수 없이 한꺼번에 돌리지 않게)


def clips(proj):
    """씬마다 시작 이미지(키프레임, 예전 방식이면 앞 씬 확정 클립의 마지막 프레임)에서 후보 생성 → ComfyUI 메모리 반환 → 검수.
    씬마다 키프레임이 있으면(ANCHORS) 모든 씬을 한 바퀴에 만들고, END_ANCHOR면 다음 씬 키프레임을 끝 프레임으로 고정한다.
    예전 방식은 앞 씬이 확정돼야 다음 씬의 시작 프레임이 생기므로 한 바퀴에 컷마다 한 씬씩 돈다."""
    m = _load(proj / "manifest.json")
    scenes, names = m["scenes"], m.get("story", {}).get("characters")
    n_chars = len(characters(proj))
    while todo := [s for s in scenes if not (scene_dir(proj, s["id"]) / "clip.mp4").exists()]:
        ready = []
        for s in todo:
            d, start = scene_dir(proj, s["id"]), start_image(proj, s, scenes)
            prev = scene_dir(proj, s["id"] - 1)
            if not is_shot(s) and not start.exists() and (prev / "clip.mp4").exists():
                d.mkdir(parents=True, exist_ok=True)
                if (prev / "last.png").exists():
                    shutil.copy(prev / "last.png", start)
                else:  # 무손실 마지막 프레임을 저장하기 전에 만든 클립
                    last_frame(prev / "clip.mp4", start, scene_frames(scenes[s["id"] - 1], round(clip_fps(prev / "clip.mp4"))))
            if start.exists():
                ready.append(s)
        if not ready:
            raise RuntimeError("시작 이미지가 있는 씬이 없습니다. 키프레임 단계를 먼저 실행하세요.")
        gen = [s for s in ready if not s.get("static")][:CLIP_BATCH]
        for s in ready:
            if s.get("static"):
                d, start = scene_dir(proj, s["id"]), start_image(proj, s, scenes)
                if s.get("static") == "flipbook":
                    working(proj, s["id"], "플립북(2장 교차) 만드는 중")
                    flipbook_clip(proj, s, start, d / "clip.mp4", gen_frames(scene_frames(s)))
                    shutil.copy(start, d / "last.png")
                    _save(d / "qa.json", {"static": "flipbook", "selected": "flipbook", "vlm": {}})
                    print(f"플립북 씬 {s['id'] + 1}/{len(scenes)}", flush=True)
                else:
                    end = end_image(proj, s, scenes)
                    working(proj, s["id"], "정지 컷(STATIC) 만드는 중")
                    still_clip(start, d / "clip.mp4", gen_frames(scene_frames(s)), end, move=still_move(s, scenes))  # still_clip은 FPS로 만든다
                    shutil.copy(end or start, d / "last.png")
                    _save(d / "qa.json", {"static": True, "selected": "static", "vlm": {}})
                    print(f"정지 컷 씬 {s['id'] + 1}/{len(scenes)}", flush=True)
        if not gen:
            continue
        try:
            for s in gen:
                d = scene_dir(proj, s["id"])
                attempt = (_load(d / "qa.json") or {"attempt": 0})["attempt"]
                if attempt >= CLIP_TRIES:  # 시도를 다 쓴 씬(시도 횟수를 줄이기 전에 다시 만들기로 했던 씬): 더 만들지 않고 검수(구제·대체)로
                    continue
                drive = drive_video(proj, s["id"])
                if drive and not (comfy_has("WanAnimate2ToVideo") and comfy_has("KidsytUnetLoaderGGUFType")):
                    print(f"씬 {s['id'] + 1}: ComfyUI에 Wan Animate 2 노드가 없어 뼈대 영상 없이 만듭니다 "
                          "(ComfyUI 업데이트, ./setup.sh 후 ComfyUI 다시 시작)", flush=True)
                    drive = None
                working(proj, s["id"], f"{'뼈대 영상으로 ' if drive else ''}영상 만드는 중 (시도 {attempt + 1})")
                n = scene_frames(s, FPS if drive else GEN_FPS)  # 영상 모델이 만들 프레임 수 (GEN_FPS로 센다)
                for k in range(SEEDS):
                    out = d / f"c{attempt}_{k}.mp4"
                    if not out.exists():
                        _clip(proj, s, out, drive, names, n_chars, n, None if drive else end_image(proj, s, scenes))
                        comfy_free()  # 후보마다 내린다: 정식 단계를 시험할 때 안 내리고 둘째 클립을 만들자 스왑으로 한 단계가 19분이 됐다
                print(f"영상 생성 씬 {s['id'] + 1}/{len(scenes)} (시도 {attempt + 1}{', 뼈대 영상' if drive else ''})",
                      flush=True)
                # 씬마다 모델을 내린다 (키프레임 단계처럼). 내리지 않고 씬 12개를 이어 만들었더니 ComfyUI가 42GB(RAM 36GB)까지 쌓여
                # 스왑으로 50배 느려졌다. 모델 내리기로 0.7GB가 됐다. 다시 올리는 데 씬마다 20~30초
                comfy_free()
        finally:
            comfy_free()  # 에러·중지로 끝나도 ComfyUI 모델을 내린다
        _sub("score", proj)
        with llm(vlm_model()):
            for s in gen:
                working(proj, s["id"], "검수 중")
                judge(proj, s)


# ── 8. 합성 ──────────────────────────────────────────────────────


# 타이틀·로고: 프로젝트에 올린 그림 (화면에서 올린다). 타이틀은 첫 가사 전까지(TITLE_SEC 사이), 로고는 내내 왼쪽 위.
# 로고는 프로젝트에 따로 올리지 않아도 assets/logo.png를 기본으로 쓴다 (지우기로 끌 수 있다).
BRAND = {"title": "title.png", "logo": "logo.png"}
DEFAULT_BRAND = {"logo": ROOT / "assets/logo.png"}
TITLE_SEC = (2.5, 6.0)
LOGO_H = 0.11  # 로고 높이 (화면 높이 비율)
LOGO_MARGIN = 32  # 화면 가장자리에서 띄우는 px (1080p)


def brand(proj, kind):
    """올린 타이틀·로고 그림 경로. 로고는 프로젝트에 없고 끄지 않았으면 기본 로고(assets/logo.png), 없으면 None."""
    if (f := proj / BRAND[kind]).exists():
        return f
    if settings(proj).get(f"no_{kind}"):
        return None
    d = DEFAULT_BRAND.get(kind)
    return d if d and d.exists() else None


def set_brand(proj, kind, data=None):
    """타이틀·로고 그림을 넣거나(data) 지운다(None). 투명 배경을 지키려고 PNG로 저장한다. 완성 영상만 다시 합성하면 된다."""
    f = proj / BRAND[kind]
    if data is None:
        f.unlink(missing_ok=True)
        if kind in DEFAULT_BRAND:
            set_setting(proj, f"no_{kind}", True)
    else:
        Image.open(BytesIO(data)).convert("RGBA").save(f)
        if settings(proj).get(f"no_{kind}"):
            set_setting(proj, f"no_{kind}", False)
    drop_videos(proj)


def set_fx(proj, i, text=None, effect=None, transition=None):
    """씬 i의 화면 글자·효과·전환을 사람이 고친다 (편집기). 씬 영상은 그대로, 미리보기·최종 영상은 지우지 않고 manifest보다
    오래된 것으로 남아(fresh가 아님) 재생성·최종 생성이 합성만 다시 한다."""
    m = _load(proj / "manifest.json")
    s = m["scenes"][i]
    if text is not None:
        s["overlay_text"] = "/".join(overlays.text_tokens(text))
    if effect in overlays.EFFECTS:
        s["effect"] = effect
    if transition in overlays.TRANSITIONS:
        s["transition"] = transition if is_shot(s) and i > 0 else "cut"
    _save(proj / "manifest.json", m)


def title_span(proj):
    """타이틀을 보여 줄 시간(초): 첫 가사 자막이 뜨기 전까지, TITLE_SEC 사이로."""
    lines = (_load(proj / "align.json") or {}).get("lines") or []
    first = lines[0]["start"] - SUB_LEAD_SEC if lines else TITLE_SEC[1]
    return min(max(first, TITLE_SEC[0]), TITLE_SEC[1])


def fx_area(proj, s, size=(OUT_W, OUT_H)):
    """효과를 둘 캐릭터 자리 [x0, y0, x1, y1] (합성 화면 좌표). 검수 때 시작 그림에서 찾은 캐릭터 상자(chars.json)가 있으면
    그것, 없으면 기획의 가로 자리로 어림한다. 부분 클로즈업, 바꿔 넣은 영상이거나 둘 다 없으면 None (화면 가운데)."""
    if detail(s) or s.get("source"):
        return None
    ow, oh = size
    boxes = list(((_load(scene_dir(proj, s["id"]) / "chars.json") or {}).get("boxes") or {}).values())
    if boxes:
        iw, ih = start_size(proj, s)
        sx, sy = ow / iw, oh / ih
        return [round(min(b[0] for b in boxes) * sx), round(min(b[1] for b in boxes) * sy),
                round(max(b[2] for b in boxes) * sx), round(max(b[3] for b in boxes) * sy)]
    if s.get("positions"):
        xs = [POSITIONS[x] for x in s["positions"]]
        return [round((min(xs) - 0.13) * ow), round(0.3 * oh), round((max(xs) + 0.13) * ow), round(0.9 * oh)]
    return None


SOFT_LAP = (3, 2)  # 전환 없는 씬 경계도 0.2초(24fps 5장) 겹친다: 앞 씬 끝 3장 + 뒤 씬 처음 2장 (2026-11 2차 시험, 이음새 C)


def xfade_in(s):
    """씬 s로 들어올 때 두 컷을 겹쳐 바꾸는 전환(overlays.XFADE)이면 그 이름, 아니면 None (새 컷의 첫 씬만, 1번 씬 제외)."""
    t = s.get("transition")
    return t if t in overlays.XFADE and is_shot(s) and s["id"] > 0 else None


def fx_spec(proj, s, scenes, title_end=0.0, size=(OUT_W, OUT_H)):
    """씬 하나의 그래픽 (overlays.SceneLayer). 전환은 새 컷의 첫 씬으로 들어올 때(trans_in)와 다음 씬이 새 컷일 때(trans_out).
    타이틀이 떠 있는 동안 시작하는 씬은 화면 글자를 빼서 겹치지 않게 한다. 그릴 것이 없으면(overlays.needed) 그래픽 영상은
    만들지 않지만 효과음 시간표(겹치는 전환의 소리)에 쓰려고 spec은 돌려준다."""
    nxt = scenes[s["id"] + 1] if s["id"] + 1 < len(scenes) else None
    spec = {"frames": scene_frames(s), "fps": FPS, "size": list(size),
            "text": "" if s["start"] < title_end else s.get("overlay_text", ""), "effect": s.get("effect", "none"),
            "trans_in": s.get("transition", "cut") if is_shot(s) and s["id"] > 0 else "cut",
            "trans_out": nxt.get("transition", "cut") if nxt and is_shot(nxt) else "cut",
            "area": fx_area(proj, s, size), "seed": s["id"]}
    return spec


def _fx_file(fx_dir, name, spec, make):
    """그래픽 영상을 fx/<높이>p/<이름>_<내용 해시>.mov로 만든다. 내용(spec)과 그리는 코드(overlays.py)가 같으면 다시 쓰지 않는다."""
    key = hashlib.sha1(json.dumps(spec, sort_keys=True).encode() + Path(overlays.__file__).read_bytes()).hexdigest()[:12]
    out = fx_dir / f"{name}_{key}.mov"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        overlays.render(make(), out)
    return out


# 재생성(편집 화면 미리보기)은 휴대폰에서도 빨리 받아 보게 720p, 최종 생성은 1080p 고화질. 미리보기 8M: 4M보다 PSNR 40.0 → 42.5dB
PREVIEW = {"size": (1280, 720), "bitrate": "8M", "file": "preview.mp4", "audio": "192k"}
# 최종: Mac 하드웨어 인코더(고정 비트레이트)보다 x264 slow·CRF 16이 같은 크기에서 훨씬 깨끗하다 (유튜브가 다시 압축해도 차이가 남는다).
# x264가 없는 ffmpeg면 하드웨어 인코더를 높은 비트레이트로
FINAL = {"size": (OUT_W, OUT_H), "bitrate": "30M", "file": "final.mp4", "audio": "320k",
         "x264": ["-preset", "slow", "-crf", "16", "-profile:v", "high"]}
LOUD = "I=-14:TP=-1.5:LRA=11"  # 유튜브 기준 음량 (EBU R128 loudnorm, 2패스)
# 같은 배경 컷끼리 색·밝기 맞추기: 그 배경 컷들의 가운뎃값 쪽으로 STRENGTH만큼 (의도한 차이까지 지우지 않게 범위를 묶는다).
# 꺼 둔다 (2026-11): 후보정이 씬마다 키프레임에 맞춘 뒤라, 새 컷 경계의 색 차이는 키프레임끼리 화면 내용 차이였다 (상관 0.94,
# 앞 장면에만 까만 충치괴물). 0.7이면 장면 전체 색을 옮겨 키프레임과의 차이가 2.7배가 되고 컷 안 씬끼리는 오히려 더 튀었다
COLOR_STRENGTH = 0.0
COLOR_GAIN = (0.85, 1.15)
COLOR_SHIFT = 12  # 0~255 밝기에서 채널마다 최대 이동
SFX_FOLLOW = (-12.0, 6.0)  # 효과음 크기를 노래 음량에 따라 옮기는 범위 (dB)
# 생성 영상 후보정 (grade.py: 키프레임에 맞추기). 영상 모델(3스텝 가속)이 어둡고 진하게 바꾼 밝기·대비·채도를 프레임마다 시작 그림
# (키프레임) → 끝 그림(다음 씬 키프레임) 쪽으로 되돌린다. 원본 클립과 검수는 그대로 두고 합성할 때만 쓴다
# (graded/<씬>_<해시>.mp4, 영상·시작·끝 그림이 바뀌면 다시 만든다)
GRADE_ON = True
UPSCALE = True  # 후보정하면서 Lanczos + CAS(0.25)로 1080p로 키운다 (grade.py --up). 끄면 합성이 lanczos로만 키운다
GRADE_JOBS = 4  # 동시에 후보정하는 클립 수 (확대하면 클립당 메모리 약 5GB: 4개 16.5GB, 36GB 맥에서 스왑 없음. 1·2개보다 빠르다)
GRADED = "graded"


def _has_encoder(name, _cache={}):
    if name not in _cache:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        _cache[name] = f" {name} " in out
    return _cache[name]


def graded_path(proj, s, scenes=None):
    """씬 s 확정 영상의 후보정 파일 (프로젝트 기준 경로). 이름에 영상·시작·끝 그림의 크기·시각과 후보정 값을 넣어, 하나라도
    바뀌면 새로 만든다. 후보정을 껐거나 영상이 없으면 None."""
    clip = scene_dir(proj, s["id"]) / "clip.mp4"
    if not GRADE_ON or not clip.exists():
        return None
    key = [[f.stat().st_size, f.stat().st_mtime_ns] if f and f.exists() else None for f in (clip, *grade_refs(proj, s, scenes))]
    key += [grade.GRADE, grade.VERSION] + ([grade.UP_H, grade.UP_CAS] if UPSCALE else [])
    if (blur := bg_blur(proj, s)) and (mask := scene_dir(proj, s["id"]) / BG_MASK).exists():
        key += [blur, mask.stat().st_mtime_ns]
    return f"{GRADED}/{s['id']:03d}_{hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12]}.mp4"


def grade_refs(proj, s, scenes=None):
    """후보정 목표 그림: (시작 그림, 끝 그림). 없는 것은 None (끝은 FLF로 고정한 씬만)."""
    start, end = start_image(proj, s, scenes), end_image(proj, s, scenes)
    return (start if start.exists() else None), (end if end and end.exists() else None)


# 동화 1인 미디엄·클로즈업 컷의 배경 흐림 (후보정이 1080p로 키운 뒤, 이 세기는 영상 모델 크기 W×H 기준 픽셀). 배경 판·키프레임을
# 흐려도 영상 모델이 1~2초 안에 다시 또렷하게 그려(선명도 0.78 → 1.91) 컷마다 초점이 맞춰지는 듯했다. 고른 영상의 처음·가운데·끝
# 캐릭터 영역 밖을 모든 프레임에서 흐리니 영상 내내 일정했다 (2026-12 시험). 미디엄 3.0은 사용자가 영상을 보고 골랐다(1.5는 약함).
# 지금은 끈다: 흐림 없는 미리보기가 더 낫다는 사용자 판단 (충치 괴물 2, 2026-12-10). 다시 켜려면 {"medium shot": 3.0, "close-up": 4.0}
BG_BLUR = {}
BG_MASK = "bgmask.npz"


def bg_blur(proj, s):
    """씬 s 영상의 배경 흐림 세기 (동화 1인 미디엄·클로즈업만) 또는 None."""
    if len(s.get("cast") or []) != 1 or detail(s):
        return None
    return BG_BLUR.get(str(s.get("camera", "")).split(",")[0].strip())


def bg_mask_todo(proj, scenes):
    """배경을 흐릴 씬 중 캐릭터 영역(bgmask.npz)이 없거나 영상이 바뀐 씬."""
    todo = []
    for s in scenes:
        clip, f = scene_dir(proj, s["id"]) / "clip.mp4", scene_dir(proj, s["id"]) / BG_MASK
        if bg_blur(proj, s) and clip.exists() and (not f.exists() or int(np.load(f)["key"]) != clip.stat().st_mtime_ns):
            todo.append(s)
    return todo


def bg_masks(proj):
    """배경을 흐릴 영상마다 처음·가운데·끝 프레임의 캐릭터 영역(SAM2 find → wholes)을 합쳐 bgmask.npz로 (별도 프로세스).
    한 프레임도 못 찾으면 흐리지 않는다(전부 캐릭터)."""
    scenes = _load(proj / "manifest.json")["scenes"]
    n_chars, checker = len(characters(proj)), None
    for s in bg_mask_todo(proj, scenes):
        clip = scene_dir(proj, s["id"]) / "clip.mp4"
        w, h, _ = grade.probe(clip)
        frames = grade.read_frames(clip, w, h)
        checker = checker or _checker(_dino())
        union = None
        for f in (frames[0], frames[len(frames) // 2], frames[-1]):
            r = checker.find(Image.fromarray(f), char_refs(proj, cast(s, n_chars)), CHAR_SIM_MIN)
            if r["masks"][0] is not None:
                whole = checker.wholes(r["frame"], r["masks"][:1])[0]
                union = whole if union is None else union | whole
        np.savez_compressed(scene_dir(proj, s["id"]) / BG_MASK, mask=union if union is not None else np.ones((h, w), bool),
                            key=clip.stat().st_mtime_ns)


def grade_clips(proj, scenes):
    """합성 전: 생성한 영상(복사해 넣은 씬 포함, 올린 영상 제외)마다 후보정 파일을 만든다. 없는 것만 GRADE_JOBS개씩 동시에
    (grade.py를 따로 띄운다: 끝나면 메모리가 돌아간다). 실패한 씬은 원본을 쓴다. 안 쓰는 예전 후보정 파일은 지운다.
    {원본 경로: 후보정 경로} (clip_source가 돌려주는 경로 기준)."""
    out, scene_of = {}, {}
    for s in scenes:
        src = s.get("source") or {}
        if "file" in src:
            continue
        t = scenes[src.get("scene", s["id"])]
        if g := graded_path(proj, t, scenes):
            raw = f"scenes/{t['id']:03d}/clip.mp4"
            out[raw], scene_of[raw] = g, t
    todo = [raw for raw, g in out.items() if not (proj / g).exists()]
    if todo:
        (proj / GRADED).mkdir(exist_ok=True)
        print(f"영상 후보정: {len(todo)}개", flush=True)
    running = []

    def finish():
        raw, part, proc = running.pop(0)
        rc = proc.wait()
        if rc == 3:  # 확대만 실패: 후보정한 파일을 다른 이름으로 이번에만 쓴다 (다음 실행에서 다시 만들고, 이 파일은 아래에서 지운다)
            out[raw] = out[raw].replace(".mp4", ".noup.mp4")
        if rc in (0, 3) and (proj / part).exists():
            (proj / part).rename(proj / out[raw])
        else:
            print(f"후보정 실패, 원본을 씁니다: {raw}", flush=True)
            out.pop(raw)
            (proj / part).unlink(missing_ok=True)

    for raw in todo:
        if len(running) >= GRADE_JOBS:
            finish()
        part, refs = out[raw].replace(".mp4", ".part.mp4"), grade_refs(proj, scene_of[raw], scenes)
        blur, mask = bg_blur(proj, scene_of[raw]), scene_dir(proj, scene_of[raw]["id"]) / BG_MASK
        running.append((raw, part, subprocess.Popen([sys.executable, str(Path(grade.__file__).resolve()), raw, part,
                                                      *(str(f.resolve()) if f else "" for f in refs), *(["--up"] if UPSCALE else []),
                                                      *(["--blur", str(mask.resolve()), str(blur)] if blur and mask.exists() else [])],
                                                     cwd=proj)))
    while running:
        finish()
    used = set(out.values())
    for f in (proj / GRADED).glob("*.mp4") if (proj / GRADED).exists() else []:
        if f"{GRADED}/{f.name}" not in used:
            f.unlink()
    return out


def clip_color(proj, s):
    """씬 확정 영상의 색 통계 [R·G·B 평균, R·G·B 표준편차] (작게 줄인 8프레임). 영상이 바뀌지 않으면 color.json의 값을 쓴다.
    후보정 파일이 있으면 그것으로 잰다 (합성에 들어가는 영상끼리 맞춘다)."""
    d = scene_dir(proj, s["id"])
    clip = d / "clip.mp4"
    if not clip.exists():
        return None
    graded = sorted((proj / GRADED).glob(f"{s['id']:03d}_*.mp4")) if GRADE_ON and (proj / GRADED).exists() else []
    clip = graded[-1] if len(graded) == 1 else clip  # grade_clips가 예전 파일을 지워 씬마다 하나만 남는다
    cache = _load(d / "color.json") or {}
    if cache.get("mtime") != clip.stat().st_mtime or cache.get("file", "clip.mp4") != clip.name:
        try:
            frames = _frames(clip, 128, 72)
        except (subprocess.CalledProcessError, ValueError):
            return None
        px = frames[np.linspace(0, len(frames) - 1, 8).astype(int)].reshape(-1, 3).astype(np.float32)
        cache = {"mtime": clip.stat().st_mtime, "file": clip.name,
                 "stats": [*px.mean(0).round(2).tolist(), *px.std(0).round(2).tolist()]}
        _save(d / "color.json", cache)
    return cache["stats"]


def color_fixes(proj, scenes):
    """같은 배경 문장의 씬끼리 색·밝기를 맞추는 채널별 (곱, 더하기) {씬 번호: [(g, o)×3]}. 컷이 바뀔 때 같은 장소인데 색감이
    튀는 것을 줄인다. 그 배경 씬들 통계의 가운뎃값 쪽으로 COLOR_STRENGTH만큼만, 곱은 COLOR_GAIN, 이동은 COLOR_SHIFT 안으로.
    바꿔 넣은 영상, 배경 문장이 없는 씬, 그 배경에 혼자인 씬은 그대로 둔다."""
    if not COLOR_STRENGTH:
        return {}
    groups = {}
    for s in scenes:
        if s.get("source") or not s.get("background") or not (st := clip_color(proj, s)):
            continue
        groups.setdefault(s["background"], []).append((s["id"], np.asarray(st)))
    out = {}
    for items in groups.values():
        if len(items) < 2:
            continue
        med = np.median([st for _, st in items], axis=0)
        for i, st in items:
            ms, ss, mt, stt = st[:3], np.maximum(st[3:], 1.0), med[:3], med[3:]
            gain = 1 + (np.clip(stt / ss, *COLOR_GAIN) - 1) * COLOR_STRENGTH
            target = ms + np.clip((mt - ms) * COLOR_STRENGTH, -COLOR_SHIFT, COLOR_SHIFT)
            offset = target - gain * ms
            if np.all(np.abs(gain - 1) < 0.01) and np.all(np.abs(target - ms) < 1):
                continue
            out[i] = [(round(float(g), 4), round(float(o), 2)) for g, o in zip(gain, offset)]
    return out


def _lut(fix):
    return "lutrgb=" + ":".join(f"{c}='clip(val*{g}+{o},0,255)'" for c, (g, o) in zip("rgb", fix)) + ","


def sfx_track(proj, scenes, specs, title, fx_dir):
    """효과음 트랙 (fx/<높이>p/sfx_<해시>.wav) 또는 None (끈 프로젝트·그래픽이 없음)."""
    import sfx

    gain = sfx.LEVELS.get(settings(proj).get("sfx", "normal"))
    if gain is None:
        return None
    timed = [(s["start"], overlays.timing(spec)) for s, spec in zip(scenes, specs) if spec]
    evts = sfx.events(timed, title=bool(title))
    for s in scenes:
        for ev in s.get("sfx") or []:
            if (name := ev.get("name")) in sfx.NAMES:
                evts.append((max(s["start"] + float(ev.get("at", 0.0)), 0.0), name))
    evts.sort()
    if not evts:
        return None
    # 크기는 노래 대비: 노래가 기준 음량(-14 LUFS)보다 크거나 작으면 효과음도 그만큼 (마지막 음량 맞추기에서 함께 움직인다)
    got = measure_loudness(proj, ["-i", song(proj).name], "[0:a]anull")
    try:
        lufs = float(got["input_i"]) if got else math.nan  # 무음이면 -inf → 가장 작게
    except ValueError:
        lufs = math.nan
    if not math.isnan(lufs):
        gain += float(np.clip(lufs + 14, *SFX_FOLLOW))
    dur = scenes[-1]["end"]
    custom = [[n, (sfx.ASSETS / f"{n}.wav").stat().st_mtime_ns] for n in sorted({e[1] for e in evts})
              if (sfx.ASSETS / f"{n}.wav").exists()]
    key = hashlib.sha1(json.dumps([evts, dur, gain, custom]).encode() + Path(sfx.__file__).read_bytes()).hexdigest()[:12]
    out = fx_dir / f"sfx_{key}.wav"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        sfx.render(evts, dur, out, gain)
    return out


def measure_loudness(proj, audio_inputs, chain):
    """음량 맞추기 1패스: 섞은 소리의 음량을 잰다 (loudnorm 측정값). 못 재면 None (그러면 1패스로 맞춘다)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *audio_inputs, "-filter_complex",
                        f"{chain},loudnorm={LOUD}:print_format=json[a]", "-map", "[a]", "-f", "null", "-"],
                       capture_output=True, text=True, cwd=proj)
    m = re.findall(r"\{[^{}]*\}", r.stderr)
    try:
        got = json.loads(m[-1]) if m else None
    except ValueError:
        return None
    return got if got and all(k in got for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")) else None


def _audio(song_i, *mix_i):
    """노래(+효과음·배경음악) 섞기: 스테레오로 맞추고, 나머지는 노래 밑에 그대로 더한다 (amix가 소리를 줄이지 않게 normalize=0).
    mix_i: 더할 입력 번호 (None은 건너뛴다)."""
    st = f"[{song_i}:a]aformat=channel_layouts=stereo"
    mix_i = [i for i in mix_i if i is not None]
    if not mix_i:
        return st
    return f"{st}[song];[song]" + "".join(f"[{i}:a]" for i in mix_i) + f"amix=inputs={len(mix_i) + 1}:normalize=0:duration=first"





def fresh(proj, q):
    """미리보기(PREVIEW)·최종(FINAL) 영상이 지금 편집 상태로 합성된 것인지 (manifest·settings.json·브랜드 그림보다 나중에 만들었는지).
    설정(효과음·배경음악 크기 등)이나 기본 로고만 바꿔도 다시 합성해야 반영된다."""
    f, st = proj / q["file"], proj / "settings.json"
    newest = max(
        (proj / "manifest.json").stat().st_mtime,
        st.stat().st_mtime if st.exists() else 0,
        *(b.stat().st_mtime for k in BRAND if (b := brand(proj, k))),
    )
    return f.exists() and f.stat().st_mtime >= newest


def drop_videos(proj):
    """미리보기·최종 영상을 지운다 (편집·재생성으로 다시 합성해야 할 때)."""
    for f in (PREVIEW["file"], FINAL["file"]):
        (proj / f).unlink(missing_ok=True)


def _clip_dur(path):
    """영상 파일의 길이(초). 읽을 수 없으면 None (더미 테스트 파일 등)."""
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    mt = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    return int(mt[1]) * 3600 + int(mt[2]) * 60 + float(mt[3]) if mt else None


def clip_source(proj, s):
    """씬 자리에 들어갈 영상 (프로젝트 기준 경로, 시작 초). 편집기에서 다른 씬 영상(복사·순서 바꾸기)이나 올린 영상을 넣었으면 그것."""
    src = s.get("source") or {}
    if "file" in src:
        return src["file"], float(src.get("offset", 0))
    k = src.get("scene", s["id"])
    return f"scenes/{k:03d}/clip.mp4", 0.0


def compose(proj, quality=None):
    """선정 클립을 씬 길이(프레임 단위)로 잘라 잇고, 그래픽(화면 글자·효과·전환, 타이틀, 로고)을 얹고, 원곡 오디오와 자막을 합친다.
    quality: PREVIEW(편집 화면용 720p, 기본) 또는 FINAL(최종 1080p). 씬 자리마다 편집기에서 바꿔 넣은 영상이 있으면 그 영상을
    자리 길이에 맞춰(길면 자르고 짧으면 마지막 화면을 늘림) 넣는다. 비율이 다른 영상은 검은 여백을 붙인다.
    그래픽은 RGB에서 얹고 마지막에 한 번만 BT.709 YUV로 바꾼다 (YUV에 얹으면 그래픽 색이 BT.601로 바뀌어 조금 틀어진다).
    겹치는 전환(overlays.XFADE)은 컷 앞 씬을 TRANS_SEC/2만큼 늘리고(클립에 남은 프레임, 없으면 마지막 화면) 뒤 씬 앞에 그만큼
    (첫 화면) 붙여 TRANS_SEC 동안 xfade로 겹친다. 그 밖의 씬 경계(덮는 전환 빼고)는 SOFT_LAP만큼 짧게 겹친다 (튀는 이음새 줄이기).
    컷 시각과 전체 길이는 그대로다. 영상이 없는 씬은 시작 이미지로 정지 컷을 만들어 채우고 경고한다."""
    q = quality or PREVIEW
    ow, oh = q["size"]
    fx_dir = proj / "fx" / f"{oh}p"
    write_ass(proj)  # 자막 모양을 바꿨을 수 있어 매번 새로 쓴다 (빠르다). PlayRes 1920×1080 기준이라 libass가 화면 크기에 맞춘다
    scenes = _load(proj / "manifest.json")["scenes"]
    title, logo = brand(proj, "title"), brand(proj, "logo")
    title_end = title_span(proj) if title else 0.0
    used, inputs, parts = set(), [], []
    if bg_mask_todo(proj, scenes):  # 배경을 흐릴 영상의 캐릭터 영역 (SAM2)
        _sub("bgmask", proj)
    graded = grade_clips(proj, scenes)  # 생성 영상 후보정 (키프레임에 맞추기). 같은 배경 색 맞추기도 후보정한 영상으로 잰다
    fixes = color_fixes(proj, scenes)
    half = round(overlays.TRANS_SEC / 2 * FPS)  # 겹치는 전환에서 컷 앞뒤로 늘리는 프레임
    xf = [xfade_in(s) for s in scenes]
    # 씬 i로 들어오는 경계의 (앞 씬 끝에 늘릴 프레임, 씬 i 앞에 붙일 프레임). 덮는 전환은 겹치지 않는다
    lap = [(0, 0)] + [(half, half) if xf[i] else (0, 0) if is_shot(s) and s.get("transition") in overlays.COVER else SOFT_LAP
                      for i, s in enumerate(scenes[1:], 1)]
    frames = []  # 씬마다 늘린 길이까지 (프레임)
    for i, s in enumerate(scenes):
        path, offset = clip_source(proj, s)
        if "file" not in (s.get("source") or {}) and not (proj / path).exists():
            t = scenes[int(path.split("/")[1])]
            fill = scene_dir(proj, t["id"]) / "fill.mp4"  # clip.mp4는 비워 둬서 clips()가 다시 만든다
            print(f"경고: {t['id']:03d}번 씬 영상이 없어 시작 이미지 정지 컷으로 채웁니다", flush=True)
            still_clip(start_image(proj, t, scenes), fill, scene_frames(t))
            path = str(fill.relative_to(proj))
        path = graded.get(path, path)
        if offset > 0 and (cdur := _clip_dur(proj / path)) is not None:
            offset = min(offset, max(cdur - 0.1, 0.0))  # 마지막 프레임 PTS 이후로 탐색(-ss)해 0프레임으로 잘리는 현상 방지
        inputs += (["-ss", f"{offset:.3f}"] if offset > 0 else []) + ["-i", path]
        n = scene_frames(s)
        pre, post = lap[i][1], lap[i + 1][0] if i + 1 < len(scenes) else 0
        frames.append(pre + n + post)
        # 모델이 프레임을 덜 만들었거나 바꿔 넣은 영상이 짧으면 마지막 프레임을 늘려서라도 길이를 맞춘다
        # 색 공간: 클립마다 붙은 표시(없으면 BT.601)대로 읽어 RGB로 바꾸고, 마지막에 HD 표준 BT.709로 바꿔 결과에도 BT.709라고 적는다.
        # 표시 없이 BT.601 값을 그대로 HD로 내보내면 플레이어가 BT.709로 읽어 빨강·초록이 틀어진다
        # 만든 영상(1280×704, 16:9보다 조금 넓다)은 화면을 채우고 양옆을 조금 자른다. 올린 영상은 잘리지 않게 검은 여백을 붙인다
        fit = (f"scale={ow}:{oh}:force_original_aspect_ratio=decrease:flags=lanczos:in_color_matrix=auto:in_range=auto,"
               f"format=gbrp,{_lut(fixes[i]) if i in fixes else ''}pad={ow}:{oh}:(ow-iw)/2:(oh-ih)/2:black"
               if "file" in (s.get("source") or {}) else
               f"scale={ow}:{oh}:force_original_aspect_ratio=increase:flags=lanczos:in_color_matrix=auto:in_range=auto,"
               f"crop={ow}:{oh},format=gbrp,{_lut(fixes[i]) if i in fixes else ''}null")
        # setpts를 fps 앞에 둔다: 뒤에 두면 프레임 속도 정보가 지워져 xfade가 받지 않는다
        parts.append(f"[{i}:v]setpts=PTS-STARTPTS,fps={FPS},tpad=start_mode=clone:start={pre}:stop_mode=clone:stop={n + post},"
                     f"trim=end_frame={pre + n + post},{fit},setsar=1[b{i}]")
    k = len(scenes)
    specs = []
    for i, s in enumerate(scenes):
        specs.append(spec := fx_spec(proj, s, scenes, title_end, (ow, oh)))
        if overlays.needed(spec):
            f = _fx_file(fx_dir, f"{i:03d}", spec, lambda: overlays.SceneLayer(spec))
            used.add(f.name)
            inputs += ["-i", str(f.relative_to(proj))]
            g = f"[{k}:v]"
            if lap[i][1]:  # 그래픽은 씬 처음부터: 앞에 붙인 프레임 동안은 투명하게 비운다
                parts.append(f"{g}tpad=start={lap[i][1]}:color=black@0[g{i}]")
                g = f"[g{i}]"
            parts.append(f"[b{i}]{g}overlay=format=gbrp:eof_action=pass[v{i}]")
            k += 1
        else:
            parts.append(f"[b{i}]null[v{i}]")
    # 겹치지 않는 씬끼리 이어 붙인 덩어리를 xfade로 차례로 겹친다
    runs = [[]]
    for i in range(len(scenes)):
        if lap[i][1]:
            runs.append([])
        runs[-1].append(i)
    if len(runs) == 1:
        chain = "".join(f"[v{i}]" for i in range(len(scenes))) + f"concat=n={len(scenes)}:v=1:a=0"
    else:
        for j, r in enumerate(runs):
            parts.append("".join(f"[v{i}]" for i in r) + f"concat=n={len(r)}:v=1:a=0,settb=1/{FPS}[r{j}]")
        chain, length = "[r0]", sum(frames[i] for i in runs[0])
        for j, r in enumerate(runs[1:], 1):
            if j > 1:
                chain += f"[x{j}];[x{j}]"
            o = sum(lap[r[0]])
            chain += (f"[r{j}]xfade=transition={overlays.XFADE.get(xf[r[0]], 'fade')}:duration={o / FPS:.6f}:"
                      f"offset={(length - o) / FPS:.6f}")
            length += sum(frames[i] for i in r) - o
    if title:
        n = round(title_end * FPS)
        spec = {"title": hashlib.sha1(title.read_bytes()).hexdigest(), "frames": n, "fps": FPS, "size": [ow, oh]}
        f = _fx_file(fx_dir, "title", spec, lambda: overlays.TitleLayer(title, n, FPS, (ow, oh)))
        used.add(f.name)
        inputs += ["-i", str(f.relative_to(proj))]
        chain += f"[c0];[c0][{k}:v]overlay=format=gbrp:eof_action=pass"
        k += 1
    if logo:
        f = fx_dir / f"logo_{hashlib.sha1(logo.read_bytes()).hexdigest()[:12]}.png"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            img = Image.open(logo).convert("RGBA")
            h = round(oh * LOGO_H)
            img.resize((max(1, round(img.width * h / img.height)), h), Image.LANCZOS).save(f)
        used.add(f.name)
        inputs += ["-i", str(f.relative_to(proj))]  # 그림 한 장: overlay가 끝까지 마지막 프레임을 되풀이한다 (eof_action 기본 repeat)
        margin = round(LOGO_MARGIN * oh / OUT_H)
        chain += f"[c1];[c1][{k}:v]overlay=x={margin}:y={margin}:format=gbrp"
        k += 1
    track = sfx_track(proj, scenes, specs, title, fx_dir)  # 효과음 (그래픽에 맞춘 시각)
    bed = bgm_track(proj, fx_dir)  # 동화 배경음악 (내레이션 문장 동안 낮춘 트랙)
    extra = [x for x in (track, bed) if x]
    for x in extra:
        used.add(x.name)
    for f in fx_dir.glob("*") if fx_dir.exists() else []:
        if f.name not in used:  # 내용이 바뀌어 안 쓰는 예전 그래픽·효과음 (다른 화질의 것은 그대로)
            f.unlink()
    fonts = os.path.relpath(FONTS, proj)
    # 소리: 노래 + 효과음 → 유튜브 기준 음량(-14 LUFS)으로 2패스 맞추기 (먼저 재고, 그 값으로 한 번에 고르게)
    audio_in = ["-i", song(proj).name] + [a for x in extra for a in ("-i", str(x.relative_to(proj)))]
    got = measure_loudness(proj, audio_in, _audio(0, *range(1, len(extra) + 1)))
    norm = (f"loudnorm={LOUD}:measured_I={got['input_i']}:measured_TP={got['input_tp']}:measured_LRA={got['input_lra']}:"
            f"measured_thresh={got['input_thresh']}:offset={got['target_offset']}:linear=true" if got else f"loudnorm={LOUD}")
    audio = f"{_audio(k, *range(k + 1, k + 1 + len(extra)))},{norm},alimiter=limit=0.891:attack=5:release=50:level=disabled,aresample=48000[aout]"
    # setparams: ffmpeg 7은 필터를 거친 프레임의 색 정보가 인코더 옵션(-color_primaries·-color_trc)보다 우선해서, 이게 없으면
    # 원색·전달 특성이 '미지정'으로 남는다 (행렬만 BT.709)
    graph = (";".join(parts) + f";{chain},ass=lyrics.ass:fontsdir={fonts},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
             f"setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[out];{audio}")
    video = (["-c:v", "libx264", *q["x264"]] if q.get("x264") and _has_encoder("libx264")
             else ["-c:v", "h264_videotoolbox", "-b:v", q["bitrate"]])
    tmp = q["file"].replace(".mp4", ".tmp.mp4")
    _ffmpeg(*inputs, *audio_in, "-filter_complex", graph, "-map", "[out]", "-map", "[aout]",
            *video, "-pix_fmt", "yuv420p", "-colorspace", "bt709",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-c:a", "aac", "-b:a", q["audio"],
            "-movflags", "+faststart", "-shortest", tmp, cwd=proj)
    (proj / tmp).rename(proj / q["file"])


def cover_clip(cover, audio, out, size=(OUT_W, OUT_H), fps=FPS, fade=0.25):
    """표지 이미지(cover)를 줌·이동 없이 완전히 고정된 좌표로 영상화한다 (zoompan·미세 줌 금지)."""
    ow, oh = size
    dur = _clip_dur(audio) or 3.5
    vf = (f"scale={ow}:{oh}:force_original_aspect_ratio=increase:flags=lanczos,"
          f"crop={ow}:{oh},setsar=1,fps={fps},"
          f"fade=t=in:st=0:d={fade:.2f},fade=t=out:st={max(dur - fade, 0):.2f}:d={fade:.2f},"
          f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
          f"setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
    lu = _lufs(Path(audio).parent, Path(audio))
    af = f"loudnorm={LOUD},alimiter=limit=0.891:attack=5:release=50:level=disabled,aresample=48000" if (lu is not None and math.isfinite(lu)) else "aresample=48000"
    _ffmpeg("-loop", "1", "-framerate", str(fps), "-i", str(cover), "-i", str(audio),
            "-vf", vf, "-af", af,
            "-t", f"{dur:.3f}", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
            "-pix_fmt", "yuv420p", *BT709, "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
            str(out))


def package_final(proj, title_text=None, intro=None):
    """최종본(final.mp4): 인트로(있으면) → 고정 좌표 표지(cover.png + 제목 나레이션·차임, 움직임 없음) → 1080p 본편(final_body.mp4)."""
    import wave
    import sfx

    proj = Path(proj)
    body = proj / "final_body.mp4"
    if not body.exists():
        if not (proj / "final.mp4").exists():
            compose(proj, FINAL)
        (proj / "final.mp4").rename(body)
    cover = proj / "cover.png"
    intro_src = Path(intro) if intro else ROOT / "assets/intro.mov"
    segs, tmp_dir = [], proj / "fx/final_pkg"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if intro_src.exists():
        intro_mp4 = tmp_dir / "intro_1080p.mp4"
        _ffmpeg("-i", str(intro_src),
                "-vf", f"scale={OUT_W}:{OUT_H}:flags=lanczos,fps={FPS},setsar=1,"
                       "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                       "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                "-af", f"loudnorm={LOUD},aresample=48000",
                "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", *BT709,
                "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2", str(intro_mp4))
        segs.append(intro_mp4)
    if cover.exists():
        story = (_load(proj / "manifest.json") or {}).get("story") or {}
        text = title_text or story.get("title") or proj.name
        tts_f, _ = tts_line(proj, text, tag=tone_tag("신나게"))
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(tts_f),
            "-af", "silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
                   "silenceremove=start_periods=1:start_threshold=-45dB,areverse",
            "-ar", "48000", "-ac", "1", "-f", "f32le", "-"])
        voice = np.frombuffer(raw, dtype=np.float32)
        voice = voice * (0.85 / (float(np.max(np.abs(voice))) or 1.0))
        dur = max(3.2, round(0.40 + len(voice) / 48000.0 + 0.85, 2))
        ch_src = tmp_dir / "chime_src.wav"
        with wave.open(str(ch_src), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sfx.SR)
            wf.writeframes(np.clip(sfx.synth("chime") * 32767, -32768, 32767).astype(np.int16).tobytes())
        chime = np.frombuffer(subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(ch_src), "-ar", "48000", "-ac", "1", "-f", "f32le", "-"]), dtype=np.float32)
        mix = np.zeros(int(round(dur * 48000)), dtype=np.float32)
        for sig, at, gain in ((chime, 0.12, 0.35), (voice, 0.40, 1.0)):
            i0 = int(at * 48000)
            n = max(0, min(len(sig), len(mix) - i0))
            mix[i0:i0 + n] += gain * sig[:n]
        cover_wav = tmp_dir / "cover_audio.wav"
        with wave.open(str(cover_wav), "wb") as wf:
            wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(48000)
            wf.writeframes((np.repeat(np.clip(mix, -0.95, 0.95)[:, None], 2, axis=1) * 32767).astype(np.int16).tobytes())
        cover_mp4 = tmp_dir / "cover_1080p.mp4"
        cover_clip(cover, cover_wav, cover_mp4)
        segs.append(cover_mp4)
    segs.append(body)
    if len(segs) == 1:
        shutil.copy2(body, proj / "final.mp4")
        return proj / "final.mp4"
    ins = [x for s in segs for x in ("-i", str(s))]
    flt = ("".join(f"[{i}:v]fps={FPS},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1,format=yuv420p[v{i}];"
                   f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{i}];" for i in range(len(segs)))
           + "".join(f"[v{i}][a{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=1[v][a]")
    tmp = proj / "final.tmp.mp4"
    _ffmpeg(*ins, "-filter_complex", flt, "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", *BT709,
            "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(tmp))
    tmp.rename(proj / "final.mp4")
    return proj / "final.mp4"


# ── 실행 ─────────────────────────────────────────────────────────


def run(proj, until=None):
    """until: None(전체: 미리보기 720p까지), clips(합성 전까지), final(최종 생성: 편집한 그대로 1080p 합성만)."""
    def step(name, done, fn):
        if not done:
            print(f"== {name}", flush=True)
            fn()

    if until == "final":
        scenes = _load(proj / "manifest.json")["scenes"]
        if missing := [s["id"] + 1 for s in scenes if not (proj / clip_source(proj, s)[0]).exists()]:
            raise RuntimeError(f"영상이 없는 씬이 있습니다: {missing}. 재생성을 먼저 하세요.")
        step("최종 합성 (1080p)", False, lambda: compose(proj, FINAL))
        if (proj / "cover.png").exists():
            (proj / "final.mp4").rename(proj / "final_body.mp4")
            step("표지·인트로 합본 (고정 좌표 표지)", False, lambda: package_final(proj))
        print("== 최종 영상 완료. 화면에서 내려받으세요.", flush=True)
        return

    # 내레이션(TTS나 녹음 정렬) → 문장별 씬
    step("내레이션", (proj / "align.json").exists(), lambda: narration(proj))
    step("자막", (proj / "lyrics.ass").exists(), lambda: write_ass(proj))
    m = _load(proj / "manifest.json")
    step("씬 분할", bool(m) and not m.get("retime"), lambda: retime_tale(proj) if m else split_tale(proj))
    try:
        step("캐릭터 2D 기준 그림", bases_ready(proj), lambda: char_bases(proj))
        if not bases_ready(proj):
            print("== 캐릭터 2D 기준 그림 후보를 만들었습니다. 화면에서 캐릭터마다 고른 뒤 다시 실행하세요", flush=True)
            return
        step("기획", False, lambda: plan(proj))
        step("배경 그림", bgs_ready(proj), lambda: bg_cands(proj))
        if not bgs_ready(proj):
            print("== 배경 그림 후보를 만들었습니다. 배경 목록에서 배경마다 고른 뒤 다시 실행하세요", flush=True)
            return
        if until == "backgrounds":
            print("== 배경 그림까지 완료. 배경 목록에서 확인하세요", flush=True)
            return
        step("키프레임", False, lambda: keyframes(proj))
        if until == "keyframes":  # 씬마다 배경·상황 프롬프트를 보고 고친 뒤(재생성) 전체 실행으로 영상
            print("== 키프레임까지 완료. 씬마다 배경·상황을 고쳐 재생성하고, 다 되면 전체 실행", flush=True)
            return
        step("영상 생성·검수", False, lambda: clips(proj))
        working(proj)
        if until == "clips":  # 컷별 영상: 합성하지 않고 멈춘다. 씬마다 확인하고 영상 다시를 누른 뒤 전체 실행(합성만)
            print("== 컷별 영상까지 완료. 씬마다 확인하고, 고칠 씬은 영상 다시를 누르세요. 다 되면 전체 실행(합성)", flush=True)
            return
        step("합성 (미리보기 720p)", fresh(proj, PREVIEW), lambda: compose(proj))
        print("== 완료. 편집 화면에서 확인·수정(메모·직접 편집 → 재생성)하고, 다 되면 최종 생성으로 내려받으세요.", flush=True)
    finally:
        working(proj)


def start(proj, until=None):
    """화면을 닫거나 Streamlit이 재시작돼도 끝까지 돌도록 새 세션으로 띄운다. caffeinate로 잠자기 방지."""
    cmd = ["/usr/bin/caffeinate", "-i", sys.executable, __file__, "run", str(proj)] + (["--until", until] if until else [])
    if running(proj):
        return
    with open(proj / "run.log", "a") as log:  # 서버 로그는 지우지 않는다. 화면은 마지막 시작 줄부터만 보여준다
        log.write(RUN_UNTIL[until] + "\n")
        log.flush()
        subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT)


def _lock(proj):
    """프로젝트당 실행은 하나만. 잠금은 프로세스가 어떻게 끝나든(정상·에러·강제 종료) 운영체제가 푼다."""
    fd = os.open(proj / "run.lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def running(proj):
    """run.lock이 잠겨 있으면 실행 중이다. pid 파일과 달리 덮어쓰이거나 죽은 프로세스를 가리킬 일이 없다."""
    fd = _lock(proj)
    if fd is None:
        return True
    os.close(fd)
    return False


def stop(proj):
    os.killpg(int((proj / "run.pid").read_text()), signal.SIGTERM)


PLAN_FIELDS = ("description", "background", "keyframe_prompt", "keyframe_cast", "motion_prompt", "shot", "location", "cast",
               "layout", "camera", "positions", "emotions", "pace", "overlay_text", "effect", "transition", "keyframe_prompt_ko",
               "motion_prompt_ko", "edited", "memo", "memo_id", "start_override", "end_override",
               "characters", "link", "bg", "spots")  # characters·link는 예전 형식


def invalidate(proj, changed):
    """입력이 바뀌면 다시 만들어야 하는 결과를 지운다. 실행하면 지운 단계부터 이어서 한다 (있는 파일은 건너뛰므로).
    changed: 바뀐 것 {"song", "lyrics", "voice", "plan"}. plan = 시나리오·캐릭터 (기획부터 다시). voice = 동화 내레이션 목소리
    (가사와 같이 내레이션·씬 분할부터). 동화에서 song은 사람이 녹음한 내레이션으로 바꾼 것이라 TTS 표시를 지운다.
    몇 시간 걸려 만든 이전 완성 영상은 지우지 않고 final_이전_<시각>.mp4로 남긴다."""
    if not changed:
        return
    voice_only = "voice" in changed and not changed & {"song", "lyrics"}  # 같은 대본을 다른 목소리로: 장면은 그대로, 시간만 맞춘다
    redo = (["vocals.wav", NARRATION_META] if "song" in changed else []) + (
        ["align.json", "lyrics.ass"] + ([] if voice_only else ["manifest.json"]) if changed & {"song", "lyrics", "voice"} else [])
    # 내레이션(song.wav, align.json, tts/)은 대본·목소리·녹음이 바뀔 때만 다시 만든다. 줄거리·캐릭터만 바뀌면(plan) 그대로 둔다.
    # 다시 읽을 때 고치지 않은 문장이 같은 말투로 읽히게, 지울 align.json의 말투를 적어 둔다 (예전 프로젝트는 planned 표시가 없다)
    if "align.json" in redo:
        try:
            al = _load(proj / "align.json") or {}
        except ValueError:  # 깨진 파일이어도 지우기는 한다
            al = {}
        remember_tones(proj, {ln["text"]: ln["tone"] for ln in al.get("lines", []) if ln.get("tone") and ln.get("planned", True)})
    for f in redo:
        (proj / f).unlink(missing_ok=True)
    if changed & {"song", "lyrics"}:  # 씬 경계가 바뀌므로 씬 번호에 붙여 둔 뼈대 영상은 맞지 않는다
        shutil.rmtree(proj / DRIVE, ignore_errors=True)
    if m := _load(proj / "manifest.json"):
        if voice_only:  # 실행하면 새 내레이션으로 씬 시간만 맞춘다 (retime_tale)
            m["retime"] = True
        if "plan" in changed:  # 기획만 다시: 씬 시간·가사는 두고 콘티·기획 내용만 지운다
            m.pop("story", None)
            for s in m["scenes"]:
                for k in PLAN_FIELDS:
                    s.pop(k, None)
        _save(proj / "manifest.json", m)
    if voice_only and "plan" not in changed:
        retire_final(proj)
    else:
        reset_keyframes(proj)


def reset_keyframes(proj):
    """모든 컷의 키프레임과 그 뒤 결과(영상)를 지운다. 기획(프롬프트)은 그대로 둔다.
    영상은 키프레임에서 시작하므로 키프레임이 바뀌면 함께 다시 만들어야 한다. 이전 완성 영상은 final_이전_<시각>.mp4로 남긴다."""
    shutil.rmtree(proj / "scenes", ignore_errors=True)
    for f in proj.glob("keyframes_review_*.png"):
        f.unlink(missing_ok=True)
    retire_final(proj)


def retire_final(proj):
    """완성 영상은 지우지 않고 final_이전_<시각>.mp4로 남기고, 미리보기는 지운다 (지금 입력과 맞지 않는다)."""
    if (proj / "final.mp4").exists():
        (proj / "final.mp4").rename(proj / f"final_이전_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
    (proj / PREVIEW["file"]).unlink(missing_ok=True)


def settings(proj):
    """프로젝트 설정 (settings.json)."""
    return _load(proj / "settings.json") or {}


def clip_fps(video):
    """영상 파일의 초당 프레임 (예전 2D 클립은 12, 지금은 24). 못 읽으면 FPS."""
    try:
        return float(grade.probe(video)[2])
    except (StopIteration, AttributeError, ValueError, OSError):
        return float(FPS)


def restyle(text):
    """예전 기획이 프롬프트에 써 넣은 화풍 문장(3D·평면 2D 시절)·낱말('3D animated scene')을 지금 화풍으로 바꾼다."""
    for old in (OLD_3D, OLD_2D_FLAT, OLD_2D):
        text = text.replace(old, STYLE)
    return re.sub(r"\b3D\b", "2D", text)


def set_setting(proj, key, value):
    """프로젝트 설정 하나를 바꾼다 (효과음 크기 등). 합성에 쓰는 값이면 미리보기·최종 영상을 다시 합성해야 한다."""
    _save(proj / "settings.json", {**settings(proj), key: value})
    if (proj / "manifest.json").exists():
        (proj / "manifest.json").touch()  # 미리보기·최종이 지금 설정을 담지 않은 것으로 보이게 (fresh)


def scene_metrics(proj, s):
    """씬의 확정 영상·키프레임 검수 점수 (보정 기록용). 확정 영상이 없거나 정지 화면으로 대체한 씬은 None."""
    d = scene_dir(proj, s["id"])
    sel = (_load(d / "qa.json") or {}).get("selected")
    if not sel or not (d / "clip.mp4").exists():
        return None
    sc = (_load(d / "scores.json") or {}).get(sel) or {}
    ks = (_load(d / "kf_scores.json") or {}).get((_load(d / "kf_qa.json") or {}).get("selected"))
    chars = sc.get("chars") or {}
    return {"motion": sc.get("motion"), "dino": sc.get("dino"), "char_min": min(chars.values()) if chars else None,
            "kf_sim": ks if isinstance(ks, (int, float)) else None, "clip": sel, "mtime": (d / "clip.mp4").stat().st_mtime}


def log_samples(rows):
    """보정 기록에 덧붙인다 (프로젝트를 지워도 남는다). rows: [{"label": "good"|"bad", ...점수}]"""
    if rows:
        with open(CALIB_LOG, "a") as f:
            for r in rows:
                f.write(json.dumps({**r, "time": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False) + "\n")


def _clear(proj, i):
    """씬 i의 영상 결과를 지운다. 시작 이미지(start.png), 키프레임과 그 후보·검수 기록(kf*)은 남긴다."""
    for f in scene_dir(proj, i).glob("*"):
        if f.name != "start.png" and f.name != "keyframe.png" and not f.name.startswith("kf"):
            f.unlink()


def char_nick(proj, k):
    """프롬프트에서 부르는 한국어 이름: 화면에서 넣은 이름(characters/<k>.nick, 사진으로 넣은 캐릭터), 없으면 저장소 이름."""
    f = proj / "characters" / f"{k}.nick"
    return (f.read_text().strip() if f.exists() else "") or char_name(proj, k)


def name_aliases(proj, names):
    """한국어 캐릭터 이름(char_nick, 앞에 @를 붙여도) → 프롬프트 속 영어 별명으로 바꾸는 함수. 긴 이름부터 ('퐁퐁이 엄마' 먼저)."""
    pairs = sorted(((n, names[k - 1]) for k in range(1, min(len(names), len(characters(proj))) + 1) if (n := char_nick(proj, k))),
                   key=lambda x: -len(x[0]))

    def sub(text):
        for ko, en in pairs:
            text = text.replace(f"@{ko}", en).replace(ko, en)
        return text
    return sub


# ── 배경 목록 ──
# 배경마다 캐릭터 없는 배경 그림(배경 판)을 후보 BG_CANDS장 중 하나 골라 두고, 그 배경을 쓰는 모든 새 컷 키프레임에 배경 참조로 넣는다.
# 예전에는 같은 장소 첫 컷의 키프레임을 넣었는데, 거기 든 캐릭터의 자세·구도까지 베꼈고(충치 괴물과 칫솔 용사 씬 28·29·30·40이 씬 1과
# 같은 그림), 사람이 배경 문장을 고쳐도 장소 번호는 그대로라 다른 배경(하늘색 배경 씬에 주방)이 들어갔다. 빈 배경 판이면 배경은 판 그대로
# 두고 캐릭터는 글대로 선다 (나무 왼쪽·오른쪽에 서기 18장 모두 맞음, 클로즈업도 됨).
# backgrounds.json {"list": [{"id", "prompt"(사람이 쓴 글, 한국어 가능), "en"(영어 문장), "upload"(직접 올린 그림)}]},
# 고른 그림 backgrounds/<id>.png, 후보 backgrounds/cands/<id>_<n>.png. 씬은 bg(배경 번호)를 갖고, background(영어 문장)는 그 배경의
# en을 따른다 (sync_backgrounds). 같은 글은 한 번만 옮겨 모든 씬이 같은 영어 문장을 쓴다 (씬마다 옮기면 조금씩 달랐다).
BG_CANDS = 3
BG_PROMPT = "{bg}, filling the whole frame. No characters, no people and no animals. {style} {light} {no_text}"
BG_DESCRIBE = """이 그림을 어린이 애니메이션의 배경으로 쓴다. 이미지 생성 모델에 줄 영어 배경 설명을 1~3문장으로 써라:
어떤 장소인지, 눈에 띄는 물건과 그 위치(왼쪽·가운데·오른쪽), 빛, 색. 사람·캐릭터·동물과 화풍(사진·3D·2D)은 쓰지 않는다.
- prompt: 영어 배경 설명"""


def bg_list(proj):
    return (_load(proj / "backgrounds.json") or {}).get("list", [])


def _save_bgs(proj, items):
    _save(proj / "backgrounds.json", {"list": items})


def bg_item(proj, i):
    return next((b for b in bg_list(proj) if b["id"] == i), None)


def bg_image(proj, i):
    return proj / "backgrounds" / f"{i}.png"


def bg_candidates(proj, i):
    return sorted((proj / "backgrounds" / "cands").glob(f"{i}_*.png"))


def bg_text(b):
    return b.get("en") or b["prompt"]


def uses_plate(s):
    """이 씬 키프레임에 배경 판을 넣는지: 새 컷 (컷 안 씬은 앞 키프레임을 고쳐 그려 배경이 이미 있다). 부분 클로즈업은 배경이 거의
    안 보이고, 메모 구간은 메모가 배경을 바꿀 수 있어 넣지 않는다 (배경 유지를 고른 메모만)."""
    memo = s.get("memo") or {}
    return is_shot(s) and not detail(s) and (not memo or bool(memo.get("keep_bg")))


def crop_plate(src, out, camera, position, insert=False):
    """가상 멀티카메라 (동화 1인 컷, 분석서 수정 3): 배경 판 한 장을 카메라 크기·자리에 맞게 미리 잘라 흐리게 해 키프레임 참조로 넣는다.
    와이드·풀샷은 그대로(src), 미디엄은 캐릭터 쪽 68%(가운데면 72%), 클로즈업은 52%, 인서트(캐릭터 없음)는 가운데 60%.
    세로는 가운데. 잘라서 W×H로 다시 키우고 out에 저장해 그 경로를 돌려준다. 예전엔 흐리게도 했는데 배경 흐림을 끄며 뺐다 (2026-12-10)."""
    shot = str(camera).split(",")[0].strip()
    if insert:
        keep = 0.60
    elif shot == "close-up":
        keep = 0.52
    elif shot == "medium shot":
        keep = 0.72 if position == "center" else 0.68
    else:
        return src
    img = Image.open(src).convert("RGB")
    w, h = img.size
    cw, ch = round(w * keep), round(h * keep)
    x = {"left": 0, "right": w - cw}.get(position, (w - cw) // 2)
    y = (h - ch) // 2
    img.crop((x, y, x + cw, y + ch)).resize((W, H), Image.LANCZOS).save(out)
    return out


def bg_scenes(proj, i, m=None):
    """배경 i를 쓰는 씬 번호 (0부터)."""
    m = m or _load(proj / "manifest.json") or {}
    return [s["id"] for s in m.get("scenes", []) if s.get("bg") == i]


def rebg(s, text):
    """씬 배경 문장을 text로. 기획이 쓴 키프레임 프롬프트는 예전 장소를 그대로 묘사해서(사탕 가게, 입속) 새 배경 판 위에 옛 장소를
    그렸다: 배경이 바뀌면 사람이 쓴 상황(한국어 원문이 있는 것)이 아닌 키프레임 프롬프트는 지워 기획 단계가 새 배경으로 다시 쓴다."""
    if s.get("background") and s["background"] != text and "background_ko" not in s and not s.get("keyframe_prompt_ko") \
            and not HANGUL.search(s.get("keyframe_prompt", "")):
        for k in ("keyframe_prompt", "keyframe_cast", "spots"):
            s.pop(k, None)
    s["background"] = text
    s.pop("background_ko", None)


def sync_backgrounds(proj, m, translate=False):
    """씬마다 배경 번호(bg)를 정하고 배경 문장(background)을 그 배경의 영어 문장으로 맞춘다. 번호가 없는 씬은 배경 문장이 같은
    배경을 찾고 없으면 목록에 넣는다 (기획의 장소마다 하나, 사람이 고친 배경도 글이 같으면 하나). translate면 한국어 배경을 영어로
    옮긴다 (기획 단계, LLM이 올라가 있을 때). m을 고쳤으면 True (저장은 부른 쪽이)."""
    items, changed = bg_list(proj), False
    by_id = {b["id"]: b for b in items}
    for s in m.get("scenes", []):
        if s.get("bg") in by_id or not (text := (s.get("background_ko") or s.get("background") or "").strip()):
            continue
        b = next((b for b in items if text in (b["prompt"], b.get("en"))), None)
        if not b:
            b = {"id": max(by_id, default=0) + 1, "prompt": text}
            en = s.get("background") or ""
            if s.get("background_ko") and en and not HANGUL.search(en):  # 이미 옮겨 둔 영어 문장
                b["en"] = en
            items.append(b)
            by_id[b["id"]] = b
        s["bg"], changed = b["id"], True
    for b in items:
        if not b.get("en") and not HANGUL.search(b["prompt"]):
            b["en"] = b["prompt"]
        elif not b.get("en") and translate and (en := _to_english(b["prompt"], TRANSLATE_KINDS["background"])):
            b["en"] = en
            print(f"배경 {b['id']}: 영어로 옮겼습니다: {en}", flush=True)
    for s in m.get("scenes", []):
        if (b := by_id.get(s.get("bg"))) and (s.get("background") != bg_text(b) or "background_ko" in s):
            rebg(s, bg_text(b))
            changed = True
    _save_bgs(proj, items)
    return changed


def bgs_used(proj, m=None):
    """배경 판을 넣는 씬(uses_plate)이 쓰는 배경 번호."""
    m = m or _load(proj / "manifest.json") or {}
    return sorted({s["bg"] for s in m.get("scenes", []) if s.get("bg") and uses_plate(s)})


def bgs_ready(proj):
    """키프레임에 넣을 배경마다 그림을 골랐는지 (고르기 전에는 키프레임으로 넘어가지 않는다, run)."""
    return all(bg_image(proj, i).exists() for i in bgs_used(proj))


def bg_cands(proj):
    """그림을 고르지 않은 배경마다 후보를 만든다 (후보가 있으면 건너뛴다. 목록에 새로 넣고 아직 안 쓰는 배경도). 2D 화풍으로,
    캐릭터 없이."""
    try:
        for b in bg_list(proj):
            i = b["id"]
            if bg_image(proj, i).exists() or bg_candidates(proj, i):
                continue
            prompt = BG_PROMPT.format(bg=bg_text(b).strip().rstrip("."), style=STYLE, light=SOFT_LIGHT, no_text=NO_TEXT)
            (proj / "backgrounds" / "cands").mkdir(parents=True, exist_ok=True)
            for n in range(BG_CANDS):
                comfy("keyframe.json", [], proj / "backgrounds" / "cands" / f"{i}_{n}.png", prompt=prompt,
                      seed=random.randrange(2**31), width=W, height=H)
            print(f"배경 {i}: 후보 {BG_CANDS}장", flush=True)
    finally:
        comfy_free()


def _fit(img):
    """그림을 W×H에 꽉 차게 (가운데를 잘라 화면비를 맞춘다)."""
    return ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), (W, H), Image.LANCZOS)


def pick_bg(proj, i, cand):
    """후보(파일 이름)를 배경 i의 그림으로. 그 배경을 쓰는 씬의 키프레임은 화면의 재생성으로 다시 그린다 (bg_stale)."""
    bg_image(proj, i).parent.mkdir(exist_ok=True)
    shutil.copy(proj / "backgrounds" / "cands" / cand, bg_image(proj, i))


def unpick_bg(proj, i):
    bg_image(proj, i).unlink(missing_ok=True)


def redo_bg_cands(proj, i):
    for f in bg_candidates(proj, i):
        f.unlink()


def set_bg_prompt(proj, i, prompt):
    """배경 i의 글을 고친다. 그림·후보는 지운다 (다음 실행에서 새 글로 후보를 만든다). 씬 문장은 기획 단계가 맞춘다."""
    items = bg_list(proj)
    b = next(b for b in items if b["id"] == i)
    b.update(prompt=prompt.strip())
    for k in ("en", "upload"):
        b.pop(k, None)
    _save_bgs(proj, items)
    unpick_bg(proj, i)
    redo_bg_cands(proj, i)


def describe_bg(img):
    """올린 배경 그림을 VLM이 보고 쓴 영어 배경 설명 (못 쓰면 "")."""
    schema = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
    with llm(vlm_model()):
        for _ in range(VLM_TRIES):
            resp = ollama.chat(model=vlm_model(), messages=[{"role": "user", "content": BG_DESCRIBE, "images": [_jpeg(img)]}],
                               format=schema, options={"temperature": 0.2, "num_predict": 512}, keep_alive=LLM_KEEP_ALIVE)
            try:
                if out := str(json.loads(resp.message.content).get("prompt", "")).strip():
                    return out
            except (ValueError, AttributeError):
                pass
    return ""


def upload_bg(proj, data, i=None):
    """직접 만든 그림을 배경으로: i가 있으면 그 배경을 바꾸고, 없으면 목록에 새로 넣는다. 글은 VLM이 그림을 보고 쓴다. 배경 번호."""
    img = _fit(Image.open(BytesIO(data)))
    desc = describe_bg(img) or "the place in the reference image"
    items = bg_list(proj)
    if i is None:
        i = max((b["id"] for b in items), default=0) + 1
        items.append({"id": i})
    b = next(b for b in items if b["id"] == i)
    b.update(prompt=desc, en=desc, upload=True)
    _save_bgs(proj, items)
    redo_bg_cands(proj, i)
    bg_image(proj, i).parent.mkdir(exist_ok=True)
    img.save(bg_image(proj, i))
    return i


def add_bg(proj, prompt):
    """글로 새 배경을 넣는다 (그림은 다음 실행에서 후보를 만든다). 배경 번호."""
    items = bg_list(proj)
    i = max((b["id"] for b in items), default=0) + 1
    _save_bgs(proj, items + [{"id": i, "prompt": prompt.strip()}])
    return i


def delete_bg(proj, i):
    """쓰는 씬이 없는 배경을 지운다."""
    if bg_scenes(proj, i):
        return
    _save_bgs(proj, [b for b in bg_list(proj) if b["id"] != i])
    unpick_bg(proj, i)
    redo_bg_cands(proj, i)


def bg_stale(proj, i, m=None):
    """배경 i의 그림보다 먼저 그린 키프레임 (배경 판을 넣는 씬만): 화면의 재생성으로 다시 그린다."""
    m = m or _load(proj / "manifest.json") or {}
    if not bg_image(proj, i).exists():
        return []
    t = bg_image(proj, i).stat().st_mtime
    return [s["id"] for s in m.get("scenes", []) if s.get("bg") == i and uses_plate(s)
            and (f := start_image(proj, s, m["scenes"])).exists() and f.stat().st_mtime < t]


def redo_bg_scenes(proj, i):
    """배경 i의 그림보다 먼저 그린 키프레임을 지운다 (그 컷의 뒤 씬도). 키프레임까지 실행하면 새 배경으로 다시 그린다."""
    for sid in bg_stale(proj, i):
        set_scene_prompts(proj, sid)


def set_scene_prompts(proj, i, bg=None, situation=None):
    """씬 i의 배경(배경 목록의 번호 bg)·상황 프롬프트를 고치고 그 키프레임부터 다시 만들게 지운다 (화면의 재생성 → 키프레임까지 실행).
    배경은 컷 단위라 이 씬부터 같은 컷 끝까지 바꾸고, 컷 안 씬이면 새 컷이 된다.
    상황은 키프레임(시작 장면)과 영상 움직임에 같이 쓴다. 한국어면 기획 단계가 영어로 옮기고(_translate), 캐릭터 이름은 영어 별명으로.
    상황에 이름을 쓴 캐릭터만 나온다 (아무도 안 쓰면 캐릭터 없는 장면). 둘 다 없으면 키프레임만 다시 그리게 지운다.
    지우는 것: 이 씬(컷 첫 씬이면 같은 컷의 뒤 씬도: 컷 첫 키프레임을 고쳐 그린다), 컷 안이면 앞 씬 영상(이 키프레임에서 끝난다)."""
    m = _load(proj / "manifest.json")
    scenes, s = m["scenes"], m["scenes"][i]
    names = m.get("story", {}).get("characters") or []
    alias = name_aliases(proj, names)
    anchor = i and not is_shot(s)
    if bg is not None and bg != s.get("bg"):
        s["shot"] = True  # 컷 중간에 배경이 바뀌면 새 컷 (컷의 첫 씬이면 그대로)
        for t in scenes[i:]:
            if t is not s and is_shot(t):
                break
            t["bg"] = bg
            rebg(t, bg_text(bg_item(proj, bg)))
    if situation is not None:
        s["keyframe_prompt"] = s["motion_prompt"] = alias(situation)
        # 나오는 캐릭터는 상황 프롬프트에 이름을 쓴 캐릭터 (기획 때 정한 등장인물이 남아 있으면 그 참조 그림으로 다른 캐릭터를 그렸다).
        # 바뀌면 그 등장인물에 맞춘 자리·표정·캐릭터별 문장은 버리고, 앞 씬과 등장인물이 달라진 씬은 새 컷 (기획의 컷 나누기와 같다)
        for k in ("keyframe_cast", "spots"):  # 캐릭터별 문장·자리는 새 상황으로 다시 받는다 (기획 단계, _plan_cast)
            s.pop(k, None)
        if (who := mentioned(s["keyframe_prompt"], names)) != s.get("cast"):
            s["cast"] = who
            for k in ("positions", "emotions", "layout"):
                s.pop(k, None)
    new_shots = [t for t in scenes[max(i, 1):i + 2] if not is_shot(t) and t.get("cast") != scenes[t["id"] - 1].get("cast")]
    for t in new_shots:
        t["shot"] = True
    for k in [] if situation is None else ["keyframe_prompt_ko", "motion_prompt_ko"]:
        s.pop(k, None)  # 예전에 옮긴 한국어 원문 (화면에 보여 주는 값)
    _save(proj / "manifest.json", m)
    if anchor:
        _clear(proj, i - 1)
    gone, head = set(), None  # 컷 안 씬은 컷 첫 그림을 고쳐 그린다: 컷 첫 그림이 바뀐 컷만 끝까지 다시 그린다
    for t in scenes[i:]:
        head = t["id"] if is_shot(t) else head
        if t["id"] == i or t in new_shots or head in gone:
            gone.add(t["id"])
            shutil.rmtree(scene_dir(proj, t["id"]), ignore_errors=True)
        elif is_shot(t):
            break
    drop_videos(proj)


def reset_scene(proj, i):
    """씬 i 영상을 다시 만들게 지운다 (키프레임은 남긴다). 같은 컷의 뒤 씬 중 이 씬 마지막 프레임에서 잇는 씬(예전 방식)은 통째로
    지운다. 자기 키프레임에서 시작하는 씬과 다음 컷은 그대로 둔다."""
    for t in redo_targets(proj, i):
        if t == i:
            _clear(proj, i)
        else:
            shutil.rmtree(scene_dir(proj, t), ignore_errors=True)
    drop_videos(proj)


def set_scene_static(proj, i, static=True):
    """씬 i의 정지 컷(STATIC 또는 'flipbook') 여부를 바꾸고, 해당 씬 영상만 다시 만들게 비운다."""
    m = _load(proj / "manifest.json")
    if static:
        m["scenes"][i]["static"] = "flipbook" if static == "flipbook" else True
    else:
        m["scenes"][i].pop("static", None)
    _save(proj / "manifest.json", m)
    reset_scene(proj, i)


def redo_targets(proj, i, scenes=None):
    """씬 i 영상을 다시 만들 때 함께 다시 만드는 씬 번호 (reset_scene): 이 씬 + 같은 컷에서 이 씬 마지막 프레임에서 잇는 뒤 씬(예전 방식)."""
    scenes = scenes or _load(proj / "manifest.json")["scenes"]
    out = [i]
    for t in scenes[i + 1:]:
        if is_shot(t) or anchored(proj, t, scenes):
            break
        out.append(t["id"])
    return out


if __name__ == "__main__":
    cmd, proj = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        # 화면이 실행 여부를 확인하느라 잠깐 잠금을 쥘 수 있어서 몇 번 더 시도한다
        for _ in range(20):
            if lock := _lock(proj):
                break
            time.sleep(0.1)
        else:
            sys.exit("이미 실행 중입니다.")
        (proj / "run.pid").write_text(str(os.getpgrp()))  # 중지 버튼이 이 프로세스 그룹을 통째로 끈다
        # 중지 버튼(SIGTERM)을 정상 종료로 바꿔 finally가 돌게 한다. 기본 동작은 정리 없이 바로 죽어서 모델이 남는다.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit("중지됨"))
        run(proj, sys.argv[4] if sys.argv[3:4] == ["--until"] else None)
    else:
        {"align": align, "score": score, "kfscore": keyframe_score, "bgmask": bg_masks}[cmd](proj)
