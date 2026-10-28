# kidsyt

음원·가사·캐릭터 원본 이미지를 넣으면 16:9 어린이 노래 2D 애니메이션 mp4를 만드는 Streamlit 앱.
모든 처리는 Mac Studio에서 로컬 모델로만 돈다.

보컬 분리(Demucs) → 가사 강제 정렬(WhisperX) → 씬 분할(Python) → 기획(Ollama qwen3:14b, 곡 전체 콘티 → 씬별 프롬프트)
→ 키프레임(ComfyUI, 새 컷마다) → 영상 생성(ComfyUI I2V, 씬당 3개) → 검수(DINOv2·깜빡임 + qwen3-vl:8b-instruct) → 합성(FFmpeg)

## 준비 (처음 한 번)

[Ollama 앱](https://ollama.com/download)을 설치하고 실행해 둔 뒤:

```sh
./setup.sh
```

- uv로 Python 3.12 환경(`.venv`)을 만들고 패키지를 설치한다.
- ffmpeg: `imageio-ffmpeg` 안의 ffmpeg(자막 libass, Mac 하드웨어 인코더 포함)를 `.venv/bin/ffmpeg`로 연결한다.
- Ollama에 `qwen3:14b`(기획), `qwen3-vl:8b-instruct`(검수)가 없으면 받는다.

정렬 모델(wav2vec2 한국어 약 1.2GB)과 DINOv2(약 350MB)는 처음 쓸 때 자동으로 받는다.

### ComfyUI (키프레임·영상 생성)

`~/kidsyt/ComfyUI`에 설치돼 있다 (Python 3.12 `.venv`, torch 안정판 MPS, GGUF 모델용 `custom_nodes/ComfyUI-GGUF`).
자동 실행(`~/Library/LaunchAgents/local.comfyui.plist`, 원본은 이 폴더의 `local.comfyui.plist`)으로
http://127.0.0.1:8188 에 항상 떠 있다. 모델은 작업할 때만 올라가고 파이프라인이 `/free`로 내린다.

- 로그: `~/Library/Logs/comfyui.log`
- 다시 시작: `launchctl kickstart -k gui/$(id -u)/local.comfyui`
- 업데이트: `cd ~/kidsyt/ComfyUI && git pull && ~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt` 후 다시 시작
- MPS 연산 오류가 나면 torch nightly로 바꾼다 (ComfyUI README의 Apple silicon 항목)
- 모델 파일 위치: `models/diffusion_models`(GGUF는 `models/unet`), `models/text_encoders`, `models/vae`

어떤 모델을 쓸지는 코드가 아니라 워크플로 파일이 정한다. 지금 들어 있는 것 (모두 Apache 2.0):

| 워크플로 | 모델 (`~/kidsyt/ComfyUI/models/`) | 바탕 |
| --- | --- | --- |
| `workflows/keyframe.json` | FLUX.2 klein 4B bf16 `diffusion_models/flux-2-klein-4b.safetensors`, `text_encoders/qwen_3_4b.safetensors`, `vae/flux2-vae.safetensors` | ComfyUI 템플릿 "FLUX.2 Klein 4B Distilled 이미지 편집" (4스텝) |
| `workflows/i2v.json` | Wan 2.2 TI2V 5B Q8_0 GGUF `unet/Wan2.2-TI2V-5B-Q8_0.gguf` + FastWan LoRA `loras/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors`, `text_encoders/umt5-xxl-encoder-Q8_0.gguf`, `vae/wan2.2_vae.safetensors` | ComfyUI 템플릿 "Wan 2.2 5B TI2V"에 FastWan(Apache 2.0, 증류) LoRA를 얹어 4스텝·cfg 1 |

템플릿 원본은 fp8 파일을 쓰는데, Mac(MPS)은 fp8 텐서를 아예 못 올려서 bf16·GGUF 파일로 바꿨다.
ComfyUI는 `--bf16-unet`으로 띄운다. Mac 기본값(fp16)으로 Wan을 돌리면 값이 넘쳐 첫 프레임 뒤로 노이즈만 나온다.

실측 (M5 Max, 1024×576, 4.3초=105프레임):

| | 시간 |
| --- | --- |
| 키프레임 (FLUX.2 klein 4스텝) | 장당 약 12초 (첫 장은 로딩 포함 34초) |
| 영상, 원본 템플릿 (20스텝·cfg 5) | 클립당 14분 48초 → 3분 곡 135회면 30시간 넘음 |
| 영상, FastWan LoRA (4스텝·cfg 1) | 클립당 약 85초 (첫 클립 109초) → 3분 곡 약 3.2시간 |

FastWan도 시드에 따라 잔상(겹쳐 보임)이 생기는 클립이 있다. 검수 단계가 거르는 대상이다.

다른 모델로 바꾸려면:

1. ComfyUI에서 워크플로를 만들고 메뉴 **Workflow → Export (API)** 로 저장한다.
   키프레임은 출력이 **SaveImage(png)**, 영상은 **mp4** (SaveVideo 또는 VHS Video Combine h264-mp4).
2. 텍스트 편집기로 열어, 매번 바뀌는 값 자리에 아래 자리표시자를 넣는다. 숫자 칸도 `"seed": "{{SEED}}"`처럼 따옴표째 넣으면 숫자로 바뀌어 들어간다.
3. `pipeline.py`의 `W`, `H`, `FRAME_STEP`을 그 모델 규격에 맞춘다.

| 자리표시자 | 들어가는 값 |
| --- | --- |
| `{{IMAGE}}` | LoadImage의 image. 키프레임: 캐릭터 원본, 영상: 그 씬의 시작 이미지 |
| `{{PROMPT}}` | 긍정 프롬프트. `"{{PROMPT}}, 2d cartoon"`처럼 문장 속에 써도 된다 |
| `{{SEED}}` | 무작위 시드 |
| `{{WIDTH}}` `{{HEIGHT}}` | 생성 해상도 (`pipeline.W`, `H`, 기본 1024×576) |
| `{{FRAMES}}` `{{FPS}}` | 영상만. 씬 길이 이상의 프레임 수 (`FRAME_STEP`·k+1), 24 |

부정 프롬프트, 스텝 수, 모델 파일은 워크플로 안에 그대로 둔다.
키프레임 워크플로는 참조 이미지를 한 장만 받게 만들어 두면 된다. 참조가 여러 장(컷에 나오는 캐릭터 각각 + 같은 장소의 앞 컷 키프레임)이면
코드가 `{{IMAGE}}`를 읽는 노드부터 `ReferenceLatent` 앞까지를 장마다 복제하고 `ReferenceLatent`를 이어 붙인다 (FLUX.2 다중 참조 방식).
Mac에선 FP8/INT8을 못 쓰니 bf16·GGUF·MLX 버전을 쓴다.

## 실행

이 Mac에는 자동 실행(`~/Library/LaunchAgents/local.kidsyt.plist`, 원본은 이 폴더의 `local.kidsyt.plist`)이 걸려 있어서,
로그인하면 앱이 켜지고 꺼지면 다시 켜진다. 터미널이나 Python 창을 닫아도 접속된다.

- 이 Mac: http://localhost:8502
- 휴대폰 등 (Tailscale): https://macstudio.tail8ab5f2.ts.net:8443
  (`tailscale serve --bg --https=8443 http://127.0.0.1:8502`로 걸어 둠. tailnet 안에서만 열린다)
- 로그: `~/Library/Logs/kidsyt.log`
- 처음 설치 (앱·ComfyUI 둘 다):
  `cp local.kidsyt.plist local.comfyui.plist ~/Library/LaunchAgents/ && for a in kidsyt comfyui; do launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.$a.plist; done`
- 코드를 고친 뒤 다시 시작: `launchctl kickstart -k gui/$(id -u)/local.kidsyt`
- 자동 실행 끄기: `launchctl bootout gui/$(id -u)/local.kidsyt`
- 다시 켜기: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.kidsyt.plist`

자동 실행 없이 쓸 때는 `./run.sh`.

## 사용

1. 왼쪽 맨 위 **프로젝트**에서 **＋ 새 프로젝트**를 고르고: 이름, 시나리오(어떤 내용의 영상인지: 줄거리·분위기·배경), 음원, 가사(한 줄에 한 소절),
   캐릭터. 캐릭터 칸의 드롭박스에서 **학습을 마친(✅) 저장소 캐릭터**를 고른다. 새 캐릭터는 **캐릭터** 화면에서 만들고 학습한 뒤 고른다.
   캐릭터가 여럿이면 **＋ 캐릭터 추가**로 칸을 늘린다 (고르지 않은 칸은 무시, 같은 캐릭터를 두 칸에 고를 수 없다).
   시나리오와 캐릭터 설명은 기획 LLM이 읽는다.
2. **키프레임까지 실행**: 분리 → 정렬 → 씬 분할 → 기획 → 컷마다 첫 장면 키프레임. 캐릭터가 원본대로, 배경 속에 나오는지 본다.
   마음에 안 드는 컷은 그 씬의 **키프레임부터 다시**를 누르고 다시 실행한다.
   이미 있는 키프레임은 건너뛰므로, 모든 컷을 새로 만들려면 **키프레임 재생성**을 누른다 (영상도 함께 지워지고, 기획은 그대로 쓴다).
3. **전체 실행** (밤새): 씬당 후보 3개 생성 → 검수 → 합성. 작업은 별도 프로세스라 브라우저를 닫아도 계속되고,
   중단돼도 다시 누르면 있는 파일은 건너뛰고 이어서 한다.
4. 완성 영상을 끝까지 직접 확인한다. 화면 위에 대체 처리된 씬 번호가 나온다.
   씬마다 **영상 다시 (이 씬부터 컷 끝까지)**로 다시 만들 수 있다. 같은 컷의 뒤 씬은 그 씬의 마지막 프레임에서 이어지므로 함께 다시 만든다.
   다음 컷부터는 자기 키프레임에서 시작하므로 그대로 남는다.

예전 방식(컷 없이 끝까지 이어 붙임)으로 기획된 프로젝트는 그대로 돈다. 새 방식으로 바꾸려면 화면의 **기획부터 다시**를 누른다.

### 이전 프로젝트 보기·수정

**프로젝트**에서 이전 프로젝트를 고르면 왼쪽 칸에 입력했던 값이 보기 전용으로 채워진다
(음원·사진은 파일 칸에 다시 넣을 수 없어서 재생기·그림으로 보여준다).

**수정**을 누르면 시나리오·가사·캐릭터 설명을 고치고, 음원을 교체하고, 캐릭터를 다른 학습 캐릭터로 바꾸거나 추가·삭제할 수 있다.
저장소가 생기기 전에 만든 프로젝트의 캐릭터는 드롭박스에 **기존 캐릭터 (저장소에 없음)**으로 나오고, 그대로 두거나 학습 캐릭터로 바꾼다.
이름은 바꿀 수 없다. 저장하기 전에 어디서부터 다시 만드는지와 예상 시간이 나온다.

| 바뀐 항목 | 다시 하는 단계 | 그대로 쓰는 것 |
| --- | --- | --- |
| 음원 | 전부 (보컬 분리부터) | 없음 |
| 가사 | 가사 정렬 → 자막 → 씬 분할 → 이후 전부 | 보컬 분리 |
| 시나리오, 캐릭터 (설명·교체·추가·삭제) | 기획 → 키프레임 → 영상 → 합성 | 분리·정렬·자막·씬 분할 |

- 저장하면 그 단계 이후 결과를 지우고, 이전 완성 영상은 `final_이전_<날짜>.mp4`로 남긴다. 실행은 자동으로 하지 않는다.
  실행 버튼을 누르면 지운 단계부터 이어서 한다.
- 기획을 다시 하면 모든 씬의 영상을 새로 만든다 (씬 29개면 약 2시간). 한두 씬만 고치려면 씬별 **영상 다시**가 훨씬 빠르다.
- 캐릭터를 지우면 남은 캐릭터 번호를 1번부터 다시 매긴다. 실행 중에는 수정할 수 없고, 수정 중에는 실행할 수 없다.

### 단계별 동작

- **씬 분할**: 3~5초. 가사 줄 시작을 우선 경계로, 없으면 비트(librosa)에 맞춘다.
- **컷**: 씬 몇 개(최대 `SHOT_MAX`=2)를 묶은 단위. 새 컷의 첫 씬은 캐릭터 원본으로 만든 키프레임(`keyframe.png`)에서 시작하고,
  컷 안의 나머지 씬은 앞 씬 확정 클립의 마지막 프레임(`start.png`)에서 시작한다.
  마지막 프레임으로 끝까지 이어 붙이면 넘어갈 때마다 변형이 쌓여 뒤로 갈수록 캐릭터가 달라져서, 컷마다 원본에서 다시 시작한다.
  장소나 등장 캐릭터가 바뀌면 컷을 나눈다 (컷 중간에 새 캐릭터가 들어오면 영상 모델이 참조 없이 지어내 그린다).
- **기획**: 두 번에 나눠 LLM을 부른다.
  ① 콘티(곡 전체를 한 번에): 캐릭터 영어 이름, 장소 목록(영어 배경 문장), 씬마다 새 컷 여부·장소·등장 캐릭터·장면 설명(한국어).
  씬이 빠지면 3번까지 다시 요청하고, 컷 규칙(첫 씬, 장소·등장 캐릭터 변경, `SHOT_MAX` 초과)은 코드가 맞춘다.
  ② 씬마다: 콘티 전체와 앞 씬 움직임을 보고 키프레임 프롬프트(새 컷만)·움직임 프롬프트(영어)를 받는다.
  같은 장소는 콘티의 배경 문장을 글자 그대로 같이 쓴다. 캐릭터는 늘 번호순으로 화면 왼쪽부터 서게 키프레임 프롬프트에 적는다
  (컷이 바뀌어도 자리가 같다). 시간 값은 코드가 그대로 둔다.
  프롬프트에서 캐릭터는 짧은 영어 이름(the chick, the rabbit)으로만 부르고 생김새는 쓰지 않게 한다 (생김새는 참조 이미지가 정한다).
  팔·손이 없는 캐릭터에게 "arms"를 쓰면 영상 모델이 사람 팔을 그려 넣어서, 몸에 있는 부위로만 움직이게 한다.
  노래·말·웃음처럼 입을 움직이는 동작은 쓰지 않게 한다 (영상 모델이 이빨·혀를 지어 그려 얼굴이 무섭게 바뀐다).
  LLM이 어기면 코드가 찾아 그 씬을 다시 요청한다 (`MOUTH`, 최대 3번).
- **키프레임 참조 이미지**: 그 컷에 나오는 캐릭터 원본을 한 장씩 따로 넣는다 (한 장에 붙이면 캐릭터끼리 섞이기 쉽다).
  같은 장소가 앞 컷에 나왔으면 그 키프레임도 배경 참조로 넣어 장소 모습을 맞춘다 (`LOCATION_REF`).
  배경 참조 때문에 캐릭터가 겹쳐 그려지면 `LOCATION_REF = False`로 끈다.
- **배경**: 캐릭터 설명이 사진 설명문이면 "plain white background" 같은 문장이 들어 있고, 기획 LLM이 이걸 옮겨 적어
  흰 배경 키프레임이 나온 적이 있다. 그래서 기획에서 배경을 따로 받고(흰·단색 배경 금지), 키프레임 프롬프트의
  흰·단색 배경 표현은 그 배경으로 바꾸고, 배경 문장을 끝에 붙인다.
- **키프레임 검수**: 컷마다 후보 3장을 만들어 등장 캐릭터 원본과의 DINOv2 유사도(`KF_SIM_MIN`) 순으로 상위 2장을 VLM이
  깨짐 판정(녹음·뭉개짐, 부위·옷 사라짐, 캐릭터가 섞이거나 두 번 나옴 등)해 처음 통과한 것을 쓴다. 모두 미달이면 한 번 더
  만들고(`KF_ROUNDS`), 그래도 미달이면 가장 비슷한 것을 쓰고 씬 카드에 경고를 띄운다.
  학습한 캐릭터가 나오는 컷은 후보마다 조합을 달리한다 (`KF_VARIANTS_LORA`): LoRA 0.6 + 참조 사진 / LoRA 0.8, 그 캐릭터 참조 없음 /
  참조만. 씬 카드의 **키프레임 후보**에 어느 조합이 뽑혔는지 남아서, 잘 되는 조합을 알 수 있다.
  LoRA는 한 컷에 한 캐릭터만 건다 (여러 개를 겹치면 캐릭터끼리 섞인다). 기록: `scenes/<번호>/kf*_*.png`, `kf_scores.json`, `kf_qa.json`.
- **영상 생성**: 씬마다 시작 이미지에서 후보 3개 생성 → ComfyUI `/free` → 검수 → 확정되면 그 마지막 프레임으로 같은 컷의 다음 씬.
  영상 모델이 만든 소리는 받자마자 지운다 (최종 영상의 소리는 원곡뿐).
- **검수**: 수치 지표(그 씬 캐릭터 원본과의 DINOv2 유사도, 프레임 간 급변)를 통과한 후보 중 상위 2개를 VLM이 형태 붕괴 판정.
  3개 모두 미달이면 시드를 바꿔 한 번 더, 그래도 미달이면 시작 프레임에 줌인했다가 원래 크기로 돌아오는 클립으로 대체하고 기록한다
  (끝을 원래 크기로 돌려야 다음 씬이 확대된 화면에서 시작하지 않는다).
  유사도는 시작 프레임이 아니라 그 씬에 나오는 캐릭터 원본과 비교한다. 이어 붙이며 캐릭터가 조금씩 변해 가는 것도 잡기 위해서다.
- **합성**: 씬 경계를 타임라인 프레임 번호로 잘라 이어서 오디오와 어긋나지 않는다. 소리는 원곡만 넣고(클립 소리는 쓰지 않음)
  노래방 자막(음절 단위로 노랗게 채워짐)을 입혀 1920×1080.

메모리: torch를 쓰는 단계(분리, 정렬, 수치 검수)는 별도 프로세스라 끝나면 반환된다.
LLM(기획·검수)은 호출 구간이 어떻게 끝나든(정상·에러·**중지** 버튼) 모델을 내리고, `ollama ps`에서 사라질 때까지 확인한 뒤
다음 단계로 넘어간다. 모델을 내리면 Ollama의 `llama-server` 프로세스도 끝난다. 프로세스가 강제로 죽어도 `keep_alive=30s`라서
30초 뒤 Ollama가 스스로 내린다. ComfyUI도 같은 방식으로 단계가 끝나면 반드시 `/free`를 부른다.

## 조정 값 (`pipeline.py` 위쪽)

- `DINO_MIN`, `FLICKER_MAX`: 검수 기준값. 샘플 곡을 돌린 뒤 씬별 **후보 점수**를 보고 정한다. 지금 값은 임시.
- `W`, `H`, `FPS`, `FRAME_STEP`: 영상 모델 규격 (지금 Wan 2.2 5B: 1024×576, 24fps, 4n+1 프레임).
- `SCENE_MIN`, `SCENE_MAX`, `SEEDS`, `PLAN_MODEL`, `VLM_MODEL`.
- `SHOT_MAX`: 한 컷에서 이어 붙이는 최대 씬 수. 줄이면 변형은 덜 쌓이지만 컷이 잦아진다.
- `LOCATION_REF`: 같은 장소의 앞 컷 키프레임을 배경 참조로 넣을지.

렌더링 시간 = 씬 수 × 3 × 클립당 생성 시간 (+ 재생성분). 3분 곡 ≈ 45씬 = 135회 생성 × 약 85초 ≈ 3.2시간.

## 파일

`projects/<이름>/`

- 입력: `scenario.txt`, `song.*`, `lyrics.txt`, `characters/1.png`·`1.txt`, `2.png`·`2.txt` … (캐릭터 번호 = 파일 이름),
  저장소 캐릭터면 `1.name`(저장소 이름)
- `vocals.wav`, `align.json`(글자별 시간), `lyrics.ass`, `manifest.json`(씬 시간, 콘티: 컷·장소·등장 캐릭터, 프롬프트)
- `scenes/<번호>/`: 시작 이미지(새 컷 `keyframe.png`, 나머지 `start.png`), 후보 `c<시도>_<n>.mp4`, `scores.json`(수치), `qa.json`(VLM 판정·선정·대체 기록), `clip.mp4`(확정)
- `final.mp4`, 수정 전 완성 영상 `final_이전_<날짜>.mp4`, `run.log`

## 캐릭터 저장소와 LoRA 학습 (선택)

맨 위 화면 전환에서 **캐릭터**를 고르면 캐릭터 저장소가 나온다 (`library.py`, `characters_page.py`). 여러 영상이 같은 캐릭터를 쓴다.

1. **학습 이미지 생성**: 캐릭터 원본 한 장으로 `training/prompts.json`의 14장(앞·옆 2·뒤, 얼굴 클로즈업, 표정 4, 동작 5)을 키프레임 모델로 만든다.
   한 장 만들 때마다 원본과의 DINOv2 유사도를 재서 `SIM_MIN`(0.8) 미만이면 `RETRIES`(5)번까지 다시 만들고, 가장 나은 것을 남긴다.
   원본을 거의 그대로 낸 시도(0.97 이상)는 미달로 친다. 그래도 미달이면 그 이미지와 캐릭터 이름 옆에 🔴로 표시한다.
   목록을 바꾸면(번호의 항목이 달라지면) 그 번호는 다음 생성 때 새로 만든다.
2. **다시 올리기**: 고칠 이미지만 직접 그린 이미지로 바꾼다. 직접 올린 이미지는 유사도를 재지 않는다.
3. **학습 시작**: 학습 이미지를 Kaggle 비공개 데이터셋으로 올리고 `training/kaggle_lora.ipynb`(이 캐릭터의 이름·트리거 단어를 넣어서)를
   비공개 노트북으로 올려 무료 GPU(T4)에서 돌린다. 2분마다 상태를 확인하고, 끝나면 LoRA를 `../ComfyUI/models/loras/`에 넣는다.
   처음 한 번 Kaggle 휴대폰 인증과 API 키(`~/.kaggle/access_token`)가 필요하다 (화면에 안내가 나온다).
4. 학습을 마친 캐릭터는 그 캐릭터가 나오는 컷의 키프레임에 LoRA와 트리거 단어가 자동으로 들어간다 (세기·조합은 위 **키프레임 검수**).

학습 도구는 [ai-toolkit](https://github.com/ostris/ai-toolkit) (확인한 커밋으로 고정), 학습은 klein Base 4B로 하고 쓰는 건 klein 4B다.
노트북은 Kaggle에서 직접 열어 돌려도 된다 (사용법은 노트북 맨 위). 저장소 이전에 만든 프로젝트의 캐릭터는 프로젝트 화면의
캐릭터 칸에서 **캐릭터 저장소에 등록**하면 연결된다.

`library/<캐릭터 이름>/`: `meta.json`(영문 id, 설명), `image.png`(원본), `training/`(00 원본, 번호별 이미지, 시도 `<번호>_a<n>.png`,
`picked.json`, `scores.json`), `lora.json`(학습 상태), `samples/`(학습 중 확인용 그림), `job.log`

## 자막 폰트

`assets/fonts/` Pretendard ExtraBold (SIL OFL, `LICENSE.txt` 참고).

## 확인

```sh
.venv/bin/python test_pipeline.py
.venv/bin/python test_library.py
```

씬 분할, 프레임 계산, 노래방 자막, 깜빡임 지표, 워크플로 자리표시자를 모델 없이 확인한다.
