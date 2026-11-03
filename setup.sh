#!/bin/bash
# 처음 한 번 실행: Python 환경, ffmpeg, Ollama 모델을 준비한다. 다시 실행해도 된다.
set -e
cd "$(dirname "$0")"

# uv로 Python 3.12 환경을 만든다 (시스템 Python 3.9는 whisperx가 지원하지 않음).
if ! command -v uv >/dev/null && [ ! -x ~/.local/bin/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
UV=$(command -v uv || echo ~/.local/bin/uv)
[ -d .venv ] || "$UV" venv --python 3.12 .venv
"$UV" pip install --python .venv/bin/python -r requirements.txt

# ffmpeg: Homebrew 없이 imageio-ffmpeg 안의 바이너리(libass, videotoolbox 포함)를 .venv/bin/ffmpeg로 연결한다.
ln -sf "$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" .venv/bin/ffmpeg

# ComfyUI (키프레임·영상): 이 폴더 옆 ../ComfyUI 에 설치하고, workflows/*.json이 쓰는 모델 파일을 받는다 (약 68GB).
# 영역 분할(Hook LoRA)·ManualSigmas·Wan Animate 2 노드는 최신 ComfyUI에만 있다. 오래된 설치는 README의 '업데이트'대로 올린다.
COMFY=../ComfyUI
if [ ! -d "$COMFY" ]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY"
  git clone --depth 1 https://github.com/city96/ComfyUI-GGUF "$COMFY/custom_nodes/ComfyUI-GGUF"
fi
# 이 저장소의 ComfyUI 노드 (참조 패널, 토큰별 시간값, Animate 2 GGUF 로더). 연결을 바꾸면 ComfyUI를 다시 시작한다
ln -sfn "$PWD/comfy_nodes" "$COMFY/custom_nodes/kidsyt"
[ -d "$COMFY/.venv" ] || "$UV" venv --python 3.12 "$COMFY/.venv"
"$UV" pip install --python "$COMFY/.venv/bin/python" torch torchvision torchaudio \
  -r "$COMFY/requirements.txt" -r "$COMFY/custom_nodes/ComfyUI-GGUF/requirements.txt"
HF=https://huggingface.co
while read -r dest url; do
  f="$COMFY/models/$dest"
  [ -f "$f" ] || { mkdir -p "$(dirname "$f")"; curl -L --fail -C - -o "$f.part" "$url"; mv "$f.part" "$f"; }
done <<EOF
diffusion_models/flux-2-klein-4b.safetensors $HF/black-forest-labs/FLUX.2-klein-4B/resolve/main/flux-2-klein-4b.safetensors
text_encoders/qwen_3_4b.safetensors $HF/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors
vae/flux2-vae.safetensors $HF/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors
unet/Wan2.2-TI2V-5B-Q8_0.gguf $HF/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/main/Wan2.2-TI2V-5B-Q8_0.gguf
loras/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors $HF/Kijai/WanVideo_comfy/resolve/main/FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors
text_encoders/umt5-xxl-encoder-Q8_0.gguf $HF/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q8_0.gguf
vae/wan2.2_vae.safetensors $HF/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors
unet/Wan-Animate-2-14B-TURBO-Q6_K.gguf $HF/realrebelai/Wan-Animate-2_GGUFs/resolve/main/Distilled/Wan-Animate-2-14B-TURBO-Q6_K.gguf
clip_vision/clip_vision_h.safetensors $HF/Comfy-Org/Wan-Animate-2/resolve/main/clip_vision/clip_vision_h.safetensors
vae/Wan2_1_VAE_bf16.safetensors $HF/Comfy-Org/Wan-Animate-2/resolve/main/vae/Wan2_1_VAE_bf16.safetensors
unet/qwen-image-edit-2511-Q5_K_M.gguf $HF/unsloth/Qwen-Image-Edit-2511-GGUF/resolve/main/qwen-image-edit-2511-Q5_K_M.gguf
text_encoders/Qwen2.5-VL-7B-Instruct-Q8_0.gguf $HF/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q8_0.gguf
text_encoders/Qwen2.5-VL-7B-Instruct-mmproj-BF16.gguf $HF/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/mmproj-BF16.gguf
vae/qwen_image_vae.safetensors $HF/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors
EOF
# Qwen 편집의 글 인코더(GGUF)는 그림을 보는 부분(mmproj)이 따로다. ComfyUI-GGUF는 글 인코더 이름(양자화 표시 뺀 것)이 든
# mmproj 파일을 같은 폴더에서 찾으므로 Qwen2.5-VL-7B-Instruct-mmproj-…로 받는다. 못 찾으면 오류 없이 참조 사진을 못 본다

if ! ollama list >/dev/null 2>&1; then
  echo "Ollama에 연결할 수 없습니다. Ollama 앱을 설치(https://ollama.com/download)하고 실행한 뒤 다시 실행하세요."
  exit 1
fi
for MODEL in $(sed -nE 's/^(PLAN|VLM)_MODEL = "([^"]*)".*/\2/p' pipeline.py); do
  ollama list | grep -q "^$MODEL " || ollama pull "$MODEL"
done

echo
echo "준비 완료. 자동 실행(LaunchAgent)은 README의 \"실행\" 참고, 직접 띄우려면 ./run.sh"
