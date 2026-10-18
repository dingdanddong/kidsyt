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

if ! ollama list >/dev/null 2>&1; then
  echo "Ollama에 연결할 수 없습니다. Ollama 앱을 설치(https://ollama.com/download)하고 실행한 뒤 다시 실행하세요."
  exit 1
fi
for MODEL in $(sed -nE 's/^(PLAN|VLM)_MODEL = "([^"]*)".*/\2/p' pipeline.py); do
  ollama list | grep -q "^$MODEL " || ollama pull "$MODEL"
done

echo
echo "준비 완료. ./run.sh 로 실행하세요."
