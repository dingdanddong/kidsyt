#!/bin/bash
# 앱을 실행하고 브라우저를 연다. 끝낼 때는 Ctrl+C. (자동 실행을 걸어 뒀으면 필요 없다)
cd "$(dirname "$0")"
[ -x .venv/bin/streamlit ] || { echo "먼저 ./setup.sh 를 실행하세요."; exit 1; }
export PATH="$PWD/.venv/bin:$PATH"  # ffmpeg
caffeinate -i streamlit run app.py &
until curl -s http://localhost:8502/_stcore/health >/dev/null; do sleep 0.5; done
open http://localhost:8502
wait
