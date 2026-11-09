#!/bin/bash
# Mac GPU(Metal)가 쓸 수 있는 메모리 한도(iogpu.wired_limit_mb)를 올린다. 큰 모델(Qwen 편집 20B, Wan Animate 14B)을 올릴 자리를 늘리려고.
# 한도를 안 정하면 macOS가 정한다 (전체 메모리의 약 2/3~3/4). sysctl 값은 재부팅하면 원래대로 돌아가서,
# 부팅할 때마다 다시 거는 LaunchDaemon(/Library/LaunchDaemons/local.iogpu.plist)도 함께 깐다.
#
#   sudo ./gpu_memory.sh           30720MB(30GB)로. 36GB Mac이면 macOS·앱에 약 6GB가 남는다
#   sudo ./gpu_memory.sh 28672     다른 값(MB)으로
#   sudo ./gpu_memory.sh off       원래대로 (0 = macOS 기본값) + LaunchDaemon 지우기
#   sysctl iogpu.wired_limit_mb    지금 값 확인 (0이면 macOS 기본값)
set -e
[ "$(uname)" = Darwin ] || { echo "macOS에서만 쓴다."; exit 1; }
[ "$(id -u)" = 0 ] || { echo "관리자 권한이 필요합니다: sudo $0 $*"; exit 1; }
sysctl -n iogpu.wired_limit_mb >/dev/null 2>&1 || { echo "이 macOS에는 iogpu.wired_limit_mb가 없습니다 (macOS 14 이상 필요)."; exit 1; }

PLIST=/Library/LaunchDaemons/local.iogpu.plist
TOTAL=$(( $(sysctl -n hw.memsize) / 1048576 ))  # 전체 메모리 (MB)
KEEP=4096  # macOS·앱 몫으로 꼭 남길 메모리 (MB). 이보다 적게 남기면 시스템이 멈추거나 재부팅될 수 있다

if [ "${1:-}" = off ]; then
  launchctl bootout system "$PLIST" 2>/dev/null || true
  rm -f "$PLIST"
  sysctl -w iogpu.wired_limit_mb=0
  echo "원래대로 돌렸습니다 (macOS 기본값). 부팅 때 거는 설정도 지웠습니다."
  exit 0
fi

MB=${1:-30720}
[[ "$MB" =~ ^[0-9]+$ ]] || { echo "MB 단위 숫자를 주세요: $MB"; exit 1; }
if [ "$MB" -gt $(( TOTAL - KEEP )) ]; then
  echo "너무 큽니다: 전체 ${TOTAL}MB 중 macOS·앱 몫으로 ${KEEP}MB는 남겨야 합니다 (최대 $(( TOTAL - KEEP ))MB)."
  exit 1
fi

sysctl -w iogpu.wired_limit_mb="$MB"

# 부팅할 때마다 다시 건다 (RunAtLoad). 지금 bootstrap하면 한 번 더 실행돼도 같은 값이다
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>local.iogpu</string>
	<key>ProgramArguments</key>
	<array>
		<string>/usr/sbin/sysctl</string>
		<string>-w</string>
		<string>iogpu.wired_limit_mb=$MB</string>
	</array>
	<key>RunAtLoad</key>
	<true/>
</dict>
</plist>
EOF
chown root:wheel "$PLIST"
chmod 644 "$PLIST"
launchctl bootout system "$PLIST" 2>/dev/null || true
launchctl bootstrap system "$PLIST"

echo
echo "GPU 메모리 한도: $(sysctl -n iogpu.wired_limit_mb)MB (전체 ${TOTAL}MB). 재부팅해도 유지됩니다."
echo "ComfyUI를 다시 시작해야 새 한도를 씁니다 (sudo 없이): launchctl kickstart -k gui/\$(id -u)/local.comfyui"
