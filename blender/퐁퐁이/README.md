# 퐁퐁이 Blender 3D 모델 (v21)

기준 그림은 `ref_front/left/back/right.png`. `.blend`는 300MB가 넘어 GitHub에 올리지 못하므로 아래 순서로 다시 만든다 (Blender 5.3, 이 폴더에서 실행).

```bash
alias B=/Applications/Blender.app/Contents/MacOS/Blender
B -b --factory-startup --python build.py -- --out still.png --res 1400 --samples 96 --density 1 --save pongpong.blend  # 모델 (약 30초)
B -b pongpong.blend --python anim.py -- --out frames/ --only 1 --save pongpong_anim.blend       # 뼈대·눈꺼풀, 폴짝 뛰기
B -b pongpong_anim.blend --python run.py -- --out frames/ --only 1 --save pongpong_run.blend    # 숲길 달리기
B -b pongpong_run.blend --python scenes.py -- --scene 0 --out frames/                           # 씬 0 걷기, 52 잠, 68 선물
```

- `--only 1`을 빼면 전체 장면을 렌더링한다.
- `rig.py`: 뼈 43개. 새 동작은 `turn`·`pose`·`fingers`·`ear`·`gait`(발이 안 미끄러지는 걸음) 함수로 만든다.
- 관절 시험: `B -b pongpong.blend --python rig.py -- 나갈폴더`

## 가족

`../퐁퐁이 엄마/build.py` 처럼 가족마다 `build.py` 하나가 있고, 여기 `build.py`를 읽어 색·귀·얼굴·소품만 바꾼다. 그래서 여기를 고치면 가족도 함께 바뀐다. 뼈대와 동작 스크립트는 그대로 쓴다 (가족 폴더에서 실행):

```bash
B -b --factory-startup --python build.py -- --out still.png --res 1400 --samples 96 --density 1 --save mom.blend
B -b mom.blend --python ../퐁퐁이/anim.py -- --out frames/ --only 1 --save mom_rig.blend    # 뼈대·눈꺼풀
B -b mom_rig.blend --python ../퐁퐁이/run.py -- --out frames/                               # 숲길 달리기
```
