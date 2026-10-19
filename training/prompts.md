# 캐릭터 학습용 그림 프롬프트

캐릭터 그림 한 장(원본)으로 학습용 그림 26장을 만드는 프롬프트. 어떤 캐릭터든 그대로 쓴다.

## 쓰는 법

앱 왼쪽 캐릭터 칸의 **학습용 그림 만들기**가 이 프롬프트로 자동으로 만든다 (원본은 `prompts.json`). 직접 만들려면:

1. Gemini(또는 키프레임 모델)에 **캐릭터 원본 그림을 올리고** 아래 프롬프트를 하나씩 넣는다.
2. 결과를 **번호 이름으로 저장**한다: `01.png`, `02.png` … (`01_front.png`처럼 뒤에 붙여도 된다).
   학습 노트북이 파일 이름의 번호를 보고 설명 글(아래 **설명 글**)을 자동으로 넣는다. `.txt`를 따로 만들 필요 없다.
3. **원본과 디자인이 달라진 그림은 버린다** (색·모양·비율이 바뀜, 없던 팔·옷이 생김). 잘 안 나오면 다시 생성한다.
   버린 번호는 빠져도 된다. 15장 이상이면 학습할 수 있다.
4. 원본 그림도 `00.png`로 함께 넣는다 (설명 글은 트리거 단어만 들어간다).

모든 프롬프트 앞에 아래 공통 문장이 붙어 있다 (디자인을 그대로 유지하고, 입고 있는 것은 빼지도 더하지도 말라는 지시):

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character.
```

## 각도

### 01. 정면

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Front view, standing still, calm neutral expression, full body, centered, plain white background.
```
설명 글: `front view, standing, neutral expression, full body, white background`

### 02. 3/4 왼쪽

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Three-quarter view facing left, standing, neutral expression, full body, plain white background.
```
설명 글: `three-quarter view facing left, standing, neutral expression, full body, white background`

### 03. 3/4 오른쪽

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Three-quarter view facing right, standing, neutral expression, full body, plain white background.
```
설명 글: `three-quarter view facing right, standing, neutral expression, full body, white background`

### 04. 옆 (왼쪽 보기)

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Side view, profile facing left, standing, full body, plain white background.
```
설명 글: `side view facing left, standing, full body, white background`

### 05. 옆 (오른쪽 보기)

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Side view, profile facing right, standing, full body, plain white background.
```
설명 글: `side view facing right, standing, full body, white background`

### 06. 뒤

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Back view, seen from behind, standing, full body, plain white background.
```
설명 글: `back view, standing, full body, white background`

### 07. 위에서

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Seen slightly from above, looking up at the viewer, full body, plain white background.
```
설명 글: `high angle view from above, looking up, full body, white background`

### 08. 아래에서

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Seen slightly from below, standing proudly, full body, plain white background.
```
설명 글: `low angle view from below, standing proudly, full body, white background`

## 표정

### 09. 웃음

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face and upper body, front view, big happy smile, plain white background.
```
설명 글: `close-up, front view, happy smile, white background`

### 10. 크게 웃음

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face and upper body, three-quarter view, laughing with mouth wide open, eyes closed happily, plain white background.
```
설명 글: `close-up, three-quarter view, laughing with open mouth, eyes closed, white background`

### 11. 놀람

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face and upper body, front view, surprised expression, wide eyes and small open mouth, plain white background.
```
설명 글: `close-up, front view, surprised expression, wide eyes, white background`

### 12. 슬픔

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face and upper body, front view, a little sad expression with droopy eyes, plain white background.
```
설명 글: `close-up, front view, sad expression, white background`

### 13. 졸림

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face and upper body, three-quarter view, sleepy and yawning, half-closed eyes, plain white background.
```
설명 글: `close-up, three-quarter view, sleepy, yawning, white background`

### 14. 궁금

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face and upper body, head tilted to one side, curious expression, plain white background.
```
설명 글: `close-up, head tilted, curious expression, white background`

### 15. 부끄러움

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face and upper body, three-quarter view, shy smile with blushing cheeks, plain white background.
```
설명 글: `close-up, three-quarter view, shy smile, blushing, white background`

### 16. 삐짐

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face and upper body, front view, pouting with puffed cheeks, mildly grumpy, plain white background.
```
설명 글: `close-up, front view, pouting, puffed cheeks, white background`

## 동작

### 17. 점프

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Jumping happily in the air, three-quarter view, full body, plain white background.
```
설명 글: `jumping, three-quarter view, happy, full body, white background`

### 18. 걷기

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Walking to the right, side view, full body, plain white background.
```
설명 글: `walking, side view facing right, full body, white background`

### 19. 달리기

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Running fast to the left, side view, full body, plain white background.
```
설명 글: `running, side view facing left, full body, white background`

### 20. 앉기

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Sitting on the ground, front view, relaxed, full body, plain white background.
```
설명 글: `sitting, front view, relaxed, full body, white background`

### 21. 춤

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Dancing cheerfully, three-quarter view, full body, plain white background.
```
설명 글: `dancing, three-quarter view, cheerful, full body, white background`

### 22. 자기

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Sleeping curled up, eyes closed, side view, full body, plain white background.
```
설명 글: `sleeping, curled up, eyes closed, side view, full body, white background`

### 23. 인사

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Saying hello with a cheerful gesture using only body parts it already has, front view, full body, plain white background.
```
설명 글: `greeting, cheerful, front view, full body, white background`

## 배경

### 24. 들판 (멀리)

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Small in the frame, standing in a sunny green meadow with flowers and a blue sky, full body, simple 2D background.
```
설명 글: `standing in a sunny meadow, far shot, full body, simple background`

### 25. 방 안

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Standing in a cozy children's bedroom, three-quarter view, full body, simple 2D background.
```
설명 글: `standing in a cozy bedroom, three-quarter view, full body, simple background`

### 26. 파스텔 얼굴

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, line thickness and 2D flat cartoon style. Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Close-up of the face, front view, gentle smile, plain pastel blue background.
```
설명 글: `close-up, front view, gentle smile, pastel blue background`
