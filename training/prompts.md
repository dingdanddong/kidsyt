# 캐릭터 학습 이미지 프롬프트

캐릭터의 3D 기준 그림 한 장으로 학습 이미지 14장을 만드는 프롬프트. 어떤 캐릭터든 그대로 쓴다. 원본은 `prompts.json`.
영상은 모두 3D 애니메이션 영화풍이라, 먼저 캐릭터 원본(2D여도 된다)을 3D로 옮긴 정면 그림 후보(klein·Qwen) 중 하나를
**캐릭터** 화면에서 고르고, 그 그림을 참조로 14장을 만든다 (원본으로 바로 14장을 3D로 그리면 장마다 털·재질이 달라진다).

앱의 **캐릭터** 화면에서 **학습 이미지 생성**을 누르면 이 프롬프트로 자동으로 만든다.
기준 그림과의 유사도가 0.8 미만이면 최대 5번 다시 만들고, 그래도 미달이면 빨간색으로 표시한다.

직접 만들려면: 3D 기준 그림을 참조로 넣고 프롬프트를 하나씩 넣어, 결과를 번호 이름(`01.png`…)으로 저장한다.
학습 노트북이 파일 이름의 번호로 설명 글을 넣는다. 기준 그림은 `00.png` (2D 원본은 넣지 않는다: 화풍이 섞인다).

모든 프롬프트 앞에 아래 공통 문장이 붙는다 (디자인을 그대로 유지하고, 입고 있는 것은 빼지도 더하지도 말라는 지시):

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground.
```

## 각도

### 01. 정면

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Front view, standing still, calm neutral expression, full body, centered, plain white background.
```
설명 글: `front view, standing, neutral expression, full body, white background`

### 02. 옆 (왼쪽 보기)

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Side view, profile facing left, standing, full body, plain white background.
```
설명 글: `side view facing left, standing, full body, white background`

### 03. 옆 (오른쪽 보기)

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Side view, profile facing right, standing, full body, plain white background.
```
설명 글: `side view facing right, standing, full body, white background`

### 04. 뒤

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Back view, seen from behind, standing, full body, plain white background.
```
설명 글: `back view, standing, full body, white background`

## 표정

### 05. 얼굴 클로즈업

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Close-up of the face, front view, calm neutral expression, plain white background.
```
설명 글: `close-up of the face, front view, neutral expression, white background`

### 06. 웃음

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Close-up of the face and upper body, three-quarter view, laughing with mouth wide open, eyes closed happily, plain white background.
```
설명 글: `close-up, three-quarter view, laughing with open mouth, eyes closed, white background`

### 07. 놀람

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Close-up of the face and upper body, front view, surprised expression, wide eyes and small open mouth, plain white background.
```
설명 글: `close-up, front view, surprised expression, wide eyes, white background`

### 08. 슬픔

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Close-up of the face and upper body, front view, a little sad expression with droopy eyes, plain white background.
```
설명 글: `close-up, front view, sad expression, white background`

### 09. 화남

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Close-up of the face and upper body, front view, angry expression with frowning eyebrows and puffed cheeks, plain white background.
```
설명 글: `close-up, front view, angry expression, frowning, white background`

## 동작

### 10. 점프

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Jumping happily in the air, three-quarter view, full body, plain white background.
```
설명 글: `jumping, three-quarter view, happy, full body, white background`

### 11. 걷기

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Walking to the right, side view, full body, plain white background.
```
설명 글: `walking, side view facing right, full body, white background`

### 12. 달리기

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Running fast to the left, side view, full body, plain white background.
```
설명 글: `running, side view facing left, full body, white background`

### 13. 앉기

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Sitting on the ground, front view, relaxed, full body, plain white background.
```
설명 글: `sitting, front view, relaxed, full body, white background`

### 14. 인사

```
Draw the same character as in the reference image. Keep its design exactly the same: body shape, proportions (head, body and leg size), colors, patterns, materials and 3D animated movie look (soft rounded shapes, smooth materials, soft lighting). Keep every item it wears exactly as in the reference image, and do not add anything it does not have (no new clothes, accessories or body parts). Only this one character. Plain pure white background, no floor and no shadow on the ground. Saying hello with a cheerful gesture using only body parts it already has, front view, full body, plain white background.
```
설명 글: `greeting, cheerful, front view, full body, white background`
