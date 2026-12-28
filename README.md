# SDXL로 만드는 드론 시점 합성데이터

**실제 드론 영상을 충분히 확보하기 어려울 때, 같은 객체를 다양한 배경과 시점에서 어떻게 학습 데이터로 만들 수 있을까?**

SDXL에 DreamBooth와 LoRA를 적용해 탱크·장갑차·군인·군용차량의 특징을 학습하고, 환경과 시점, 날씨를 바꿔 이미지를 생성했습니다. 이 저장소는 석사논문 중 **참조 이미지에서 합성 이미지와 생성 기록을 만드는 과정**을 다룹니다.

| 탱크 · Tank | 장갑차 · APC | 군인 · Soldier | 군용차량 · Military vehicle |
| :---: | :---: | :---: | :---: |
| ![설원 배경의 탱크](assets/tank.jpg) | ![도로 위 장갑차](assets/apc.jpg) | ![초지의 군인](assets/soldier.jpg) | ![비포장도로 위 군용차량](assets/military_vehicle.jpg) |

*논문 그림 16에서 발췌한 합성 이미지입니다. 아래 수치는 기존 생성 기록과 논문에서 가져왔습니다.*

| 생성 기록 | 탐지 실험용 SD 데이터 | FID ↓ | Improved Precision ↑ | Improved Recall ↑ |
| ---: | ---: | ---: | ---: | ---: |
| 4개 클래스 × 1,000장 | 2,145장 | 100.87 | 0.427 | 0.127 |

[공통 학습 코드](synthesis/train.py) · [LoRA 구현](synthesis/lora.py) · [공통 생성 코드](synthesis/generate.py) · [실험 기록과 한계](docs/experiments.md) · [실행 방법](docs/usage.md)

## 클래스별 연구 코드

| 클래스 | 학습 코드 | 이미지 생성 코드 |
| --- | --- | --- |
| 탱크 · Tank | [train_tank.py](original_experiments/tank/train_tank.py) | [generate_tank.py](original_experiments/tank/generate_tank.py) |
| 장갑차 · APC | [train_apc.py](original_experiments/apc/train_apc.py) | [generate_apc.py](original_experiments/apc/generate_apc.py) |
| 군인 · Soldier | [train_soldier.py](original_experiments/soldier/train_soldier.py) | [generate_soldier.py](original_experiments/soldier/generate_soldier.py) |
| 군용차량 · Military Vehicle | [train_military_vehicle.py](original_experiments/military_vehicle/train_military_vehicle.py) | [generate_military_vehicle.py](original_experiments/military_vehicle/generate_military_vehicle.py) |

군인 학습 코드는 `train_soldier_3.py` 실험 버전입니다. 군인 생성 코드는 별도 실험인 `train_soldier_4_1.py`의 체크포인트를 사용합니다. [클래스별 실험 기록 보기](docs/experiments.md#클래스별-생성-기록)

## 어떻게 만들었나

1. **객체 특징 학습** · SDXL의 원래 가중치를 고정하고 U-Net 어텐션의 Q·K·V·출력 투영에 LoRA를 추가했습니다. 고유 식별 문구와 일반 클래스 문구를 함께 사용해 특정 참조 이미지에만 맞춰지는 현상을 줄이고자 했습니다.
2. **배경 다양화** · 1단계에서 학습 손실이 가장 낮은 LoRA를 불러와 학습률을 10분의 1로 낮췄습니다. 눈밭·숲·농경지 등으로 프롬프트를 확장하고 Min-SNR 가중치를 적용했습니다.
3. **대량 생성과 기록** · 환경·시점·기상 조건을 조합하고 CFG와 시드를 샘플링합니다. 각 이미지에 사용한 프롬프트와 설정을 저장해 중단된 작업을 이어갈 수 있습니다.

> 이 코드는 연구 스크립트를 공통 모듈로 재구성한 버전입니다. 기존 군용차량 생성에는 1단계의 50에포크 체크포인트를 사용했습니다. 클래스별 경로와 논문 설정의 차이는 [실험 기록](docs/experiments.md)에 정리했습니다.

## 장갑차 한 클래스로 따라 하기

Python 3.10에서 저장소 루트를 열고 실행합니다. 첫 명령은 별도 패키지나 GPU 없이 생성할 프롬프트와 시드를 출력합니다.

```bash
python -m synthesis.generate apc --preview --count 1
```

```text
ohwx_apc armored personnel carrier, forest environment, drone shot, clear sky
```

[환경과 데이터 준비](docs/usage.md)를 마친 뒤 아래 순서로 학습하고 생성합니다.

```bash
python -m synthesis.train apc --stage 1
python -m synthesis.train apc --stage 2 --init runs/apc/stage1/best_model/lora_weights.safetensors
python -m synthesis.generate apc --weights runs/apc/stage2/best_model/lora_weights.safetensors --count 4
```

다른 클래스는 `apc`와 경로 안의 클래스명을 `tank`, `soldier`, `military_vehicle` 중 하나로 바꾸면 됩니다. [클래스 설정](configs/classes.json)과 [프롬프트 목록](configs/prompts.json)을 코드와 분리했습니다.

## 합성 이미지가 실제 탐지에도 도움이 됐나

논문에서 SDXL 합성데이터는 세 합성 소스 중 FID가 가장 낮았습니다. 같은 합성데이터를 실제 학습 이미지에 1:1로 추가한 결과는 탐지 모델에 따라 달랐습니다.

| 탐지 모델 | 실제 2,145장 | 실제 + SD 4,290장 | mAP50 변화 |
| --- | ---: | ---: | ---: |
| YOLOv8s | 0.766 | 0.804 | **+0.038** |
| RT-DETR-L | 0.848 | 0.821 | **−0.027** |

실제 이미지 294장으로 평가한 단일 시드 결과입니다. 이 차이 때문에 생성 이미지의 분포 유사도와 실제 탐지 성능을 별도로 평가했습니다. [품질 비교와 해석](docs/experiments.md#분포-유사도)

## 연구 범위

김승호, **「국방분야 객체탐지를 위한 합성데이터 활용전략 연구」**, 인하대학교 공학대학원 미래융합기술학과 빅데이터전공, 2026.

- 이 저장소는 SDXL 학습·생성, 설정, 테스트와 논문 예시를 포함합니다. 원본 학습 이미지, 모델 가중치, 전체 생성 데이터는 별도로 관리합니다.
- 이미지 선별 및 바운딩 박스 어노테이션, 품질 지표 계산, 탐지기 학습·평가 코드는 이 저장소의 범위에서 제외했습니다.
- 기반 모델은 [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)과 [SDXL VAE FP16 Fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)입니다.
