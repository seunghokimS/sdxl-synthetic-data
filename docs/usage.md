# 실행 방법

[프로젝트 개요](../README.md) · [실험 기록](experiments.md)

## 1. 설치 전 확인

저장소 루트에서 다음 명령을 실행하면 표준 Python만으로 프롬프트 조합과 시드, 중단 복구 테스트를 확인할 수 있습니다.

```bash
python -m synthesis.generate tank --preview --count 3 --seed 42
python -m unittest discover -s tests -v
```

## 2. GPU 환경

로컬 점검 환경은 Windows, Python 3.10, NVIDIA RTX 4090 24 GB, PyTorch 2.5.1 + CUDA 12.1입니다. 학습은 BF16 지원 GPU가 필요합니다. 아래 명령은 Windows PowerShell에서 새 가상환경을 사용하는 예입니다.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

이후 명령의 `python`은 해당 환경의 실행 파일을 가리킵니다. 환경을 활성화하지 않았다면 `.\.venv\Scripts\python.exe`로 바꿔 실행하세요. 첫 실행 시 SDXL Base와 VAE를 Hugging Face에서 내려받으며, 로컬에 캐시된 모델도 사용할 수 있습니다.

## 3. 데이터 준비와 학습

사용 권한이 있는 이미지 파일을 클래스별 폴더에 넣습니다. 바로 아래의 JPG, JPEG, PNG 파일을 읽습니다. 예시는 장갑차 한 클래스입니다.

```text
data/
└── apc/
    ├── images/     # 참조 이미지
    └── prior/      # 선택 사항. 일반 클래스 이미지
```

`prior/`가 비어 있으면 LoRA를 주입하기 전에 기본 모델로 일반 클래스 이미지를 100장까지 생성합니다. 100장보다 많으면 정렬된 앞 100장을 사용합니다. 각 단계에서 같은 폴더를 재사용합니다.

```bash
python -m synthesis.train apc --stage 1 --seed 42
python -m synthesis.train apc --stage 2 --init runs/apc/stage1/best_model/lora_weights.safetensors --seed 42
```

- 학습 결과는 `runs/apc/stage1/`과 `runs/apc/stage2/`에 저장합니다. `run.json`은 설정, `history.json`은 에포크별 학습 손실입니다. 각 체크포인트에는 가중치와 에포크·손실을 저장합니다.
- 2단계에는 1단계 LoRA 파일이 필요합니다. 최적화 상태는 새로 시작합니다. 기존 학습 폴더를 덮어쓰지 않으므로 다시 학습할 때는 새 `--out` 경로를 지정하세요.
- `--data`는 클래스 폴더의 상위 경로입니다. `--epochs`와 `--warmup`으로 기본값을 변경할 수 있습니다. 짧은 실험에서는 워밍업을 총 업데이트 수보다 작게 제한합니다.
- 체크포인트 하나는 FP32 기준 약 743 MB입니다. 두 단계 모두 실행하면 가중치 여러 개가 저장되므로 충분한 디스크 공간을 준비하세요.

## 4. 생성과 재개

```bash
python -m synthesis.generate apc --weights runs/apc/stage2/best_model/lora_weights.safetensors --count 4 --seed 42 --out runs/apc/demo
```

`--weights`는 [LoRA 모듈](../synthesis/lora.py)의 자체 키 구조를 쓰는 파일입니다. 예를 들어 키는 `down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k_lora.down.weight` 형태입니다. 일반 PEFT 형식은 별도 변환이 필요합니다. 원본 연구에서 저장한 같은 형식의 가중치가 있다면 학습을 건너뛰고 파일 경로를 직접 지정할 수 있습니다.

| 출력 | 내용 |
| --- | --- |
| `run.json` | 모델, 해상도, 샘플러, 입력 가중치 SHA-256, 시드와 프롬프트 설정 |
| `images/*.png` | 1,024 × 1,024 합성 이미지 |
| `records/*.json` | 이미지별 프롬프트, 네거티브 프롬프트, CFG, 실제 시드, 스텝, 체크포인트 |
| `metadata.json` | 완료 후 전체 이미지 기록을 모은 목록 |
| `statistics.json` | 총 이미지 수, 고유 프롬프트 및 시드 수, 평균 CFG |

작업이 중단되면 **동일한 명령을 다시 실행**합니다. 이미지와 개별 기록이 모두 있는 항목은 건너뜁니다. 이미지 수, 가중치, 시드 등 설정을 바꿀 때는 새 출력 폴더를 사용합니다. 예를 들어 대량 생성에는 `--count 1000 --out runs/apc/bulk`를 지정합니다. 동일 폴더에서 여러 프로세스를 동시에 실행하지 마세요.

## 5. 점검한 범위

- 표준 Python 테스트에서 프롬프트 개수, 시드 재현, 중단 복구와 가중치 변경 감지를 검사했습니다.
- 원본 네 클래스의 체크포인트 각각에서 1,120개 텐서를 로드하고 256 × 256, 2스텝으로 유한한 잠재값이 출력되는지 확인했습니다.
- 기존 APC 가중치로 1,024 × 1,024, 80스텝 이미지 1장과 기록 저장을 확인했습니다.
- 논문에 수록된 APC 예시 한 장을 참조·사전 보존 입력에 공통으로 사용해 각 단계에서 한 번씩 옵티마이저를 실행하고 가중치 저장과 다음 단계 로드를 확인했습니다. 이 점검에서는 클래스 이미지 자동 생성과 전체 에포크 학습을 생략했습니다.
- 기존 설치 환경에서 시험했습니다. 새 가상환경 설치, 전체 데이터 재학습과 논문 수치 재현은 검증 범위에 포함하지 않았습니다.
