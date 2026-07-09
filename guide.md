# OpenTouch + Pi3 + WiLoR 원격 서버 셋업 가이드

> **대상 머신**: RTX 5090 (Blackwell, SM_120, 32GB VRAM)
> **작성일**: 2026-03-27
> **작업 디렉토리**: 이 가이드는 원격 서버의 Claude가 한번에 실행할 수 있도록 구성됨

---

## 호환성 검토 결과

### RTX 5090 (Blackwell) 핵심 이슈

| 항목 | 현재 로컬 (RTX 4090) | RTX 5090 요구사항 | 호환 여부 |
|------|----------------------|-------------------|-----------|
| Compute Capability | SM_89 (Ada) | SM_120 (Blackwell) | - |
| CUDA Driver | 12.8 (570.x) | **12.8+ (570.x+)** | 드라이버 확인 필요 |
| PyTorch (opentouch) | 2.11.0+cu130 | **2.6.0+ nightly 또는 2.7.0+** | 재설치 필요 |
| PyTorch (pi3/wilor) | 2.5.1+cu124 | **2.6.0+ nightly 또는 2.7.0+** | 재설치 필요 |
| bfloat16 | 지원 | **FP16 권장** (bfloat16 native 미확인) | Pi3 코드 수정 필요 |
| EasyMocap/MANO | CPU 기반 fitting | 동일 | 호환 |
| pyrender (EGL) | EGL offscreen | EGL + `EGL_DEVICE_ID` | 호환 |

### 핵심 경고
- **torch 2.5.1은 RTX 5090에서 동작하지 않음** — SM_120 미지원
- **최소 PyTorch nightly (cu128) 또는 torch>=2.7.0 필요**
- Pi3의 `requirements.txt`에 `torch==2.5.1` 고정되어 있으므로 무시하고 호환 버전 설치

---

## 0. 사전 확인 (원격 서버에서)

```bash
# GPU 및 드라이버 확인
nvidia-smi
# → Driver Version >= 570.x, CUDA Version >= 12.8 확인

# CUDA compute capability 확인
python3 -c "import torch; print(torch.cuda.get_device_capability())"
# → (12, 0) 이면 SM_120 = Blackwell 정상

# conda 확인
conda --version
```

---

## 1. 프로젝트 클론

```bash
# 작업 디렉토리
WORK_DIR=~/Workspace/sangjun_noh
mkdir -p $WORK_DIR && cd $WORK_DIR

# pi-touch repo 클론 (opentouch 포함)
git clone <pi-touch-repo-url> pi-touch
cd pi-touch/libs/opentouch

# 서브모듈 (EasyMocap)
git submodule update --init --recursive
```

---

## 2. 데이터

데이터는 rsync로 이미 전송됨:
```
/home/ailab-tectile/Workspace/sangjun_noh/3d-vis-tac/data/
├── *.hdf5 (26개, ~20GB)
└── final_annotations/ (25개 CSV)
```

심볼릭 링크 생성:
```bash
cd ~/Workspace/sangjun_noh/pi-touch/libs/opentouch
ln -sfn /home/ailab-tectile/Workspace/sangjun_noh/3d-vis-tac/data data
```

---

## 3. MANO 모델

MANO_RIGHT.pkl, MANO_LEFT.pkl이 필요함. 원격 서버에 복사 후:
```bash
mkdir -p preprocess/scratch
ln -sf /path/to/MANO_RIGHT.pkl preprocess/scratch/MANO_RIGHT.pkl
ln -sf /path/to/MANO_LEFT.pkl preprocess/scratch/MANO_LEFT.pkl

# WiLoR용
ln -sf /path/to/MANO_RIGHT.pkl libs/wilor/mano_data/MANO_RIGHT.pkl
```

---

## 4. 환경 설치 (3개 conda env)

### RTX 5090 호환 PyTorch 설치 전략

RTX 5090은 SM_120 아키텍처이므로 PyTorch nightly 또는 >=2.7.0 필요:
```bash
# 아래 URL에서 최신 nightly 확인
# https://download.pytorch.org/whl/nightly/cu128/
# 또는 stable에 SM_120 지원이 들어간 버전 확인:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 4-1. opentouch 환경 (기본 + 공식 시각화)

```bash
conda create -n opentouch python=3.10 -y
conda activate opentouch

# RTX 5090 호환 PyTorch (설치 시점의 최신 stable 확인)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 호환 확인
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# OpenTouch + rendering deps
cd ~/Workspace/sangjun_noh/pi-touch/libs/opentouch
pip install -e ".[rendering]"
pip install matplotlib

# chumpy (빌드 이슈 우회)
pip install chumpy==0.70 --no-build-isolation

# EasyMocap
cd EasyMocap && pip install -e . && cd ..
```

### 4-2. pi3_env 환경 (Pi3 pointmap)

```bash
conda create -n pi3_env python=3.10 -y
conda activate pi3_env

# RTX 5090 호환 PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Pi3 클론 및 deps (torch 버전 고정 무시)
cd ~/Workspace/sangjun_noh/pi-touch/libs/opentouch
git clone https://github.com/yyfz/Pi3.git libs/pi3
pip install numpy pillow opencv-python plyfile huggingface_hub safetensors plotly kaleido

# 호환 확인
python -c "import torch; print(torch.cuda.is_available())"
```

### 4-3. wilor_env 환경 (WiLoR hand detection)

```bash
conda create -n wilor_env python=3.10 -y
conda activate wilor_env

# RTX 5090 호환 PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# WiLoR 클론
cd ~/Workspace/sangjun_noh/pi-touch/libs/opentouch
git clone https://github.com/rolpotamias/WiLoR.git libs/wilor

# deps (chumpy 제외)
pip install chumpy==0.70 --no-build-isolation
pip install numpy opencv-python pyrender pytorch-lightning scikit-image \
    "smplx==0.1.28" yacs timm einops xtcocotools pandas \
    hydra-core hydra-submitit-launcher hydra-colorlog \
    pyrootutils rich webdataset gradio "ultralytics==8.1.34"

# 가중치 다운로드
cd libs/wilor
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt -P ./pretrained_models/
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt -P ./pretrained_models/
cd ../..
```

---

## 5. RTX 5090 전용 주의사항

### 5-1. LD_LIBRARY_PATH 충돌

로컬에서 `/usr/local/cuda/lib64`가 pip torch 라이브러리와 충돌했음.
원격 서버에서도 동일 이슈 가능:
```bash
# 문제 시:
LD_LIBRARY_PATH="" conda run -n pi3_env python your_script.py
```

### 5-2. Pi3 bfloat16 → float16 변경

Pi3 코드 (`visualization/step2_pi3_pointmap.py`)에서:
```python
# RTX 5090에서 bfloat16 이슈 시 float16으로 변경
dtype = torch.float16  # torch.bfloat16 대신
```

Pi3 원본 코드 (`libs/pi3/example_mm.py:108`)도 동일:
```python
# 변경 전
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
# 변경 후 (5090에서 bfloat16 이슈 시)
dtype = torch.float16
```

### 5-3. pyrender EGL 설정

```bash
export PYOPENGL_PLATFORM=egl
# 특정 GPU 선택 필요 시:
export EGL_DEVICE_ID=0
```

---

## 6. 실행 스크립트

### Step 1: 공식 시각화 (opentouch env)
```bash
conda activate opentouch
cd ~/Workspace/sangjun_noh/pi-touch/libs/opentouch/preprocess
PYOPENGL_PLATFORM=egl python build_demo.py \
    --hdf5 ../data/office_ml_p1.hdf5 \
    --demo-id demo_007 \
    --fps 30
# 결과: data/office_ml_p1/demo_007/combined.mp4
```

### Step 2: Pi3 pointmap (pi3_env)
```bash
conda activate pi3_env
cd ~/Workspace/sangjun_noh/pi-touch/libs/opentouch
python visualization/step2_pi3_pointmap.py
# 결과: visualization/step2_pointmap.html, pointmap_*.npy
```

### Step 3: WiLoR hand detection (wilor_env)
```bash
conda activate wilor_env
cd ~/Workspace/sangjun_noh/pi-touch/libs/opentouch
python visualization/step3_wilor_detect.py
# 결과: visualization/step3_wilor_*.png, wilor_keypoints_*.npy
```

### Step 4: 통합 시각화 (opentouch env)
```bash
conda activate opentouch
cd ~/Workspace/sangjun_noh/pi-touch/libs/opentouch
python visualization/step4_integrated.py  # Step 2,3 결과 필요
```

---

## 7. 생성되는 파일 목록

```
visualization/
├── step1_frame_{000,030,060,090}.png   # RGB + landmarks + pressure
├── rgb_frames/                         # Step 2,3 입력용 RGB npy/jpg
│   ├── *.npy
│   └── jpg/*.jpg
├── step2_pointmap.html                 # Pi3 3D interactive
├── step2_confidence_*.png              # Pi3 confidence maps
├── pointmap_*.npy                      # Pi3 raw pointmaps
├── step3_wilor_*.png                   # WiLoR hand mesh overlay
├── wilor_keypoints_*.npy               # WiLoR 3D keypoints
├── step4_integrated_*.png              # 통합 시각화
├── official_combined.mp4               # 공식 MANO tactile+pose video
├── mid.mp4                             # RGB video
├── right_touch.mp4                     # Tactile MANO video
└── right_pose.mp4                      # Pose MANO video
```

---

## 8. RTX 5090 VRAM 예상

| Task | 예상 VRAM | RTX 5090 (32GB) |
|------|-----------|-----------------|
| Pi3 (10 frames, 480x640) | ~15GB | 여유 |
| Pi3 (3 frames) | ~8GB | 여유 |
| WiLoR (1 image) | ~4GB | 여유 |
| build_demo.py (MANO) | ~2GB | 여유 |
| Pi3 + WiLoR 동시 | ~19GB | 가능 |

RTX 5090의 32GB VRAM이면 Pi3 10프레임도 단독 실행 가능. 현재 로컬(RTX 4090, 24GB)에서 OOM 났던 문제가 해결됨.

---

## 9. 트러블슈팅

| 증상 | 원인 | 해결 |
|------|------|------|
| `sm_120 is not compatible` | torch가 SM_120 미지원 | `pip install torch --index-url .../cu128` nightly 또는 >=2.7 |
| `undefined symbol: __nvJitLink` | LD_LIBRARY_PATH 충돌 | `LD_LIBRARY_PATH=""` 로 실행 |
| `CUDA out of memory` | - | Pi3: `MAX_FRAMES` 줄이기 |
| `pyrender` 검은 화면 | EGL 미설정 | `export PYOPENGL_PLATFORM=egl` |
| `chumpy` 빌드 실패 | numpy 호환 | `pip install chumpy==0.70 --no-build-isolation` |
| `MANO_RIGHT.pkl not found` | 경로 미설정 | `preprocess/scratch/`에 심볼릭 링크 |
| `Input height not multiple of 14` | ViT patch size | 이미 코드에서 자동 리사이즈 처리됨 |
