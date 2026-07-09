# OpenTouch Architecture Analysis

## 1. Tactile Encoder (`CNNetEmbedding`)

**File:** `src/opentouch/tactile_encoder.py`

### Architecture

| Stage | Layer | Shape |
|-------|-------|-------|
| Input | Raw tactile pressure | `[B, T, 16, 16]` |
| CNN Block 1 | Conv2d(1,32,5,pad=2) + ReLU + MaxPool2d(2) | `[B*T, 32, 8, 8]` |
| CNN Block 2 | Conv2d(32,32,5,pad=2) + ReLU + MaxPool2d(2) | `[B*T, 32, 4, 4]` |
| CNN Block 3 | Conv2d(32,32,5,pad=2) + ReLU + MaxPool2d(2) | `[B*T, 32, 2, 2]` |
| Flatten | - | `[B*T, 128]` |
| GRU | 2-layer bidirectional, hidden=120 | `[T, B, 240]` |
| Combine | forward[-1] + backward[0] | `[B, 240]` |
| Projection | Linear(240, embed_dim) | `[B, embed_dim]` |

- **Total CNN layers:** 3 conv blocks
- **GRU:** 2-layer bidirectional (hidden_size=120, total output=240)
- **Output dim:** `embed_dim` (default **64** from model config)
- **Input constraint:** `_TACTILE_HW = (16, 16)`, normalized by 255.0

### Tactile Feature Output Shape

```
[B, embed_dim]  # default [B, 64]
```

Full pipeline:
```
[B, T, 16, 16] -> normalize/255 -> CNN [B*T, 128] -> GRU [T, B, 240] -> proj [B, 64]
```

---

## 2. Pose Encoder (`PoseEncoder`)

**File:** `src/opentouch/pose_encoder.py`

### Architecture

| Stage | Layer | Shape |
|-------|-------|-------|
| Input | Hand landmarks | `[B, T, 21, 3]` |
| Normalize | Wrist-center + hand-size scale | `[B, T, 21, 3]` |
| Reshape | Flatten joints | `[B*T, 63]` |
| MLP 1 | Linear(63,128) + BN + GELU + Dropout(0.1) | `[B*T, 128]` |
| MLP 2 | Linear(128,128) + BN + GELU + Dropout(0.1) | `[B*T, 128]` |
| MLP 3 | Linear(128,128) + GELU + Dropout(0.1) | `[B*T, 128]` |
| MLP 4 | Linear(128,128) | `[B*T, 128]` |
| Temporal Pool | mean over T | `[B, 128]` |
| Projection | Linear(128, embed_dim) | `[B, embed_dim]` |

- **Total dense layers:** 4 MLP + 1 projection
- **Output dim:** `embed_dim` (default **64**)

### Pose Input: NOT FK-based

Pose uses **MediaPipe 21-joint hand landmarks** (xyz), NOT forward kinematics.

Normalization strategy (`normalize_mode="simple"`):
1. Center at wrist (joint 0)
2. Scale by average distance between thumb/index/middle MCP joints
3. No joint angle representation, no FK chain

---

## 3. Visual Encoder (`DINOv3Encoder`, default)

**File:** `src/opentouch/visual_encoder.py`

- Backbone: DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`), frozen
- Extract CLS token -> `[B*T, 768]`
- Temporal pool (mean) -> `[B, 768]`
- Projection: `Linear(768, embed_dim)` -> `[B, 64]`

Alternative: `ResNetEncoder` (ResNet18/50 + MLP projection)

---

## 4. VP2T Task: Visual + Pose -> Tactile

**File:** `src/opentouch/model.py` (CrossRetrievalModel), `src/opentouch_train/data.py`

### Task Definition
```python
TASK_ALIASES = {
    "vp2t": (["visual", "pose"], ["tactile"]),
    ...
}
```

### Fusion Method
1. Encode visual -> `[B, 64]`
2. Encode pose -> `[B, 64]`
3. Concat -> `[B, 128]`
4. `pose_visual_fusion = nn.Linear(128, 64)` -> `[B, 64]`
5. L2 normalize -> `[B, 64]`

Contrastive loss (ClipLoss) aligns fused visual+pose embedding with tactile embedding.

### Pose Input in VP2T
- Raw 21-joint xyz landmarks from dataset (MediaPipe format)
- **No FK, no joint angles, no kinematic chain**
- Simple wrist-centered, hand-size-normalized Cartesian coordinates

---

## 5. Summary Table

| Encoder | Class | Layers | Input Shape | Output Shape |
|---------|-------|--------|-------------|--------------|
| Tactile | `CNNetEmbedding` | 3 Conv + 2-layer biGRU + Linear | `[B, T, 16, 16]` | `[B, 64]` |
| Pose | `PoseEncoder` | 4 MLP + Linear | `[B, T, 21, 3]` | `[B, 64]` |
| Visual | `DINOv3Encoder` | ViT-B/16 + Linear | `[B, T, 3, 224, 224]` | `[B, 64]` |
| VP2T Fusion | `Linear` | 1 Linear | `[B, 128]` | `[B, 64]` |

All encoders output **embed_dim=64** (configurable in model config JSON).

---

## 6. Key Observations

1. **Tactile representation is low-res:** 16x16 pressure map, likely single-sensor full-hand coverage (WireSens glove)
2. **No FK anywhere:** All pose processing uses raw Cartesian landmarks, not joint angles or kinematic chains
3. **Temporal modeling varies by modality:** Tactile uses bidirectional GRU, visual/pose use simple mean pooling
4. **Cross-modal learning:** CLIP-style contrastive loss aligns modality embeddings in shared 64-dim space
5. **Built on OpenCLIP:** Codebase structure follows OpenCLIP patterns
