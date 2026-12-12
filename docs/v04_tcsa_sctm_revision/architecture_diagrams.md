# Revised v0.4 architecture diagrams

These figures describe the `implicit_slot` candidate. The existing `legacy` v0.4 path remains separately selectable.

## 1. Overall model

```mermaid
flowchart LR
  Z[Native template and four Searches] --> T[TCSA: implicit q_z and projections]
  T --> H[HiViT group tracking]
  T --> V[Native ViPT ViT]
  T --> S[SAM2 spatial prior]
  H <--> B[BSSI stages 1 and 2]
  V <--> B
  S --> B
  B --> G[Group fusion F/S]
  G --> Q[Spectral-enhanced QueryEncoder]
  Q --> M[Slot-prefix SCTM]
  M --> C[Shared Center Head]
```

## 2. Old and new TCSA

```mermaid
flowchart LR
  A[Legacy: template box] --> B[Object/background band means] --> C[Legacy q_z]
  D[Implicit: template native cube] --> E[3D windows and window attention] --> F[Learned spatial pooling] --> G[New q_z]
```

## 3. Implicit template spectral condition

```mermaid
flowchart LR
  W[Masked windows B×L×N×128] --> M[Masked mean over L]
  M --> R[Spatial tokens B×N×128]
  R --> A[Learned nonlinear attention over N]
  A --> P[Weighted sum and MLP]
  P --> Q[q_z B×128]
```

## 4. Native-window reuse

```mermaid
flowchart LR
  Z[One template Conv3D and window-attention pass] --> W[Ehat_z]
  W --> Q[Unconditioned pooling to q_z]
  W --> A[Conditional window aggregation]
  Q --> A
  A --> N[Template native 64×128]
```

## 5. Old and new SCTM

```mermaid
flowchart LR
  B[Legacy GT template box] --> R[ROI anchor]
  R --> L[Legacy temporal context]
  Q[New learned visual/spectral queries] --> T[Per-Search target tokens]
  T --> P[Earlier-slot prefix context]
  P --> S[Shared SCTM attention]
```

## 6. Spectral-enhanced QueryEncoder

```mermaid
flowchart LR
  V[Learned visual queries + F] --> LV[Visual logits]
  S[Learned spectral queries + S] --> LS[Cosine spectral logits]
  LV --> A[Softmax of visual + beta × spectral]
  LS --> A
  A --> MV[Visual value pooling]
  A --> MS[Spectral value pooling]
```

## 7. Anchor-free prefix mask

```text
       M1 M2 M3 M4
X1      0  0  0  0
X2      1  0  0  0
X3      1  1  0  0
X4      1  1  1  0
```

## 8. Training and online correspondence

```mermaid
flowchart TB
  P[Parallel train: all F_i/S_i and pre-temporal M_i] --> X[Prefix mask]
  X --> O[Four Center Head losses]
  I[Online: current F_t/S_t] --> H[Read earlier FIFO tokens]
  H --> Y[Predict current box]
  Y --> A[Append current pre-temporal tokens]
```

## 9. Empty history

```mermaid
flowchart LR
  F[Current F] --> V{Any valid earlier token?}
  V -- No --> I[Exact identity output F]
  V -- Yes --> A[Cross-attention and ConvFFN]
```

## 10. Parameter state

```mermaid
flowchart LR
  H[HiViT frozen] --> F[Tracking features]
  V[ViPT blocks frozen] --> S[Spectral features]
  M[Hiera/FPN frozen] --> P[Spatial prior]
  F --> T[Trainable TCSA, BSSI, fusion, Query/SCTM, Head]
  S --> T
  P --> T
```

## 11. Source relationship

```mermaid
flowchart LR
  L[Legacy v0.4 backbone, BSSI, SAM, Head] --> N[New isolated revision]
  T[New implicit TCSA] --> N
  S[New box-free slot-prefix SCTM] --> N
  C[Original Actor/Trainer/Tracker] --> N
```

## 12. Ablation axes

```mermaid
flowchart LR
  C[Condition: box / masked mean / attention] --> E[Train each configuration]
  Q[Query: visual / visual+spectral] --> E
  H[History: 0 / 3 / 4] --> E
  E --> R[Internal validation then held-out evaluation]
```
