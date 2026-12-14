# v0.5 SSTD architecture

```mermaid
flowchart LR
  Z[Template native HSI] --> T[Implicit TCSA]
  X[Four sparse Search crops] --> T
  T --> H[Shared HiViT, two groups]
  T --> V[Native spectral ViPT]
  T --> S[SAM2 Tiny spatial prior]
  H --> B[Two-stage BSSI]
  V --> B
  S --> C[SCFA]
  C --> B
  B --> F[Group features and native spectral tokens retained]
  F --> Q[Template-conditioned group queries]
  Q --> D[Real-frame-id causal history decoder]
  F --> L[Weighted baseline and group late fusion]
  D --> L
  L --> M[Optional template spectral matching]
  M --> A[Optional adapted SAM late residual]
  A --> P[Original 512-channel Center Head]
```

`weighted` recovers the v0.4 pre-Head fusion path. `concat_residual` adds a small normalized channel residual before the inherited temporal path. The SSTD variant retains both group tensors, applies a template condition gate, uses four queries per group, reads at most three **earlier** frames from the same group, then fuses static and temporal features before one shared Head. Online prediction runs before the current pre-temporal tokens are appended to FIFO. The template condition is computed once from the initial crop; there is no per-frame GT or box-derived Query.

The optional matcher pools pair-aligned template spectral tokens and compares them with Search spectral tokens using one shared learned projection. Its cosine response gates a residual feature path; it is a learned feature similarity, **not** a physical spectral angle. The optional direct SAM branch projects SCFA-adapted Search prior tokens into the final feature. All ablations keep 1 template, 4 Search crops and the original Head.
