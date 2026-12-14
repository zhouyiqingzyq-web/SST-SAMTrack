# v0.6 architecture and stage status

The design authority is the two root-level v0.6 decision/prompt documents. The executable `stage=full` candidate now contains NSRA, synchronized three-branch BSSA, recursive CSTP, and USSTD. One-step verification and Pilot checks do not establish tracking accuracy.

```mermaid
flowchart LR
    H[Native 15/16/25 band Z and 3 Search slots] --> N[NSRA shared descriptors]
    N --> VH[HiViT correlation Top9 real bands]
    N --> SA[SAM correlation Top3 real bands]
    H --> S[Full-band native 3D encoder + ViPT]
    VH --> V[Shared frozen HiViT, 3 groups]
    SA --> A[Frozen SAM2.1 Tiny Hiera + FPN]
    V <--> B[Two synchronous BSSA stages]
    S <--> B
    A <--> B
    V --> T[CSTP 3 x 4 recursive tokens]
    S --> T
    A --> T
    T --> D[USSTD: 2 decoder layers]
    V --> D
    S --> D
    A --> D
    Z[Initial template native identity] --> D
    Z --> T
    D --> C[GN Center/Size/Offset; one box]
```

P1 has 3 HiViT groups and 3 Search frames. It exposes low native, post-ViPT spectral, SAM, and stable template tokens as separate decoder memory sources. GT center selects only the loss regression cell. Online decoding uses argmax without Hann and image-boundary clip with margin 0.

P2 replaces the P1 soft groups with pair-specific real-band Top9/Top3 from two separate correlation heads. It recomputes the template HiViT stem and SAM prior for each Search. Continuous per-band features and a masked self-expression loss provide differentiable paths to both heads; the full-band native/ViPT branch remains independent. P2 still uses the existing HiViT/ViPT prompts and final SAM adaptation.

P3 interacts after Hiera blocks 2 and 9; the updated tensors enter later frozen Hiera blocks and FPN. P4 passes a fixed 12-token recursive state across Search slots and online frames. `stage=full` adds true selected-band identity to BSSA and USSTD. Official HOT2023 validation is **NOT RUN** for v0.6. No v0.5 code or configuration was replaced.
