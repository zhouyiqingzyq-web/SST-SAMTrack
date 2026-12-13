# SCFA architecture

At BSSI stage 2, the reverse-updated shared ViPT state is projected into the 128-dimensional native spectral state `S`. Template `S_z` and Search `S_x` condition their own SAM2 FPN spatial tokens `P_z` and `P_x`. SCFA computes `softmax(Q(S) K(P)^T / sqrt(64)) V(P)`, projects the retrieved SAM values to 256 dimensions, and adds a learned 0.01-scale residual to the original SAM tokens. The original `SAMTrackingInjection` receives the adapted prior, shared across both HiViT groups. The same final spectral state feeds GroupFusion and SCTM.

SAM2 Hiera and FPN parameters remain frozen, but their forward pass retains autograd so TCSA's SAM image projection can learn. SCFA does not receive a target box or future Search frame. The `implicit_slot` TCSA and SCTM are unchanged. Setting `SCFA_ENABLED: false` omits the module and preserves the old path.

The key projection has no bias: a constant key bias gives every attention logit the same offset and cancels in Softmax. The final SCFA contains 58,497 trainable scalar parameters.
