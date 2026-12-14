# Pinned Ascend sources

The build subset of [hualunjun/DeepGEMM-Ascend](https://github.com/hualunjun/DeepGEMM-Ascend/tree/f97ea3e922bdf4226714b175457d5d90f73f9e3d) from `feat/m2-selectable-activation` includes the M2 regression scripts and MIT license. The first import commit contains the unmodified upstream files. Later commits add W2 decode.

The two build dependencies are the headers at the gitlinks of that revision, with their licenses.

- [DeepJIT](https://github.com/deepseek-ai/DeepJIT/tree/18fe520b0473fc45d32d2f0e86923da707de19ab)
- [magic_enum](https://github.com/Neargye/magic_enum/tree/b233b96e49d371bad00300f59b5ba581100b8745)

The editor-only clangd shim is omitted. The build uses setup.py with the target CANN toolchain.

## Local build adaptations

The W2 changes add a project-specific symmetric MXFP2 codebook and keep signed INT2. The build guards the optional DeepJIT libdwfl header, checks the selected toolkit for aclnn_gemm_syrk.h and excludes the host-only utility header from Bisheng. Without libdwfl headers, error traces retain symbol names via dladdr and omit file and line lookup.

For batched_syrk, SDKs with the SYRK header use the declared aclnnGemmSyrkGetWorkspaceSize signature. SDKs without the header use ATen bmm_out for A @ A.transpose(-1, -2). The Python binding stays available in both builds. The MegaMoE device code does not call this helper.
