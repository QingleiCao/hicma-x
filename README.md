# Report for QingleiCao/hicma-x#3 (mixed-precision iterative refinement)

This branch holds only the report of the pull request and the figures its description shows.
It has no code and is not meant to be merged.

- `mixed_precision_ir_report.pdf`: the full report: design (three versions of the data path, several
  GPUs), correctness and numerical accuracy (58 kernel matrices, 522 mixed factorizations), performance
  against cuSOLVER, cusolverMg and MAGMA on A100, H100 and V100 GPUs, the phase profile of the three
  versions, the test runs, and how to reproduce every number. Evaluated commit `d036d71` (the PR head:
  `71735c2`, at which every timing and accuracy result was measured, the fixes of two defects of
  `--ir_gpu_direct 1`, and the fix of the build without CUDA or HIP); baseline `e1f791f` (`ecrc/main`) and the FP64 tile Cholesky of the same build.
  Current: revision 5 of 2026-12-14 (the build without CUDA or HIP, which failed to link, fixed in
  `d036d71` and tested); revisions 1 to 4 are in this branch's history.
- `fig/`: figures of the report as PNG, for the PR description.

The report's sources, its figure script and the processed data it reads are kept with the sources of the
accompanying paper, not in this repository.
