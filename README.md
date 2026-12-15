# Report for QingleiCao/hicma-x#3 (mixed-precision iterative refinement)

This branch holds only the report of the pull request and the figures its description shows.
It has no code and is not meant to be merged.

- `mixed_precision_ir_report.pdf`: the full report: design (three versions of the data path, several
  GPUs), correctness and numerical accuracy (58 kernel matrices, 522 mixed factorizations), performance
  against cuSOLVER, cusolverMg and MAGMA on A100, H100 and V100 GPUs, the phase profile of the three
  versions, the test runs, and how to reproduce every number. Evaluated commit `0de5e36` (the PR head:
  the branch rebased onto HiCMA-X main `9eaf773`; before the rebase `d036d71`: `71735c2`, at which every
  timing and accuracy result was measured, the fixes of two defects of `--ir_gpu_direct 1`, and the fix
  of the build without CUDA or HIP); baseline `9eaf773` (`main`; `e1f791f` for the timings) and the FP64
  tile Cholesky of the same build.
  Current: revision 7 of 2026-12-15 (rebased onto `main` `9eaf773` and retested, with an A/B of the
  rebase); revisions 1 to 6 are in this branch's history.
- `fig/`: figures of the report as PNG, for the PR description.

The report's sources, its figure script and the processed data it reads are kept with the sources of the
accompanying paper, not in this repository.
