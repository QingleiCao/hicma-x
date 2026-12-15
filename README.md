# Report for QingleiCao/hicma-x#7 (`--runtime_budget`)

This branch holds only the report of the pull request and the figures its description shows.
It has no code and is not meant to be merged.

- `runtime_budget_report.pdf`: the full report (46 pages): design, proofs, accuracy, performance, profiling of the
  FP64 promotion, large matrices, the promotion pool prototype (and why its filled pool was slower: the pause before the timer), and the checks of 11 December on the code
  (reproduction, the budgets with the pool (and why its largest pool was slower: the same pause), growth with NT, why D2 and D8 exceed the tolerance at 1e-8, the tests on HIP, a Radeon VII, and why D2 exceeds the tolerance there: its FP32 GEMMs, with the same FP32 check on the A100 and the H100, D2's FP32 GEMMs measured in place on the Radeon VII on 13 December, and a 32 times larger FP32 charge tried there and, at N = 40960, on the H100, also with the promotion pool, sized to cover every promotion or not, and why a pool of every FP32-stored tile was slow at times; and, on 15 December, the cost of scaling the FP16 operands on CUDA as on HIP).
  Evaluated: 367ae9c (all of the code); the PR head baa781d adds only documentation and scripts/test_CI.sh.
- `fig/`: the figures of the report as PNG.
