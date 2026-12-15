# Report for ecrc/hicma-x#22 and QingleiCao/hicma-x#8 (energy readout and `--energy_budget`)

This branch holds only the technical report of the two pull requests. It has no code and is not meant to be merged.

- `energy_budget_report.pdf` (34 pages): the energy-budget study of HiCMA-X. Section 6 is the report of the two
  pull requests: the design of the readout and of the planner, the readout against an external 20 ms sampler, the
  planner on an H100 (runs 1 and 2; run 3: FP8 with E8 fitted to completed runs; run 4: the fallback for a budget
  that no tolerance fits; run 5: E32 and E16 fitted to mixed runs at N = 61440, tested on plans it was not
  fitted to), the same fit at N = 40960 and 71680 on the H100 and at N = 49152 on a V100 (runs 6 and 7, with the
  error of the uniform-run calibration split into GPU energy, CPU-package energy and time), the commits measured
  (the table at the start of Section 6), and the limits. The other sections are the study the work builds on.

Revision 2026-12-15: the NVML reads of #22 are out of the timed region (head fd3d0a4: the start counters are
read before the barrier, the end counters after the time is printed). Section 6, Table 19: with the readout on
and off interleaved on methane's A100, the printed time went from +5.8 ms to -0.1 ms and the best time from
+5.9 % to -0.3 %. Revision 2026-12-14 made the readout off by default (99de438). No run of the planner was
repeated; the times of runs 1 to 7 include one NVML read per GPU of the node (Section 6, Table 18).
Heads: fd3d0a4 (#22) and e05418b (#8, which still merges #22 at e6ad3b9). Baseline: ecrc/main 9eaf773.
Runs 1 to 4 measured the commits before the rebase, on branch qinglei/runtime-budget-pre-restack of the fork (old
head 70dcefc); run 5 measured 288cd28; runs 6 and 7 ran at f37403f with the library built at 288cd28.
The previous revision (34 pages, 2026-12-14, #22 at 99de438) is the parent commit of this one.
