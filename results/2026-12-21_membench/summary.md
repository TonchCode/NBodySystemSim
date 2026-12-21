# 2026-12-21 — Memory latency and bandwidth on the RTX 4080 SUPER

Tool: `tools/microbench/membench.cu` (build `tools/microbench/build_membench.bat`), driver 621.47,
nvcc 13.4. GPU idle before the run (SM 210 MHz, ~10 % desktop load). SM clock during the run
2760 MHz (log: `gpu_clock_log.csv`), memory clock 11701 MHz, PCIe link Gen4 x16.

| Level | Footprint | cycles/hop | ≈ ns at 2.72 GHz |
|---|---|---|---|
| L1 (LDG, default caching) | 16 KB | 42.4 (≈ 38 without the 1 IMAD.WIDE per hop) | 15.6 |
| shared | 16 KB | 25.9 | 9.5 |
| L2 (`__ldcg`) | 8 MB | 326.0 | 120 |
| DRAM (`__ldcg`) | 256 MB | 669.7 | 246 |
| DRAM (`__ldcg`) | 1 GB | 670.3 | 246 (event-timed: 246.5 ns/hop) |

| Bandwidth | median | theoretical |
|---|---|---|
| DRAM read 1 GB | 721.7 GB/s | 736 GB/s (98 %) |
| DRAM copy 1 GB, R+W counted | 588.6 GB/s | 80 % |
| L2-resident read 32 MB | 2588.3 GB/s | — |
| PCIe H2D pinned 256 MB | 23.9 GB/s | 31.5 (76 %) |
| PCIe D2H pinned 256 MB | 26.2 GB/s | 31.5 (83 %) |

**Error logged:** the first version (`membench_v1_dram-bug.txt`) restarted the DRAM chain at index 0
every repeat, so repeats re-walked the same 16 MB and hit L2 (DRAM 324 ≈ L2 322 cycles). Fixed by
continuing the chain across repeats and walking > 64 MB per repeat. Only the DRAM rows changed.

Comparison: Luo et al. (RTX 4090) L1 32.0, shared 30.1, L2 273 cycles. Ours: L2 ~20 % slower.
