# 2026-12-21 — Re-check of the headline 1M numbers on driver 621.47

Same flags as the clean rerun (plummer, theta 0.5, warmup 300 ms, 11 runs, batch 1).

| Config | Oct clean rerun (617.42) | Dec run 1 | Dec rep 2 | Dec rep 3 | Oct code rebuilt (b59b8a7), Dec |
|---|---|---|---|---|---|
| #5 bh_sorted leaf 32 b256 | 34.45 ms | 39.28 | 38.27 | 38.14 | 38.14 |
| #7 bh_warp leaf 16 b64 | 5.99 ms | 7.15 | 7.11 | 7.07 | 6.91 |
| all-pairs tiled (5 runs) | 861 ms | 908.6 | — | — | — |

- SM clock median: run 1 2625 MHz (hit the 272 W cap, 82 °C), rep 2 2745 MHz; October 2760.
  All-pairs is explained by the clock: 861 × 2760/2625 = 905 ms vs 908.6 measured.
- The tree kernels are 11–19 % slower and that is NOT the clock (rep 2 at 2745 MHz) and NOT the
  code: the October commit rebuilt today gives the same times. Remaining causes: driver 621.47 vs
  617.42, or background GPU load (idle utilisation 9–13 % at 210 MHz from open apps: browser,
  Movies & TV, game launchers, Unity Hub, Word). October's loaded round was also slower than its
  0 %-load rerun.
- Speedup #7 over #5 at 1M today: 38.14/7.07 = 5.4× (October 5.76×).
- Accuracy matches: #5 rms 6.56e-3, #7 rms 4.71e-3 (run 1, validated).
- Rebuilt binary hash differs from Oct `2b789683…` (toolchain updated since), see binary_hash*.txt.

## Clean run (13:11, AnyDesk disconnected by the owner)

The AnyDesk-quiet probe failed (PowerShell execution policy blocked `anydesk_gpu.ps1`, so it printed
nothing) and the script fell back to its 8-minute timeout. At run time the GPU idle load was 1 %
at 210 MHz (9-13 % before), so the background was quiet. Log: `clean_run_log.txt`.

| Config | Oct | clean rep 1 | clean rep 2 |
|---|---|---|---|
| #5 bh_sorted leaf 32 b256 | 34.45 | 35.50 | 35.51 |
| #7 bh_warp leaf 16 b64 | 5.99 | 6.68 | 6.80 |

SM median 2685 MHz (Oct 2760, -2.7 %). #5 is explained by clock + noise; #7 stays ~10 % slower after
the clock. Speedup 5.3x (Oct 5.76x). The October code gives the same times today, so the most
likely cause of the remaining #7 gap is driver 621.47; not proven (no rollback). Per-process GPU
counters before the run: AnyDesk 2.1 %, Claude app 0.4 %, all other apps ~0.
