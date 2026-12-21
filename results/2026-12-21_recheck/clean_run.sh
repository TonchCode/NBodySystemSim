cd /d/NBodyProblemSim; R=results/2026-12-21_recheck; L=$R/clean_run_log.txt; : > $L
ok=0; for i in $(seq 1 96); do v=$(powershell -NoProfile -File $R/anydesk_gpu.ps1 | tr -d '\r'); echo "$(date +%T) anydesk_gpu=$v" >> $L
  if awk "BEGIN{exit !($v < 0.1)}"; then ok=$((ok+1)); else ok=0; fi; [ $ok -ge 3 ] && break; sleep 5; done
echo "$(date +%T) quiet streak=$ok, waiting 15 s" >> $L; sleep 15
nvidia-smi --query-gpu=utilization.gpu,clocks.sm,temperature.gpu --format=csv,noheader >> $L
(nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -lms 200 > $R/gpu_clock_log_clean.csv 2>&1) &
for rep in 1 2; do for cfg in "bh_sorted 32 256" "bh_warp 16 64"; do set -- $cfg
  ./build/nbody_bench.exe --kernel $1 --n 1048576 --ic plummer --leaf $2 --block $3 --theta 0.5 --warmup-ms 300 --runs 11 --batch 1 --no-validate > $R/$1_1M_clean$rep.txt 2>&1
  echo "$(date +%T) rep$rep $(grep -o 'kernel=[a-z_]*\|median=[0-9.]* ms' $R/$1_1M_clean$rep.txt | tr '\n' ' ')" >> $L; done; done
taskkill //F //IM nvidia-smi.exe >/dev/null 2>&1
awk -F', ' 'NR>1 && $3+0>1000 {print $3+0}' $R/gpu_clock_log_clean.csv | sort -n | awk '{a[NR]=$1} END{print "SM median",a[int(NR/2)+1],"n",NR}' >> $L
cat $L
