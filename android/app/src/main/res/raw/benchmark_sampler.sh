# Fixed read-only sampler; never accepts input from the recording or UI.
printf 'READY %s\n' "$(id -u)"
i=0
while [ "$i" -lt 600 ]; do
  if [ -r /proc/stat ]; then
    while read -r key values; do
      case "$key" in
        cpu) ;;
        cpu[0-9]*) printf 'CPU %s %s\n' "$key" "$values";;
        *) break;;
      esac
    done < /proc/stat
  fi
  for core in /sys/devices/system/cpu/cpu[0-9]*; do
    if [ -r "$core/cpufreq/scaling_cur_freq" ] &&
      read -r khz < "$core/cpufreq/scaling_cur_freq"; then
      printf 'FREQ %s %s\n' "${core##*/}" "$khz"
    fi
  done
  g=/sys/class/kgsl/kgsl-3d0
  if [ -r "$g/gpuclk" ] && read -r hz < "$g/gpuclk"; then printf 'GPUHZ %s\n' "$hz"; fi
  if [ -r "$g/gpu_busy_percentage" ] && read -r pct < "$g/gpu_busy_percentage"; then
    printf 'GPUPCT %s\n' "$pct"
  elif [ -r "$g/gpubusy" ] && read -r ticks < "$g/gpubusy"; then
    printf 'GPUBUSY %s\n' "$ticks"
  fi
  if [ $((i % 5)) -eq 0 ]; then
    for d in /sys/class/power_supply/*; do
      [ -r "$d/type" ] || continue
      read -r type < "$d/type" || continue
      for k in status online current_now current_avg voltage_now charge_counter energy_now; do
        if [ -r "$d/$k" ] && read -r value < "$d/$k"; then
          printf 'POWER %s %s %s %s\n' "${d##*/}" "$type" "$k" "$value"
        fi
      done
    done
  fi
  if [ $((i % 5)) -eq 0 ]; then
    for d in /sys/class/devfreq/*; do
      name="${d##*/}"
      if [ -r "$d/name" ]; then read -r name < "$d/name" || name="${d##*/}"; fi
      case "$name" in
      *[nN][pP][uU]*|*[dD][sS][pP]*|*[hH][tT][pP]*|*[hH]exagon*)
        for k in cur_freq min_freq max_freq load utilization; do
          if [ -r "$d/$k" ] && read -r value < "$d/$k"; then
            printf 'DSP %s %s %s\n' "$name" "$k" "$value"
          fi
        done;;
      esac
    done
  fi
  printf 'END\n'
  i=$((i + 1))
  sleep 1
done
