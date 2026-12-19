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
  printf 'END\n'
  i=$((i + 1))
  sleep 1
done
