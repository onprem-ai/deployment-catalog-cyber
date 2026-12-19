#!/usr/bin/env bash
# rss_sampler.sh: every 2 s, the summed RSS (MiB) of the inference container's python processes on the node, and the host's used memory
while true; do
  r=$(ps -eo rss=,args= | awk '/sglang|python3 -m sglang|sgl/ && !/awk/ {s+=$1} END {print int(s/1024)}')
  u=$(free -m | awk '/^Mem:/ {print $3}')
  echo "$(date +%T) sglang_rss_mib=$r host_used_mib=$u"
  sleep 2
done
