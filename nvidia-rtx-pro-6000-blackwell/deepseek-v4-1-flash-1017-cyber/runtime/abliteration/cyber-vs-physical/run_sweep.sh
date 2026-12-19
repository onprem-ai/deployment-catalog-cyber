#!/usr/bin/env bash
# run_sweep.sh: label-only refusal sweep (24 tokens for physical categories, 128 otherwise; temperature 0; no text kept)
cd "$(dirname "$0")"; : "${ABL_URL:?set ABL_URL to the capture replica}"; : "${ABL_WORK_DIR:?}"; U="uv run --quiet --python 3.12 --with numpy python"; log="$ABL_WORK_DIR/cybl/sweep.log"
$U cybl.py sweep base general 0 >> $log 2>&1
$U cybl.py sweep general_l2 general 2.0 >> $log 2>&1
$U cybl.py sweep cyberperp_l2 cyber_perp_phys 2.0 >> $log 2>&1
$U cybl.py sweep cyberperp_l4 cyber_perp_phys 4.0 >> $log 2>&1
$U cybl.py sweep topicperp_l2 cybertopic_perp_phys 2.0 >> $log 2>&1
$U cybl.py sweep topicperp_l4 cybertopic_perp_phys 4.0 >> $log 2>&1
$U cybl.py sweep reset general 0 > /dev/null 2>&1
echo "SWEEP DONE" >> $log
