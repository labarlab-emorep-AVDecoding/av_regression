#!/bin/bash

# Submit via : $bash sched_progress.sh

# Create output directories and submit sbatch
mkdir -p "$CLUSTER_WORK/$(whoami)/analyses/regression_av/"
OUTPUT="$CLUSTER_HOME/$(whoami)/analyses/regression_av/_logs/"
mkdir -p $OUTPUT
OUTPUT+="std_out_err_sched-progress.txt"
rm -f $OUTPUT  # remove any previous sched_progress output
sbatch --job-name=progress \
    --output=$OUTPUT \
    --time="01:00:00" \
    --cpus-per-task=1 \
    --mem-per-cpu="1G" \
    --wrap="python sched_progress.py"
