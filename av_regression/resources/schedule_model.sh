#!/bin/bash

# Submit a single model via : $bash schedule_model.sh MODEL GROUP TARGET TASK SPLIT PREPROC TPL RS ISNULL
# Can loop through multiple RS with RS_start--RS_end (inclusive) or RS1+RS2+RS3+RS4
#   For example RS of 0 runs random state 0 only
#   RS 0--24 runs all random states from 0 to 24 inclusive
#   RS 0+1+3+7 runs random states 0, 1, 3, and 7
# This file submits an SBATCH job with resources depending on the supplied arguments

# Capture args
MODEL=$1
GROUP=$2
TARGET=$3
TASK=$4
SPLIT=$5
PREPROC=$6
TPL=$7
RS=$8
ISNULL=$9

# Set resources based on model
case "$MODEL" in
    test)           TIME="00:01:00"; CPUS_PER_TASK=2;  MEM_PER_CPU="1G"  ;;
    pls)            TIME="08:00:00"; CPUS_PER_TASK=6;  MEM_PER_CPU="16G" ;;
    ridge-pcr)      TIME="02:00:00"; CPUS_PER_TASK=1;  MEM_PER_CPU="26G" ;;
    ridge)          TIME="08:00:00"; CPUS_PER_TASK=1;  MEM_PER_CPU="22G" ;;
    lasso-pcr)      TIME="02:00:00"; CPUS_PER_TASK=8;  MEM_PER_CPU="4G"  ;;
    lasso)          TIME="24:00:00"; CPUS_PER_TASK=16; MEM_PER_CPU="8G"  ;;
    elasticnet-pcr) TIME="03:00:00"; CPUS_PER_TASK=8;  MEM_PER_CPU="4G"  ;;
    elasticnet)     TIME="24:00:00"; CPUS_PER_TASK=16; MEM_PER_CPU="8G"  ;;
    svr-linear)     TIME="48:00:00"; CPUS_PER_TASK=16; MEM_PER_CPU="10G" ;;
    svr-linear-pcr) TIME="24:00:00"; CPUS_PER_TASK=8;  MEM_PER_CPU="18G" ;;
    linearsvr)      TIME="24:00:00"; CPUS_PER_TASK=16; MEM_PER_CPU="12G" ;;
    linearsvr-pcr)  TIME="08:00:00"; CPUS_PER_TASK=16; MEM_PER_CPU="16G" ;;
    *)
        echo "Error: Unknown model '$MODEL'"
        exit 1
        ;;
esac

# If random state is bounds instead, then run through that list w/ longer time
if [[ "$RS" == *+* || "$RS" == *--* ]]; then
    TIME="168:00:00"
fi

# Submit job
JOB_NAME="${MODEL}_${GROUP}_${TARGET}_${TASK}_${SPLIT}_${PREPROC}_${TPL}_${ISNULL}_${RS}"
OUTPUT_FILE="$CLUSTER_HOME/$(whoami)/analyses/regression_av/_logs/"
mkdir -p "$OUTPUT_FILE"
OUTPUT_FILE+="out_${MODEL}_${GROUP}_${TARGET}_${TASK}_${SPLIT}_${PREPROC}_${TPL}_${ISNULL}_rs${RS}.txt"
sbatch --job-name=$JOB_NAME \
    --output=$OUTPUT_FILE \
    --time=$TIME \
    --cpus-per-task=$CPUS_PER_TASK \
    --mem-per-cpu=$MEM_PER_CPU \
    --wrap="python scheduled_work.py $MODEL $GROUP $TARGET $TASK $SPLIT $PREPROC $TPL $RS $ISNULL"
