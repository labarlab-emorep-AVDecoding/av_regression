"""Runs a model on the DCC within a SLURM job.

Wraps regress_model.run_regressor.
Triggered by schedule_model.sh
"""

import json
import os
import sys
import time
import pandas as pd
from av_regression.resources import read_data, variables, regress_model


print("SLURM Job ID:", os.getenv("SLURM_JOB_ID"))
print(
    f"\tStarting with {variables.cpu_num()} cpus "
    + f"and {os.getenv('SLURM_MEM_PER_CPU')} mem-per-cpu"
)

# Catch arguments
model = sys.argv[1]
group = sys.argv[2]
target = sys.argv[3]
task = sys.argv[4]
split = sys.argv[5]
preproc = sys.argv[6]
tpl = sys.argv[7]
rs = sys.argv[8]
is_null = sys.argv[9].capitalize() == "True"
cfg_t = ["valence", "arousal"] if "av" in target else target
print(
    "\tbash schedule_model.sh "
    + f"{model} {group} {target} {task} {split} {preproc} {tpl} "
    + f"{rs} {sys.argv[9]}"
)

# Get list of random states from rs str
nums = variables.rs_to_set(rs, return_list=True)
if len(nums) > 1:
    df_headstart = read_data.get_betas(group, task, 1, preproc, tpl)
else:
    df_headstart = pd.DataFrame()


# Initialize the runtime report path
met_path = variables.figures_regression(
    variables.get_config(
        model, group, cfg_t, task, 1, split, preproc, tpl, nums[0], is_null
    ),
    "metrics",
    filetype="csv",
)
report_path = os.path.join(
    variables.fig_regression_dir(
        model, group, target, task, split, preproc, tpl
    ),
    "_report",
    f"report_{sys.argv[9]}_{sys.argv[8]}.txt",
)
os.makedirs(os.path.dirname(report_path), exist_ok=True)

# Find which metrics are on file server
with open(variables.get_mets_json_path(), "r") as f:
    json_load = json.load(f)
file_server_mets = {tuple(json.loads(k)): set(v) for k, v in json_load.items()}

# Now, run each random state
sync = variables.SyncResults()
for rs in nums:
    # Check if it has completed already (metrics on DCC or file server)
    cfg = variables.get_config(
        model, group, cfg_t, task, 1, split, preproc, tpl, rs, is_null
    )
    metrics_path = variables.figures_regression(cfg, "metrics", filetype="csv")
    mets_key = (model, group, target, task, split, preproc, tpl, is_null)
    if os.path.exists(metrics_path) or (
        mets_key in file_server_mets
        and os.path.basename(metrics_path) in file_server_mets[mets_key]
    ):
        print(f"Model random_state={rs} already completed!")
        continue

    # Run the model
    t0 = time.time()
    regress_model.run_regressor(
        model=model,
        group=group,
        target=target,
        task=task,
        preproc=preproc,
        tpl=tpl,
        split=split,
        random_state=rs,
        is_null=is_null,
        df_headstart=df_headstart,
    )
    t_fin = (time.time() - t0) / 60
    print(f"Completed in {round(t_fin, 2)} minutes!")

    # Write random state and runtime to report
    with open(report_path, "a") as f:
        f.write(f"{rs},{round(t_fin, 2)}\n")

    # Sync this report
    sync.rsync_single(report_path)
