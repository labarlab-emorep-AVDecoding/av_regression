# av_regression
This package contains code for the decoding of arousal and valence from fMRI data obtained during emotion inductions.

## Requirements
- Python >= 3.11
- FSL >= 6.0.6.4

Running models on the DCC requires the following global environmental variables:
- `SQL_PASS` to hold the user password for the MySQL database `db_emorep`
- `RSA_LS2` to contain a path to an RSA key for the lab server
- `LS2_IP` to contain the lab server IP address
- `LS2_PLATFORM` to contain the str name of the lab server. Used specifically with `os.environ["LS2_PLATFORM"] in platform.uname().node` to distinguish if the code is being run on the lab server or compute cluster.
- `CLUSTER_HOME` to contain the root path for the cluster home directory. If working on the DCC, set to `/hpc/home`
- `CLUSTER_WORK` to contain the root path for the cluster work directory. If working on the DCC, set to `/work`
- If multiple users are running models on the DCC, `AV_USERS` containing usernames running jobs separated by a comma (ex. "user1,user2") so that jobs can be tracked accurately

For voxel mapping, FSL must be configured and executable in the environment. If FSL is not configured and the code is running on the lab server, the shared installation of FSL v6.0.6.4 will be used instead.

## Workflows
Primary workflows include:
- `wf_all`: Run all of the workflows listed below
- `wf_ratings`: Collect arousal and valence ratings
- `wf_graphing`: Graph figures to examine arousal/valence ratings and model performance
- `wf_map`: Map important voxels from MVPA models
- `wf_manuscript`: Gather files used in the manuscript

### Output
All output will be written to `analyses/regression_av`.
- Ratings will be written to `regression_av/ratings`
- Graphing results will be saved to `regression_av/figures_metrics`
- Mapping results will be written to `regression_av/figures_voxel-mapping`
- Manuscript figures will be gathered in `regression_av/manuscript`

### Setup
For voxel mapping, FSL must be configured and executable in the environment. If FSL is not configured and the code is running on the lab server, the shared installation of FSL v6.0.6.4 will be used instead.

### Usage
The workflow module can be triggered using Python in the terminal:
```
$python
>>> from av_regression.workflows import workflow
>>> workflow.wf_all()
```

### Considerations
`wf_graphing`, `wf_map`, and `wf_manuscript` require models to be completed with corresponding results available in `analyses/regression_av/figures_regression`. Run these workflows after running MVPA models.


## Running MVPA Models
MVPA models must be ran on the DCC. A number of models and settings are supported. Results automatically sync from the DCC to the lab server. Require ratings to have been collected previously via `wf_ratings` (see above).

### Output
Output will be written to `regression_av/analyses/regression_av/figures_regression` on the file server and the DCC (starting with `$CLUSTER_WORK/[your_user]/analyses/regression_av/...`)

### Usage
When running MVPA models on the DCC for the first time, activate the environment, and from resources run `$bash sched_progress.sh`. This will sync all necessary files from the file server to the DCC, such as ratings and existing model results, and identify jobs that need to be run, printing them into its output file, which is saved to `$CLUSTER_HOME/[your_user]/analyses/regression_av/_logs/std_out_err_sched-progress.txt`. From this directory, run `$cat std_out_err_sched-progress.txt` to see the jobs needed.

Schedule jobs by running `$bash schedule_model.sh MODEL GROUP TARGET TASK SPLIT PREPROC TPL RS ISNULL` from the resources directory with arguments filled in. The script `schedule_model.sh` wraps `regress_model.run_regressor`. See `run_regressor` for more details on the arguments. Jobs printed via `sched_progress.sh` already match the format required by `schedule_model.sh`.

Results from scheduled jobs are automatically synced from the DCC to the file server.