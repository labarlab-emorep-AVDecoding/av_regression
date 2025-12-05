"""Identify models to be run and track progress.

To be run on the DCC.

estimate_runtimes : Estimate runtime of remaining null permutations using
reports files
jobs_expected_finish : Returns a df of DCC jobs with their expected completion
time
find_jobs : Finds jobs that need to be run.

"""

from collections import defaultdict
from datetime import datetime, timedelta
import os
import glob
import time
import numpy as np
import pandas as pd
from typing import Tuple
from av_regression.resources import variables


def estimate_runtimes(searches_count: dict[str, int]) -> pd.DataFrame:
    """Estimate runtime of remaining null permutations using reports files."""

    # Specify some variables to start
    resources = variables.get_resources()
    rs_req = {
        "labels": len(variables.get_rs(null=False)),
        "null": len(variables.get_rs(null=True)),
    }
    results = []
    for args in variables.get_cfg_to_run():
        # Get these model args
        m, g, tg, t, s, p, tpl, is_null = (
            args[k] for k in ("m", "g", "tg", "t", "s", "p", "tpl", "is_null")
        )

        # Find number of completed searches to find how many are needed
        n_searches_completed = searches_count[
            (m, g, tg, t, s, p, tpl, is_null)
        ]
        rs_num = rs_req["null"] if is_null else rs_req["labels"]
        n_reps_needed = round(rs_num - n_searches_completed / 5, 1)
        if n_reps_needed == 0:
            n_reps_needed = np.nan

        # Get cpus and memory from resources
        cpus, mem_per_cpu = resources[m].values()
        mem_per_job = cpus * mem_per_cpu
        n_parallel_jobs = min(
            int(np.floor(1460 / mem_per_job)), int(np.floor(390 / cpus))
        )

        # Prep output
        this_model = {
            "model": m,
            "group": g,
            "target": tg,
            "task": t,
            "split": s,
            "preproc": p,
            "tpl": tpl,
            "is_null": is_null,
            "reps_needed": n_reps_needed,
            "n_reports": np.nan,
            "n_parallel (per user)": n_parallel_jobs,
            "runtime_per_rep (min)": np.nan,
            "runtime_total (parallel) (hrs)": np.nan,
            "reps_per_7day": np.nan,
            "runtime_core-hours": np.nan,
            "runtime_gb-hours": np.nan,
        }

        # Find all reports
        paths = glob.glob(
            os.path.join(
                variables.fig_regression_dir(m, g, tg, t, s, p, tpl),
                "_report",
                f"report_{str(is_null).lower()}_*.txt",
            )
        )
        if not paths:
            results.append(this_model)
            continue

        # Read reports
        df_reports = pd.concat(
            [pd.read_csv(x, header=None, names=["rs", "rt"]) for x in paths]
        )
        this_model["n_reports"] = len(df_reports)
        if len(df_reports) < 25:
            results.append(this_model)
            continue

        # Estimate runtime to complete the permutations of this model
        rt_rep = df_reports["rt"].median()  # minutes
        rt_tot = n_reps_needed * rt_rep  # minutes
        rt_parallel = rt_tot / 60 / n_parallel_jobs  # hrs
        this_model["runtime_per_rep (min)"] = round(rt_rep, 2)
        this_model["runtime_total (parallel) (hrs)"] = round(rt_parallel, 2)
        this_model["reps_per_7day"] = int(7 * 24 * 60 / rt_rep)
        this_model["runtime_core-hours"] = cpus * rt_rep / 60
        this_model["runtime_gb-hours"] = mem_per_job * rt_rep / 60
        results.append(this_model)

    # Create and organize the df
    df = pd.DataFrame(results)
    df.set_index(
        keys=[
            "model",
            "group",
            "target",
            "task",
            "split",
            "preproc",
            "tpl",
            "is_null",
        ],
        inplace=True,
    )
    df = df.dropna(subset="n_reports")  # no helpful info in these rows

    # Print out the best-case time to complete permutations
    t_all = df["runtime_total (parallel) (hrs)"].sum()
    print(
        "Best case total runtime for remaining permutations: "
        + f"{round(t_all, 2)} hours or {round(t_all / 24, 2)} days"
    )

    # Save and return
    df.to_csv(variables.get_runtime_paths("runtime"))
    return df


def jobs_expected_finish(
    df_rt: pd.DataFrame, searches_set: set
) -> pd.DataFrame:
    """Returns a df of DCC jobs with their expected completion time."""

    def get_job_time(jt_str: str) -> timedelta:
        """Parses job time from the job time str."""
        # Parse if minutes:seconds
        jt_split = jt_str.split(":")
        if len(jt_split) == 2:
            minutes, seconds = map(int, jt_split)
            return timedelta(minutes=minutes, seconds=seconds)
        elif len(jt_split) > 3:
            raise ValueError("Job time in unknown format")

        # Parse if hours:minutes:seconds
        if "-" not in jt_split[0]:
            hours, minutes, seconds = map(int, jt_split)
            return timedelta(hours=hours, minutes=minutes, seconds=seconds)

        # Parse if days:hours:minutes:seconds
        jt_split2 = jt_split[0].split("-")
        minutes, seconds = map(int, jt_split[1:])
        days, hours = map(int, jt_split2)
        return timedelta(
            days=days, hours=hours, minutes=minutes, seconds=seconds
        )

    def get_reps(
        rs: str,
        m: str,
        g: str,
        tg: str,
        t: str,
        s: str,
        p: str,
        tpl: str,
        is_null: bool,
        searches_set: set,
    ) -> Tuple[int, datetime | None]:
        """Get the reps remaining for this job from the rs str."""
        # Find assigned rs folds completed already
        rs_assigned = variables.rs_to_set(rs, return_list=True)
        cfg = variables.get_config(
            m, g, tg, t, 1, s, p, tpl, rs_assigned[0], is_null
        )
        n_searches = 0
        rflag = "ridge" in m or "svr" in m or m == "pls"  # if param reduction
        ts_recent = datetime.now() - timedelta(days=1)  # track most recent ts
        for rs_val in rs_assigned:
            cfg["rs"] = rs_val
            for n in range(5):
                p = variables.figures_regression(
                    cfg, "df-search", fold_idx=n, filetype="csv"
                )
                paths = [p.removesuffix(".csv") + "x.csv", p] if rflag else [p]
                for x in paths:
                    if os.path.exists(x):
                        n_searches += 1
                        ts = datetime.fromtimestamp(os.stat(x).st_ctime)
                        if ts > ts_recent:
                            ts_recent = ts  # if this ts is more recent
                        break
                    elif os.path.basename(x) in searches_set:
                        # If it isn't on the DCC, it could be on file server
                        n_searches += 1

        # Calculate how many rs remaining (5 folds per rs)
        n_rs_to_complete = round(len(rs_assigned) - n_searches / 5, 1)

        # If the job's RS range includes already completed RS, then
        #   searches could be produced by other jobs
        # So only use this search if ts is within a few hours to now
        #   Requires that multiple jobs aren't currently running the same RS...
        if datetime.now() - ts_recent > timedelta(hours=6):
            ts_recent = None

        return n_rs_to_complete, ts_recent

    # Read in the running jobs with user attached
    running_jobs = variables.find_running_jobs(job_only=False, keep_user=True)
    df_list = []
    for user, jobs in running_jobs.items():
        jobs = [x for x in jobs if x != "progress"]
        if not jobs:
            continue
        df_temp = pd.DataFrame(jobs)
        df_temp["user"] = user
        df_list.append(df_temp)

    # End if no jobs
    if not df_list:
        return pd.DataFrame()

    # Modify existing columns
    df_jobs = pd.concat(df_list)
    df_jobs.reset_index(drop=True, inplace=True)
    orig_cols = [
        "model",
        "group",
        "target",
        "task",
        "split",
        "preproc",
        "tpl",
        "is_null",
        "rs",
        "job_time",
        "job_id",
    ]
    df_jobs[orig_cols] = (
        df_jobs[0].str.replace(" ", "_").str.split("_", expand=True)
    )
    df_jobs = df_jobs[orig_cols + ["user"]]

    # Calculate expected runtime for each job
    new_cols = [
        "cpu",
        "mem",
        "rs_remaining",
        "min_per_rep",
        "job_reps",
        "job_per_rep",
        "job_factor",
        "job_recent_rep",
        "job_rep_range",
        "expect_fin_hrs",
        "expect_fin_time",
        "expect_to_complete",
        "expect_tot_hrs",
    ]
    out = {x: [np.nan] * len(df_jobs) for x in new_cols}
    resources = variables.get_resources()
    for idx, row in df_jobs.iterrows():
        # Get values from this row
        m, g, tg, t, s, p, tpl, is_null, rs, jt, _ = row[orig_cols]
        is_null = bool(is_null)
        jt = get_job_time(jt)  # make it a timedelta object
        cpus, mem_per_cpu = resources[m].values()
        out["cpu"][idx] = cpus
        out["mem"][idx] = cpus * mem_per_cpu

        # Find this job's report
        report_path = os.path.join(
            variables.fig_regression_dir(m, g, tg, t, s, p, tpl),
            "_report",
            f"report_{str(is_null).lower()}_{rs}.txt",
        )
        df_job = (
            pd.read_csv(report_path, header=None, names=["rs", "runtime"])
            if os.path.exists(report_path)
            else pd.DataFrame()
        )
        out["job_reps"][idx] = len(df_job)

        # Get expected runtime from runtime df
        key = (m, g, tg, t, s, p, tpl, is_null)
        rt_rep = (
            df_rt.loc[key]["runtime_per_rep (min)"]
            if key in df_rt.index
            else np.nan
        )
        out["min_per_rep"][idx] = round(rt_rep, 2)
        rt_job_rep = df_job["runtime"].median() if len(df_job) > 0 else np.nan

        # Compare assigned rs with completed rs and get a recent timestamp
        n_rs_left, t_recent = get_reps(
            rs, m, g, tg, t, s, p, tpl, is_null, searches_set
        )
        out["rs_remaining"][idx] = n_rs_left

        # Get metrics from the job's report if there are any
        if np.isnan(rt_rep) and np.isnan(rt_job_rep):
            continue  # done if no runtimes to estimate with
        if not df_job.empty:
            out["job_per_rep"][idx] = round(rt_job_rep, 2)
            out["job_factor"][idx] = round(rt_rep / rt_job_rep, 2)
            out["job_recent_rep"][idx] = df_job.iloc[-1]["runtime"]
            out["job_rep_range"][
                idx
            ] = f"{df_job['runtime'].min()} to {df_job['runtime'].max()}"

        # Get current running job time
        jt_left = timedelta(days=7) - jt
        t_done = datetime.now() + jt_left
        if not t_recent:
            t_recent = datetime.now() - jt  # If no folds yet, use job start

        # Estimate runtime, balancing expected expected rt and this job's rt
        rep_time = np.nanmean([rt_job_rep, rt_rep]) * n_rs_left
        td_to_fin = timedelta(seconds=int(rep_time * 60))
        t_fin = t_recent + td_to_fin
        out["expect_to_complete"][idx] = t_fin < t_done
        out["expect_tot_hrs"][idx] = round(
            (t_fin - (datetime.now() - jt)).total_seconds() / 3600, 2
        )

        # Stop here if the job is only queued
        if jt.total_seconds() == 0:
            continue

        # Estimate hours to completion and time of completion
        if t_fin < t_done:
            fin_hrs = (t_fin - datetime.now()).total_seconds() / 3600
            out["expect_fin_hrs"][idx] = round(fin_hrs, 2)
            out["expect_fin_time"][idx] = t_fin.strftime("%m/%d %H:%M")
        else:
            # If it won't complete, cap to job 7 days
            hrs_left = jt_left.total_seconds() / 3600
            out["expect_fin_hrs"][idx] = round(hrs_left, 2)
            out["expect_fin_time"][idx] = t_done.strftime("%m/%d %H:%M")

    # Add these columns and sort
    df_jobs = df_jobs.assign(**out)
    df_jobs.sort_values(by=["expect_fin_hrs", "expect_tot_hrs"], inplace=True)
    df_jobs = df_jobs.reset_index(drop=True)

    # Save and return
    df_jobs.to_csv(variables.get_runtime_paths("jobs"))
    return df_jobs


def find_jobs(
    rs_expected: set,
    m: str,
    g: str,
    tg: str,
    t: str,
    s: str,
    p: str,
    tpl: str,
    is_null: bool,
    mets: set,
    all_jobs: list,
    df_runtime: pd.DataFrame,
) -> set:
    """Finds jobs that need to be run."""

    # Get the rs completed already from metrics csv's on file server
    null_str = str(is_null).lower()
    settings = [m, g, tg, t, s, p, tpl, null_str]
    rs_complete_mets = {int(x.split("rs")[-1].split(".csv")[0]) for x in mets}

    # Look at RS covered by jobs currently running
    rs_jobs = set()
    for job in all_jobs:
        # Verify this job has the desired settings
        job_settings = job.split("_")
        if not all(a == b for a, b in zip(settings, job_settings[:-1])):
            continue
        pass

        # Get the random states it's running
        rs_str = job_settings[-1]
        these_rs = variables.rs_to_set(rs_str, return_list=False)
        rs_jobs.update(these_rs)

    # Also delete logs for jobs no longer running
    log_paths = glob.glob(
        os.path.join(
            f"{os.environ['CLUSTER_HOME']}/{os.environ['USER']}/"
            + "analyses/regression_av",
            "_logs",
            f"out_{m}_{g}_{tg}_{t}_{s}_{p}_{tpl}_{null_str}_*.txt",
        )
    )
    for log in log_paths:
        name = os.path.basename(
            log.replace("out_", "").replace(".txt", "").replace("_rs", "_")
        )
        if name not in all_jobs:
            os.remove(log)

    # And finally get the rs still needed
    rs_complete = rs_complete_mets | rs_jobs
    rs_needed = rs_expected - rs_complete

    # Print jobs using bounds
    bounds_len = _get_bounds_length(
        m, g, tg, t, s, p, tpl, is_null, df_runtime
    )
    ranges = []
    for x in sorted(rs_needed):
        ranges.append(str(x))
        if len(ranges) == bounds_len:
            rs_bound = (
                ranges[0] + "--" + ranges[-1]
                if int(ranges[-1]) - int(ranges[0]) + 1 == len(ranges)
                else "+".join(ranges)
            )
            print(
                f"bash schedule_model.sh {m} {g} {tg} "
                + f"{t} {s} {p} {tpl} {rs_bound} {null_str}"
            )
            ranges = []
    if len(ranges) == 1:
        print(
            f"bash schedule_model.sh {m} {g} {tg} "
            + f"{t} {s} {p} {tpl} {ranges[0]} {null_str}"
        )
    elif len(ranges) > 1:
        rs_bound = (
            ranges[0] + "--" + ranges[-1]
            if int(ranges[-1]) - int(ranges[0]) + 1 == len(ranges)
            else "+".join(ranges)
        )
        print(
            f"bash schedule_model.sh {m} {g} {tg} "
            + f"{t} {s} {p} {tpl} {rs_bound} {null_str}"
        )

    # Space out sections
    if len(rs_needed) > 0:
        print()

    return rs_needed


def _default_bounds_length(m: str) -> int:
    """Return the default number of reps to assign per job."""

    if m == "elasticnet-pcr":
        return 75
    elif m == "lasso-pcr":
        return 300
    elif m == "ridge":
        return 50
    elif m == "pls":
        return 100
    elif "svr" in m:
        return 10
    return 25


def _get_bounds_length(
    m: str,
    g: str,
    tg: str,
    t: str,
    s: str,
    p: str,
    tpl: str,
    is_null: bool,
    df_runtime: pd.DataFrame,
) -> int:
    """Return the number of reps to assign per job.

    Dynamically calculates the adequate number of reps to submit per job
    using runtime reports, if available.
    Uses df_runtime from estimate_runtimes().
    """

    key = (m, g, tg, t, s, p, tpl, is_null)
    if key not in df_runtime.index:
        return _default_bounds_length(m)
    rt = df_runtime.loc[key]["runtime_per_rep (min)"]
    if np.isnan(rt):
        return _default_bounds_length(m)
    return int(7 * 24 * 60 * 0.6 / rt)


def clean_dcc(
    mets_dict: dict,
    searches_set: set,
    searches_to_sync: set,
    all_jobs: list,
):
    """Cleans files from the DCC work directory."""

    # Find metrics and searches for running jobs
    running_cfg = defaultdict(set)
    for job in all_jobs:
        m, g, tg, t, s, p, tpl, is_null, rs = job.split("_")
        is_null = is_null == "true"
        rs_set = variables.rs_to_set(rs)
        running_cfg[(m, g, tg, t, s, p, tpl, is_null)].update(rs_set)

    # Clean metrics
    print("Cleaning DCC metrics...")
    t0 = time.time()
    base = os.path.join(variables.figures_regression(), "figures_*", "*")
    dcc_mets = glob.glob(
        os.path.join(base, "null_metrics", "rs_????-????", "*.csv")
    )
    dcc_mets += glob.glob(os.path.join(base, "metrics", "*.csv"))
    for x in dcc_mets:
        # Don't delete if these metrics aren't on file server or running now
        m, g, tg, t, s, p, tpl, is_null, rs, _ = variables.get_cfg_from_file(x)
        key = (m, g, tg, t, s, p, tpl, is_null)
        if key not in mets_dict:
            continue
        if os.path.basename(x) not in mets_dict[key]:
            continue
        if key in running_cfg and rs in running_cfg[key]:
            continue
        # print(f"\tCleaned: {os.path.basename(x)}")
        os.remove(x)
    print(f"\tCleaned DCC metrics in {round(time.time() - t0, 2)} seconds!")

    # Clean searches
    print("Cleaning DCC searches...")
    t0 = time.time()
    searches_sync_bn = {os.path.basename(x) for x in searches_to_sync}
    dcc_searches = glob.glob(
        os.path.join(base, "null_df-search", "rs_????-????", "*.csv")
    )
    dcc_searches += glob.glob(os.path.join(base, "df-search", "*.csv"))
    for x in dcc_searches:
        # Don't delete if
        #   - It is currently running
        #   - It was synced
        #   - It is not on file server
        m, g, tg, t, s, p, tpl, is_null, rs, _ = variables.get_cfg_from_file(x)
        key = (m, g, tg, t, s, p, tpl, is_null)
        if key in running_cfg and rs in running_cfg[key]:
            continue
        this_file = os.path.basename(x)
        if this_file in searches_sync_bn:
            continue
        if this_file not in searches_set:
            continue
        # print(f"\tCleaned: {this_file}")
        os.remove(x)
    print(f"\tCleaned DCC searches in {round(time.time() - t0, 2)} seconds!")


if __name__ == "__main__":
    print("bash sched_progress.sh")
    # Sync files...
    sync = variables.SyncResults()
    if not os.path.exists(variables.ratings_path("block")):
        print("Syncing file server ratings...")
        _, _ = sync.rsync_file_server_ratings()  # sync AV ratings if needed
        print("\tSynced file server ratings!")

    # Sync reports DCC to file server and vice versa
    print("Syncing file server reports!")
    t0 = time.time()
    _, _ = sync.rsync_file_server_reports()  # sync reports
    print(f"\tSynced file server reports in {round(time.time() - t0, 2)} sec!")
    print("Syncing DCC reports...")
    t0 = time.time()
    _, _ = sync.rsync_reports()
    print(f"\tSynced DCC reports in {round(time.time() - t0, 2)} sec!")

    # Sync DCC results
    print("Syncing all results...")
    t0 = time.time()
    _, _ = sync.rsync_results()
    print(f"\tSynced results in {round(time.time() - t0, 2)} sec!")

    # Find searches on file server
    print("Finding file server searches...")
    t0 = time.time()
    searches_dict_rs = sync.list_file_server_searches()
    print(
        f"\tIdentified file server searches in {round(time.time() - t0, 2)} "
        + "sec!"
    )

    # Originally listed with RS, but reformat w/ count
    searches_count = defaultdict(int)
    for (
        m,
        g,
        tg,
        t,
        s,
        p,
        tpl,
        is_null,
        _,
    ), values in searches_dict_rs.items():
        searches_count[(m, g, tg, t, s, p, tpl, is_null)] += len(values)
    searches_set = {
        os.path.basename(x) for _, v in searches_dict_rs.items() for x in v
    }

    # Write out runtime estimate dataframes
    df_runtime = estimate_runtimes(searches_count)
    _ = jobs_expected_finish(df_runtime, searches_set)

    # Find jobs to complete (and also any searches to sync)
    print("Finding jobs to queue...\n")
    t0 = time.time()
    rs_labels = set(variables.get_rs(null=False))
    rs_nulls = set(variables.get_rs(null=True))
    all_jobs = variables.find_running_jobs(job_only=True, keep_user=False)
    all_jobs = [x for x in all_jobs if x != "progress"]  # exclude this job
    mets_dict = sync.list_file_server_metrics()
    searches_to_sync = set()
    for args in variables.get_cfg_to_run():
        # Find jobs to run
        m, g, tg, t, s, p, tpl, is_null = (
            args[k] for k in ("m", "g", "tg", "t", "s", "p", "tpl", "is_null")
        )
        rs_set = rs_nulls if is_null else rs_labels
        rs_needed = find_jobs(
            rs_set,
            m,
            g,
            tg,
            t,
            s,
            p,
            tpl,
            is_null,
            mets=mets_dict[(m, g, tg, t, s, p, tpl, is_null)],
            all_jobs=all_jobs,
            df_runtime=df_runtime,
        )

        # Find searches to sync from file server
        # Any searches needed for incomplete jobs
        for x in rs_needed:
            key = (m, g, tg, t, s, p, tpl, is_null, x)
            vals = searches_dict_rs.get(key)
            if vals:
                searches_to_sync.update(vals)
        # Sync any searches used for params
        if not ("pls" in m or "svr" in m or "ridge" in m):
            continue
        rs_params = (
            np.arange(0, variables.get_nsearches(m))
            if is_null
            else variables.get_rs(null=False)
        )
        for x in rs_params:
            key = (m, g, tg, t, s, p, tpl, is_null, x)
            vals = searches_dict_rs.get(key)
            if vals:
                searches_to_sync.update(vals)

    print(f"\tFound jobs to queue in {round(time.time() - t0, 2)} sec!")

    # Also sync runtime estimation files from the DCC to file server
    print("Syncing running jobs...")
    t0 = time.time()
    other_paths = [
        variables.get_runtime_paths("runtime"),
        variables.get_runtime_paths("jobs"),
    ]
    _, _ = sync.rsync_running_jobs(other_paths)
    print(f"\tSynced running jobs in {round(time.time() - t0, 2)} sec!")

    # Sync file server searches
    print("Syncing necessary file server searches to DCC...")
    t0 = time.time()
    _, _ = sync.rsync_file_server_searches(searches_to_sync)
    print(
        f"\tSynced file server searches in {round(time.time() - t0, 2)} sec!"
    )

    print("Successfully synced between the DCC and file server!")

    # And lastly clean DCC files
    clean_dcc(mets_dict, searches_set, searches_to_sync, all_jobs)
