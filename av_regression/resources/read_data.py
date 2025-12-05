"""Methods to read data

get_ratings : Returns a df of ratings.
filter_ratings : Filters the supplied ratings df to a specified task.
collect_ratings : Collect individual, group, and block arousal/valence ratings.
get_betas : Read beta weights and attach arousal/valence values.
"""

from multiprocessing import Pool
import os
import glob
import time
from typing import Tuple
import numpy as np
import pandas as pd
from av_regression.resources import sql_database
from av_regression.resources import variables


def get_ratings(level: str, group: str = "", task: str = "combined"):
    """Returns a df of ratings, such as block, stimulus indiv, or
    stimulus group."""

    # Although reading ratings from SQL would be efficient and organized,
    #   the csv is used to save the edit time

    # Get the ratings
    path = variables.ratings_path(level, group)
    if not os.path.exists(path):
        if variables.running_dcc():
            # If on the DCC, sync if the ratings don't exist
            _, _ = variables.SyncResults.rsync_file_server_ratings()
            print("Ratings synced to the DCC!")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Ratings for {level} {group} not found.")
    df = pd.read_csv(path, index_col=0, header=0)

    # Filter by task if needed
    if task.lower() != "combined":
        df = filter_ratings(df, level, task)

    return df


def filter_ratings(
    df_all: pd.DataFrame, level: str, task: str
) -> pd.DataFrame:
    """Filters the supplied ratings df to a specified task."""

    # Get values for filtering
    task = task.lower()
    check_col = "stimulus_id" if level == "stimulus" else "task"
    check_val = ".txt" if level == "stimulus" else "scenarios"

    # Filter depending on the task
    if task == "movies":
        return df_all[~df_all[check_col].str.contains(check_val)]
    elif task == "scenarios":
        return df_all[df_all[check_col].str.contains(check_val)]
    elif task == "combined":
        return df_all
    else:
        raise ValueError("task incorrectly specified.")


def collect_ratings():
    """Collect individual, group, and block arousal/valence ratings.

    'ratings_block.csv' is most important and contains the arousal/valence
    targets used in regression.

    Creates 3 .csv files:
    - ratings_stimulus_individual.csv
        - Every individual stimulus AV rating.
        - Identifier columns include subject and stimulus.
        - Data columns include arousal and valence scores.
    - ratings_stimulus_group.csv
        - Aggregated AV ratings for each stimulus. Created using individual
        stimuli ratings.
        - Identifier column is the stimulus.
        - Data columns include arousal and valence scores, supplied as mean,
        median, stdev, and count.
    - ratings_block.csv
        - AV ratings for each block. Creeated using group and individual
        stimuli ratings. Blocks are 5 sequential stimuli of the same emotion
        category. There are 3-4 blocks per run and 8 task runs per session.
        Arousal and valence scores for each block are the mean of the AV
        ratings for the 5 stimuli.
        - Identifier columns include subject, session, task, run, and block.
        - Data columns include three versions of arousal and valence scores:
        1. 'group' being the average of the group mean of each stimulus.
        2. 'indiv' being the average of this subject's ratings for this
        stimulus.
        3. 'mixed' being the 'indiv' but with missing ratings filled with
        the group average.
        - Other columns include stimulus ID's, the 5 scores composing each
        version, and the number of individual ratings for each block.

    """

    # First, get participant ratings for each stimulus
    df_indiv = _generate_ratings_individual()

    # Second, average the individual ratings
    df_group = _generate_ratings_group(df_indiv)

    # Third, get AV for each block by referencing event files
    _generate_block_ratings(df_group, df_indiv)


def _generate_ratings_individual() -> pd.DataFrame:
    """Collect all individual AV ratings."""

    # Read in the original surveys
    survey_paths = variables.original_survey_paths()
    if not all(os.path.exists(path) for path in survey_paths):
        raise FileNotFoundError("Survey paths not found.")
    df_day2 = pd.read_csv(survey_paths[0])
    df_day3 = pd.read_csv(survey_paths[1])
    df_ratings = pd.concat([df_day2, df_day3], ignore_index=True)

    # Adjust the format
    df_ratings = df_ratings.pivot(
        index=["study_id", "type", "emotion", "stimulus"],
        columns="prompt",
        values="response",
    )
    df_ratings.columns = df_ratings.columns.str.lower() + "_response"
    df_ratings = df_ratings.reset_index()

    # Add stimulus_id column
    df_ratings["stimulus_id"] = np.where(
        df_ratings["type"] == "Scenarios",
        df_ratings["emotion"] + "_" + df_ratings["stimulus"] + ".txt",
        df_ratings["emotion"] + "_" + df_ratings["stimulus"],
    )

    # Make sure they're integers
    df_ratings["arousal_response"] = df_ratings["arousal_response"].astype(int)
    df_ratings["valence_response"] = df_ratings["valence_response"].astype(int)

    # Remove unneccessary columns
    df_ratings = df_ratings[
        ["study_id", "stimulus_id", "arousal_response", "valence_response"]
    ]

    # Save the df and return
    df_ratings.to_csv(variables.ratings_path("stimulus", "indiv"))
    print("Individual stimulus ratings have been saved to file server!")
    return df_ratings


def _generate_ratings_group(df_individual: pd.DataFrame) -> pd.DataFrame:
    """Collect all group AV ratings."""

    # Get group values
    df_mid = df_individual.groupby("stimulus_id")
    df_group = pd.DataFrame(
        {
            "arousal_mean": df_mid["arousal_response"].mean(),
            "arousal_median": df_mid["arousal_response"].median(),
            "arousal_stdev": df_mid["arousal_response"].std(),
            "arousal_count": df_mid["arousal_response"].count(),
            "valence_mean": df_mid["valence_response"].mean(),
            "valence_median": df_mid["valence_response"].median(),
            "valence_stdev": df_mid["valence_response"].std(),
            "valence_count": df_mid["valence_response"].count(),
        }
    ).reset_index()

    # Save the df
    df_group.to_csv(variables.ratings_path("stimulus", "group"))
    print("Group stimulus ratings have been saved to file server!")
    _stimulus_ratings_to_sql(df_group)
    print("Group stimulus ratings have been saved to SQL!")
    return df_group


def _generate_block_ratings(df_group: pd.DataFrame, df_indiv: pd.DataFrame):
    """Generate arousal/valence ratings for task blocks."""

    # Get event paths
    rawdata_path = variables.rawdata_path()
    event_paths = glob.glob(
        os.path.join(rawdata_path, "sub-*", "ses-*", "func", "*.tsv")
    )

    # Convert df_indiv and df_group to dicts for fast lookup
    # Could also use df.loc w/ indicies...
    group_dict = df_group.set_index("stimulus_id").to_dict(orient="index")
    indiv_dict = df_indiv.set_index(["study_id", "stimulus_id"]).to_dict(
        orient="index"
    )

    # Now, get a df for each path
    df = pd.DataFrame()
    for event_path in event_paths:
        df_run = _collect_run_ratings(event_path, group_dict, indiv_dict)
        df = pd.concat([df, df_run], ignore_index=True)

    # Also add group median
    df["arousal_group-median"] = df["stimuli_list"].apply(
        lambda x: np.mean([group_dict[k]["arousal_median"] for k in x])
    )
    df["valence_group-median"] = df["stimuli_list"].apply(
        lambda x: np.mean([group_dict[k]["valence_median"] for k in x])
    )

    # Drop list columns, unless debugging...
    df.drop(["arousal_list_group", "valence_list_group"], axis=1, inplace=True)

    # Save this df to a csv
    df.to_csv(variables.ratings_path("block"))
    print("Block ratings have been saved to file server!")

    # Additionally, save to SQL
    _block_ratings_to_sql(df)
    print("Block ratings have been saved to SQL!")


def _collect_run_ratings(
    event_path: str | os.PathLike, group_dict: dict, indiv_dict: dict
) -> pd.DataFrame:
    """Collect arousal/valence ratings for the blocks of this run."""

    # This could probably be simplified, ex. just get list of stimuli and then
    # lambda the entire df using mean of vals retrieved from indexed df's

    # Read the events tsv file and get the stimuli
    df_event = pd.read_table(event_path)
    df_event = df_event[
        df_event["trial_type"].isin(["movie", "scenario", "emotion"])
    ]
    run_stimuli = df_event["stim_info"]

    # Get info about the run
    subj, sess, task, run = _get_run_info(event_path)

    # Initialize dict for this block and list for these blocks
    block = _get_empty_block(subj, sess, task, run)
    df_blocks = []

    # Gather the events and reference the desired score
    for event in run_stimuli:
        # Check if it's within a block, or the end of the block
        if event != "select_emotion":
            # Save this for later
            stim = event
            block["stimuli_list"].append(stim)

            # Get the group mean value
            a_val = group_dict[stim]["arousal_mean"]
            v_val = group_dict[stim]["valence_mean"]
            block["arousal_list_group"].append(a_val)
            block["valence_list_group"].append(v_val)

            # Get the individual rating if it exists
            key = (subj, stim)
            a_val, v_val = np.nan, np.nan
            if key in indiv_dict:
                a_val = indiv_dict[key]["arousal_response"]
                v_val = indiv_dict[key]["valence_response"]
                block["indiv_count"] += 1
            block["arousal_list_indiv"].append(a_val)
            block["valence_list_indiv"].append(v_val)
        else:
            # End of the block, so calculate AV for both arousal and valence
            for x in ["arousal", "valence"]:
                glist = block[f"{x}_list_group"]
                ilist = block[f"{x}_list_indiv"]
                block[f"{x}_group"] = np.mean(glist)  # take the mean
                block[f"{x}_mixed"] = block[f"{x}_group"]  # default to group
                if block["indiv_count"] > 0:
                    mix = [
                        group if np.isnan(indiv) else indiv
                        for group, indiv in zip(glist, ilist)
                    ]
                    block[f"{x}_mixed"] = np.mean(mix)
                    block[f"{x}_indiv"] = np.nanmean(ilist)

            # Final info and then combine with df_run
            block["block"] = stim.split("_")[0]
            df_blocks.append(pd.DataFrame([block]))
            block = _get_empty_block(subj, sess, task, run)

    return pd.concat(df_blocks, ignore_index=True)


def _get_run_info(event_path: str | os.PathLike) -> Tuple[str, str, str, str]:
    """Gets info about a run from the supplied event path."""

    path_split = os.path.basename(event_path).split("_")
    subj = path_split[0].split("-")[-1]
    sess = path_split[1].split("-")[-1]
    task = path_split[2].split("-")[-1]
    run = path_split[3][-1]

    return subj, sess, task, run


def _get_empty_block(subj: str, sess: str, task: str, run: str) -> dict:
    """Returns a dict to prepare for the block ratings dataframe."""

    return {
        "study_id": subj,
        "session": sess,
        "task": task,
        "run": run,
        "block": "",
        "arousal_group": -1,
        "valence_group": -1,
        "arousal_mixed": -1,
        "valence_mixed": -1,
        "arousal_indiv": np.nan,
        "valence_indiv": np.nan,
        "arousal_group-median": -1,
        "valence_group-median": -1,
        "stimuli_list": [],
        "arousal_list_group": [],
        "valence_list_group": [],
        "arousal_list_indiv": [],
        "valence_list_indiv": [],
        "indiv_count": 0,
    }


def _stimulus_ratings_to_sql(df: pd.DataFrame):
    """Writes average stimulus ratings to SQL.

    The columns are task_id, emo_id, num_stim, arousal, valence.
    """

    # Breakdown stimulus_id
    df["emotion"] = df.apply(
        lambda row: row["stimulus_id"].split("_")[0], axis=1
    )
    df["task"] = df.apply(
        lambda row: "scenarios" if ".txt" in row["stimulus_id"] else "movies",
        axis=1,
    )
    df["num_stim"] = df.apply(
        lambda row: int(row["stimulus_id"].split("_")[-1].split(".")[0]),
        axis=1,
    )
    df = df.rename(
        columns={"arousal_mean": "arousal", "valence_mean": "valence"}
    )

    # Open a connection to use
    db_con = sql_database.DbConnect()

    # Adjust to SQL IDs using ref
    ref = _load_sql_references(name_to_id=True, db_con=db_con)
    df["task_id"] = df["task"].map(ref["task"])
    df["emo_id"] = df["emotion"].map(ref["emo"])

    # Trim columns
    cols = ["task_id", "emo_id", "num_stim", "arousal", "valence"]
    df = df[cols]

    # Round the ratings to 6 decimals
    df["arousal"] = df["arousal"].round(6)
    df["valence"] = df["valence"].round(6)

    # Insert into SQL
    sql_cmd = (
        f"insert ignore into {variables.sql_stimulus_ratings()}"
        + f"({', '.join(cols)}) "
        + "values (%s, %s, %s, %s, %s)"
    )
    tbl_input = list(df.itertuples(index=False, name=None))
    db_con.exec_many(sql_cmd, tbl_input)

    # And close connection
    db_con.close_con()


def _block_ratings_to_sql(df: pd.DataFrame):
    """Writes block ratings to SQL.

    The columns are subj_id, task_id, num_block, emo_id, group_id,
    arousal_block, valence_block. The group_id column codes for
    the rating group: 1 for group, 2 for mixed, 3 for individual.
    """

    # Open a connection to use
    db_con = sql_database.DbConnect()

    # Adjust to SQL IDs using ref
    ref = _load_sql_references(name_to_id=True, db_con=db_con)
    df["subj_id"] = df["study_id"].map(ref["subj"])
    df["task_id"] = df["task"].map(ref["task"])
    df["num_block"] = np.where(df["run"].astype(int) <= 4, 1, 2)
    df["emo_id"] = df["block"].map(ref["emo"])

    # Adjust indiv rows, exclude if < certain num of ratings in that block
    df.loc[
        df["indiv_count"] < variables.indiv_count(),
        ["arousal_indiv", "valence_indiv"],
    ] = np.nan

    # Trim columns
    id_cols = ["subj_id", "task_id", "num_block", "emo_id"]
    val_cols = [
        "arousal_group",
        "valence_group",
        "arousal_mixed",
        "valence_mixed",
        "arousal_indiv",
        "valence_indiv",
    ]
    cols = id_cols + val_cols
    df = df[cols]

    # Adjust to longer format for SQL
    df_long = df.melt(
        id_vars=id_cols,
        value_vars=val_cols,
        var_name="rating_type",
        value_name="rating_value",
    )

    # Extract level and dimension
    df_long["group_id"] = df_long["rating_type"].str.extract(
        r"_(group|mixed|indiv)"
    )
    df_long["group_id"] = df_long["group_id"].map(
        {"group": 1, "mixed": 2, "indiv": 3}
    )
    id_cols.append("group_id")
    df_long["dimension"] = df_long["rating_type"].str.extract(
        r"(arousal|valence)"
    )

    # Pivot, this also drops NaN ratings (if indiv not many ratings)
    df_sql = df_long.pivot_table(
        index=id_cols, columns="dimension", values="rating_value"
    ).reset_index()
    df_sql = df_sql.rename(
        columns={"arousal": "arousal_block", "valence": "valence_block"}
    )

    # Round the ratings to 6 decimals
    df_sql["arousal_block"] = df_sql["arousal_block"].round(6)
    df_sql["valence_block"] = df_sql["valence_block"].round(6)

    # Insert into SQL
    sql_cmd = (
        f"insert ignore into {variables.sql_block_ratings()}"
        + f"({', '.join(id_cols)}, arousal_block, valence_block) "
        + "values (%s, %s, %s, %s, %s, %s, %s)"
    )
    tbl_input = list(df_sql.itertuples(index=False, name=None))
    db_con.exec_many(sql_cmd, tbl_input)

    # And close connection
    db_con.close_con()


def get_betas(
    group: str = "group",
    task: str = "combined",
    subset: float = 1.0,
    preproc: str = "smoothed",
    tpl: str = "whole",
) -> pd.DataFrame:
    """Read beta weights and attach arousal/valence values.

    Parameters
    ----------
    group : {"group", "indiv", "mixed"}
        Which block-level data group to run.
    task : {"movies", "scenarios", "combined"}
        The task to be scored.
    subset : float, default=1.0
        The subset of data to be used. >0 and <=1
    preproc : {"smoothed", "scaled"}
        Preprocessing type.
    tpl : {"whole", "cortex", "control", "default", "dorsattn", "limbic",\
            "salventattn", "somatomotor", "visual"}
        Template type

    Returns
    -------
    pd.DataFrame
        The dataframe of beta weights per block, with arousal and valence.

    """

    # Validate arguments
    if group not in ["group", "mixed", "indiv"]:
        raise ValueError("group must be 'group', 'mixed', or 'indiv'")
    if preproc not in ["scaled", "smoothed"]:
        raise ValueError(f"Unsupported 'preproc' value : {preproc}")
    if tpl not in [
        "whole",
        "cortex",
        "control",
        "default",
        "dorsattn",
        "limbic",
        "salventattn",
        "somatomotor",
        "visual",
    ]:
        raise ValueError(f"Unsupported 'tpl' value : {tpl}")

    # Run either from SQL or file server
    sql = True  # csv's are no longer up to date...
    if sql:
        return _get_betas_sql(group, task, subset, preproc, tpl)
    return _get_betas_sheets(group, task, subset, preproc, tpl)


def _get_betas_sheets(
    group: str, task: str, subset: float, preproc: str, tpl: str
) -> pd.DataFrame:
    """Get beta weights from csv sheets on file server."""

    # Read in the ratings
    print(
        f"Collecting {preproc} {tpl} {group} {task} beta weights"
        + "from file server"
    )
    print(
        "\tWARNING! get_betas via sheets is not recommended. "
        + "Data is not guaranteed to be up to date!"
    )
    raise ValueError("get_betas via sheets is not recommended! Use SQL!")
    df_ratings = get_ratings("block", group, task)

    # If individual, filter w/ indiv count, nan removed later
    if group == "indiv":
        df_ratings.loc[
            df_ratings["indiv_count"] < variables.indiv_count(),
            ["arousal_indiv", "valence_indiv"],
        ] = np.nan

    # Set index
    df_ratings.set_index(
        ["study_id", "session", "task", "run", "block"], inplace=True
    )

    # Construct paths based on available ratings
    available_runs = df_ratings.index.droplevel(-1).unique().tolist()
    paths = [
        _get_beta_path(x, preproc, tpl)
        for x in available_runs
        if os.path.exists(_get_beta_path(x, preproc, tpl))
    ]
    df_ratings = df_ratings.droplevel("session")  # session no longer needed

    # Optionally, take subset (easier on memory for testing)
    if subset < 1:
        upper = max(int(subset * len(paths)), 1)
        paths = paths[0:upper]
        print(f"Using a subset of {len(paths)} runs!")

    # Watch out for runs with NaN values
    known_nan = _get_nan_betas(preproc, tpl)

    # Now, read each sheet and attach AV values
    t0 = time.time()
    vals = [[df_ratings, group, path, known_nan] for path in paths]
    with Pool(variables.cpu_num()) as pool:
        df_list = pool.starmap(_get_beta_single, vals)

    df_total = pd.concat(df_list, ignore_index=True)
    print(f"Took {round(time.time() - t0, 2)} seconds to get betas!")
    print(f"Beta weights and ratings ready from {len(df_total)} blocks!")

    return df_total


def _get_beta_path(key: Tuple, preproc: str, tpl: str) -> str | os.PathLike:
    """Get the path for a beta sheet."""

    return os.path.join(
        variables.beta_path(),
        f"sub-{key[0]}",
        f"ses-{key[1]}",
        "func",
        "betas",
        f"sub-{key[0]}_ses-{key[1]}_task-{key[2]}_run-0{key[3]}_"
        + f"preproc-{preproc}_"
        + "level-first_name-sep_con-stim_"
        + f"tpl-{tpl}_betas.csv",
    )


def _get_beta_single(
    df_ratings: pd.DataFrame,
    group: str,
    path: str | os.PathLike,
    known_nan: set,
) -> pd.DataFrame:
    """Reads a single beta sheet, adjusts its format, and adds AV values."""

    # Read in the original beta weights
    df = pd.read_csv(path, header=0)

    # Flip to a wide format
    df = df.transpose()
    df.columns = df.iloc[0]
    df.columns.name = None
    df = df[1:]

    # Gather info
    path_split = os.path.basename(path).split("_")
    subj = path_split[0].split("-")[-1]
    task = path_split[2].split("-")[-1]
    run = path_split[3][-1]
    blocks = [x.split("emo_")[-1] for x in df.index]

    # Prepare dict
    dict_info = {
        "study_id": subj,
        "task": task,
        "run": run,
        "block": blocks,
        "arousal": [],
        "valence": [],
    }

    # Add arousal and valence
    for block in blocks:
        ratings = df_ratings.loc[(subj, task, int(run), block)]
        dict_info["arousal"].append(ratings[f"arousal_{group}"])
        dict_info["valence"].append(ratings[f"valence_{group}"])

    # Merge the ID and AV columns with the beta weights
    df_info = pd.DataFrame(dict_info)
    df.reset_index(drop=True, inplace=True)
    df = pd.concat([df_info, df], axis=1)

    # Check for NaN if individual ratings
    if group == "indiv":
        df.dropna(subset=["arousal"], inplace=True)

    # Check for NaN if known to have NaN somewhere
    # (Computationally expensive to check for every sheet every time)
    if (subj, task, run) in known_nan:
        df.dropna(inplace=True)

    # Remove ambiguous types, saves a lot of memory!
    id_cols = ["study_id", "task", "run", "block", "arousal", "valence"]
    decimal_cols = [col for col in df.columns if col[0].isdigit()]
    df = pd.concat([df[id_cols], df[decimal_cols].astype(float)], axis=1)

    return df


def _get_betas_sql(
    group: str, task: str, subset: float, preproc: str, tpl: str
) -> pd.DataFrame:
    """Get beta weights from SQL."""

    # Read in the ratings
    print(f"Collecting {preproc} {tpl} {group} {task} beta weights from SQL")
    df_ratings = get_ratings("block", group, task)

    # If individual, filter w/ indiv count, nan removed later
    if group == "indiv":
        df_ratings.loc[
            df_ratings["indiv_count"] < variables.indiv_count(),
            ["arousal_indiv", "valence_indiv"],
        ] = np.nan

    # Get num_block and set index
    df_ratings["num_block"] = np.where(df_ratings["run"] <= 4, 1, 2)
    df_ratings.set_index(
        ["study_id", "task", "num_block", "block"], inplace=True
    )

    # Get unique subj, task, num_block combinations
    db_con_outer = sql_database.DbConnect()
    ref = _load_sql_references(name_to_id=True, db_con=db_con_outer)
    sql_uniques = _get_sql_sections(task, preproc, tpl, ref, db_con_outer)

    # Trim data without ratings
    tpl_id = sql_uniques[0][0]  # all have the same tpl_id and preproc_id
    preproc_id = sql_uniques[0][1]
    rating_keys = set(
        (tpl_id, preproc_id, ref["subj"][a], ref["task"][b], c)
        for a, b, c in df_ratings.index.droplevel(-1).unique()
    )
    sql_uniques = [x for x in sql_uniques if x in rating_keys]

    # Optionally, take subset (easier on memory for testing)
    if subset < 1:
        upper = max(int(subset * len(sql_uniques)), 1)
        sql_uniques = sql_uniques[0:upper]
        print(f"\tUsing a subset of {len(sql_uniques)} SQL sections!")

    # Set some variables for the multiprocessing
    ref = _load_sql_references(name_to_id=False, db_con=db_con_outer)
    db_con_outer.close_con()  # done with this connection

    # Break into chunks for each cpu so they can reuse connections
    def chunk_list(lst: list, n: int):
        """Split a list into n sub-lists."""
        for idx in range(0, n):
            yield lst[idx::n]

    # Limit DCC connections b/c there may be many jobs connecting at once
    cpu_num = (
        variables.cpu_num()
        if not variables.running_dcc()
        else min(variables.cpu_num(), 2)
    )
    sql_chunks = list(chunk_list(sql_uniques, cpu_num))
    sql_chunks = [[x, ref, df_ratings, group] for x in sql_chunks]

    # Now, retrieve each SQL section, format it, and attach AV values
    t0 = time.time()
    with Pool(cpu_num) as pool:
        df_list_list = pool.starmap(_run_sql_chunk, sql_chunks)

    df_list = [df for sublist in df_list_list for df in sublist]
    df = pd.concat(df_list, ignore_index=True)
    ref_voxel = _load_sql_references(name_to_id=False, tpl=tpl)["voxel"]
    df.rename(columns=ref_voxel, inplace=True)
    df.sort_values(by=["study_id", "task", "num_block"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"\tTook {round(time.time() - t0, 2)} seconds to get betas!")
    print(f"\tBeta weights and ratings ready from {len(df)} blocks!")

    return df


def _run_sql_chunk(
    sql_uniques: list, ref: dict, df_ratings: pd.DataFrame, group: str
) -> list:
    """Reads a set of SQL sections with the same connection."""

    # Start a connection for this CPU
    db_con = sql_database.DbConnect()
    results = [
        _get_sql_single(row, ref, df_ratings, group, db_con)
        for row in sql_uniques
    ]
    db_con.close_con()

    return results


def _get_sql_single(
    row: Tuple,
    ref: dict,
    df_ratings: pd.DataFrame,
    group: str,
    db_con: sql_database.DbConnect | None = None,
) -> pd.DataFrame:
    """Read a single SQL section."""

    # Read this section from the SQL tbl and remove NaNs
    df = _read_sql_section(*row, db_con)
    df.dropna(axis=1, inplace=True)

    # Original df carries extra digits (example: 0.000) so convert to float
    decimal_cols = [col for col in df.columns if "emo_" in col]
    df = pd.concat([df["voxel_id"], df[decimal_cols].astype(float)], axis=1)

    # Flip to a wide format
    df = df.transpose()
    df.columns = df.iloc[0]
    df.columns.name = None
    df = df[1:]

    # Re-attach identifier info
    subj, task, num_block = ref["subj"][row[2]], ref["task"][row[3]], row[4]
    blocks = [x.split("emo_")[-1] for x in df.index]
    dict_info = {
        "study_id": subj,
        "task": task,
        "num_block": num_block,
        "block": blocks,
        "arousal": [],
        "valence": [],
    }

    # Add arousal and valence
    for block in blocks:
        ratings = df_ratings.loc[(subj, task, num_block, block)]
        dict_info["arousal"].append(ratings[f"arousal_{group}"])
        dict_info["valence"].append(ratings[f"valence_{group}"])

    # Merge the ID and AV columns with the beta weights
    df_info = pd.DataFrame(dict_info)
    df.reset_index(drop=True, inplace=True)
    df = pd.concat([df_info, df], axis=1)

    # Check for NaN if individual ratings
    if group == "indiv":
        df.dropna(subset=["arousal"], inplace=True)

    return df


def _get_sql_columns(db_con: sql_database.DbConnect | None = None) -> list:
    """Returns a list of columns in the SQL tbl."""

    # Can share a connection or make one here
    close_conn = False
    if not db_con:
        db_con = sql_database.DbConnect()
        close_conn = True

    # Run command
    sql_cmd = (
        "select COLUMN_NAME from information_schema.columns "
        + f"where table_name = '{variables.beta_tbl()}' "
        + "order by ordinal_position;"
    )
    rows = db_con.fetch_rows(sql_cmd)

    # Close connection if created here
    if close_conn:
        db_con.close_con()

    return [x[0] for x in rows]


def _load_sql_references(
    name_to_id: bool,
    tpl: str = "",
    db_con: sql_database.DbConnect | None = None,
) -> dict:
    """Supply relevant mappings in format {id: name}, or {name: id} if
    name_to_id=True. Optionally return voxel references provided a template."""

    # Can share a connection or make one here
    close_conn = False
    if not db_con:
        db_con = sql_database.DbConnect()
        close_conn = True

    # Get references for each item
    ref = {}
    for item in ["subj", "task", "emo", "preproc", "tpl", "voxel"]:
        if item != "voxel":
            sql_cmd = f"select * from ref_{item}"
        elif tpl != "":
            sql_cmd = f"select * from ref_voxel_gm_{tpl}"
        else:
            break

        df_ref = db_con.fetch_df(sql_cmd, [f"{item}_id", f"{item}_name"])
        keys = df_ref[f"{item}_name"] if name_to_id else df_ref[f"{item}_id"]
        vals = df_ref[f"{item}_id"] if name_to_id else df_ref[f"{item}_name"]
        ref[item] = pd.Series(vals.values, index=keys.values).to_dict()

    # Close connection if created here
    if close_conn:
        db_con.close_con()

    return ref


def _get_sql_sections(
    task: str,
    preproc: str,
    tpl: str,
    ref: dict = {},
    db_con: sql_database.DbConnect | None = None,
) -> list:
    """Get unique subj_id, task_id, num_block ID combinations."""

    # Can share a connection or make one here
    close_conn = False
    if not db_con:
        db_con = sql_database.DbConnect()
        close_conn = True

    # Get ID columns
    col_ids = [x for x in _get_sql_columns(db_con) if "emo_" not in x]
    ids = ", ".join(col_ids[:-1])  # remove voxel_id

    # Get desired task and preproc
    if ref == {}:
        ref = _load_sql_references(name_to_id=True, db_con=db_con)
    preproc_id = ref["preproc"][preproc]
    tpl_id = ref["tpl"][tpl]
    if task != "combined":
        task_statement = f"and task_id = {ref['task'][task]}"

    # Get the unique rows
    sql_cmd = (
        f"select distinct {ids} from {variables.beta_tbl()} "
        + f"where preproc_id={preproc_id} "
        + f"and tpl_id={tpl_id} "
        + task_statement
    )
    rows = db_con.fetch_rows(sql_cmd)

    # Close connection if created here
    if close_conn:
        db_con.close_con()

    return rows


def _read_sql_section(
    tpl_id: int,
    preproc_id: int,
    subj_id: int,
    task_id: int,
    num_block: int,
    db_con: sql_database.DbConnect | None = None,
) -> pd.DataFrame:
    """Read the corresponding rows from the SQL table."""

    # Only need voxel_id and emo columns
    cols = ["voxel_id"] + [f"emo_{x}" for x in variables.get_emotions()]

    # Create a connection if not supplied
    close_conn = False
    if not db_con:
        db_con = sql_database.DbConnect()
        close_conn = True

    # Get this section
    sql_cmd = (
        f"select {', '.join(cols)} "
        + f"from {variables.beta_tbl()} "
        + f"where tpl_id = {tpl_id} "
        + f"and preproc_id = {preproc_id} "
        + f"and subj_id = {subj_id} "
        + f"and task_id = {task_id} "
        + f"and num_block = {num_block};"
    )
    df = db_con.fetch_df(sql_cmd, col_names=cols)

    # Close connection if created here
    if close_conn:
        db_con.close_con()

    return df


def _get_nan_betas(preproc: str, tpl: str) -> set:
    """Returns identifiers for sheets with known NaN values."""

    # Some beta sheets are known to have NaN value(s)
    # It's computationally expensive to check for NaN
    # every time the beta weights are read in,
    # so they're stored in a csv
    path = variables.nan_beta_path(preproc, tpl)
    if not os.path.exists(path):
        print("\tNaN beta sheets not identified yet...")
        _find_nan_betas(preproc, tpl)

    df = pd.read_csv(path, index_col=0, dtype=str)
    return {tuple(row) for row in df.to_records(index=False)}


def _find_nan_betas(preproc: str, tpl: str):
    """Generate the known NaN betas csv file."""

    # Get all run paths
    df_ratings = get_ratings("block", "group", "combined")
    df_ratings.set_index(
        ["study_id", "session", "task", "run", "block"], inplace=True
    )
    available_runs = df_ratings.index.droplevel(-1).unique().tolist()
    paths = [
        _get_beta_path(x, preproc, tpl)
        for x in available_runs
        if os.path.exists(_get_beta_path(x, preproc, tpl))
    ]

    # Check for NaN values
    print("\t\tFinding NaN beta sheets...")
    vals = [[path] for path in paths]
    with Pool(variables.cpu_num()) as pool:
        df_list = pool.starmap(_check_nan, vals)

    # Save the results
    df_total = pd.concat(df_list, ignore_index=True)
    df_total.to_csv(variables.nan_beta_path(preproc, tpl))
    print("\t\tFound NaN beta sheets!")


def _check_nan(path: str | os.PathLike) -> pd.DataFrame:
    """Check if a beta sheet has any NaN values."""

    vals = []
    df_orig = pd.read_csv(path)
    nan_columns = df_orig.filter(regex=r"^emo_").isna().any()
    if nan_columns.any():
        path_split = os.path.basename(path).split("_")
        subj = path_split[0].split("-")[-1]
        task = path_split[2].split("-")[-1]
        run = path_split[3][-1]
        vals = [subj, task, run]
        return pd.DataFrame([vals], columns=["study_id", "task", "run"])
    else:
        return pd.DataFrame(columns=["study_id", "task", "run"])
