"""Provides variables and other miscellaneous helpers.

cpu_num : Returns the number of CPU's to use for multiprocessing.
check_path : Builds a directory if the supplied path doesn't exist.
running_dcc : Returns whether running on DCC.
base_path : Returns the base path for the EmoRep directory.
template_path : Returns the path to the template file.
analysis_path : Returns the path for the analysis folder: regression_av.
beta_path : Returns the start of the path for the beta weights folder.
beta_tbl : Returns the name of the beta tbl on the SQL server.
sql_block_ratings : Returns the name of the block ratings tbl on SQL.
sql_stimulus_ratings : Returns the name of the stimulus ratings tbl on
    the SQL server.
rawdata_path : Returns the path for the rawdata folder.
original_survey_paths : Returns the paths for the original surveys.
ratings_path : Returns the path for the collected survey.
figures_metrics : Returns the path for metrics figures.
figures_performance : Returns the path for model performance figures.
nan_beta_path : Returns the path for known NaN beta sheets.
fig_regression_dir : Returns the figures_regression model directory.
get_rs_bin : Returns a str bin for a random state.
figures_regression : Returns the path for regression df predictions.
figures_mapping : Returns the path for mapping model results.
indiv_count : Returns the minimum number of individual ratings to compose
    a block.
get_config : Returns config dict. Additionally validates arguments.
get_all_tpls : Returns a list of all valid templates.
get_emotion_color_dict : Returns a dict of emotions and their colors.
get_colors : Returns 15 colors corresponding to the 15 original emotion
    classes.
get_emotions : Return a list of the 15 emotion categories in alphabetical
    order.
get_model_list : Returns models ordered for figures.
style_model : Styles a model str.
allow_map : Returns True/False if the map should be created.
get_rs : Returns random states iterated by models.
get_nsearches : Returns the number of RS for param reduction
get_voxel_zthresh : Returns the voxel z-threshold.
get_cluster_thresh : Returns the cluster threshold for unsalted maps.
get_atlas_paths : Returns a dictionary of atlas paths.
SyncResults : Sync results between DCC and file server.
get_resources : Returns a dict of cpus and mem-per-cpu of models.
find_running_jobs : Finds jobs running on the DCC across all users.
get_cfg_to_run : Returns a list of tuples of regression model parameters to
    be run.
get_runtime_paths : Returns runtime paths for use in sched_progress.
get_mets_json_path : Returns the path for the file server metrics dict. Used
    in conjunction with SyncResults list_file server_metrics.
get_avparam_files : Returns a list of needed AV parametric modulation files.

"""

from collections import defaultdict
import getpass
import glob
import os
import json
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Tuple
import numpy as np


def cpu_num() -> int:
    """Returns the number of CPU's to use for multiprocessing."""

    if running_dcc():
        return int(os.getenv("SLURM_CPUS_PER_TASK"))
    return min(os.cpu_count(), 8)


def check_path(path: str | os.PathLike):
    """Builds a directory if the supplied path doesn't exist."""

    # First, check if this is a file or folder, then make it if needed
    check = os.path.dirname(path) if "." in os.path.basename(path) else path
    os.makedirs(check, exist_ok=True)


def running_dcc() -> bool:
    """Returns True if running on DCC."""

    return "dcc" in platform.uname().node


def base_path() -> str | os.PathLike:
    """Returns the base path for the EmoRep directory."""

    if running_dcc():
        return os.path.join(os.environ["CLUSTER_WORK"], os.environ["USER"])
    else:
        return os.path.join(
            os.environ["FILE_SERVER"], "EmoRep", "Exp2_Compute_Emotion"
        )


def template_path(brain_only: bool = False) -> str | os.PathLike:
    """Returns the path to the template file."""

    # use either brain only or all
    if brain_only:
        tpl_path = os.path.join(
            figures_mapping(), "tpl-MNI152_T1_1mm_brain.nii.gz"
        )
    else:
        tpl_path = os.path.join(
            figures_mapping(), "tpl-MNI152NLin6Asym_res-02_T1w.nii.gz"
        )
    if not os.path.exists(tpl_path):
        raise FileNotFoundError(f"Expected to find template : {tpl_path}")

    return tpl_path


def analysis_path() -> str | os.PathLike:
    """Returns the path for the analysis folder: regression_av."""

    return os.path.join(base_path(), "analyses", "regression_av")


def beta_path() -> str | os.PathLike:
    """Returns the start of the path for the beta weights folder."""

    return os.path.join(
        base_path(), "data_scanner_BIDS", "derivatives", "model_fsl"
    )


def beta_tbl() -> str:
    """Returns the name of the beta tbl on the SQL server."""

    return "tbl_betas_sep_stim_gm"


def sql_block_ratings() -> str:
    """Returns the name of the block ratings tbl on the SQL server."""
    return "tbl_av_block_ratings"


def sql_stimulus_ratings() -> str:
    """Returns the name of the stimulus ratings tbl on the SQL server."""
    return "tbl_av_stimulus_ratings"


def rawdata_path() -> str | os.PathLike:
    """Returns the path for the rawdata folder."""

    return os.path.join(base_path(), "data_scanner_BIDS", "rawdata")


def original_survey_paths() -> list:
    """Returns the paths for the original surveys."""

    base = os.path.join(base_path(), "data_survey")
    day2_path = os.path.join(base, "visit_day2", "df_post_scan_ratings.csv")
    day3_path = os.path.join(base, "visit_day3", "df_post_scan_ratings.csv")
    return [day2_path, day3_path]


def ratings_path(level: str, group: str = "") -> str | os.PathLike:
    """Returns the path for the collected survey."""

    if level not in ["stimulus", "block"]:
        raise ValueError("level incorrectly specified.")
    if level == "stimulus" and group not in ["group", "indiv"]:
        raise ValueError("group incorrectly specified.")

    if level == "stimulus":
        level = f"{level}-{group}"
    name = f"ratings_{level}.csv"

    path = os.path.join(analysis_path(), "ratings", name)
    check_path(path)
    return path


def figures_metrics(
    level: str = "", style: str = "", group: str = "", density: str = ""
) -> str | os.PathLike:
    """Returns the path for metrics figures."""

    if level == "":
        path = os.path.join(analysis_path(), "figures_metrics")
        check_path(path)
        return path

    # Simple error check
    if level not in ["stimulus", "block"]:
        raise ValueError("level incorrectly specified.")

    # Create name (plus address a case for 2D histograms)
    style2 = style + "-" + density.lower() if density != "" else style
    name = f"ratings_{level}_{style2}_{group}.png"
    name = name.lower()

    # Construct path
    path = os.path.join(
        analysis_path(), "figures_metrics", f"ratings_{level}_{style}", name
    )
    check_path(path)
    return path


def figures_performance(style: str = "") -> str | os.PathLike:
    """Returns the path for model performance figures."""

    if style == "":
        return figures_metrics()

    path = os.path.join(figures_metrics(), f"model_{style}")
    check_path(path)
    return path


def nan_beta_path(preproc: str, tpl: str) -> str | os.PathLike:
    """Returns the path for known NaN beta sheets."""

    name = f"_known-nan-beta-sheets_preproc-{preproc}_tpl-{tpl}.csv"
    path = os.path.join(analysis_path(), "_helper", name)
    check_path(path)
    return path


def _fig_regression_base() -> str | os.PathLike:
    """Returns the base dir for figures_regression."""
    path = os.path.join(analysis_path(), "figures_regression")
    check_path(path)
    return path


def fig_regression_dir(
    m: str,
    g: str,
    tg: str,
    t: str,
    s: str,
    p: str,
    tpl: str,
    subset: float = 1,
) -> str | os.PathLike:
    """Returns the figures_regression model directory."""

    sub_str = f"_sub-{int(subset * 100)}" if subset != 1 else ""
    path = os.path.join(
        _fig_regression_base(),
        f"figures_{m}",
        f"{g}_{tg}_{t}_{s}_{p}_{tpl}{sub_str}",
    )
    os.makedirs(path, exist_ok=True)
    return path


def get_rs_bin(rs: int) -> str:
    """Returns a str bin for a random state.

    For example, rs of 123 fits in rs_0100-0199 since it is between
    100 and 199."""
    start = (rs // 100) * 100
    end = start + 99
    return f"rs_{str(start).zfill(4)}-{str(end).zfill(4)}"


def figures_regression(
    cfg: dict = {}, item: str = "", fold_idx: int = -1, filetype: str = "png"
) -> str | os.PathLike:
    """Returns the path for regression df predictions."""

    # Return just the folder if config not supplied
    if not cfg:
        return _fig_regression_base()

    # Create the path
    m, g, tg, t, subset, s, p, tpl, rs, is_null = cfg.values()
    tg1 = "av" if isinstance(tg, list) or "av" in tg else tg
    tg2 = "av" if isinstance(tg, list) else tg
    sub_str = f"_sub-{int(subset * 100)}" if subset != 1 else ""
    fold = "" if fold_idx < 0 else f"_f{fold_idx}"
    if is_null:
        rs_bin = get_rs_bin(rs)
        item = f"null_{item}"
        intermediate = os.path.join(item, rs_bin)
        rs = str(rs).zfill(4)
    else:
        intermediate = item
    path = os.path.join(
        fig_regression_dir(m, g, tg1, t, s, p, tpl, subset),
        intermediate,
        f"{item}_{m}_{g}_target-{tg2}_"
        + f"task-{t}_split-{s}"
        + f"_preproc-{p}_tpl-{tpl}{sub_str}"
        + f"_rs{rs}{fold}.{filetype}",
    )
    check_path(path)
    return path


def figures_mapping(
    cfg: dict = {},
    binary: bool = False,
    polarity: bool = False,
    zthresh: float = 0,
) -> str | os.PathLike:
    """Returns the path for mapping model results."""

    name = "figures_voxel-mapping"
    if not cfg:
        path = os.path.join(analysis_path(), name)
        check_path(path)
        return path

    model, group, target, task, subset, split, preproc, tpl, _, _ = (
        cfg.values()
    )
    t = "av" if isinstance(target, list) else target
    binary_str = "binary" if binary else "importance"
    sub_str = f"_sub-{int(subset * 100)}" if subset != 1 else ""
    z_str = f"_z-{zthresh}" if binary else ""
    p_str = "_bi" if polarity and not binary else ""
    path = os.path.join(
        analysis_path(),
        name,
        "maps",
        f"{model}",
        f"{t}_{binary_str}",
        f"map_{model}_{binary_str}_{group}_{t}_"
        + f"{task}_{split}_{preproc}_{tpl}"
        + f"{sub_str}{z_str}{p_str}.nii.gz",
    )
    check_path(path)
    if len(path) > 256:
        print(
            "WARNING: Created path w/ length > 256. Cannot verify stability",
            path,
        )
    return path


def figures_pdfs(
    style: str = "", model: str = "", group: str = ""
) -> str | os.PathLike:
    """Returns the path for MRIcroGL or AFNI map pdfs."""

    if style == "" and model == "" and group == "":
        path = os.path.join(figures_mapping(), f"{style}_pdfs")
    else:
        path = os.path.join(
            figures_mapping(), f"{style}_pdfs", f"{group}_{model}"
        )
    check_path(path)
    return path


def indiv_count() -> int:
    """Returns the minimum number of individual ratings to compose a block."""

    return 2


def get_config(
    model: str,
    group: str,
    target: str | list,
    task: str,
    subset: float,
    split: str,
    preproc: str,
    tpl: str,
    random_state: int,
    is_null: bool,
) -> dict:
    """Returns config dict. Additionally validates arguments.

    Used in a variety of regress and regression methods to coordinate
    constants for a model. Validates arguments as well.

    """

    # Validate arguments here
    def check_arg(arg_value: str, arg_name: str, expected: list):
        """Raise error for unsupported args."""
        if arg_value not in expected:
            raise ValueError(f"Unexpected {arg_name} value : {arg_value}")

    expected_args = {
        "model": [
            "pls",
            "elasticnet",
            "elasticnet-pcr",
            "ridge",
            "ridge-pcr",
            "lasso",
            "lasso-pcr",
            "svr-linear",
            "svr-linear-pcr",
            "linearsvr",
            "linearsvr-pcr",
        ],
        "group": ["group", "indiv", "mixed"],
        "target": [
            "arousal",
            "valence",
            ["valence", "arousal"],  # for two-target in regress_model...
            "av-arousal",  # map_voxels maps AV separate...
            "av-valence",  # map_voxels maps AV separate...
            "av",
        ],
        "task": ["movies", "scenarios", "combined"],
        "preproc": ["scaled", "smoothed"],
        "split": ["all", "high", "low", "high-median", "low-median"],
        "tpl": get_all_tpls(),
    }
    check_arg(model, "model", expected_args["model"])
    check_arg(group, "group", expected_args["group"])
    check_arg(target, "target", expected_args["target"])
    check_arg(task, "task", expected_args["task"])
    check_arg(preproc, "preproc", expected_args["preproc"])
    check_arg(split, "split", expected_args["split"])
    check_arg(tpl, "tpl", expected_args["tpl"])
    if subset <= 0 or subset > 1:
        raise ValueError(f"Unexpected subset value : {subset}")
    if random_state < -1:
        raise ValueError(f"Unexpected random_state value : {random_state}")
    if random_state == -1 and is_null:
        raise ValueError("random_state cannot be -1 for null models")

    return {
        "model": model,
        "group": group,
        "target": target,
        "task": task,
        "subset": subset,
        "split": split,
        "preproc": preproc,
        "tpl": tpl,
        "rs": random_state,
        "is_null": is_null,
    }


def get_all_tpls() -> list:
    """Returns a list of all valid templates."""

    return [
        "whole",
        "cortex",
        "control",
        "default",
        "dorsattn",
        "limbic",
        "salventattn",
        "somatomotor",
        "visual",
        "control_scen",
        "default_scen",
        "dorsattn_scen",
        "limbic_scen",
        "salventattn_scen",
        "somatomotor_scen",
        "visual_scen",
    ]


def get_emotion_color_dict() -> dict:
    """Returns a dict of emotions and their colors."""

    path = os.path.join(base_path(), "code", "emo-color_mapping.json")
    if os.path.exists(path):
        # If it exists, read it in
        with open(path, "r") as f:
            emotion_color_dict = json.load(f)
    else:
        # If it doesn't exist, here's the mapping anyways
        emotion_color_dict = {
            "amusement": "#aec7e8",  # Cloudy Blue - Amusement
            "anger": "#d62728",  # Red - Anger
            "anxiety": "#ff5b00",  # Orange - Anxiety
            "awe": "#8a2be2",  # Electric Violet - Awe
            "calmness": "#2ca02c",  # Green - Calmness
            "craving": "#af6f09",  # Caramel - Craving
            "disgust": "#a3c14a",  # Puke Green - Disgust
            "excitement": "#ff9408",  # Light Orange - Excitement
            "fear": "#800080",  # Dark Purple - Fear
            "horror": "#8c564b",  # Brown - Horror
            "joy": "#fac205",  # Goldenrod - Joy
            "neutral": "#7f7f7f",  # Gray - Neutral
            "romance": "#ff69b4",  # Hot Pink - Romance
            "sadness": "#1f77b4",  # Blue - Sadness
            "surprise": "#00ced1",  # Turquoise - Surprise
        }
        # And save it for centralized use
        check_path(path)
        with open(path, "w") as f:
            json.dump(emotion_color_dict, f)
        print(f"Emotion-color mapping not found! Mapping saved to {path}!")

    return emotion_color_dict


def get_colors(get_dict: bool = False) -> list | dict:
    """Returns 15 colors corresponding to the 15 original emotion classes."""

    if get_dict:
        return get_emotion_color_dict()
    else:
        return list(get_emotion_color_dict().values())


def get_emotions():
    """Return a list of the 15 emotion categories in alphabetical order."""

    return list(get_emotion_color_dict().keys())


def get_model_list(styled: bool = False) -> list:
    """Returns models ordered for figures."""

    if styled:
        return [
            "Ridge",
            "ElasticNet-PCR",
            "LASSO-PCR",
            "PLS",
            "SVR-Linear",
        ]
    return [
        "ridge",
        "elasticnet-pcr",
        "lasso-pcr",
        "pls",
        "svr-linear",
    ]


def style_model(model: str) -> str:
    """Styles a model str."""

    return (
        model.replace("pcr", "PCR")
        .replace("elasticnet", "ElasticNet")
        .replace("ridge", "Ridge")
        .replace("lasso", "LASSO")
        .replace("pls", "PLS")
        .replace("svr-linear", "SVR-Linear")
        .replace("conjunct-", "Conjunct ")
    )


def allow_map(
    m: str, g: str, tg: str, t: str, s: str, b: bool | str, p: bool
) -> bool:
    """Returns True/False if the map should be created.

    It helps storage space to avoid generating every possible combination.
    Used for commonality across wf_map, run_mricrogl, and wf_map_pdfs."""

    # Make sure b is a boolean
    if isinstance(b, str):
        b = b == "binary"

    # And return with this big conditional
    # - No binary when not conjunct
    # - No AV or importance when conjunct
    # - No polarity when binary
    # - No AV when SVR
    # - No splits when not movies
    # - No splits when not group
    # - No splits when not ridge
    # - No splits when conjunct
    # - No groups when not ridge

    return not (
        (b and "conjunct" not in m)
        or ("conjunct" in m and ("av" in tg or not b))
        or (b and p)
        or ("svr-linear" in m and "av" in tg)
        or (s != "all" and t != "movies")
        or (s != "all" and g != "group")
        or (s != "all" and m != "ridge")
        or (s != "all" and "conjunct" in m)
        or (g != "group" and m != "ridge")
    )


def get_rs(null: bool = False) -> np.ndarray:
    """Returns random states repeated by models."""
    if null:
        return np.arange(0, 1000)
    return np.arange(-1, 24)


def get_nsearches(model: str) -> int:
    """Returns the number of permutations with unrestricted searches."""
    return 25 if "svr" in model else 100


def get_voxel_zthresh() -> float:
    """Returns the voxel z-threshold."""
    # z of 1.96 is ~2.5 each tail, total 5
    # z of 2.326 is ~1 each tail, total 2
    # z of 2.576 is ~0.5 each tail, total 1
    # return 2.576
    return 1.96


def get_cluster_thresh() -> int:
    """Returns the cluster threshold for unsalted maps."""
    return 30


def get_z_col() -> str:
    """Returns the name of the z-scored coefficients column for mapping."""
    return "coef_z"


def get_atlas_paths() -> dict:
    """Returns a dictionary of atlas paths.

    Atlases used:
    - Atlases from FSL v6.0.6.4:
        - Harvard-Oxford Cortical Structural Atlas
        - Harvard-Oxford Subcortical Structural Atlas
        - Cerebellar Atlas in MNI152 space after normalization with FNIRT
    - Harvard Ascending Arousal Network Atlas - Version 2.0
        - Edlow, BL; Kinney, HC (2023), Harvard Ascending Arousal
        Network Atlas - Version 2.0, Dryad Digital Repository,
        https://doi.org/10.5061/dryad.zw3r228d2

    All atlases are in MNI152 space.
    If available, probability versions are used.
    """

    base = os.path.join(os.environ["FSLDIR"], "data", "atlases")
    return {
        "Cortical": {
            "full_name": "Harvard-Oxford Cortical Structural Atlas",
            "data": os.path.join(
                base, "HarvardOxford", "HarvardOxford-cort-prob-2mm.nii.gz"
            ),
            "labels": os.path.join(base, "HarvardOxford-Cortical.xml"),
        },
        "Subcortical": {
            "full_name": "Harvard-Oxford Subcortical Structural Atlas",
            "data": os.path.join(
                base, "HarvardOxford", "HarvardOxford-sub-prob-2mm.nii.gz"
            ),
            "labels": os.path.join(base, "HarvardOxford-Subcortical.xml"),
        },
        "Cerebellar": {
            "full_name": "Cerebellar Atlas in MNI152 space after "
            + "normalization with FNIRT",
            "data": os.path.join(
                base, "Cerebellum", "Cerebellum-MNIfnirt-prob-2mm.nii.gz"
            ),
            "labels": os.path.join(base, "Cerebellum_MNIfnirt.xml"),
        },
        "Brainstem": {
            "full_name": "Harvard Ascending Arousal Network Atlas "
            + "- Version 2.0",
            "data": os.path.join(
                figures_mapping(),
                "tpl-MNI152_AAN_Brainstem_1mm_v2p0.nii",
            ),
            "labels": None,
        },
    }


def rs_to_set(rs: str, return_list: bool = False) -> set | list:
    """Converts a random state str to a set of RS."""

    # rs can be:
    #   A range of rs A--B
    #   A list of rs separated by +
    #   A single rs
    if "+" in rs:
        nums = map(int, rs.split("+"))
    elif "--" in rs:
        start, end = map(int, rs.split("--"))
        nums = range(start, end + 1)
    else:
        nums = [int(rs)]

    if return_list:
        return sorted(list(nums))
    return set(nums)


class SyncResults:
    """Methods to sync results between the DCC and file server."""

    def __init__(self):
        """Initialize."""
        if not running_dcc():
            raise ValueError("SyncResults must be run from the DCC!")
        try:
            self._rsa_key = os.environ["RSA_LS2"]
        except KeyError as e:
            raise Exception(
                "Missing required environmental variable RSA_LS2"
            ) from e
        self._file_server_path = os.path.join(
            f"{os.environ['FILE_SERVER']}/EmoRep/",
            "Exp2_Compute_Emotion/analyses/regression_av",
        )
        self._dcc_cwd = (
            f"{os.environ['CLUSTER_WORK']}/{os.environ['USER']}/"
            + "analyses/regression_av"
        )
        self._file_server_regression_dir = os.path.join(
            os.environ["FILE_SERVER"],
            "EmoRep",
            "Exp2_Compute_Emotion",
            "analyses",
            "regression_av",
            "figures_regression",
        )

    @property
    def _ls2_ip(self):
        """Return the lab server ip addr."""
        return os.environ["LS2_IP"]

    @property
    def _ls2_addr(self) -> str:
        """Return user@the_lab_server."""
        return os.environ["USER"] + "@" + self._ls2_ip

    def rsync_files(self, src: str, dst: str, args: str = "-auv") -> Tuple:
        """Execute rsync between DCC and the lab server."""
        bash_cmd = f"""\
            rsync \
            -e "ssh -i {self._rsa_key}" \
            {args} {src} {dst}
        """
        h_sp = subprocess.Popen(
            bash_cmd,
            cwd=self._dcc_cwd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        h_out, h_err = h_sp.communicate()
        h_sp.wait()
        return (h_out, h_err)

    def rsync_single(self, path: str | os.PathLike) -> Tuple:
        """Sync a single file from DCC to file server."""
        if "regression_av/" not in path:
            raise ValueError(f"regression_av base not in path : {path}")
        file_server_dest = os.path.join(
            self._file_server_path, path.split("regression_av/")[-1]
        )
        dest = f"{self._ls2_addr}:{file_server_dest}"
        h_out, h_err = self.rsync_files(path, dest, "-auv")
        return (h_out, h_err)

    def rsync_results(self) -> Tuple:
        """Sync all new results within figures_regression at DCC to
        file server."""
        src = "figures_regression"
        dest = f"{self._ls2_addr}:{self._file_server_path}"
        args = "-av --ignore-existing --exclude='_logs/'"
        h_out, h_err = self.rsync_files(src, dest, args)
        return (h_out, h_err)

    def rsync_reports(self) -> Tuple:
        """Sync reports of all models from DCC to file server."""
        src = "figures_regression/*/*/_report"
        file_server_dest = os.path.join(self._file_server_path)
        dest = f"{self._ls2_addr}:{file_server_dest}"
        args = "-auv --relative"
        h_out, h_err = self.rsync_files(src, dest, args)
        return (h_out, h_err)

    def rsync_running_jobs(self, other_paths: list = []) -> Tuple:
        """Send a file of jobs running on the DCC to file server."""
        # Write out a list of running jobs to the DCC
        temps = []
        src = "figures_regression/_logs"
        os.makedirs(os.path.join(self._dcc_cwd, src), exist_ok=True)
        running_jobs = find_running_jobs(job_only=False, keep_user=True)

        # Write a list of jobs running for all users
        if len(running_jobs) > 1:
            path_all = os.path.join(self._dcc_cwd, src, "running_jobs.txt")
            all_jobs = [x for jobs in running_jobs.values() for x in jobs]
            with open(path_all, "w") as f:
                for job in sorted(all_jobs):
                    f.write(f"{job}\n")
            temps.append(path_all)

        # And write a list of cpu and memory usage
        path_use = os.path.join(self._dcc_cwd, src, "running_usage.txt")
        user_usage = find_user_usage()
        with open(path_use, "w") as f:
            for user in user_usage:
                f.write(f"{user}\n")
        temps.append(path_use)

        # Sync these files (and anything else in _logs) to file server
        file_server_dest = os.path.join(
            self._file_server_path, "figures_regression"
        )
        dest = f"{self._ls2_addr}:{file_server_dest}"
        args = f"-auv --exclude={os.path.basename(get_mets_json_path())}"
        h_out, h_err = self.rsync_files(src, dest, args)

        # And remove intermediate files
        temps.extend(other_paths)
        for temp in temps:
            if os.path.exists(temp):
                os.remove(temp)
        return (h_out, h_err)

    def rsync_file_server_all(self) -> Tuple:
        """Sync all searches and metrics from file server to DCC."""
        file_server_src = (
            self._file_server_path + "/./figures_regression/figures_*/*/"
        )
        src = f"{self._ls2_addr}:{file_server_src}"
        dest = self._dcc_cwd
        arg_list = [
            "-av",
            "--relative",
            "--ignore-existing",
            "--exclude=figures_regression/figures_elasticnet/**",
            "--exclude=figures_regression/figures_lasso/**",
            "--exclude=figures_regression/figures_svr-linear-pcr/**",
            "--exclude=_report/",  # sync reports separate b/c want to --update
            "--exclude=df-coef/",
            "--exclude=df-pred/",
            "--exclude=fig/",
            "--exclude=null_df-coef/",
        ]
        args = " ".join(arg_list)
        h_out, h_err = self.rsync_files(src, dest, args)
        return (h_out, h_err)

    def rsync_file_server_searches(self, searches_to_sync: set) -> Tuple:
        """Sync specific searches from file server to DCC."""

        # Make a temp file for list of searches to sync
        temp = os.path.join(
            self._dcc_cwd,
            "figures_regression",
            "_logs",
            "searches_to_sync.txt",
        )
        os.makedirs(os.path.dirname(temp), exist_ok=True)
        with open(temp, "w") as f:
            for path in searches_to_sync:
                # Make path relative, starting at figures_regression
                f.write(
                    os.path.relpath(path, start=self._file_server_path) + "\n"
                )

        # Run the rsync
        file_server_src = self._file_server_path + "/./"
        src = f"{self._ls2_addr}:{file_server_src}"
        dest = self._dcc_cwd
        arg_list = [
            "-av",
            "--relative",
            "--ignore-existing",
            f"--files-from={temp}",
        ]
        args = " ".join(arg_list)
        h_out, h_err = self.rsync_files(src, dest, args)

        # Delete temp and return
        os.remove(temp)
        return (h_out, h_err)

    def rsync_file_server_reports(self) -> Tuple:
        """Sync reports of all models from file server to DCC."""
        file_server_src = (
            self._file_server_path + "/./figures_regression/*/*/_report/*"
        )
        src = f"{self._ls2_addr}:{file_server_src}"
        dest = self._dcc_cwd
        args = "-auv --relative"
        h_out, h_err = self.rsync_files(src, dest, args)
        return (h_out, h_err)

    def rsync_file_server_ratings(self) -> Tuple:
        """Sync arousal/valence ratings from file server to DCC."""
        file_server_src = self._file_server_path + "/ratings"
        src = f"{self._ls2_addr}:{file_server_src}"
        dest = self._dcc_cwd
        args = "-auv"
        h_out, h_err = self.rsync_files(src, dest, args)
        return (h_out, h_err)

    def list_file_server_metrics(self) -> dict:
        """Finds all metrics files on file server and returns a dict of
        filepaths."""
        mets_path = os.path.join(
            self._file_server_regression_dir,
            "figures_*",
            "*",
            "*metrics",
        )
        bash_cmd = f"""\
            ssh -i {self._rsa_key} {self._ls2_addr} \
            'find {mets_path} -type f'
        """
        result = subprocess.run(
            bash_cmd,
            shell=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        files = result.stdout.strip().splitlines()

        # Organize into dict with tuple keys
        grouped = defaultdict(set)
        for path in files:
            try:
                m, g, tg, t, s, p, tpl, is_null, _, _ = get_cfg_from_file(path)
                key = (m, g, tg, t, s, p, tpl, is_null)
                grouped[key].add(os.path.basename(path))
            except ValueError as e:
                print(f"Error in get_cfg_from_file: {e}")
                continue

        # Also write to a JSON on the DCC for reference later...
        with open(get_mets_json_path(), "w") as f:
            json.dump(
                {json.dumps(k): list(v) for k, v in grouped.items()},
                f,
                indent=2,
            )

        return grouped

    def list_file_server_searches(self) -> dict:
        """Returns a dict of all file server searches."""
        # For each subdir, count files recursively
        search_path = os.path.join(
            self._file_server_regression_dir,
            "figures_*",
            "*",
            "*df-search",
        )
        bash_cmd = f"""\
            ssh -i {self._rsa_key} {self._ls2_addr} \
            'find {search_path} -type f'
        """
        result = subprocess.run(
            bash_cmd,
            shell=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        files = result.stdout.strip().splitlines()

        # Organize into dict with tuple keys
        grouped = defaultdict(set)
        for path in files:
            try:
                m, g, tg, t, s, p, tpl, is_null, rs, _ = get_cfg_from_file(
                    path
                )
                key = (m, g, tg, t, s, p, tpl, is_null, rs)
                grouped[key].add(path)
            except ValueError as e:
                print(f"Error in get_cfg_from_file: {e}")
                continue

        return grouped


def get_cfg_from_file(path: str | os.PathLike) -> Tuple:
    """Gets model, group, target, ... from a figures_regression metrics
    or search file."""

    path_split = os.path.basename(path).split(".")[0].split("_")
    is_null = False
    fold_idx = np.nan
    if "df-search" in path_split:
        if "null" == path_split[0]:
            is_null = True
            path_split = path_split[1:]
        _, m, g, tg, t, s, p, tpl, rs, fold_idx = path_split
        fold_idx = int(fold_idx.replace("f", "").replace("x", ""))
    elif "metrics" in path_split:
        if "null" == path_split[0]:
            is_null = True
            path_split = path_split[1:]
        _, m, g, tg, t, s, p, tpl, rs = path_split
    else:
        raise ValueError(f"Cannot get cfg from path: {path}")

    tg = tg.split("-")[-1]
    t = t.split("-")[-1]
    s = s.split("-")[-1]
    p = p.split("-")[-1]
    tpl = tpl.split("-")[-1]
    rs = int(rs.replace("rs", ""))
    return m, g, tg, t, s, p, tpl, is_null, rs, fold_idx


def get_resources() -> dict:
    """Returns a dict of cpus and mem-per-cpu of models."""
    return {
        "ridge": {"cpus": 1, "mem": 22},
        "lasso-pcr": {"cpus": 8, "mem": 4},
        "elasticnet-pcr": {"cpus": 8, "mem": 4},
        "pls": {"cpus": 6, "mem": 16},
        "svr-linear": {"cpus": 16, "mem": 10},
    }


def _get_users() -> list:
    """Returns a list of users actively running AV models on the DCC."""
    if not running_dcc():
        raise ValueError("_get_users must be run from the DCC!")
    users = os.environ.get("AV_USERS", "")
    if not users:
        print(
            "\tWARNING: 'AV_USERS' not set in environment. "
            + "Using only the current user."
        )
        return [getpass.getuser()]
    return users.split(",")


def find_running_jobs(
    job_only: bool = True, keep_user: bool = False
) -> dict | list:
    """Finds jobs running on the DCC across all users."""

    # Get running jobs for each user
    form = "%j" if job_only else "%j %M %i"
    users = _get_users()
    running_jobs = {}
    for u in users:
        # Get jobs via squeue
        sq_cmd = ["squeue", "-u", u, "--noheader", "--format", form]
        out = subprocess.check_output(sq_cmd, text=True)
        lines = out.strip().split("\n")
        if len(lines) == 0:
            continue

        # Only keep arousal/valence jobs
        user_jobs = []
        for x in lines:
            try:
                x2 = x if job_only else x.split(" ")[0]
                m, g, tg, t, s, p, tpl, null, rs = x2.split("_")
                rs = rs_to_set(rs, return_list=True)[0]
                get_config(m, g, tg, t, 1, s, p, tpl, rs, null)
            except ValueError:
                continue
            user_jobs.append(x)
        if user_jobs:
            running_jobs[u] = user_jobs

    if keep_user:
        return running_jobs
    return [x for jobs in running_jobs.values() for x in jobs]


def find_user_usage() -> list:
    """Finds the number of jobs, cpus, and memory used by each user."""

    usage = []
    for user in _get_users():
        cmd = (
            f"squeue -u {user} "
            "--Format='NumCPUs,MinMemory,StateCompact' --noheader | "
            "awk 'BEGIN{pending=0; jobs=0; cpu=0; mem=0} "
            '{if($3=="PD") pending++; '
            'else if($3=="R"){gsub(/G/, "", $2);'
            "   cpu+=$1; mem+=($1*$2); jobs++}} "
            "END{print pending, jobs, cpu, mem}'"
        )
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True
        )
        pending, jobs, cpu, mem = result.stdout.strip().split()
        usage.append(
            f"{user}: {jobs} jobs, {cpu} cpus, "
            + f"{mem} GB memory, {pending} queued"
        )

    return usage


def get_cfg_to_run() -> list:
    """Returns a list of tuples of regression model parameters to be run."""

    args = []
    for m, g, tg, t, s, p, tpl, is_null in [
        (m, g, tg, t, s, p, tpl, is_null)
        for m in get_model_list()
        for g in ["group"]  # , "indiv"]
        for tg in ["arousal", "valence"]
        for t in ["movies", "scenarios"]
        for s in ["all"]  # , "high", "low"]
        for p in ["smoothed"]
        for tpl in ["whole"]
        for is_null in [True, False]
        # if not (
        #     (s != "all" and (t != "movies" or m != "ridge"))
        #     or (g != "group" and
        #       (m != "ridge" or s != "all" or t != "movies"))
        # )
    ]:
        arg_dict = {
            "m": m,
            "g": g,
            "tg": tg,
            "t": t,
            "s": s,
            "p": p,
            "tpl": tpl,
            "is_null": is_null,
        }
        args.append(arg_dict)

    return args


def get_runtime_paths(style: str) -> str | os.PathLike:
    """Returns runtime paths for use in sched_progress."""

    if style == "runtime":
        path = os.path.join(figures_regression(), "_logs", "df_runtime.csv")
    elif style == "jobs":
        path = os.path.join(figures_regression(), "_logs", "df_jobs.csv")
    else:
        raise ValueError(f"Style incorrectly specified : {style}")
    check_path(path)
    return path


def get_mets_json_path() -> str | os.PathLike:
    """Returns the path for the file server metrics dict. Used in conjunction
    with SyncResults list_file server_metrics."""
    return os.path.join(figures_regression(), "_logs", "file_server_mets.json")


def get_avparam_files() -> list[str | os.PathLike]:
    """Returns a list of needed AV parametric modulation files."""
    avp_base = os.path.join(
        base_path(),
        "data_scanner_BIDS",
        "derivatives",
        "avparams",
        "level-third_model-avparams_des-*_*.gfeat",
        "cope1.feat",
    )
    avp_files = [
        "thresh_zstat1.nii.gz",
        "cluster_zstat1_std.txt",
        "lmax_zstat1_std.txt",
    ]
    avp_paths = []
    for file in avp_files:
        avp_paths.extend(glob.glob(os.path.join(avp_base, file)))
    if not avp_paths:
        raise FileNotFoundError("AV parametric modulation paths not found!")
    return avp_paths


def get_avparam_maps(
    file_style: str, target: str, task: str, file_ext: str
) -> dict[str, Path]:
    """Returns AV parametric paths positive and negative."""
    base = Path(figures_mapping()) / "maps" / "avparams"
    if not base.exists():
        raise FileNotFoundError(
            "AV parametric maps not found! "
            + "Hint: Run workflow.wf_map beforehand to copy files!"
        )
    if target == "arousal":
        target = "arous"
    elif target == "valence":
        target = "val"
    else:
        raise ValueError(f"Target incorrectly specified {target}")
    paths = {
        "pos": base / f"{file_style}_{task}_{target}Pos.{file_ext}",
        "neg": base / f"{file_style}_{task}_{target}Neg.{file_ext}",
    }
    for p in paths.values():
        if not p.exists():
            raise FileNotFoundError(
                f"AV parametric file not found: {file_style}, {target}"
            )
    return paths


def find_manuscript_figures(submission_num: int):
    """Finds figures used in the manuscript and copies them to
    the regression_av/manuscript directory."""
    if submission_num == 1:
        _find_manuscript_figures_v1()
    else:
        raise ValueError(
            f"Manuscript submission_num {submission_num} not supported!"
        )
    print("Copied manuscript figures to regression_av/manuscript!")

    # Copy CNS files into conference directory
    poster_dir = (
        Path(analysis_path()) / "manuscript" / "conference" / "cns_04-2025"
    )
    poster_dir.mkdir(parents=True, exist_ok=True)
    mri_base = Path(figures_mapping()) / "mricrogl_images"
    for cns_slice in (mri_base / "images_poster").glob("*.png"):
        tg, t = cns_slice.name.split("_")[3:5]
        new_name = f"ridge_{tg}_{t}_full_axial.png"
        dest = poster_dir / new_name
        shutil.copy(cns_slice, dest)
    print("Copied CNS maps to regression_av/manuscript!")


def _find_manuscript_figures_v1():
    """Finds figures used for manuscript submission #1.

    Other figures, ending in "manual" are manually curated. See the
    existing submission folders on file server for details.

    Notes
    -----
    Figures gathered from folders:
    Main Manuscript
    - Block AV ratings scatter plot
    - Model predictions
    - Model 2x2 boxplot
    - Ridge slices movies
    - Ridge slices scenarios valence

    Supplementals
    - Model boxplots w/ permutations (movies and scenarios)
    - Ridge evenly spaced slices
    - Ridge cluster tables
    - Parametric modulation slices, niftis, and cluster tables
    - Model runtime table and boxplot
    """

    # Get some paths to help out
    met_base = Path(figures_metrics())
    map_base = Path(figures_mapping())
    mri_base = Path(figures_mapping()) / "mricrogl_images"
    fig_names: dict[Path, str] = {}

    # Get some main manuscript single file paths
    ratings_scatter = (
        met_base
        / "ratings_block_scatter"
        / "ratings_block_scatter_group_betas.png"
    )
    fig_names[ratings_scatter] = "ms_ratings_scatter.png"
    agg_hist2d = (
        met_base
        / "model_hist2d"
        / "model_hist2d_movies_group_all_smoothed_whole.png"
    )
    fig_names[agg_hist2d] = "ms_model_predictions.png"
    model_boxplot = met_base / "model_boxplot" / "multi" / "model_box_r2.png"
    fig_names[model_boxplot] = "ms_model_boxplot.png"

    # Handle boxplot glob paths
    box_base = met_base / "model_boxplot" / "pairs"
    sp_boxplots = [
        p
        for p in list(box_base.glob("model_box_*_*_null.png"))
        if "_rmse_" not in p.name
    ]
    for p in sp_boxplots:
        t, met = p.name.split("_")[2:4]
        fig_names[p] = f"sp_null_boxplot_{t}_{met}.png"

    rt_paths = [
        met_base / "model_runtime" / "model_runtime_table.csv",
        met_base / "model_runtime" / "model_runtime_boxplot.png",
    ]
    for p in rt_paths:
        fig_names[p] = f"sp_{p.name}"

    # Handle slice, nifti, and lmax glob paths
    ms_slices = list((mri_base / "images_manuscript").glob("*.png"))
    ridge_name = "map_ridge_importance_group_*_*_all_smoothed_whole_bi"
    sp_ridge_slices = list(
        (mri_base / "images_ridge").glob(
            "ridge_group_importance_*_*_all_smoothed_whole_axial_bi.png"
        )
    )
    sp_ridge_niftis = list(
        (map_base / "maps" / "ridge").rglob(f"{ridge_name}_unsalted.nii.gz")
    )
    sp_ridge_ctables = list(
        (map_base / "maps" / "ridge").rglob(
            f"{ridge_name}_clus-fsl-lmax-form.csv"
        )
    )
    sp_avparam_slices = list(
        (mri_base / "images_avparams").glob("avparams_*_*_full_axial.png")
    )
    sp_avparam_niftis = list(
        (map_base / "maps" / "avparams").glob("thresh_zstat1_*_*.nii.gz")
    )
    sp_avparam_ctables = list(
        (map_base / "maps" / "avparams").glob("lmax_zstat1_std_*_*-form.csv")
    )
    # Also local maxima tables with only the top maxima per cluster
    sp_ridge_ctables_top1 = list(
        (map_base / "maps" / "ridge").rglob(
            f"{ridge_name}_clus-fsl-lmax-form-top1.csv"
        )
    )
    sp_avparam_ctables_top1 = list(
        (map_base / "maps" / "avparams").glob(
            "lmax_zstat1_std_*_*-form-top1.csv"
        )
    )
    for paths, (b0, b1), model, name, ms_sp in [
        (ms_slices, (3, 5), "ridge", "slice", "ms"),
        (sp_ridge_slices, (3, 5), "ridge", "slice", "sp"),
        (sp_ridge_niftis, (4, 6), "ridge", "nifti", "sp"),
        (sp_ridge_ctables, (4, 6), "ridge", "lmax", "sp"),
        (sp_ridge_ctables_top1, (4, 6), "ridge", "lmax-top1", "sp"),
        (sp_avparam_slices, (1, 3), "avparam", "slice", "sp"),
        (sp_avparam_niftis, (2, 4), "avparam", "nifti", "sp"),
        (sp_avparam_ctables, (3, 5), "avparam", "lmax", "sp"),
        (sp_avparam_ctables_top1, (3, 5), "avparam", "lmax-top1", "sp"),
    ]:
        for p in paths:
            ext = "".join(p.suffixes)
            tg, t = p.name.split("_")[b0:b1]
            tg = tg.split("-")[0].split(".")[0]
            t = t.split("-")[0].split(".")[0]
            this_p = f"{ms_sp}_{model}_{t}_{tg}_{name}{ext}"
            if (
                name in ["slice", "lmax", "lmax-top1", "nifti"]
                and ms_sp == "sp"
            ):
                fig_names[p] = os.path.join(f"{ms_sp}_{model}", this_p)
            else:
                fig_names[p] = this_p

    # Copy each path to figures with its new filename
    dest = Path(analysis_path()) / "manuscript" / "submission_1" / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    for p, new_name in fig_names.items():
        if not p.exists():
            raise FileNotFoundError(f"Did not find file: {str(p)}")
        p2 = dest / new_name
        p2.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, p2)
