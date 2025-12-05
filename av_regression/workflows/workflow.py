"""Collection of workflows.



To conduct the full analysis, run...
1. wf_ratings to collect the ratings.
    After this, wf_graphing can be run to visualize ratings.
2. wf_model with a specified model.
3. wf_map to map coefficients.

wf_all : Runs all workflows
wf_ratings : Collect ratings
wf_map : Map all available coefficients
wf_map_pdfs : Generate pdfs of map images for each model and task
wf_graphing : Generate all graphs
wf_graph_ratings : Generate arousa/valence figures
wf_graph_metrics : Generate figures from MVPA results
wf_manuscript : Gathers files across various directories used in the
    manuscript and moves them to regression_av/manuscript/ directory.

"""

import glob
from multiprocessing import Pool
import os
from pathlib import Path
import platform
import shutil
from av_regression.resources import (
    graph_metrics,
    graph_ratings,
    map_voxels,
    read_data,
    variables,
)


def wf_all():
    """Runs all workflows."""
    wf_ratings()
    wf_graphing()
    wf_map()
    wf_manuscript()


def wf_ratings():
    """Collect ratings.

    To be run on the lab server."""
    read_data.collect_ratings()


def wf_map(
    preproc: str = "smoothed",
    tpl: str = "whole",
    av_included: bool = False,
    get_afni: bool = False,
):
    """Map all available coefficients. Optionally generate AFNI images.

    To be run on the lab server."""

    # Check arguments
    if preproc not in ["smoothed", "scaled"]:
        raise ValueError(f"Unexpected argument for preproc : {preproc}")
    if tpl not in variables.get_all_tpls():
        raise ValueError(f"Unexpected argument for tpl : {tpl}")

    # For later visualization, copy mricrogl script to folder for external use
    # (so that the script can be used easily and still tracked in github...)
    src = os.path.join(
        os.getcwd(), "av_regression", "resources", "run_mricrogl.py"
    )
    dest = os.path.join(variables.figures_mapping(), "run_mricrogl.py")
    if os.path.exists(src):
        shutil.copy(src, dest)
        print(f"Copied run_mricrogl.py to: {dest}")
    else:
        print(f"Could not copy run_mricrogl.py to: {dest}")

    # Also copy AV parametric paths to figures_voxel-mapping for follow-up
    for p in variables.get_avparam_files():
        p = Path(p)
        _, _, task, target = p.parent.parent.name.split("_")
        task = task.replace("des-", "")[:-2]
        target = target.replace(".gfeat", "")
        file_ext = "".join(p.suffixes)
        new = p.name.replace(file_ext, "") + f"_{task}_{target}" + file_ext
        dest = Path(variables.figures_mapping()) / "maps" / "avparams" / new
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dest)
    print("AV parametric modulation files are now available in maps!")

    # Use the shared FSL installation on the lab server if FSLDIR isn't set
    if (
        "FSLDIR" not in os.environ
        and os.environ["LS2_PLATFORM"] in platform.uname().node
    ):
        print("FSLDIR is being set to the shared lab server FSL install!")
        fsl_install = "/usr/share/fsl"
        add_path = os.path.join(fsl_install, "6.0.6.4", "share", "fsl", "bin")
        if not os.path.exists(fsl_install):
            raise FileNotFoundError(
                "Shared lab server FSL install not found at "
                f"expected path: {fsl_install}"
            )
        if not os.path.exists(add_path):
            raise FileNotFoundError(
                "Shared lab server FSL install not found at "
                f"expected path: {add_path}"
            )
        os.environ["FSLDIR"] = fsl_install
        os.environ["PATH"] = os.pathsep.join([add_path, os.environ["PATH"]])
        os.environ["FSLOUTPUTTYPE"] = "NIFTI_GZ"
        print("\tShared FSL install identified and set!")
    elif "FSLDIR" not in os.environ:
        raise FileNotFoundError("FSLDIR must be set in the environment!")
    else:
        print("FSL installation has been identified!")

    # Get all the coef. paths
    coef_paths = glob.glob(
        os.path.join(
            variables.analysis_path(),
            "figures_regression",
            "figures_*",
            f"*_{preproc}_{tpl}",
            "df-coef",
            "df-coef_*_rs-1.csv",
        )
    )

    # Remove certain paths
    coef_paths = [
        x
        for x in coef_paths
        if (
            (name := os.path.basename(x))  # walrus := in python >= 3.8
            and f"_preproc-{preproc}_" in name  # constrain preproc
            and f"_tpl-{tpl}" in name  # constrain tpl
            and "_sub-" not in name  # no subset models
            and "_ridge-pcr_" not in name  # redundant model
            and "_svr-linear-pcr_" not in name  # redundant model
            and "_lasso_" not in name  # redundant model
            and "_elasticnet_" not in name  # redundant model
            and "linearsvr" not in name  # unused model
            and "_split-high-median_" not in name  # only high/low
            and "_split-low-median_" not in name  # only high/low
            and "_mixed_" not in name  # only group
            and (av_included or "_target-av" not in name)  # optionally AV
        )
    ]

    # Now, produce the .nii.gz files, multiprocessing over coef_paths
    with Pool(variables.cpu_num()) as pool:
        pool.map(_write_coef, coef_paths)

    # Also, produce conjunct maps
    mask = map_voxels.ImportanceMask()
    combinations = ["e1l1r0", "e1l1p0r0s0"]
    for c, g, tg, t, s in [
        (c, g, tg, t, s)
        for c in combinations
        for g in ["group"]  # could add conjunct for: "indiv", "mixed"]
        for tg in ["arousal", "valence"]
        for t in ["movies", "scenarios"]
        for s in ["all"]
        if not (
            (s != "all" and g != "group") or (s != "all" and t != "movies")
        )
    ]:
        try:
            _ = mask.conjunct_analysis(
                c, g, tg, t, s, preproc, tpl, cluster=True
            )
        except FileNotFoundError as e:
            print(f"\t\tError encountered : {e}")

    # Merge AV parametric modulation files
    for tg, t in [
        (tg, t)
        for tg in ["arousal", "valence"]
        for t in ["movies", "scenarios"]
    ]:
        mask._merge_avparams(tg, t)

    # And generate afni images and pdfs if desired
    if get_afni:
        map_voxels.map_afni()
        map_voxels.gen_pdfs("afni")

    # First, mricrogl images need to be generated externally
    #   But it'll use what it has, if anything
    map_voxels.gen_pdfs("mricrogl")


def _write_coef(coef_path: str | os.PathLike):
    """Writes a single coefficient path if applicable."""

    # Initialize variables using the path
    mask = map_voxels.ImportanceMask()
    splits = os.path.basename(coef_path).split(".csv")[0].split("_")
    model = splits[1]
    group = splits[2]
    target = splits[3].split("target-")[-1]
    task = splits[4].split("task-")[-1]
    split = splits[5].split("split-")[-1]
    for binary, polarity in zip([False, False, True], [True, False, False]):
        if not variables.allow_map(
            model, group, target, task, split, binary, polarity
        ):
            continue

        # Finally, write the coefficients nifti file
        _ = mask.coef_mask(
            model_name=model,
            group_name=group,
            target_name=target,
            task_name=task,
            preproc_type=splits[6].split("preproc-")[-1],
            tpl_type=splits[7].split("tpl-")[1],
            split_name=split,
            subset=1,
            binary=binary,
            cluster=True,
            polarity=polarity,
        )


def wf_map_pdfs():
    """Generate pdfs of map images from MRIcroGL and AFNI
    for each model and task."""
    map_voxels.gen_pdfs("mricrogl")
    map_voxels.gen_pdfs("afni")


def wf_graphing():
    """Generate all graphs."""
    graph_ratings.graph_all_ratings()
    graph_metrics.graph_all_performance()


def wf_graph_ratings():
    """Generate arousa/valence figures."""
    graph_ratings.graph_all_ratings()


def wf_graph_metrics():
    """Generate figures from MVPA results."""
    graph_metrics.graph_all_performance()


def wf_manuscript(submission_number: int = 1):
    """Gathers figures across various directories used in the manuscript and
    copies them to regression_av/manuscript/ directory."""
    variables.find_manuscript_figures(submission_number)
