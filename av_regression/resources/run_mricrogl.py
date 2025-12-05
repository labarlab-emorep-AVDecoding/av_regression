"""MRIcroGL settings to produce voxel map images.

The following .py file is to be run in the MRIcroGL scripting window.
"""

import gl  # type: ignore
import os

# set to "all", "indiv", "overlap", "poster", "manuscript", "5x2", "avparams"
start = ""
plot_single = False  # set to True to only generate one map

# Fill in with the root path to EmoRep
#   ex. /Volumes/.../EmoRep
emorep_dir = ""

# If plotting a single plot, adjust the following settings
if plot_single:
    model = "ridge"
    group = "group"
    target = "valence"  # arousal or valence
    task = "movies"  # movies or scenarios
    figure_type = "full"  # full or poster
    polarity = True


def _get_file_server_path() -> str:
    """Returns the path to file server's EmoRep folder."""
    # NOTE: adjust
    return emorep_dir


def _get_base_path() -> str:
    """Returns the path to figures_voxel-mapping."""

    return os.path.join(
        _get_file_server_path(),
        "Exp2_Compute_Emotion",
        "analyses",
        "regression_av",
        "figures_voxel-mapping",
    )


def get_colorbar_minmax():
    """Returns colorbar min/max values."""
    return (0.01, 4)


def _slice_str_full(slice_type: str):
    """Return slice str for full figures."""

    if slice_type == "axial":
        slice_str = """A 76 71 66 62 57 52;
        47 43 38 33 28 24;
        19 14 9 5 0 -5;
        -10 -14 -19 -24 -29 -33;
        -38 -43 -48 -52 -57 -62"""
    elif slice_type == "coronal":
        slice_str = """C 68 63 58 53 49 44;
        39 34 29 24 19 15;
        10 5 0 -5 -10 -15;
        -19 -24 -29 -34 -39 -44;
        -49 -53 -58 -63 -68 -73;
        -78 -83 -87 -92 -97 -102"""
    elif slice_type == "sagittal":
        slice_str = """S -68 -63 -59 -54 -49;
        -45 -40 -35 -30 -26;
        -21 -16 -12 -7 -2;
        2 7 12 16 21;
        26 30 35 40 45;
        49 54 59 63 68"""
    return slice_str


def _slice_str_poster(target: str):
    """Return slice str for poster figures.

    Used to create images presented on a poster at the
    2025 Cognitive Neuroscience Society (CNS) conference held in
    Boston, Massachusetts in March 2025.
    """

    # Both movies
    if target == "arousal":
        slice_str = """A V 0.05
        68.4 56.7 43;
        23.1 18.1 5;
        -3 -46 S X -5"""
    elif target == "valence":
        slice_str = """A V 0.05
        48.8 34 22;
        10.2 2 0;
        -12.1 -17.6 S X -4"""
    else:
        raise ValueError("Target not specified")
    return slice_str


def _slice_str_manuscript(target: str, task: str):
    """Return slice str for manuscript figures."""

    if target == "arousal" and task == "movies":
        slice_str = """A V 0.05
        70 44 28;
        18 4 -4;
        -40 -52 S X -4"""
    elif target == "valence" and task == "movies":
        slice_str = """A V 0.05
        52 28 22;
        8 2 -18;
        -32 -40 S X -4"""
    elif target == "valence" and task == "scenarios":
        slice_str = """A V 0.05
        56 46 28;
        10 -6 -18;
        -32 -40 S X 2"""
    else:
        raise ValueError(f"No match for target/task: {target}, {task}")
    return slice_str


def _slice_str_5x2(target: str, task: str):
    """Return slice str for 5x2 figures."""

    if target == "arousal" and task == "movies":
        slice_str = """A V 0.05
        70 57 45 28 18;
        4 -4 -40 -52 S X -5"""
    elif target == "valence" and task == "movies":
        slice_str = """A V 0.05
        52 28 22 8 2;
        -18 -32 -40 -52 S X -4"""
    elif target == "valence" and task == "scenarios":
        slice_str = """A V 0.05
        56 47 28 10 0;
        -5 -18 -32 -40 S X 2"""
    else:
        raise ValueError(f"No match for target/task: {target}, {task}")
    return slice_str


def _get_slice_str(
    slice_type: str,
    figure_type: str = "full",
    target: str = "",
    task: str = "",
) -> str:
    """Return slice strings depending on slice_type and figure_type."""

    if figure_type == "full":
        # Create full maps w/ evenly spaced slices
        #   I adjusted the row/col to make these look good on a page
        return _slice_str_full(slice_type)
    elif figure_type == "poster":
        # Re-create the CNS poster figures...
        return _slice_str_poster(target)
    elif figure_type == "manuscript":
        # Re-create the manuscript figures...
        return _slice_str_manuscript(target, task)
    elif figure_type == "5x2":
        # Re-create the 5x2 figures...
        return _slice_str_5x2(target, task)
    else:
        raise ValueError(f"figure_type incorrectly specified: {figure_type}")


def _get_combinations(lst: list) -> list:
    """Returns unordered combinations of a list of 2 to 4 elements."""

    if len(lst) > 4 or len(lst) < 2:
        raise ValueError("lst is the incorrect size")

    # Missing some imports so it's done out
    result = []
    n = len(lst)
    for r in range(2, n + 1):
        for i in range(n):
            for j in range(i + 1, n):
                if r == 2:
                    result.append([lst[i], lst[j]])
                for k in range(j + 1, n):
                    if r == 3:
                        result.append([lst[i], lst[j], lst[k]])
                    for m in range(k + 1, n):
                        if r == 4:
                            result.append([lst[i], lst[j], lst[k], lst[m]])

    return result


def _get_cmap(code_list: list, code: str) -> tuple:
    """Get the cmap depending on code and code_list."""

    if len(code_list) > 4:
        raise ValueError("code_list is too long")

    # If only two models, use red blue for those, then green overlap
    if len(code_list) == 2:
        base = [(255, 0, 0), (0, 0, 255)]
        if len(code) == 2:
            return base[code_list.index(code)]
        return (0, 255, 0)

    # For 3 or 4 models, individual models use the following colors
    # The single overlap will use a specified colormap
    base = [
        (220, 20, 60),  # crimson
        (0, 200, 0),  # bright green
        (30, 144, 255),  # dodger blue
        (0, 255, 255),  # cyan
    ]
    if len(code) == 2:
        return base[code_list.index(code)]
    else:
        raise ValueError(f"Wrong code supplied : {code}")

    # Old code for graphing every overlap
    #
    # if len(code_list) == 3:
    #     # Base models use red, blue, green
    #     base = [(255, 0, 0), (0, 0, 255), (0, 255, 0)]
    #     if len(code) == 2:
    #         return base[code_list.index(code)]
    #     elif len(code) == 4:
    #         # overlap two adds the colors
    #         v1 = base[code_list.index(code[0:2])]
    #         v2 = base[code_list.index(code[2:4])]
    #         return tuple(v1[i] + v2[i] for i in range(len(v1)))
    #     elif len(code) == 6:
    #         return (255, 165, 0)  # orange, wasn't used before
    #
    # if len(code_list) == 4:
    #     base = [
    #         (0, 255, 255),  # cyan
    #         (0, 200, 0),  # bright green
    #         (30, 144, 255),  # dodger blue
    #         (220, 20, 60),  # crimson
    #     ]
    #     if len(code) == 2:
    #         return base[code_list.index(code)]
    #     else:
    #         raise ValueError(f"Wrong code supplied : {code}")


def generate_map(
    model: str,
    group: str,
    target: str,
    task: str,
    figure_type: str,
    binary_str: str = "importance",
    polarity: bool = False,
    split: str = "all",
    preproc: str = "smoothed",
    tpl: str = "whole",
    plot_single: bool = False,
):
    """Graphs a single voxel map."""

    print(
        f"Generating map for: model={model}, binary={binary_str}, "
        + f"group={group}, target={target}, task={task}, "
        + f"polarity={polarity}, preproc={preproc}, tpl={tpl}"
    )

    # Misc variables
    conjunct_code = ""
    if "conjunct" in model:
        conjunct_code = model.split("conjunct")[1]
        model = "conjunct"
        binary_str = "binary"
    polarity = polarity and binary_str == "importance" and model != "conjunct"
    p_str = "_bi" if polarity else ""
    fig_type_str = (
        model
        if figure_type not in ["poster", "manuscript", "5x2"]
        else figure_type
    )

    # Create path, skip if it exists
    #   Assumes all present if third slice type exists
    slice_type = "sagittal" if figure_type == "full" else "axial"
    name = (
        f"{model}{conjunct_code}_{group}_{binary_str}_{target}_"
        + f"{task}_{split}_{preproc}_{tpl}_{slice_type}{p_str}.png"
    )
    out_path = os.path.join(
        _get_base_path(), "mricrogl_images", f"images_{fig_type_str}", name
    )
    if os.path.exists(out_path) and not plot_single:
        print("\tImages already exist! Continuing...")
        return

    # Get overlay path
    overlay_path = os.path.join(
        _get_base_path(),
        "maps",
        model,
        f"{target}_{binary_str}",
        f"map_{model}{conjunct_code}_{binary_str}_{group}_{target}_"
        + f"{task}_{split}_{preproc}_{tpl}{p_str}_unsalted.nii.gz",
    )
    if not os.path.exists(overlay_path):
        print("\tOverlay does not exist! Continuing...")
        return

    # Misc. + open background image
    gl.resetdefaults()
    gl.view(16)
    gl.loadimage("mni152")

    # Open overlay(s)
    gl.overlayload(overlay_path)
    if conjunct_code:
        # Conjunct maps use this colormap
        gl.colorname(1, "Plasma")
        gl.minmax(1, 0.01, 1)
    elif binary_str == "binary":
        # Binary maps use a single color
        r, g, b = (255, 0, 0)
        gl.colornode(1, 0, 255, r, g, b, 0)
        gl.colornode(1, 1, 255, r, g, b, 0)
        gl.colornode(1, 2, 255, r, g, b, 0)
        gl.minmax(1, 0, 1)
    else:
        # Importance maps use this colormap
        gl.colorname(1, "8redyell")
        min_val, max_val = get_colorbar_minmax()
        gl.minmax(1, min_val, max_val)
        # If polarity, load the same overlap with blue for negative values
        if polarity:
            gl.overlayload(overlay_path)
            gl.minmax(2, -min_val, -max_val)
            gl.colorname(2, "6bluegrn")

    # Create and save each slice
    slices = (
        ["axial"]
        if figure_type in ["poster", "manuscript", "5x2"] or plot_single
        else ["axial", "coronal", "sagittal"]
    )
    for slice_type in slices:
        slice_str = _get_slice_str(slice_type, figure_type, target, task)

        # Finally, make the mosaic from slice_str
        gl.mosaic(slice_str)
        gl.colorbarsize(0.03)
        gl.backcolor(255, 255, 255)  # white background
        gl.colorbarcolor(255, 255, 255, 255)  # white colorbar background

        # Save output
        if plot_single:
            continue
        name = (
            f"{model}{conjunct_code}_{group}_{binary_str}_{target}_"
            + f"{task}_{split}_{preproc}_{tpl}_{slice_type}{p_str}.png"
        )
        out_path = os.path.join(
            _get_base_path(), "mricrogl_images", f"images_{fig_type_str}", name
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        gl.savebmp(out_path)


def generate_overlap(
    model_code: str,
    group: str,
    target: str,
    task: str,
    figure_type: str,
    split: str = "all",
    preproc: str = "smoothed",
    tpl: str = "whole",
):
    """Graphs overlay voxel maps."""

    print(
        f"Generating overlap map for: code={model_code}, group={group}, "
        + f"target={target}, task={task}"
    )

    # Verify the code is alphabetical
    check = [
        model_code[idx : idx + 2]  # noqa E203
        for idx in range(0, len(model_code), 2)
    ]
    code_list = sorted(check)
    model_code = "".join(code_list)

    # Now specify model list
    mapping = {
        "e": "elasticnet",
        "l": "lasso",
        "p": "pls",
        "r": "ridge",
        "s": "svr-linear",
    }
    model_list = [
        mapping[p[0]] + ("-pcr" if p[1] == "1" else "") for p in code_list
    ]
    if len(model_list) < 2:
        raise ValueError(f"Invalid model_code : {model_code}")

    # Create path, skip if it exists
    slice_type = "sagittal"  # assumes all present if third slice type exists
    out_path = os.path.join(
        _get_base_path(),
        "mricrogl_images",
        "images_conjunct",
        f"overlap-{model_code}_{group}_{target}_"
        + f"{task}_{split}_{preproc}_whole_{slice_type}.png",
    )
    if os.path.exists(out_path):
        print("\tImages already exist! Continuing...")
        return

    # Get the paths to individual model files
    indiv_paths = []
    for x in model_list:
        path = os.path.join(
            _get_base_path(),
            "maps",
            x,
            f"{target}_importance",
            f"map_{x}_importance_{group}_{target}_"
            + f"{task}_{split}_{preproc}_{tpl}_unsalted.nii.gz",
        )
        if not os.path.exists(path):
            print(f"\tModel does not exist! Continuing... (code={x})")
            return
        indiv_paths.append(path)

    # Get the paths to overlap nifti files
    overlay_path = os.path.join(
        _get_base_path(),
        "maps",
        "conjunct",
        f"{target}_binary",
        f"map_conjunct-{model_code}_binary_{group}_{target}_"
        + f"{task}_{split}_{preproc}_{tpl}_unsalted.nii.gz",
    )
    if not os.path.exists(overlay_path):
        print("\tOverlay does not exist! Continuing...")
        return

    # Old code if graphing every overlap of the models
    # overlap_paths = []
    # overlaps = sorted(["".join(x) for x in _get_combinations(code_list)])
    # for x in overlaps:
    # path = os.path.join(
    #     _get_base_path(),
    #     "maps",
    #     "conjunct",
    #     f"{target}_binary",
    #     f"map_conjunct-{model_code}_binary_{group}_{target}_"
    #     + f"{task}_{preproc}_whole.nii.gz",
    # )
    # if not os.path.exists(path):
    #     raise ValueError(f"Overlap file missing for code : {x}")
    # overlay_paths.append(path)
    # overlap_paths = sorted(overlap_paths, key=len)

    # Misc. + open background image
    gl.resetdefaults()
    gl.view(16)
    gl.loadimage("mni152")

    # Open individuals
    mapping2 = {v: k for k, v in mapping.items()}
    for idx1, path in enumerate(indiv_paths):
        model = os.path.basename(path).split("_")[1].split("-pcr")
        code = mapping2[model[0]] + ("1" if len(model) == 2 else "0")
        gl.overlayload(path)
        gl.coloreditor(idx1 + 1)
        r, g, b = _get_cmap(code_list, code)
        gl.colornode(idx1 + 1, 0, 255, int(r / 6), int(g / 6), int(b / 6), 0)
        gl.colornode(idx1 + 1, 1, 255, r, g, b, 0)
        gl.colornode(idx1 + 1, 2, 255, r, g, b, 0)
        gl.colornode(idx1 + 1, 3, 255, r, g, b, 0)
        min_val, max_val = get_colorbar_minmax()
        gl.minmax(idx1 + 1, min_val, max_val)

    # Plot the overlap
    if len(indiv_paths) > 2:
        # this will show 2-3 of 3 models, or 2-4 of 4 models
        gl.overlayload(overlay_path)
        gl.colorname(idx1 + 2, "Plasma")
        gl.minmax(idx1 + 2, 0.01, 1)
    else:
        # this will show 2 of 2 models, true overlap
        gl.overlayload(overlay_path)
        gl.coloreditor(idx1 + 2)
        r, g, b = _get_cmap(code_list, model_code)
        gl.colornode(idx1 + 2, 0, 255, r, g, b, 0)
        gl.colornode(idx1 + 2, 1, 255, r, g, b, 0)
        gl.colornode(idx1 + 2, 2, 255, r, g, b, 0)
        gl.minmax(idx1 + 2, 0, 1)

    # Old code for graphing every overlap
    # for idx2, path in enumerate(overlap_paths):
    #     code = os.path.basename(path).split("_")[1].split("-")[1]
    #     gl.overlayload(path)
    #     gl.coloreditor(idx2 + idx1 + 2)
    #     r, g, b = _get_cmap(code_list, code)
    #     gl.colornode(idx2 + idx1 + 2, 0, 255, r, g, b, 0)
    #     gl.colornode(idx2 + idx1 + 2, 1, 255, r, g, b, 0)
    #     gl.colornode(idx2 + idx1 + 2, 2, 255, r, g, b, 0)
    #     gl.colornode(idx2 + idx1 + 2, 3, 255, r, g, b, 0)
    #     gl.minmax(idx2 + idx1 + 2, 1, 1)

    # Create a figure for each slice_str
    for slice_type in ["axial", "coronal", "sagittal"]:
        slice_str = _get_slice_str(slice_type, figure_type, target, task)

        # Finally, make the mosaic from slice_str
        gl.mosaic(slice_str)
        gl.colorbarsize(0.03)
        gl.backcolor(255, 255, 255)  # white background
        gl.colorbarcolor(255, 255, 255, 255)  # white colorbar background

        # Save output
        out_path = os.path.join(
            _get_base_path(),
            "mricrogl_images",
            "images_conjunct",
            f"overlap-{model_code}_{group}_{target}_"
            + f"{task}_all_{preproc}_whole_{slice_type}.png",
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        gl.savebmp(out_path)


def generate_avparam_map(
    overlay_pos: str, overlay_neg: str, tg: str, task: str, fig_type: str
):
    """Generate an image for parametric modulation files."""

    print(
        "Generating map for AV parametric modulation: "
        + f"target={tg}, task={task}"
    )

    # Create output path, skip if it exists
    #   Assumes all present if sagittal exists
    out_dir = os.path.join(
        _get_base_path(), "mricrogl_images", "images_avparams"
    )
    check_st = "axial" if fig_type != "full" else "sagittal"
    check_path = os.path.join(
        out_dir, f"avparams_{tg}_{task}_{fig_type}_{check_st}.png"
    )
    if os.path.exists(check_path):
        print("\tImages already exist! Continuing...")
        return

    # Check overlay path
    if not os.path.exists(overlay_pos) or not os.path.exists(overlay_neg):
        print("\tOverlay does not exist! Continuing...")
        return

    # Misc. + open background image
    gl.resetdefaults()
    gl.view(16)
    gl.loadimage("mni152")

    # Open overlay positive side
    min_val, max_val = (0.01, 8)
    gl.overlayload(overlay_pos)
    gl.colorname(1, "8redyell")
    gl.minmax(1, min_val, max_val)

    # Load the same overlap with blue for negative values
    gl.overlayload(overlay_neg)
    gl.minmax(2, min_val, max_val)
    gl.colorname(2, "6bluegrn")

    # Create and save each slice
    slices = (
        ["axial", "coronal", "sagittal"] if fig_type == "full" else ["axial"]
    )
    for slice_type in slices:
        # Finally, make the mosaic from slice_str
        gl.mosaic(_get_slice_str(slice_type, fig_type, tg, task))
        gl.colorbarsize(0.03)
        gl.backcolor(255, 255, 255)  # white background
        gl.colorbarcolor(255, 255, 255, 255)  # white colorbar background

        # Save output
        if plot_single:
            continue
        out_path = os.path.join(
            out_dir, f"avparams_{tg}_{task}_{fig_type}_{slice_type}.png"
        )
        os.makedirs(out_dir, exist_ok=True)
        gl.savebmp(out_path)


def _run_indivs():
    """Create all individual model images."""
    for m, g, tg, t, b, p, s in [
        (m, g, tg, t, b, p, s)
        for m in [
            "ridge",
            "lasso-pcr",
            "elasticnet-pcr",
            "pls",
            "svr-linear",
            "conjunct-e1l1p0r0s0",
        ]
        for g in ["group", "indiv", "mixed"]
        for tg in ["arousal", "valence", "av-arousal", "av-valence"]
        for t in ["movies", "scenarios"]
        for b in ["importance", "binary"]
        for p in [True, False]
        for s in ["all", "high", "low", "high-median", "low-median"]
    ]:
        generate_map(m, g, tg, t, "full", b, p, s)


def _run_poster():
    """Create all the poster figures."""
    for tg in ["arousal", "valence"]:
        generate_map(
            "ridge",
            "group",
            tg,
            "movies",
            "poster",
            "importance",
            polarity=True,
            split="all",
            preproc="smoothed",
            tpl="whole",
        )


def _run_manuscript():
    """Create all the figures for the manuscript."""
    for tg, t in zip(
        ["arousal", "valence", "valence"], ["movies", "movies", "scenarios"]
    ):
        generate_map(
            "ridge",
            "group",
            tg,
            t,
            "manuscript",
            "importance",
            polarity=True,
            split="all",
            preproc="smoothed",
            tpl="whole",
        )


def _run_5x2():
    """Create 5x2 figures."""
    for tg, t in zip(
        ["arousal", "valence", "valence"], ["movies", "movies", "scenarios"]
    ):
        generate_map(
            "ridge",
            "group",
            tg,
            t,
            "5x2",
            "importance",
            polarity=True,
            split="all",
            preproc="smoothed",
            tpl="whole",
        )


def _run_overlaps():
    """Create all overlap images."""
    for c, g, tg, t in [
        (c, g, tg, t)
        for c in ["e1p0s0", "e1l1r0"]
        for g in ["group", "indiv", "mixed"]
        for tg in ["arousal", "valence"]
        for t in ["movies", "scenarios"]
    ]:
        generate_overlap(c, g, tg, t, "full")


def _run_parametric():
    """Create all images of parametric modulation results."""
    base = os.path.join(_get_base_path(), "maps", "avparams")
    for fig_type, t, tg in [
        (fig_type, t, tg)
        for fig_type in ["full", "manuscript"]
        for t in ["movies", "scenarios"]
        for tg in ["arous", "val"]
        if not (
            fig_type == "manuscript" and t == "scenarios" and tg == "arous"
        )
    ]:
        av_pos = os.path.join(base, f"thresh_zstat1_{t}_{tg}Pos.nii.gz")
        av_neg = os.path.join(base, f"thresh_zstat1_{t}_{tg}Neg.nii.gz")
        tg = "arousal" if tg == "arous" else "valence"
        generate_avparam_map(av_pos, av_neg, tg, t, fig_type)


# Plot a single plot or loop through many
if plot_single:
    generate_map(
        model,
        group,
        target,
        task,
        figure_type,
        polarity=polarity,
        plot_single=plot_single,
    )
elif start:
    if start in ["indiv", "all"]:
        # Generate all the full figures
        _run_indivs()
    if start in ["overlap", "all"]:
        # Generate the overlap figures
        _run_overlaps()
    if start in ["poster", "all"]:
        # Generate the poster figures
        _run_poster()
    if start in ["5x2", "all"]:
        # Generate the 5x2 figures
        _run_5x2()
    if start in ["manuscript", "all"]:
        # Generate the manuscript figures
        _run_manuscript()
    if start in ["avparams", "all"]:
        # Generate the valence overlap figures
        _run_parametric()
