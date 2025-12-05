"""Methods for visualization of model results.

graph_all_performance : Run all model performance visualization methods.
get_metrics_table : Creates a table from regression metrics.
graph_metrics_bar : Graph bar plots of model metrics.
graph_agg_pred : Graphs 2d histograms of model predictions for each target
    each model.
graph_model_dist : Graphs distributions of model performance with null models.
"""

import glob
import os
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from av_regression.resources import variables


def graph_all_performance():
    """Run all model performance visualization methods."""

    df = get_metrics_table(to_save=True)
    for s in ["all", "high", "low"]:
        graph_metrics_bar(df, group="group", split=s, add_av=False)
    # graph_metrics_bar(df, group="mixed", split="all", add_av=False)
    # graph_metrics_bar(df, group="indiv", split="all", add_av=False)
    graph_metrics_box(include_null=False, style="multi")
    graph_metrics_box(include_null=True, style="pair")
    graph_metrics_box(include_null=False, style="pair")
    graph_agg_pred("movies")
    graph_agg_pred("scenarios")
    graph_model_dist()
    graph_runtimes()


def _get_metrics_paths() -> list:
    """Collects base paths for metrics files in figures_regression."""

    # Get all paths
    #   (Only returns paths without subset and whole-brain)
    base_paths = glob.glob(
        os.path.join(
            variables.figures_regression(),
            "figures_*",
            "*_whole",
            "metrics",
        )
    )

    # Remove redundant metrics
    base_paths = [
        x for x in base_paths if "_ridge-pcr_" not in os.path.basename(x)
    ]

    return base_paths


def get_metrics_table(to_save: bool = True) -> pd.DataFrame:
    """Creates a table from regression metrics."""

    print("Writing metrics table...")

    # Get metrics
    metrics_paths = _get_metrics_paths()

    # Get data for each metrics csv
    df = pd.DataFrame()
    for path in metrics_paths:
        # Get model iterations
        reps = glob.glob(os.path.join(path, "*.csv"))
        if len(reps) == 0:
            continue
        nreps = glob.glob(
            os.path.join(
                path.replace("metrics", "null_metrics"), "rs_*", "*.csv"
            )
        )

        # Get misc information
        splits = os.path.basename(reps[0]).split(".csv")[0].split("_")
        results = {
            "Template": splits[7].split("tpl-")[-1],
            "Preproc": splits[6].split("preproc-")[-1],
            "Task": splits[4].split("task-")[-1],
            "Group": splits[2],
            "Target": splits[3].split("target-")[-1],
            "Split": splits[5].split("split-")[-1],
            "Model": splits[1],
            "iterations": len(reps),
            "null_iterations": len(nreps),
        }

        # Get results across all iterations, null too
        df_reps = pd.DataFrame()
        for rep in reps:
            df_rep = pd.read_csv(rep, header=0, index_col=0)
            df_reps = pd.concat([df_reps, df_rep.mean().to_frame().T])
        df_nreps = pd.DataFrame()
        for rep in nreps:
            df_nrep = pd.read_csv(rep, header=0, index_col=0)
            df_nreps = pd.concat([df_nreps, df_nrep.mean().to_frame().T])

        # Get the values
        tg = results["Target"]
        tg_list = ["arousal", "valence"] if tg == "av" else [tg]
        names = ["r2", "rmse", "rmse-base", "corr-spearman", "corr-pearson"]
        for tg in tg_list:
            for m in names:
                # Metrics
                avg = df_reps[f"{m}_{tg}"].mean()
                std = df_reps[f"{m}_{tg}"].std()
                results[f"{m}-{tg}_mean"] = avg
                results[f"{m}-{tg}_std"] = std
                if len(reps) > 1:
                    results[f"{m}_{tg}_val"] = (
                        f"{round(avg, 3)} +/- {round(std, 3)}"
                    )
                else:
                    results[f"{m}_{tg}_val"] = f"{round(avg, 3)} +/- ???"

                # Also compare each metric to null iterations
                if len(nreps) < 100:
                    continue
                if m == "rmse-base":
                    continue
                # p-value estimated from number of null repetitions out-scoring
                #   the mean score from the regular model repetitions
                met = f"{m}_{tg}"
                score = df_reps[met].mean()
                if "rmse" in m and "base" not in m:
                    results[f"p-{m}-{tg}"] = (
                        np.sum(df_nreps[met] <= score) + 1.0
                    ) / (len(df_nreps[met]) + 1)
                else:
                    results[f"p-{m}-{tg}"] = (
                        np.sum(df_nreps[met] >= score) + 1.0
                    ) / (len(df_nreps[met]) + 1)

        # Update the df
        df = pd.concat([df, pd.DataFrame([results])], ignore_index=True)

    # Get a version w/ mean and std to return
    df1 = df.drop(columns=[x for x in df.columns if "_val" in x])

    # Save formatted and unformatted version
    if to_save and not df.empty:
        save_path = variables.figures_performance("performance")
        df1.to_csv(os.path.join(save_path, "df_performance.csv"))
        df1[(df1["iterations"] >= 25) & (df1["null_iterations"] > 0)].to_csv(
            os.path.join(save_path, "df_performance_short.csv")
        )
        df2 = df.set_index(
            ["Task", "Group", "Target", "Split", "Model", "Preproc"]
        )
        df2 = df2.drop(
            columns=[x for x in df2.columns if "_mean" in x or "_std" in x]
        )
        df2.sort_index(inplace=True)
        df2 = df2.T
        df2.to_csv(os.path.join(save_path, "df_performance_formatted.csv"))
        print("Saved performance dataframes!")

    return df1


def graph_metrics_bar(
    df: pd.DataFrame = pd.DataFrame(),
    group: str = "group",
    split: str = "all",
    add_av: bool = False,
    single: bool = False,
):
    """Graph bar plots of model metrics."""

    print(f"Writing metrics bar plots: {group}, {split}")

    # Get metrics and constrain certain settings
    if df.empty:
        df = get_metrics_table(to_save=False)
    df = df[df["Template"] == "whole"]
    df = df[df["Preproc"] == "smoothed"]
    df = df[df["Group"] == group]
    df = df[df["Split"] == split]

    # Create a bar plot for each target,
    #   either single images or in a 2x2 grid
    if single:
        _graph_metrics_bar_singles(df, group, split, add_av)
    else:
        _graph_metrics_bar_multis(df, group, split, add_av)


def _graph_metrics_bar_singles(
    df: pd.DataFrame, group: str, split: str, add_av: bool
):
    """Generates images of single metric bar plots."""

    for task, tg, m in [
        (task, tg, m)
        for task in ["movies", "scenarios"]
        for tg in ["arousal", "valence"]
        for m in [
            f"r2-{tg}",
            f"rmse-{tg}",
            # f"corr-spearman-{tg}",
            f"corr-pearson-{tg}",
        ]
    ]:
        _, ax = plt.subplots(1, 1, figsize=(4, 4))
        # _graph_metrics_bar_single(df_sub, t, task, group, split, add_av)
        err = _populate_bar_ax(ax, m, task, tg, df, add_av, single=True)
        if err != "":
            plt.close()
            continue
        plt.tight_layout()
        av_str = "_av" if add_av else ""
        save_path = os.path.join(
            variables.figures_performance("bar"),
            "singles",
            f"model_bar_{m}_{group}_{split}_smoothed{av_str}.png",
        )
        variables.check_path(save_path)
        plt.savefig(save_path)
        plt.close()


def _graph_metrics_bar_multis(
    df: pd.DataFrame, group: str, split: str, add_av: bool
):
    """Generates images with 2x2 metric bar plots."""

    # For 2x2 metric bar plots
    for m in ["r2", "corr-pearson", "rmse"]:
        _, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8, 8))
        err1 = _populate_bar_ax(
            ax1, f"{m}-arousal", "movies", "arousal", df, add_av
        )
        err2 = _populate_bar_ax(
            ax2, f"{m}-valence", "movies", "valence", df, add_av
        )
        err3 = _populate_bar_ax(
            ax3, f"{m}-arousal", "scenarios", "arousal", df, add_av
        )
        err4 = _populate_bar_ax(
            ax4, f"{m}-valence", "scenarios", "valence", df, add_av
        )
        if any([err1, err2, err3, err4]):
            plt.close()
            continue

        # Save this figure
        plt.tight_layout()
        av_str = "_av" if add_av else ""
        save_path = os.path.join(
            variables.figures_performance("bar"),
            f"model_bar_{m}_{group}_{split}_smoothed{av_str}.png",
        )
        variables.check_path(save_path)
        plt.savefig(save_path)
        plt.close()


def _populate_bar_ax(
    ax: plt.Axes,
    m: str,
    task: str,
    tg: str,
    df: pd.DataFrame,
    add_av: bool = False,
    single: bool = False,
) -> str:
    """Populate a single bar plot ax."""

    # Get data
    df = df[df["Task"] == task]
    df_t = df[df["Target"] == tg].set_index("Model")
    if add_av:
        df_av = df[df["Target"] == "av"].set_index("Model")
    if df_t.empty:
        return "err"
    for x in variables.get_model_list(styled=False):
        if x not in df_t.index:
            # print(f"\t{x} not in df_t.index: {df_t.index}")
            return "err"

    # Create the figure and collect values
    models = variables.get_model_list(styled=False)
    models_styled = variables.get_model_list(styled=True)
    model_vals = [df_t.loc[x][f"{m}_mean"] for x in models]
    model_stds = [df_t.loc[x][f"{m}_std"] for x in models]
    colors = ["k" for _ in models]

    # If RMSE, add a baseline value
    if "rmse" in m:
        models_styled.append("Baseline")
        model_vals.append(df_t[f"rmse-base-{tg}_mean"].iloc[0])
        model_stds.append(df_t[f"rmse-base-{tg}_std"].iloc[0])
        colors.append("tab:green")

    # Add AV values if desired
    if add_av and not df_av.empty:
        av_models = df_av.index.to_list()
        model_vals_av = [
            df_av.loc[x][f"{m}_mean"] if x in av_models else np.nan
            for x in models
        ]
        model_stds_av = [
            df_av.loc[x][f"{m}_std"] if x in av_models else np.nan
            for x in models
        ]
        ax.errorbar(
            [x + 0.25 for x in range(len(models))],
            model_vals_av,
            yerr=model_stds_av,
            color="tab:orange",
            fmt="." if task == "movies" else "x",
            capsize=5,
            alpha=0.8,
            label="2-Target",
            markersize=10 if task == "movies" else None,
        )

    # And finally add the models
    ax.errorbar(
        models_styled,
        model_vals,
        yerr=model_stds,
        color="k",
        fmt="." if task == "movies" else "x",
        capsize=5,
        alpha=0.8,
        label="Model",
        markersize=10 if task == "movies" else None,
    )

    # Misc. settings
    ax.set_xticks(range(len(models_styled)))
    ax.set_xticklabels(models_styled, rotation=45, ha="right", fontsize=12)
    m_str = m.split(f"-{tg}")[0]
    m_str = m_str.replace("r2", r"$R^2$")
    m_str = m_str.replace("corr-spearman", "Spearman's Correlation")
    m_str = m_str.replace("corr-pearson", "Pearson's Correlation")
    m_str = m_str.replace("rmse", "RMSE")
    if tg == "arousal" and not single:
        ax.set_ylabel(f"{task.capitalize()}\n\n{m_str}", fontsize=14)
    elif single:
        ax.set_ylabel(m_str, fontsize=12)
    if task == "movies" and not single:
        ax.set_title(tg.capitalize(), fontsize=14)
    ax.grid(linestyle="--", axis="y", alpha=0.8)
    if add_av:
        ax.legend()


def graph_agg_pred(
    task: str,
    group: str = "group",
    split: str = "all",
    preproc: str = "smoothed",
    tpl: str = "whole",
):
    """Graphs 2d histograms of model predictions for each target each model
    on the first random_state."""

    print(f"Generating predictions plot: {group}, {split}, {preproc}, {tpl}")

    # Specify models and their colormaps
    models = variables.get_model_list()
    cmaps = ["Blues", "Oranges", "Greens", "Reds", "Purples"]

    # Get the performance table
    df_mets = get_metrics_table(to_save=False)
    df_mets.set_index(
        ["Template", "Preproc", "Task", "Group", "Target", "Split", "Model"],
        drop=True,
        inplace=True,
    )

    # Create a figure
    fig, ax_tuple = plt.subplots(2, 5, figsize=(22.5, 8))
    for (target, model), ax in zip(
        [
            (target, model)
            for target in ["arousal", "valence"]
            for model in models
        ],
        ax_tuple.flatten(),
    ):
        # Get paths for later
        cfg = variables.get_config(
            model,
            group,
            target,
            task,
            1,
            split,
            preproc,
            tpl,
            -1,  # Only graphs the first random state
            False,
        )
        pred_path = variables.figures_regression(
            cfg, "df-pred", filetype="csv"
        )

        # Get x and y values
        df_pred = pd.read_csv(pred_path, header=0, index_col=0)
        fold_cols = [f"{target}_fold{idx}" for idx in range(5)]
        pred_cols = [f"{target}_pred_fold{idx}" for idx in range(5)]
        x_val = np.nanmean(df_pred[fold_cols].values, axis=1)
        y_val = np.nanmean(df_pred[pred_cols].values, axis=1)

        # Get and adjust the colormaps
        cmap = cmaps[models.index(model)]
        base = plt.colormaps[cmap]
        colors = base(np.linspace(0, 1, 256))
        colors[0] = [1, 1, 1, 1]  # set first color to white
        cmap = ListedColormap(colors)

        # Create hist2d
        s = 0.2
        bins = np.arange(1 - s / 2, 9 + s, s)
        h = ax.hist2d(x_val, y_val, bins=bins, cmap=cmap, density=True)
        fig.colorbar(h[3], ax=ax)

        # Get metrics
        met_row = df_mets.loc[
            (tpl, preproc, task, group, target, split, model)
        ]
        r2 = (
            f"{round(met_row[f'r2-{target}_mean'], 3):.3f}"
            + f" ± {round(met_row[f'r2-{target}_std'], 3):.3f}"
        )

        if f"p-r2-{target}" not in met_row:
            p_str = ""
        else:
            p = float(met_row[f"p-r2-{target}"])
            p_str = _get_p_str(p)

        # And generate overlay text
        if p_str:
            text = f"$\\it{{R}}^{{2}}$ = {r2}\n{p_str}"
        else:
            text = f"$\\it{{R}}^{{2}}$ = {r2}"

        # Could add linear fit, but it makes the figure a bit messy
        # m, b = np.polyfit(x_val, y_val, 1)
        # ax.plot(
        #     x_val, m * x_val + b, linestyle="--", color="tab:red", alpha=0.6
        # )

        # Add ideal trend
        ax.plot([1, 9], [1, 9], linestyle="--", color="k", alpha=0.6)
        ax.grid(linestyle="--", alpha=0.4)

        # Misc. attributes
        ax.text(
            0.05,
            0.95,
            text,
            transform=ax.transAxes,
            fontsize=14,
            verticalalignment="top",
            horizontalalignment="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
        fig.text(0.5, -0.01, "Rating", ha="center", fontsize=16)
        fig.text(
            -0.01,
            0.5,
            "Predicted Rating",
            va="center",
            rotation="vertical",
            fontsize=16,
        )
        ax.set_xticks(range(1, 10))
        ax.set_yticks(range(1, 10))
        if target == "arousal":  # top row
            ax.set_title(variables.style_model(model), fontsize=16)
        if model == models[0]:  # left side
            ax.set_ylabel(target.capitalize(), fontsize=16)

    fig.suptitle(f"Aggregated Predictions ({task.capitalize()})", fontsize=16)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            variables.figures_performance("hist2d"),
            f"model_hist2d_{task}_{group}_{split}_{preproc}_{tpl}.png",
        ),
        bbox_inches="tight",
    )
    plt.close()


def _collect_iterations(paths: list, tg: str) -> dict:
    """Collect metrics from iterations of a model."""

    vals = {"r2": [], "SpCorr": [], "PrCorr": [], "RMSE": []}
    for path in paths:
        df = pd.read_csv(path, header=0, index_col=0)
        vals["r2"].append(df[f"r2_{tg}"].mean())
        vals["SpCorr"].append(df[f"corr-spearman_{tg}"].mean())
        vals["PrCorr"].append(df[f"corr-pearson_{tg}"].mean())
        vals["RMSE"].append(df[f"rmse_{tg}"].mean())

    return vals


def graph_model_dist():
    """Graphs distributions of model performance with null models."""

    print("Generating distribution plots...")
    for m, tg, t in [
        (m, tg, t)
        for m in variables.get_model_list(styled=False)
        for tg in ["arousal", "valence"]
        for t in ["movies", "scenarios"]
    ]:
        _graph_model_dist_single(m, tg, t)


def _graph_model_dist_single(model: str, target: str, task: str):
    """Graph the distribution of a model's performance."""

    # Arguments for null model
    group = "group"
    split = "all"
    preproc = "smoothed"
    tpl = "whole"

    # This is the test we are looking at
    this_test = os.path.join(
        variables.figures_regression(),
        f"figures_{model}",
        f"{group}_{target}_{task}_{split}_{preproc}_{tpl}",
    )

    # Collect the metrics from all iterations
    files = glob.glob(os.path.join(this_test, "metrics", "*.csv"))
    vals = _collect_iterations(files, target)
    files_null = glob.glob(
        os.path.join(this_test, "null_metrics", "rs_*", "*.csv")
    )
    vals_null = _collect_iterations(files_null, target)
    if len(files_null) < 100:
        # print(f"WARNING: {len(files_null)} null models. Stopping...")
        return

    for met in ["r2", "PrCorr"]:
        # Calculate p-value
        model_score = np.median(vals[met])
        p_val = (np.sum(vals_null[met] >= model_score) + 1.0) / (
            len(vals_null[met]) + 1
        )

        # Create the figure
        _, ax = plt.subplots(1, 1, figsize=(6, 4))

        # Plot the histograms
        s = 0.01
        bin_min = np.floor(np.nanmin(vals[met] + vals_null[met]) * 100) / 100
        bin_max = np.ceil(np.nanmax(vals[met] + vals_null[met]) * 100) / 100
        s = (
            0.01
            if bin_max - bin_min > 0.3
            else (0.001 if bin_max - bin_min < 0.1 else 0.005)
        )
        bins = np.arange(bin_min - s, bin_max + s, s)
        ax.hist(
            vals_null[met],
            bins=bins,
            alpha=0.8,
            color="tab:blue",
            density=True,
            label="Permuted Labels",
        )
        ax.hist(
            vals[met],
            bins=bins,
            alpha=0.8,
            color="tab:orange",
            density=True,
            label="True Labels",
        )

        # Add markers
        ax.axvline(
            np.mean(vals[met]), color="r", linestyle="--", label="True Mean"
        )
        ax.axvline(
            np.nanpercentile(vals_null[met], 95),
            color="k",
            linestyle="--",
            label="Perm. 95th Percentile",
        )

        # Misc settings
        p_str = _get_p_str(p_val)
        ax.set_title(
            f"{variables.style_model(model)} Performance Distribution"
            + f" ({target.capitalize()}, {task.capitalize()})\n{p_str}"
        )
        xlabel = r"$R^2$" if met == "r2" else met
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(loc="upper center")
        ax.grid(linestyle="--", alpha=0.8)

        plt.savefig(
            os.path.join(
                variables.figures_performance("dist"),
                f"dist_{model}_{group}_{target}_"
                + f"{task}_{split}_{preproc}_{tpl}_{met.lower()}.png",
            )
        )
        plt.close()


def graph_metrics_box(include_null: bool = False, style: str = "single"):
    """Produces metrics box plots in various styles."""

    print(
        "Writing metrics boxplots: "
        + f"include_null={include_null}, style={style}"
    )

    if "single" in style:
        _graph_metrics_box_singles(include_null)
    elif "pair" in style:
        _graph_metrics_box_pairs(include_null)
    else:
        _graph_metrics_box_multis(include_null)


def _graph_metrics_box_singles(include_null: bool):
    """Generates images of single metric box plots."""

    for task, target, m in [
        (task, target, m)
        for task in ["movies", "scenarios"]
        for target in ["arousal", "valence"]
        for m in ["r2", "corr-pearson", "rmse"]
    ]:
        _, ax = plt.subplots(1, 1, figsize=(4, 4))
        _populate_box_ax(ax, target, task, m, include_null, "single")
        plt.tight_layout()
        null_str = "_null" if include_null else ""
        save_path = os.path.join(
            variables.figures_performance("boxplot"),
            "singles",
            f"model_box_{target}_{task}_{m}{null_str}.png",
        )
        variables.check_path(save_path)
        plt.savefig(save_path)
        plt.close()


def _graph_metrics_box_pairs(include_null: bool):
    """Generates images with 1x2 metric box plots."""

    for task, m in [
        (task, m)
        for task in ["scenarios", "movies"]
        for m in ["r2", "corr-pearson", "rmse"]
    ]:
        _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
        _populate_box_ax(ax1, "arousal", task, m, include_null, "pair")
        _populate_box_ax(ax2, "valence", task, m, include_null, "pair")

        # Save this figure
        plt.tight_layout()
        null_str = "_null" if include_null else ""
        save_path = os.path.join(
            variables.figures_performance("boxplot"),
            "pairs",
            f"model_box_{task}_{m}{null_str}.png",
        )
        variables.check_path(save_path)
        plt.savefig(save_path)
        plt.close()


def _graph_metrics_box_multis(include_null: bool):
    """Generates images with 2x2 metric box plots."""

    for m in ["r2", "corr-pearson", "rmse"]:
        _, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8, 8))

        _populate_box_ax(ax1, "arousal", "movies", m, include_null, "multi")
        _populate_box_ax(ax2, "valence", "movies", m, include_null, "multi")
        _populate_box_ax(ax3, "arousal", "scenarios", m, include_null, "multi")
        _populate_box_ax(ax4, "valence", "scenarios", m, include_null, "multi")

        # Save this figure
        plt.tight_layout()
        null_str = "_null" if include_null else ""
        save_path = os.path.join(
            variables.figures_performance("boxplot"),
            "multi",
            f"model_box_{m}{null_str}.png",
        )
        variables.check_path(save_path)
        plt.savefig(save_path)
        plt.close()


def _populate_box_ax(
    ax: plt.Axes,
    target: str,
    task: str,
    metric: str,
    include_null: bool,
    style: str,
):
    """Populate a single boxplot ax."""

    models = variables.get_model_list()
    true_scores = []
    null_scores = []
    for model in models:
        # Get metrics for actual and null repetitions
        path = os.path.join(
            variables.figures_regression(),
            f"figures_{model}",
            f"group_{target}_{task}_all_smoothed_whole",
            "metrics",
            "*.csv",
        )
        rep_paths = glob.glob(path)
        reps = []
        for rep in rep_paths:
            df_rep = pd.read_csv(rep, header=0, index_col=0)
            reps.append(df_rep.mean().to_frame().T)
        df_reps = pd.concat(reps).reset_index(drop=True)
        true_scores.append(df_reps[f"{metric}_{target}"].to_list())

        if include_null:
            # Considering how many null_metrics there are now, it would
            #   be helpful to collect all paths once higher up...
            nrep_paths = glob.glob(
                path.replace("metrics", "null_metrics/rs_*")
            )
            if not nrep_paths:
                null_scores.append([])
                continue
            nreps = []
            for nrep in nrep_paths:
                df_nrep = pd.read_csv(nrep, header=0, index_col=0)
                nreps.append(df_nrep.mean().to_frame().T)
            df_nreps = pd.concat(nreps).reset_index(drop=True)
            null_scores.append(df_nreps[f"{metric}_{target}"].to_list())

    if include_null:
        data = []
        positions = []
        colors = []
        spread = 0.1
        for idx in range(len(models)):
            data.append(true_scores[idx])
            data.append(null_scores[idx])
            positions.extend([idx, idx + spread])
            colors.extend(["tab:blue", "tab:orange"])
    else:
        spread = 0
        data = true_scores
        positions = [idx for idx in range(len(models))]
        colors = ["tab:blue" for _ in range(len(models))]

    # Boxplot without built-in fliers
    bp = ax.boxplot(
        [np.array(d)[~np.isnan(d)] for d in data],  # remove any NaN
        positions=positions,
        widths=0.5,
        patch_artist=True,
        showfliers=False,  # hide default outliers
        medianprops=dict(color="black"),
    )

    # Color boxes with transparency
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # Manually plot outliers
    for d, pos, color in zip(data, positions, colors):
        if not d:
            continue
        d = np.array(d)
        q1 = np.nanpercentile(d, 25)
        q3 = np.nanpercentile(d, 75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = d[(d < lower) | (d > upper)]
        if len(outliers) > 0:
            jittered_x = np.random.normal(
                loc=pos, scale=0.05, size=len(outliers)
            )
            ax.scatter(jittered_x, outliers, color=color, alpha=0.6, s=10)

    # Misc. attributes
    ax.set_xticks([i + spread / 2 for i in range(len(models))])
    ax.set_xticklabels(
        variables.get_model_list(styled=True),
        rotation=45,
        ha="right",
        fontsize=12,
    )
    # Adjusting R2 scenarios a bit
    # if include_null and metric == "r2" and task == "scenarios":
    #     null_min = np.min([np.min(x) for x in null_scores])
    #     if null_min < -0.05:
    #         adj_min = np.min([np.median(x) for x in null_scores]) - 0.005
    #         ax.set_ylim(bottom=adj_min)
    m_str = metric.replace("r2", r"$R^2$")
    m_str = m_str.replace("corr-spearman", "Spearman's Correlation")
    m_str = m_str.replace("corr-pearson", "Pearson's Correlation")
    m_str = m_str.replace("rmse", "RMSE")
    if target == "arousal" and "single" not in style:
        ax.set_ylabel(f"{task.capitalize()}\n\n{m_str}", fontsize=14)
    elif "single" in style:
        ax.set_ylabel(m_str, fontsize=12)
    if task == "movies" and "single" in style or "pair" in style:
        ax.set_title(target.capitalize(), fontsize=14)
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    if include_null:
        legend_handles = [
            Patch(color="tab:blue", alpha=0.4, label="True"),
            Patch(color="tab:orange", alpha=0.4, label="Null"),
        ]
        ax.legend(handles=legend_handles)


def _get_p_str(p: float) -> str:
    """Returns a str describing the p-value."""
    if np.isnan(p):
        return ""
    elif p > 0.05:
        return "N.S."
    elif p < 0.001:
        return "p < 0.001"
    else:
        return f"p = {round(p, 3):.3f}"


def graph_runtimes():
    """Graphs boxplots of model runtimes."""

    print("Creating runtime figures...")

    # Misc variables
    resources = variables.get_resources()
    color_src = {
        "ridge": "tab:blue",
        "elasticnet-pcr": "tab:orange",
        "lasso-pcr": "tab:green",
        "pls": "tab:red",
        "svr-linear": "tab:purple",
    }
    models = variables.get_model_list(styled=True)
    colors_model = [color_src[m.lower()] for m in models]

    # Get reports for each model
    labels: list[str] = []
    colors: list[str] = []
    data: dict[str, list[list[float]]] = {"Core Hours": [], "GB Hours": []}
    results_table: list[dict] = []
    data_model_cpu = {k: [] for k in color_src.keys()}
    data_model_mem = {k: [] for k in color_src.keys()}
    for args in variables.get_cfg_to_run():
        # Get these model args
        m, g, tg, t, s, p, tpl, is_null = (
            args[k] for k in ("m", "g", "tg", "t", "s", "p", "tpl", "is_null")
        )
        paths = glob.glob(
            os.path.join(
                variables.fig_regression_dir(m, g, tg, t, s, p, tpl),
                "_report",
                f"report_{str(is_null).lower()}_*.txt",
            )
        )
        if not paths:
            continue
        df_reports = pd.concat(
            [pd.read_csv(x, header=None, names=["rs", "rt"]) for x in paths]
        )
        if len(df_reports) < 25:
            continue
        cpu, mem_per_cpu = resources[m].values()
        mem = cpu * mem_per_cpu
        cpu_vals = list(df_reports["rt"] / 60 * cpu)
        mem_vals = list(df_reports["rt"] / 60 * mem)
        data["Core Hours"].append(cpu_vals)
        data["GB Hours"].append(mem_vals)
        labels.append(f"{variables.style_model(m)} {tg.title()} {t.title()}")
        colors.append(color_src[m])

        # Save by model, rather than model-target-task
        data_model_cpu[m].extend(cpu_vals)
        data_model_mem[m].extend(mem_vals)

        # Save results for a table
        this_result = {
            "Model": variables.style_model(m),
            "Target": tg.title(),
            "Task": t.title(),
            "Random States Recorded": len(cpu_vals),
            "Requested Cores": cpu,
            "Requested Memory (GB)": mem,
            "Median Core Hours": round(np.median(cpu_vals), 2),
            "Core Hours IQR": f"({round(np.percentile(cpu_vals, 25), 2)},"
            + f" {round(np.percentile(cpu_vals, 75), 2)})",
            "Median GB Hours": round(np.median(mem_vals), 2),
            "GB Hours IQR": f"({round(np.percentile(mem_vals, 25), 2)},"
            + f" {round(np.percentile(mem_vals, 75), 2)})",
        }
        results_table.append(this_result)

    # Save the runtime table
    out_path = os.path.join(
        variables.figures_metrics(), "model_runtime", "model_runtime_table.csv"
    )
    pd.DataFrame(results_table).to_csv(out_path)

    # Initialize the plot
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
    positions = [idx for idx, _ in enumerate(labels)]
    for ax, name in zip([ax1, ax2], ["Core Hours", "GB Hours"]):
        bp = ax.boxplot(
            data[name],
            positions=positions,
            widths=0.5,
            patch_artist=True,
            showfliers=False,  # hide default outliers
            medianprops=dict(color="black"),
        )

        # Color boxes with transparency
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        # Manually plot outliers
        for d, pos, color in zip(data[name], positions, colors):
            if not d:
                continue
            d = np.array(d)
            q1 = np.percentile(d, 25)
            q3 = np.percentile(d, 75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = d[(d < lower) | (d > upper)]
            if len(outliers) > 0:
                jittered_x = np.random.normal(
                    loc=pos, scale=0.05, size=len(outliers)
                )
                ax.scatter(jittered_x, outliers, color=color, alpha=0.6, s=10)

        # Misc. attributes
        ax.set_xticks([idx for idx, _ in enumerate(labels)])
        ax.set_xticklabels(labels, rotation=90, ha="center", fontsize=12)
        ax.set_ylabel(f"{name} per Permutation", fontsize=12)
        ax.grid(linestyle="--", alpha=0.8, axis="y")
        ax.set_yscale("log")
        legend_handles = [
            Patch(facecolor=color, label=name)
            for color, name in zip(colors_model, models)
        ]
        ax.legend(handles=legend_handles)

    # Save the full figure
    out_path = os.path.join(
        variables.figures_metrics(),
        "model_runtime",
        "model_runtime_boxplot_full.png",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    # Write the merged figure
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 5))
    positions = [idx for idx, _ in enumerate(models)]
    for ax, name, data_dict in zip(
        [ax1, ax2],
        ["Core Hours", "GB Hours"],
        [data_model_cpu, data_model_mem],
    ):
        data = [data_dict[m.lower()] for m in models]
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.5,
            patch_artist=True,
            showfliers=False,  # hide default outliers
            medianprops=dict(color="black"),
        )

        # Color boxes with transparency
        for patch, color in zip(bp["boxes"], colors_model):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        # Manually plot outliers
        for d, pos, color in zip(data, positions, colors_model):
            if not d:
                continue
            d = np.array(d)
            q1 = np.percentile(d, 25)
            q3 = np.percentile(d, 75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = d[(d < lower) | (d > upper)]
            if len(outliers) > 0:
                jittered_x = np.random.normal(
                    loc=pos, scale=0.05, size=len(outliers)
                )
                ax.scatter(jittered_x, outliers, color=color, alpha=0.6, s=10)

        # Misc. attributes
        ax.set_xticks([idx for idx, _ in enumerate(models)])
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=12)
        ax.set_ylabel(f"{name} per Permutation", fontsize=12)
        ax.grid(linestyle="--", alpha=0.8, axis="y")
        ax.set_yscale("log")
        legend_handles = [
            Patch(facecolor=color, label=name)
            for color, name in zip(colors_model, models)
        ]
        ax.legend(handles=legend_handles)

    out_path = os.path.join(
        variables.figures_metrics(),
        "model_runtime",
        "model_runtime_boxplot.png",
    )
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    # Write the merged figure as a violin plot
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 5))
    positions = [idx for idx, _ in enumerate(models)]
    for ax, name, data_dict in zip(
        [ax1, ax2],
        ["Core Hours", "GB Hours"],
        [data_model_cpu, data_model_mem],
    ):
        data = [data_dict[m.lower()] for m in models]
        vp = ax.violinplot(
            data,
            positions=positions,
            widths=0.7,
            showmeans=False,
            showmedians=True,
            showextrema=False,  # we'll handle outliers manually
        )

        # Color boxes with transparency
        for patch, color in zip(vp["bodies"], colors_model):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        if "cmedians" in vp and vp["cmedians"] is not None:
            vp["cmedians"].set_color("black")
            # vp["cmedians"].set_linewidth(2)

        # Misc. attributes
        ax.set_xticks([idx for idx, _ in enumerate(models)])
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=12)
        ax.set_ylabel(f"{name} per Permutation", fontsize=12)
        ax.grid(linestyle="--", alpha=0.8, axis="y")
        ax.set_yscale("log")
        legend_handles = [
            Patch(facecolor=color, label=name)
            for color, name in zip(colors_model, models)
        ]
        ax.legend(handles=legend_handles)

    out_path = os.path.join(
        variables.figures_metrics(),
        "model_runtime",
        "model_runtime_violin.png",
    )
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
