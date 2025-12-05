"""Methods for visualization of arousal/valence ratings.

graph_all_ratings : Run all rating visualization methods.
graph_ratings_scatter : Graphs a scatter plot of the specified data.
graph_ratings_hist2d : Graphs a 2D histogram of the specified data.
graph_ratings_distribution : Graphs individual stimulus rating distribution
    in the supplied style.
graph_ratings_corr : Graph indivudal ratings vs group averages on a scatter
    plot.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from av_regression.resources import read_data
from av_regression.resources import variables


def graph_all_ratings():
    """Run all rating visualization methods."""

    # Analyze ratings with a bunch of helper functions
    graph_ratings_scatter("block")
    graph_ratings_scatter("stimulus")
    graph_ratings_scatter_betas()
    graph_ratings_hist2d("block")
    graph_ratings_hist2d("stimulus")
    graph_ratings_hist1d("block")
    graph_ratings_hist1d("stimulus")
    graph_ratings_distribution()
    graph_ratings_corr()


def graph_ratings_scatter(level: str):
    """Graphs a scatter plot of the specified data."""

    # Specify data and other info
    group = "group" if level == "stimulus" else ""
    df_all = read_data.get_ratings(level, group)

    # Create 2D histograms depending on level
    if level == "block":
        for group in ["group", "group-median", "indiv", "mixed"]:
            data_cols = [f"{x}_{group}" for x in ["valence", "arousal"]]
            _graph_ratings_scatter_single(df_all, level, group, data_cols)
    elif level == "stimulus":
        data_cols = ["valence_mean", "arousal_mean"]
        _graph_ratings_scatter_single(df_all, level, group, data_cols)


def _graph_ratings_scatter_single(
    df_all: pd.DataFrame, level: str, group: str, data_cols: list
):
    """Graphs a single scatter plot figure."""

    print(f"Generating ratings scatter plot: {level}, {group}")

    # Generate a figure for each task
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    for task, ax in zip(["Movies", "Scenarios"], [ax1, ax2]):
        # Filter the df to this task (and trim if needed)
        df = read_data.filter_ratings(df_all, level, task)
        if level == "block" and group == "indiv":
            df = df.loc[df["indiv_count"] >= variables.indiv_count()]

        # Get colors by emotion, also marker
        colors, emotions, cvals = _get_scatter_cvals(df, level)
        m = "." if level == "block" else "o"
        # could differ m by task but it didn't really visualize well

        # Populate the figure (and add to the combined plot)
        ax.scatter(
            df[data_cols[0]], df[data_cols[1]], marker=m, c=cvals, alpha=0.6
        )
        # group2 = group.replace("-", " ").title()
        ax.set_title(f"{task} {level.capitalize()} Ratings")

        # Misc settings
        ax.set_xlabel(data_cols[0].split("_")[0].capitalize())
        ax.set_ylabel(data_cols[1].split("_")[0].capitalize())
        ax.grid(linestyle="--", alpha=0.4)
        ax.set_xlim(1, 9)
        ax.set_ylim(1, 9)

    # Add emotion/color pairs to legend
    for color, emotion in zip(colors, emotions):
        ax2.scatter([], [], color=color, label=emotion)
    ax2.legend(title="Emotions", bbox_to_anchor=(1, 1))

    # Finalize and save the figure
    # fig.suptitle(f"{group2} {level.capitalize()} Ratings")
    plt.tight_layout()
    plt.savefig(variables.figures_metrics(level, "scatter", group))
    plt.close()


def _get_scatter_cvals(
    df: pd.DataFrame, level: str
) -> tuple[list, list, list]:
    """Returns a list of emotion colors for this ratings df."""

    # Specify colors, get emotions, anmd get cvals
    colors = variables.get_colors()
    if level == "block":
        emotions = list(np.unique(df["block"]))
        cvals = [colors[emotions.index(x)] for x in df["block"]]
    elif level == "stimulus":
        emotions = list(sorted({x.split("_")[0] for x in df["stimulus_id"]}))
        cvals = [
            colors[emotions.index(x.split("_")[0])] for x in df["stimulus_id"]
        ]

    return colors, emotions, cvals


def graph_ratings_scatter_betas():
    """Graphs block AV scatter plots for blocks in the regression analysis."""

    for group in ["group", "groupmedian", "indiv", "mixed"]:
        # Long runtime b/c gets betas internally, so check if exists already
        path = variables.figures_metrics("block", "scatter", group).replace(
            ".png", "_betas.png"
        )
        if not os.path.exists(path):
            _graph_ratings_scatter_betas(group)


def _graph_ratings_scatter_betas(group: str):
    """Graphs a single scatter plot figure using beta weights."""

    print(f"Generating ratings scatter plot w/ betas: {group}")

    # Get ratings
    df_ratings = read_data.get_ratings("block")
    df_ratings["num_block"] = np.where(
        df_ratings["run"].astype(int) <= 4, 1, 2
    )
    x_col = f"valence_{group}"
    y_col = f"arousal_{group}"
    if group == "groupmedian":
        group = "group-median"

    # Generate a figure for each task
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    for task, ax in zip(["movies", "scenarios"], [ax1, ax2]):
        # Trim ratings to this task
        df_sub = df_ratings[df_ratings["task"] == task]

        # Get betas to compare with
        #   It would be more faster to ping SQL for each ratings
        #   But it's done this way b/c
        group2 = "group" if group == "group-median" else group
        df_betas = read_data.get_betas(group2, task, 1, "smoothed", "whole")
        df_betas = df_betas[[x for x in df_betas.columns if "." not in x]]
        df_betas.set_index(
            ["study_id", "task", "num_block", "block"],
            inplace=True,
            drop=True,
        )

        # Only keep ratings with betas in the regression
        valid_keys = set(df_betas.index)
        ratings_keys = list(
            zip(df_sub.study_id, df_sub.task, df_sub.num_block, df_sub.block)
        )
        mask = [key in valid_keys for key in ratings_keys]
        df_sub = df_sub[mask]

        # Get colors by emotion, also marker
        colors, emotions, cvals = _get_scatter_cvals(df_sub, "block")

        # Populate the figure
        ax.scatter(
            df_sub[x_col], df_sub[y_col], marker=".", c=cvals, alpha=0.6
        )
        # group2 = group.replace("-", " ").title()
        ax.set_title(f"{task.capitalize()} Block Ratings")

        # Misc settings
        ax.set_xlabel(x_col.split("_")[0].capitalize())
        ax.set_ylabel(y_col.split("_")[0].capitalize())
        ax.grid(linestyle="--", alpha=0.4)
        ax.set_xlim(1, 9)
        ax.set_ylim(1, 9)

    # Add emotion/color pairs to legend
    for color, emotion in zip(colors, emotions):
        ax2.scatter([], [], color=color, label=emotion)
    ax2.legend(title="Emotions", bbox_to_anchor=(1, 1))

    # Finalize and save the figure
    plt.tight_layout()
    group = "groupmedian" if "median" in group else group
    plt.savefig(
        variables.figures_metrics("block", "scatter", group).replace(
            ".png", "_betas.png"
        )
    )
    plt.close()


def graph_ratings_hist2d(level: str, group: str = ""):
    """Graphs a 2D histogram of the specified data."""

    # Create 2D histograms depending on level
    if level == "block":
        df_all = read_data.get_ratings(level, group)
        for group in ["group", "indiv", "mixed"]:
            data_cols = [f"{x}_{group}" for x in ["valence", "arousal"]]
            _graph_ratings_hist2d_single(df_all, level, group, data_cols)
    elif level == "stimulus":
        for group in ["indiv", "group"]:
            df_all = read_data.get_ratings(level, group)
            name = "response" if group == "indiv" else "mean"
            data_cols = [f"valence_{name}", f"arousal_{name}"]
            for density in ["Density", ""]:
                _graph_ratings_hist2d_single(
                    df_all, level, group, data_cols, density
                )


def _graph_ratings_hist2d_single(
    df_all: pd.DataFrame,
    level: str,
    group: str,
    data_cols: list,
    density: str = "",
):
    """Graph a single 2D histogram figure."""

    density_print = f", {density.lower()}" if density != "" else ""
    print(f"Generating ratings 2D histogram: {level}, {group}{density_print}")

    # Generate a figure for each task
    fig, ax_tuple = plt.subplots(1, 3, figsize=(18, 5))
    for task, ax in zip(
        ["Movies", "Scenarios", "Combined"], ax_tuple.flatten()
    ):
        # Filter the df to this task (and trim if needed)
        df = read_data.filter_ratings(df_all, level, task)
        if level == "block" and group == "indiv":
            df = df.loc[df["indiv_count"] >= variables.indiv_count()]

        if level == "stimulus":
            bins = np.linspace(0.5, 9.5, 10)
        elif level == "block":
            step = 1 / 4
            bins = np.arange(1 - step / 2, 9 + step, step)

        # Populate the figure
        h = ax.hist2d(
            df[data_cols[0]],
            df[data_cols[1]],
            bins=bins,
            cmap="CMRmap",
            density=(density != ""),
        )

        # If stimulus, overlay text of each score
        if level == "stimulus":
            _overlay_hist2d_text(ax, h, density)

        # Misc ax settings
        title_type = "Count" if density == "" else density
        fig.colorbar(h[3], ax=ax)
        ax.set_xlabel(data_cols[0])
        ax.set_ylabel(data_cols[1])
        ax.set_title(f"2D Histogram ({task}, {title_type})")
        if level == "block":
            ax.grid(linestyle="--", alpha=0.4)

    # Finalize and save the figure
    fig.suptitle(f"{group.capitalize()} {level.capitalize()} Ratings")
    plt.tight_layout()
    plt.savefig(variables.figures_metrics(level, "hist2d", group, density))
    plt.close()


def _overlay_hist2d_text(ax: plt.Axes, h: tuple, density: str):
    """Overlays text on a hist2d ax."""

    for i in range(h[0].shape[0]):
        for j in range(h[0].shape[1]):
            val = h[0][i, j]
            valr = int(round(val, 0)) if density == "" else round(val, 3)
            x = (h[1][i] + h[1][i + 1]) / 2
            y = (h[1][j] + h[1][j + 1]) / 2
            c = "white" if valr < np.max(h[0]) / 4 else "black"
            s = 0 if valr == 0 else 6
            ax.text(x, y, valr, fontsize=s, ha="center", va="center", color=c)


def graph_ratings_hist1d(level: str, group: str = ""):
    """Graphs a 1D histogram of the specified data."""

    # Create 1D histograms depending on level
    if level == "block":
        df_all = read_data.get_ratings(level)
        for group in ["group", "indiv", "mixed"]:
            data_cols = [f"{x}_{group}" for x in ["valence", "arousal"]]
            for data_col in data_cols:
                _graph_ratings_hist1d_single(df_all, level, group, data_col)
    elif level == "stimulus":
        for group in ["indiv", "group"]:
            df_all = read_data.get_ratings(level, group)
            name = "response" if group == "indiv" else "mean"
            data_cols = [f"valence_{name}", f"arousal_{name}"]
            for data_col in data_cols:
                _graph_ratings_hist1d_single(df_all, level, group, data_col)


def _graph_ratings_hist1d_single(
    df_all: pd.DataFrame, level: str, group: str, data_col: str
):
    """Graph a single 1D histogram figure."""

    print(f"Generating ratings 1D histogram: {level}, {group}, {data_col}")

    # Generate a figure for each task
    tasks = ["Movies", "Scenarios", "Combined"]
    fig, ax_tuple = plt.subplots(1, 3, figsize=(18, 5))
    for task, ax in zip(tasks, ax_tuple.flatten()):
        # Filter the df to this task (and trim if needed)
        df = read_data.filter_ratings(df_all, level, task)
        if level == "block" and group == "indiv":
            df = df.loc[df["indiv_count"] >= variables.indiv_count()]

        # Adjust bins depending on level
        if level == "block":
            step = 1 / 4
            bins = np.arange(1 - step / 2, 9 + step, step)
        elif level == "stimulus":
            bins = np.linspace(0.5, 9.5, 10)

        # Populate the figure
        ax.hist(df[data_col], bins=bins, alpha=0.8)

        # Also add skew and kurtosis
        s = skew(df[data_col])
        k = kurtosis(df[data_col])

        # Misc ax settings
        ax.set_xlabel(data_col)
        ax.set_ylabel("Count")
        ax.set_title(
            f"Histogram ({task})\n"
            + f"skew={round(s, 3)}, kurtosis={round(k, 3)}"
        )
        if level == "block":
            ax.grid(linestyle="--", alpha=0.8)

    # Finalize and save the figure
    fig.suptitle(
        f"{group.capitalize()} {data_col.split('_')[0].capitalize()} Ratings"
    )
    plt.tight_layout()
    plt.savefig(
        variables.figures_metrics(
            level, "hist1d", f"{group}-{data_col.split('_')[0]}"
        )
    )
    plt.close()


def graph_ratings_distribution(style: str = ""):
    """Graphs individual stimulus rating distribution in the supplied style."""

    # Check the style
    rerun = style == ""  # prepare to run again if no style supplied
    style = "boxplot" if style == "" else style
    if style not in ["boxplot", "heatmap"]:
        raise ValueError("style incorrectly specified.")

    print(f"Generating stimuli rating distributions with {style}s")

    # Get the individual stimulus ratings
    df = pd.read_csv(
        variables.ratings_path("stimulus", "indiv"), index_col=0, header=0
    )

    # Split up the stimuli
    emotion_groups = {}
    for stimulus in df["stimulus_id"]:
        emotion = stimulus.split("_")[0]
        group = "scenarios" if ".txt" in stimulus else "movies"
        if emotion not in emotion_groups:
            emotion_groups[emotion] = {"movies": set(), "scenarios": set()}
        emotion_groups[emotion][group].add(stimulus)

    # Create a figure for each emotion class
    for emotion in emotion_groups:
        fig, ax_tuple = plt.subplots(2, 2, figsize=(12, 12))
        for ax, av, group in zip(
            ax_tuple.flatten(),
            ["arousal", "arousal", "valence", "valence"],
            ["movies", "scenarios", "movies", "scenarios"],
        ):
            # Get just this emotion and task
            df_sub = df[df["stimulus_id"].isin(emotion_groups[emotion][group])]

            # Collect the ratings
            stimuli = sorted(emotion_groups[emotion][group])
            scores = np.zeros((10, 9))
            score_dict = {stimulus: [] for stimulus in stimuli}
            for _, row in df_sub.iterrows():
                stim = row["stimulus_id"]
                resp = row[f"{av}_response"]
                score_dict[stim].append(resp)  # For boxplot
                scores[stimuli.index(stim)][resp - 1] += 1  # For heatmap

            if style == "boxplot":
                _write_stimulus_dist_boxplot(ax, score_dict, av, group)
            elif style == "heatmap":
                _write_stimulus_dist_heatmap(
                    ax, fig, scores, av, group, stimuli
                )

        # Finalize and save the figure
        fig.suptitle(f"Individual Stimulus Ratings ({emotion})")
        plt.tight_layout()
        plt.savefig(
            variables.figures_metrics("stimulus", style, "indiv_" + emotion)
        )
        plt.close()

    if rerun:
        graph_ratings_distribution("heatmap")


def _write_stimulus_dist_boxplot(
    ax: plt.Axes, score_dict: dict, av: str, group: str
):
    """Writes the stimulus distribution boxplot."""

    ax.boxplot(
        list(score_dict.values()),
        vert=False,
        patch_artist=True,
        flierprops={"marker": "o", "linestyle": "none", "alpha": 0.4},
        medianprops={"color": "k"},
        boxprops={"alpha": 0.6},
        labels=score_dict.keys(),
    )
    ax.set_title(f"Boxplot ({av}, {group})")
    ax.set_yticks(range(1, len(score_dict.keys()) + 1))
    ax.set_yticklabels(score_dict.keys())
    ax.grid(linestyle="--")
    ax.set_xlabel("Rating")
    ax.set_xlim(0.5, 9.5)


def _write_stimulus_dist_heatmap(
    ax: plt.Axes,
    fig: plt.Figure,
    scores: np.ndarray,
    av: str,
    group: str,
    stimuli: list,
):
    """Writes the stimulus distribution heatmap."""

    for idx, row in enumerate(scores):
        scores[idx] = row / np.sum(row)
    im = ax.imshow(scores, cmap="BuPu", aspect="auto", vmax=0.4)
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Heatmap ({av}, {group})")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Stimuli")
    ax.set_yticks(ticks=np.arange(0, 10, 1), labels=stimuli)
    ax.set_xticks(ticks=np.arange(0, 9, 1), labels=np.arange(1, 10, 1))


def graph_ratings_corr():
    """Graph individual ratings vs group averages."""

    print("Generating ratings individual-group correlation plots")

    # Run for block
    df = read_data.get_ratings("block")
    df = df.loc[df["indiv_count"] >= variables.indiv_count()]
    df_mp4 = df[df["task"] == "movies"]
    df_txt = df[df["task"] == "scenarios"]
    for style in ["scatter", "hist2d"]:
        _graph_ratings_corr_single(style, "block", df_mp4, df_txt)

    # Run for stimulus
    df_indiv = read_data.get_ratings("stimulus", "indiv")
    df_group = read_data.get_ratings("stimulus", "group")
    id = "stimulus_id"
    df_group.set_index(id, drop=True, inplace=True)
    df_indiv["group_arousal"] = df_indiv[id].map(df_group["arousal_mean"])
    df_indiv["group_valence"] = df_indiv[id].map(df_group["valence_mean"])
    df_mp4 = df_indiv[~df_indiv[id].str.endswith("txt")]
    df_txt = df_indiv[df_indiv[id].str.endswith("txt")]
    for style in ["scatter", "hist2d"]:
        _graph_ratings_corr_single(style, "stimulus", df_mp4, df_txt)


def _graph_ratings_corr_single(
    style: str, level: str, df_mp4: pd.DataFrame, df_txt: pd.DataFrame
):
    """Graph a single correlation plot"""

    # Make the plot
    figsize = (10, 9) if style == "hist2d" else (9, 9)
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)

    # Loop by task and target
    for df, task, ax, t in zip(
        [df_mp4, df_mp4, df_txt, df_txt],
        ["Movies", "Movies", "Scenarios", "Scenarios"],
        [ax1, ax2, ax3, ax4],
        ["arousal", "valence", "arousal", "valence"],
    ):
        # Set x and y vals
        x_val = df[f"{t}_group"] if level == "block" else df[f"group_{t}"]
        y_val = df[f"{t}_indiv"] if level == "block" else df[f"{t}_response"]

        if style == "scatter":
            ax.scatter(x_val, y_val, marker=".", alpha=0.2)
        else:
            bins = (
                np.arange(1 - 0.25 / 2, 9 + 0.25, 0.25)
                if level == "block"
                else np.linspace(0.5, 9.5, 10)
            )
            h = ax.hist2d(x_val, y_val, bins=bins, cmap="CMRmap", density=True)
            fig.colorbar(h[3], ax=ax)

        # Overlay Spearman's Correlation
        corr_val = round(x_val.corr(y_val, method="spearman"), 3)
        ax.text(
            0.03,
            0.97,
            f"SpCorr = {round(corr_val, 2):.2f}",
            transform=ax.transAxes,
            fontsize=12,
            verticalalignment="top",
            horizontalalignment="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
        )

        # Misc. attributes
        c = "w" if style == "hist2d" else "k"
        ax.plot([1, 9], [1, 9], linestyle="--", color=c, alpha=0.2)
        ax.set_xticks(range(1, 10))
        ax.set_yticks(range(1, 10))
        ax.set_title(f"{t.capitalize()}, {task}", fontsize=14)
        ax.grid(linestyle="--", alpha=(0.6 if style != "hist2d" else 0.2))
        ax.set_xlabel(f"Group {level.capitalize()} Rating", fontsize=12)
        ax.set_ylabel(f"Individual {level.capitalize()} Rating", fontsize=12)

    # Save figure
    fig.suptitle(
        f"Group vs Individual {level.capitalize()} Rating", fontsize=14
    )
    plt.tight_layout()
    dir_name = os.path.join(variables.figures_metrics(), "ratings_corr")
    variables.check_path(dir_name)
    plt.savefig(
        os.path.join(
            dir_name, f"ratings_corr-{style}_{level}_group-indiv.png"
        ),
        bbox_inches="tight",
    )
    plt.close()
