"""Base methods for regression.

prep_data : Retrieve and prepare data for analysis. Provides 5 folds.
train_test_split_data : Split data using the supplied train and test indices.
create_pipeline : Create a Pipeline object to coordinate analysis.
score_regression : Predicts on the test data and generates related metrics.
conduct_gridsearch : Conducts a grid search provided a parameter distribution.
regression_title : Returns a str for the regression plot title.
metrics_title : Returns a str describing metrics.
plot_correlation : Plot target versus predicted values.
plot_residuals_vblock : Plot residuals in the order of collection.
plot_residuals_vpred : Plot residuals versus predicted value.
plot_residuals_hist : Plot residuals histogram.
plot_target2 : Plot target versus predicted with two targets.
"""

import os
from typing import Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from av_regression.resources import read_data
from av_regression.resources import variables


def prep_data(
    cfg: dict,
    single_fold: bool = False,
    df_headstart: pd.DataFrame = pd.DataFrame(),
) -> Tuple[pd.DataFrame, pd.DataFrame, list, pd.DataFrame]:
    """Get and prepare the data for analysis."""

    # Unpack the config dict
    _, group, target, task, subset, split, preproc, tpl, rs, is_null = (
        cfg.values()
    )

    # Get metrics (or use headstart)
    df = (
        read_data.get_betas(group, task, subset, preproc, tpl)
        if df_headstart.empty
        else df_headstart
    )

    # Split data if desired
    df = _split_data(df, split, target)

    # Prepare X and y
    id_cols = (
        ["study_id", "task", "run", "block"]
        if "run" in df.columns
        else ["study_id", "task", "num_block", "block"]
    )
    X = df.drop(id_cols + ["arousal", "valence"], axis=1)
    y = df[target].to_frame() if isinstance(target, str) else df[target]
    df_groups = df[["study_id"]]

    # If null model, shuffle targets
    if is_null:
        y = _shuffle_target(y, df_groups, rs)

    # Split with GroupKFold to avoid the possibility of learning
    #   from participant-specific trends
    gkf = get_gkf(rs)
    gkf_folds = []
    for train_idx, test_idx in gkf.split(X, y, df_groups):
        # Save the groups for later
        groups = {
            "train": df_groups.iloc[train_idx],
            "test": df_groups.iloc[test_idx],
            "train_idx": train_idx,
            "test_idx": test_idx,
        }
        gkf_folds.append(groups)
        if single_fold:
            break

    # Can get emotions and colors for optional later use
    df_emo = df["block"].to_frame()
    df_emo["emo_color"] = df["block"].map(variables.get_colors(get_dict=True))

    return X, y, gkf_folds, df_emo


def _split_data(df: pd.DataFrame, split: str, t: str | list) -> pd.DataFrame:
    """Helper to split data depending on 'split'."""

    # Do nothing if no split
    if split == "all":
        return df

    # If two-target, run for each target
    if isinstance(t, list):
        if "-median" in split:
            v0, v1 = df[t[0]].median(), df[t[1]].median()
        else:
            v0, v1 = 5, 5
        df = df[df[t[0]] <= v0] if "low" in split else df[df[t[0]] > v0]
        df = df[df[t[1]] <= v1] if "low" in split else df[df[t[1]] > v1]
        return df

    # Typical split
    val = df[t].median() if "-median" in split else 5
    df = df[df[t] <= val] if "low" in split else df[df[t] > val]
    return df


def _shuffle_target(
    y: pd.DataFrame, df_groups: pd.DataFrame, random_state: int
) -> pd.DataFrame:
    """Shuffle the targets within group (study_id in this case).

    Code adapted from SciKit-Learn's permutation_test_score method,
    specifically the inner _shuffle method."""

    # random_state has already been verified to be >= 0 (in get_config)
    random_state_np = np.random.RandomState(random_state)
    groups = df_groups["study_id"]

    # Shuffle within each group
    indices = np.arange(len(groups))
    for group in np.unique(groups):
        this_mask = groups == group
        indices[this_mask] = random_state_np.permutation(indices[this_mask])

    # Return the new targets
    return y.iloc[indices].reset_index(drop=True)


def train_test_split_data(
    X: pd.DataFrame,
    y: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df_emo: pd.DataFrame = pd.DataFrame(),
) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Split data using the supplied train and test indices."""

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]
    if not df_emo.empty:
        df_emo = df_emo.iloc[test_idx]

    return X_train, X_test, y_train, y_test, df_emo


def create_pipeline(
    regression: PLSRegression | ElasticNet | ElasticNetCV,
    zscale: bool = True,
    maxabs: bool = False,
    pca: bool = False,
) -> Pipeline:
    """Create a Pipeline object to coordinate analysis."""

    # Add applicable pre-processing
    steps = []
    if maxabs:
        steps.append(("scaler", MaxAbsScaler()))
    elif zscale:
        steps.append(("scaler", StandardScaler()))
    if pca:
        steps.append(("pca", PCA(random_state=42)))

    # Add regression
    steps.append(("regression", regression))

    return Pipeline(steps)


def score_regression(
    cfg: dict,
    pipe: Pipeline,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.DataFrame,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.DataFrame,
    df_emo: pd.DataFrame = pd.DataFrame(),
    metrics: dict = {},
    path_pred: str | os.PathLike = "",
    path_metrics: str | os.PathLike = "",
) -> Tuple[pd.DataFrame, dict]:
    """Predicts on the test data and generates related metrics."""

    # Predict on the test set
    print("\tScoring the model...")
    target = cfg["target"]
    y_pred = pipe.predict(X_test)
    df_pred = _collect_pred(y_test, y_pred, target, df_emo, path_pred)

    # Get baseline predictions
    pipe_base = create_pipeline(DummyRegressor(strategy="mean"), zscale=True)
    pipe_base.fit(X_train, y_train)
    y_pred_base = pipe_base.predict(X_test)
    df_pred_base = _collect_pred(y_test, y_pred_base, target)

    # Calculate metrics
    target_list = [target] if isinstance(target, str) else target
    metrics.update(**_calc_metrics(df_pred, target_list, df_pred_base))

    # Print out the metrics
    for k, v in metrics.items():
        print(f"\t\t{k}:\t{round(v, 3)}")

    # Done if not saving the metrics here
    if path_metrics == "":
        return df_pred, metrics

    # Could save the metrics here as a txt if path_metrics is passed
    with open(path_metrics, "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: \t {v}\n")
    return df_pred, metrics


def _collect_pred(
    y_test: pd.DataFrame,
    y_pred: np.ndarray,
    target: str | list,
    df_emo: pd.DataFrame = pd.DataFrame(),
    save_path: str | os.PathLike = "",
) -> pd.DataFrame:
    """Collects y_test and y_pred in a dataframe."""

    # Collect the predictions in a df and merge it
    cols = (
        [f"{target[0]}_pred", f"{target[1]}_pred"]
        if y_test.shape[1] == 2
        else [f"{target}_pred"]
    )
    df_ypred = pd.DataFrame(y_pred, columns=cols, index=y_test.index)
    df_pred = pd.concat([y_test, df_ypred], axis=1)

    # Add residuals
    target_list = [target] if isinstance(target, str) else target
    for t in target_list:
        df_pred[f"{t}_resid"] = df_pred[t] - df_pred[f"{t}_pred"]

    # Also add df_emo if applicable
    if not df_emo.empty:
        df_pred = pd.concat([df_pred, df_emo], axis=1)

    # Save the DataFrame and return
    if save_path != "":
        df_pred.to_csv(save_path)
    return df_pred


def _calc_metrics(
    df_pred: pd.DataFrame, tlist: list, df_predb: pd.DataFrame
) -> dict:
    """Helper function to calculate metrics from df_pred."""

    # Calculate each metric for each target and combine
    dict_r2 = {
        f"r2_{t}": r2_score(df_pred[t], df_pred[f"{t}_pred"]) for t in tlist
    }
    dict_corr = {
        f"corr-{m}_{t}": df_pred[t].corr(df_pred[f"{t}_pred"], method=m)
        for t in tlist
        for m in ["pearson", "spearman"]
    }
    dict_rmse = {
        f"rmse_{t}": np.sqrt(
            mean_squared_error(df_pred[t], df_pred[f"{t}_pred"])
        )
        for t in tlist
    }
    dict_rmse_base = {
        f"rmse-base_{t}": np.sqrt(
            mean_squared_error(df_predb[t], df_predb[f"{t}_pred"])
        )
        for t in tlist
    }

    # For two-target, also add a combined r2 score...
    if len(tlist) > 1:
        preds = [f"{x}_pred" for x in tlist]
        dict_r2.update({"r2": r2_score(df_pred[tlist], df_pred[preds])})

    return {**dict_r2, **dict_corr, **dict_rmse, **dict_rmse_base}


def regression_title(
    cfg: dict, metrics_avg: dict, fold_idx: int, params: dict
) -> str:
    """Generate the regression plot title."""

    # General title
    model, group, target, task, subset, split, preproc, tpl, rs, _ = (
        cfg.values()
    )
    split_str = "" if split == "all" else f"{split} "
    subset_str = f" with subset={subset}" if subset < 1 else ""
    rs_str = f"\nRandom State = {rs}"
    fold_str = "" if fold_idx < 0 else f", Fold #{fold_idx}"
    tpl_str = "whole-brain" if tpl == "whole" else tpl
    fig_title = (
        f"{model} for {preproc} {tpl_str} {group}, {split_str}{target}, {task}"
        + subset_str
        + rs_str
        + fold_str
        + f"\nParams: {params}"
    )

    # Add metrics avg over 5 folds if applicable
    metrics_str = (
        f"\n(5-Fold): {metrics_title(metrics_avg, target, True)}"
        if metrics_avg != {}
        else ""
    )
    fig_title += metrics_str

    return fig_title


def metrics_title(
    metrics: dict, target: str | list, folds: bool = False
) -> str:
    """Returns a str describing metrics for plot titles."""

    # Reformat the values
    if folds:
        m_adjusted = {
            col: (
                f"{round(metrics[col]['mean'], 3)} "
                + f"± {round(metrics[col]['std'], 3)}"
            )
            for col in metrics
        }
    else:
        m_adjusted = {k: round(v, 3) for k, v in metrics.items()}

    # Get the correlation values
    title_dict = {}
    for m in ["r2", "corr-spearman", "rmse", "rmse-base"]:
        if isinstance(target, str):
            title_dict[m] = m_adjusted[f"{m}_{target}"]
        elif isinstance(target, list):
            this_str = ", ".join(
                f"{t.capitalize()} = {m_adjusted[f'{m}_{t}']}" for t in target
            )
            title_dict[m] = f"[{this_str}]"

    # Produce the title
    line_break = "\n" if isinstance(target, list) else ", "
    return (
        f"{r'$R^2$'} = {title_dict['r2']}"
        + line_break
        + f"Spearman's Corr. = {title_dict['corr-spearman']}"
        + "\n"
        + f"RMSE = {title_dict['rmse']}"
        + line_break
        + f"RMSE (base) = {title_dict['rmse-base']}"
    )


def plot_correlation(
    ax: plt.Axes,
    df_pred: pd.DataFrame,
    metrics: dict,
    fold_idx: int,
    t: str,
    color_emo: bool,
):
    """Plot target versus predicted values."""

    # Get values from df_pred b/c they're used a lot
    y_test = df_pred[t]
    y_pred = df_pred[f"{t}_pred"]

    # Create a line representing the correlation
    m, b = np.polyfit(y_test, y_pred, 1)

    # Graph points and correlations
    c = df_pred["emo_color"] if color_emo else "tab:blue"
    ax.scatter(y_test, y_pred, alpha=0.8, marker=".", color=c)
    ax.plot(
        y_test,
        m * y_test + b,
        linestyle="--",
        color="tab:red",
        label=f"Corr (Pearson's) = {round(metrics[f'corr-pearson_{t}'], 3)}",
        alpha=0.6,
    )

    # Set x and y limits
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    min_val = min(x_min, y_min)
    max_val = max(x_max, y_max)
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)

    # Now plot ideal correlation
    ax.plot(
        [1, 9],
        [1, 9],
        linestyle="--",
        color="k",
        label="Ideal Correlation",
        alpha=0.6,
    )

    # Misc. settings
    ax.set_xlabel("Rated Score")
    ax.set_ylabel("Predicted Score")
    fold_str = "" if fold_idx < 0 else f"Fold #{fold_idx} "
    ax.set_title(
        f"{fold_str}{t.capitalize()} Predicted vs. Rated Score\n"
        + metrics_title(metrics, t)
    )
    # ax.legend()
    ax.grid(linestyle="--")


def plot_residuals_vblock(
    ax: plt.Axes,
    df_pred: pd.DataFrame,
    pred_len: int,
    target: str,
    color_emo: bool,
):
    """Plot residuals in the order of collection."""

    # Graph points and correlations
    resid = df_pred[f"{target}_resid"]
    c = df_pred["emo_color"] if color_emo else "tab:blue"
    ax.scatter(df_pred.index, resid, alpha=0.8, marker=".", color=c)
    ax.axhline(y=0, color="gray", linestyle="--")

    # Misc. settings
    if pred_len > 0:
        ax.set_xlim(0, pred_len)
    ymax = np.max([abs(np.max(resid)), abs(np.min(resid))])
    ax.set_ylim(-ymax - 0.1, ymax + 0.1)
    ax.set_xlabel("Block Number")
    ax.set_ylabel("Residuals")
    ax.set_title(f"{target.capitalize()} Residuals vs Block Number")
    ax.grid(linestyle="--")


def plot_residuals_vpred(
    ax: plt.Axes, df_pred: pd.DataFrame, target: str, color_emo: bool
):
    """Plot residuals versus predicted value."""

    # Graph points and correlations
    pred = df_pred[f"{target}_pred"]
    resid = df_pred[f"{target}_resid"]
    c = df_pred["emo_color"] if color_emo else "tab:blue"
    ax.scatter(pred, resid, alpha=0.8, marker=".", color=c)
    ax.axhline(y=0, color="gray", linestyle="--")

    # Moving avg line
    # w = int(0.1 * len(resid))
    # df_pred_sort = df_pred.sort_values(by=f"{target}_pred")
    # ax.plot(
    #     df_pred_sort[f"{target}_pred"],
    #     df_pred_sort[f"{target}_resid"].rolling(window=w).mean(),
    #     color="k",
    #     alpha=0.4,
    # )

    # Misc. settings
    ymax = np.max([abs(np.max(resid)), abs(np.min(resid))])
    ax.set_ylim(-ymax - 0.1, ymax + 0.1)
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals")
    ax.set_title(f"{target.capitalize()} Residuals vs Predicted Values")
    ax.grid(linestyle="--")


def plot_residuals_hist(ax: plt.Axes, df_pred: pd.DataFrame, target: str):
    """Plot residuals histogram."""

    # Plot the residuals
    resid = df_pred[f"{target}_resid"]
    xmax = np.max([abs(np.max(resid)), abs(np.min(resid))])
    bins = np.linspace(-xmax, xmax, 25)
    ax.hist(resid, bins=bins, alpha=0.8)

    # Misc settings
    ax.set_xlim(-xmax - 0.1, xmax + 0.1)
    ax.set_xlabel("Residuals")
    ax.set_ylabel("Count")
    ax.set_title(f"{target.capitalize()} Residuals Histogram")
    ax.grid(linestyle="--")


def plot_target2(ax: plt.Axes, df_pred: pd.DataFrame):
    """Plot target versus predicted with two targets.

    Results are plotted in one 2D space of valence and arousal.
    Actual values are plotted in black.
    Predicted values are colored in the direction from their actual value.
    Predicted values are more transparent if closer to predicted.

    """

    # Find the maximum distance
    max_dist = np.max(
        np.sqrt(
            (df_pred["valence_pred"] - df_pred["valence"]) ** 2
            + (df_pred["arousal_pred"] - df_pred["arousal"]) ** 2
        )
    )

    # Now, plot each point and prediction
    for _, row in df_pred.iterrows():
        obsv = [row["valence"], row["arousal"]]
        pred = [row["valence_pred"], row["arousal_pred"]]
        c, a = _vector_to_color(pred[0] - obsv[0], pred[1] - obsv[1], max_dist)
        ax.scatter(
            obsv[0], obsv[1], color="k", alpha=0.8, marker=".", zorder=2.5
        )
        ax.scatter(
            pred[0], pred[1], color=np.sqrt(c), alpha=a, marker="*", zorder=2.5
        )
        ax.plot(
            [obsv[0], pred[0]],
            [obsv[1], pred[1]],
            color=c,
            linestyle="--",
            alpha=a,
        )

    # Make legend
    ax.scatter(obsv[0], obsv[1], color="k", marker=".", label="Actual")
    ax.scatter(pred[0], pred[1], color=np.sqrt(c), alpha=0, label="Predicted")
    ax.legend()

    # Misc. plot settings
    ax.set_xlim(1, 9)
    ax.set_ylim(1, 9)
    ax.set_xlabel("Valence")
    ax.set_ylabel("Arousal")
    ax.set_title("2-Target Results")
    ax.grid(linestyle="--")


def _vector_to_color(
    x: float, y: float, max_dist: float
) -> Tuple[Tuple[int, int, int], float]:
    """Transforms a vector to a color and transparency."""

    # Get alpha value from distance
    alpha = (np.sqrt(x**2 + y**2)) / max_dist

    # Get RGB values from x and y values
    angle = np.degrees(np.arctan2(y, x))
    angle = (angle + 360) % 360
    angle_norm = angle / 360.0
    r, g, b, _ = plt.cm.hsv(angle_norm)

    return (r, g, b), alpha**2


def get_gkf(random_state: int = -1) -> GroupKFold:
    """Returns a GroupKFold object w/ the specified random_state."""

    return (
        GroupKFold(n_splits=5)
        if random_state < 0
        else GroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    )
