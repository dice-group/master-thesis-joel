"""Score new prediction panels without fixed laws, folds or language counts."""
import numpy as np
import pandas as pd

# Historical defaults retained for callers of the lower-level scoring API.
FOLDS = ("largest_N_act", "E32", "K200_common_languages")
KEYS = ["trajectory_id", "readout_id", "language"]


def from_parquet(data):
    """Rescore the two saved final-law fits from the numerical package."""
    predictions = pd.read_parquet(data / "fit_predictions.parquet")
    selected = predictions[predictions.fit_campaign.eq("final_law") &
                           predictions.model.isin(["RN13-psi-tied", "RN14-stored-reuse"])]
    return {"scores": analyze(selected[selected.case.eq("grid")], folds=FOLDS)}

def grid_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Average squared errors within trajectory, then across trajectories."""
    if frame.duplicated(["model", "fold", *KEYS]).any():
        raise ValueError("duplicate held-out prediction membership")
    if not np.isfinite(frame[["adjusted_loss", "prediction"]]).all().all():
        raise ValueError("nonfinite prediction")
    work = frame.assign(squared_error=(frame.prediction - frame.adjusted_loss)**2)
    return (work.groupby(["model", "fold", "trajectory_id"]).squared_error.mean()
            .groupby(["model", "fold"]).mean().pow(.5).unstack("fold"))


def endpoint_scores(frame: pd.DataFrame, expected_languages=200) -> pd.Series:
    """Equal-language endpoint RMSE; incomplete cohorts remain unavailable."""
    if frame.duplicated(["model", "language"]).any():
        raise ValueError("duplicate L26 prediction membership")
    work = frame.assign(squared_error=(frame.prediction - frame.adjusted_loss)**2)
    complete = work.groupby("model").language.nunique().eq(expected_languages)
    if not np.isfinite(work[["adjusted_loss", "prediction"]]).all().all():
        raise ValueError("nonfinite L26 prediction")
    return work[work.model.isin(complete[complete].index)].groupby("model").squared_error.mean().pow(.5)


def analyze(predictions, *, folds, endpoint_predictions=None, endpoint_languages=None):
    """Configuration-balanced RMSE on exactly paired model populations.

    Missing folds retain NaN, including the mean. Available models in each fold
    must have identical row identities and targets. Endpoints require an
    explicit language cohort and represent one run, not language replicates.
    No model selection, optimizer fit or comparison to published values occurs.
    """
    folds = tuple(folds)
    if not folds or len(set(folds)) != len(folds):
        raise ValueError("unique nonempty folds required")
    data = predictions[predictions.fold.isin(folds)].copy()
    if data.empty or data[["model", "fold", *KEYS]].isna().any().any():
        raise ValueError("empty prediction panel or missing identity")
    if data.duplicated(["model", "fold", *KEYS]).any():
        raise ValueError("duplicate held-out prediction membership")
    for fold, panel in data.groupby("fold"):
        reference = None
        for model, part in panel.groupby("model"):
            part = part.set_index(KEYS).sort_index().adjusted_loss
            if reference is not None and (not part.index.equals(reference.index)
                    or not np.allclose(part, reference, rtol=0, atol=1e-12)):
                raise ValueError(f"different scoring population or targets: {fold}/{model}")
            reference = part
    scores = grid_scores(data).reindex(columns=folds)
    scores["mean_rmse"] = scores[list(folds)].mean(axis=1, skipna=False)
    if endpoint_predictions is not None:
        if endpoint_predictions.empty or endpoint_predictions[["model", "language"]].isna().any().any():
            raise ValueError("empty endpoint panel or missing identity")
        if endpoint_predictions.duplicated(["model", "language"]).any():
            raise ValueError("duplicate endpoint prediction membership")
        if endpoint_languages is None:
            raise ValueError("explicit endpoint language cohort required")
        languages = tuple(endpoint_languages)
        if not languages or len(set(languages)) != len(languages):
            raise ValueError("unique nonempty endpoint cohort required")
        targets = None
        for model, part in endpoint_predictions.groupby("model"):
            if set(part.language) != set(languages):
                raise ValueError(f"incomplete or foreign endpoint cohort: {model}")
            values = part.set_index("language").sort_index().adjusted_loss
            if targets is not None and (not values.index.equals(targets.index)
                    or not np.allclose(values, targets, rtol=0, atol=1e-12)):
                raise ValueError("different endpoint targets")
            targets = values
        scores = scores.reindex(scores.index.union(endpoint_predictions.model.unique(), sort=False))
        scores["endpoint_rmse"] = endpoint_scores(endpoint_predictions, expected_languages=len(languages))
    return scores


def manuscript_scores(text):
    """Compatibility helper; manuscript parsing belongs to reproduction."""
    from .reproduce import manuscript_scores as read_published
    return read_published(text)


def run(evidence, output):
    """Compatibility entrypoint for the separate published-result reproduction."""
    from .reproduce import run as reproduce
    return reproduce(evidence, output)
