"""Experiments for Homework 8."""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import softmax
from scipy.optimize import minimize
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

C_GRID = [.01, .1, 1., 10.]
METRICS = ["accuracy", "precision", "recall", "f1", "auc"]


def fit_svm(X, y, C, seed=42):
    model = LinearSVC(penalty="l1", dual=False, C=C, tol=1e-4,
                      max_iter=20000, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(X, y)
        except ConvergenceWarning:
            # Solve the same L1-penalized squared-hinge objective.
            design = np.column_stack([X, np.ones(len(X))])
            signs = 2 * np.asarray(y) - 1
            width = design.shape[1]
            def objective(parts):
                weights = parts[:width] - parts[width:]
                residual = np.maximum(1 - signs * (design @ weights), 0)
                gradient = -2 * C * (design.T @ (signs * residual))
                value = parts.sum() + C * (residual @ residual)
                return value, np.r_[1 + gradient, 1 - gradient]
            solution = minimize(
                objective, np.zeros(2 * width), jac=True,
                method="L-BFGS-B", bounds=[(0, None)] * (2 * width),
                options={"ftol": 1e-13, "gtol": 1e-7,
                         "maxiter": 30000, "maxls": 100},
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            weights = solution.x[:width] - solution.x[width:]
            model.coef_ = weights[:-1].reshape(1, -1)
            model.intercept_ = weights[-1:]
            model.n_iter_ = solution.nit
    return model


def tune(X, y, seed):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    scores = np.zeros((len(C_GRID), 5))
    for fold, (a, b) in enumerate(folds):
        scaler = MinMaxScaler().fit(X[a])
        Xt, Xv = scaler.transform(X[a]), scaler.transform(X[b])
        for j, C in enumerate(C_GRID):
            scores[j, fold] = np.mean(fit_svm(Xt, y[a], C, seed).predict(Xv) == y[b])
    # Grid order resolves ties in favor of smaller C.
    return C_GRID[np.argmax(scores.mean(axis=1))], scores


def normalized_svm(X, y, C, seed):
    scaler = MinMaxScaler().fit(X)
    model = fit_svm(scaler.transform(X), y, C, seed)
    return scaler, model


def metric_values(y, pred, score):
    return dict(accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, score))


def stratified_test(y, seed):
    rng = np.random.default_rng(seed)
    test = np.concatenate([rng.choice(np.flatnonzero(y == label),
                           int(np.ceil(.2 * np.sum(y == label))), replace=False)
                           for label in [0, 1]])
    return np.setdiff1d(np.arange(len(y)), test), np.sort(test)


def cancer_run(X, y, seed):
    threadpool_limits(limits=1)
    train, test = stratified_test(y, seed)
    Xt, Xv, yt, yv = X[train], X[test], y[train], y[test]
    rows, predictions, tuning, audit = [], [], [], []

    def record(method, train_pred, test_pred, train_score, test_score):
        for split, ids, truth, pred, score in [
            ("train", train, yt, train_pred, train_score),
            ("test", test, yv, test_pred, test_score),
        ]:
            rows.append(dict(run=seed, method=method, split=split,
                             **metric_values(truth, pred, score)))
            predictions.append(pd.DataFrame(dict(
                run=seed, method=method, split=split, row=ids,
                actual=truth, predicted=pred, score=score)))

    C, scores = tune(Xt, yt, seed)
    tuning.append(dict(run=seed, method="Supervised", C=C,
                       cv_accuracy=scores.mean(axis=1).max()))
    scaler, model = normalized_svm(Xt, yt, C, seed)
    st, sv = [model.decision_function(scaler.transform(a)) for a in [Xt, Xv]]
    record("Supervised", st > 0, sv > 0, st, sv)

    rng = np.random.default_rng(seed + 1000)
    labeled = np.concatenate([rng.choice(np.flatnonzero(yt == label),
                 int(np.floor(np.sum(yt == label)/2)), replace=False)
                 for label in [0, 1]]).tolist()
    initial = labeled.copy()
    unlabeled = np.setdiff1d(np.arange(len(yt)), labeled)
    labels = yt[labeled].copy()
    C, scores = tune(Xt[labeled], labels, seed)
    tuning.append(dict(run=seed, method="Self-training", C=C,
                       cv_accuracy=scores.mean(axis=1).max()))
    scaler, model = normalized_svm(Xt[labeled], labels, C, seed)
    steps = []
    while len(unlabeled):
        scores = model.decision_function(scaler.transform(Xt[unlabeled]))
        j = np.argmax(np.abs(scores))
        row = unlabeled[j]
        pseudo_label = int(scores[j] > 0)
        steps.append(dict(run=seed, step=len(steps)+1, row=int(train[row]),
                          pseudo_label=pseudo_label, confidence=abs(scores[j]),
                          max_confidence=float(np.max(abs(scores)))))
        labeled.append(row)
        labels = np.r_[labels, pseudo_label]
        unlabeled = np.delete(unlabeled, j)
        scaler, model = normalized_svm(Xt[labeled], labels, C, seed)
    st, sv = [model.decision_function(scaler.transform(a)) for a in [Xt, Xv]]
    record("Self-training", st > 0, sv > 0, st, sv)
    audit.append(pd.DataFrame(dict(run=seed, row=train[initial], label=yt[initial])))
    scaler = MinMaxScaler().fit(Xt)
    Zt, Zv = scaler.transform(Xt), scaler.transform(Xv)
    km = KMeans(2, init="random", n_init=30, random_state=seed).fit(Zt)
    distances = km.transform(Zt)
    votes = []
    for cluster in range(2):
        nearest = np.argsort(distances[:, cluster], kind="stable")[:30]
        votes.append(int(yt[nearest].sum() > 15))
    train_pred = np.asarray(votes)[km.labels_]
    test_cluster = km.predict(Zv)
    test_pred = np.asarray(votes)[test_cluster]
    st = softmax(-distances, axis=1) @ votes
    sv = softmax(-km.transform(Zv), axis=1) @ votes
    record("K-means", train_pred, test_pred, st, sv)
    tuning.append(dict(run=seed, method="K-means", C=np.nan, cv_accuracy=np.nan,
                       vote0=votes[0], vote1=votes[1], inertia=km.inertia_))

    # Transductive fit_predict uses feature rows only. Cluster votes use training labels.
    spectral = SpectralClustering(n_clusters=2, affinity="rbf", gamma=1.,
                                  n_init=30, random_state=seed)
    cluster = spectral.fit_predict(np.vstack([Zt, Zv]))
    train_cluster, test_cluster = cluster[:len(yt)], cluster[len(yt):]
    fractions = np.array([yt[train_cluster == k].mean() for k in range(2)])
    pred_labels = (fractions > .5).astype(int)
    record("Spectral", pred_labels[train_cluster], pred_labels[test_cluster],
           fractions[train_cluster], fractions[test_cluster])
    tuning.append(dict(run=seed, method="Spectral", C=np.nan, cv_accuracy=np.nan,
                       vote0=int(pred_labels[0]), vote1=int(pred_labels[1]),
                       fraction0=fractions[0], fraction1=fractions[1]))
    return pd.DataFrame(rows), pd.concat(predictions), pd.DataFrame(tuning), pd.concat(audit), pd.DataFrame(steps)


def cancer_experiment(X, y, output):
    runs = Parallel(n_jobs=4)(delayed(cancer_run)(X, y, seed) for seed in range(30))
    names = ["cancer_metrics", "cancer_predictions", "cancer_parameters",
             "self_training_initial", "self_training_steps"]
    tables = []
    for i, name in enumerate(names):
        table = pd.concat([run[i] for run in runs], ignore_index=True)
        table.to_csv(output / (name+".csv"), index=False)
        tables.append(table)
    metrics, predictions = tables[:2]
    summary = metrics.groupby(["method", "split"])[METRICS].agg(["mean", "std"])
    summary.to_csv(output / "cancer_summary.csv")
    return metrics, predictions, summary


def banknote_trial(X, y, Xtest, ytest, seed):
    threadpool_limits(limits=1)
    rng = np.random.default_rng(seed)
    # Ten initial records with five per class make five-fold stratification feasible.
    initial = np.r_[rng.choice(np.flatnonzero(y == 0), 5, replace=False),
                    rng.choice(np.flatnonzero(y == 1), 5, replace=False)]
    rows, acquisition = [], []
    for method in ["Passive", "Active"]:
        pool = initial.tolist()
        remaining = np.setdiff1d(np.arange(len(y)), initial)
        for size in range(10, 901, 10):
            ids = np.asarray(pool)
            C, cv = tune(X[ids], y[ids], seed)
            scaler, model = normalized_svm(X[ids], y[ids], C, seed)
            error = np.mean(model.predict(scaler.transform(Xtest)) != ytest)
            rows.append(dict(run=seed, method=method, size=size, C=C,
                             cv_accuracy=cv.mean(axis=1).max(), test_error=error,
                             **{f"cv_C_{j}":cv[j].mean() for j in range(len(C_GRID))}))
            if size == 900:
                break
            if method == "Passive":
                chosen = rng.choice(remaining, 10, replace=False)
                margins = np.full(10, np.nan)
            else:
                scores = abs(model.decision_function(scaler.transform(X[remaining])))
                nearest = np.argsort(scores, kind="stable")[:10]
                chosen, margins = remaining[nearest], scores[nearest]
                assert np.max(margins) <= np.partition(scores, 9)[9] + 1e-12
            acquisition.append(pd.DataFrame(dict(
                run=seed, method=method, size=size, row=chosen,
                absolute_margin=margins)))
            pool.extend(chosen.tolist())
            remaining = np.setdiff1d(remaining, chosen)
        acquisition.append(pd.DataFrame(dict(
            run=seed, method=method, size=0, row=initial,
            absolute_margin=np.nan)))
        assert len(set(pool)) == 900
    return pd.DataFrame(rows), pd.concat(acquisition, ignore_index=True)


def banknote_experiment(X, y, Xtest, ytest, output):
    runs = Parallel(n_jobs=4)(delayed(banknote_trial)(X, y, Xtest, ytest, seed)
                              for seed in range(50))
    curves = pd.concat([run[0] for run in runs], ignore_index=True)
    audit = pd.concat([run[1] for run in runs], ignore_index=True)
    curves.to_csv(output / "learning_curves.csv", index=False)
    audit.to_csv(output / "acquisition_order.csv", index=False)
    summary = curves.groupby(["method", "size"]).test_error.agg(["mean", "std"])
    summary.to_csv(output / "learning_curve_summary.csv")
    return curves, summary


def representative_plots(predictions, method):
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6))
    sample = predictions.loc[(predictions.run == 0) & (predictions.method == method)]
    for ax, split in zip(axes[:2], ["train", "test"]):
        frame = sample.loc[sample.split == split]
        cm = confusion_matrix(frame.actual, frame.predicted, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > cm.max()/2 else "black")
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["B","M"],
               yticklabels=["B","M"], xlabel="Predicted", ylabel="Actual",
               title=split.title())
        fpr, tpr, _ = roc_curve(frame.actual, frame.score)
        axes[2].plot(fpr, tpr, label=split)
    axes[2].plot([0,1], [0,1], "k--", lw=.6)
    axes[2].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC")
    axes[2].legend(fontsize=8)
    fig.suptitle(method+" · run 0")
    fig.tight_layout()
    plt.show()
