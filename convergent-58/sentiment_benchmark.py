"""Reproduce an offline sentiment benchmark. Export aggregate statistics only."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion
from threadpoolctl import threadpool_limits

from cohort import prepare_real_records, read_records


SEED = 42
BOOTSTRAP_SEED = 20261108
BOOTSTRAP_DRAWS = 2000
LABELS = ("positif", "netral", "campuran", "negatif")
COMPLAINT = {"campuran", "negatif"}
TEXT_MODELS = ("word_lr", "char_lr", "word_char_lr")
MODELS = ("always_no_complaint", "inverse_stars", *TEXT_MODELS)
WORD_OPTIONS = {
    "ngram_range": (1, 2), "max_features": 20_000, "min_df": 2,
    "token_pattern": r"(?u)\b\w+(?:['’]\w+)?\b",
    "sublinear_tf": True,
}
CHAR_OPTIONS = {
    "analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 40_000,
    "min_df": 2, "sublinear_tf": True,
}


def read_data(args):
    source = read_records(args.corpus)
    source_position = {row["record_id"]: i for i, row in enumerate(source, 1)}
    rows, audit = prepare_real_records(source)
    expected_exclusions = {
        "explicitly_ineligible_or_off_topic": 6,
        "potential_terminal_ellipsis_uncertainty": 3,
    }
    if len(source) != 1524 or len(rows) != 1515 or audit["excluded"] != expected_exclusions:
        raise ValueError("Unexpected cohort. Check the source and audit before comparison.")
    if any(row.get("rating_used_for_annotation") is not False for row in rows):
        raise ValueError("The star comparator requires ratings independent of annotation inputs.")
    for row in rows:
        position = source_position[row["record_id"]]
        row["annotation_batch_proxy"] = f"B{np.searchsorted([800, 1140, 1252], position, side='left') + 1}"
    return rows, audit, Counter(row["sentiment_4class"] for row in source)


def fit_text_models(train_texts, train_y, test_texts):
    union = FeatureUnion([
        ("word", TfidfVectorizer(**WORD_OPTIONS)),
        ("char", TfidfVectorizer(**CHAR_OPTIONS)),
    ])
    train, test = union.fit_transform(train_texts), union.transform(test_texts)
    split = len(union.transformer_list[0][1].vocabulary_)
    matrices = {
        "word_lr": (train[:, :split], test[:, :split]),
        "char_lr": (train[:, split:], test[:, split:]),
        "word_char_lr": (train, test),
    }
    scores = {}
    for name, (train_x, test_x) in matrices.items():
        classifier = LogisticRegression(
            C=1.0, class_weight="balanced", solver="liblinear", max_iter=1000,
            random_state=SEED,
        )
        classifier.fit(train_x, train_y)
        if int(classifier.n_iter_[0]) == 1000:
            raise ValueError("Logistic regression reached its iteration limit.")
        scores[name] = classifier.predict_proba(test_x)[:, 1]
    return scores


def average_precision(y, score):
    return float(average_precision_score(y, score)) if y.sum() else None


def budget_result(y, score):
    budget = math.ceil(0.05 * len(y))
    cutoff = np.partition(score, len(y) - budget)[len(y) - budget]
    above, tied = score > cutoff, score == cutoff
    remaining = budget - int(above.sum())
    above_positives = int(y[above].sum())
    tied_positives = int(y[tied].sum())
    tied_count = int(tied.sum())
    tied_negatives = tied_count - tied_positives
    minimum = above_positives + max(0, remaining - tied_negatives)
    maximum = above_positives + min(remaining, tied_positives)
    # Expected performance under uniform random tie-breaking at the cutoff.
    found = float(y[above].sum() + remaining * y[tied].mean())
    return {
        "reviews": budget,
        "strictly_above_boundary_n": int(above.sum()),
        "strictly_above_boundary_critical_n": above_positives,
        "boundary_tie_size": tied_count,
        "boundary_tie_critical_n": tied_positives,
        "boundary_slots": remaining,
        "minimum_complaint_bearing_found": minimum,
        "maximum_complaint_bearing_found": maximum,
        "expected_complaint_bearing_found": found,
        "expected_precision": found / budget,
        "expected_recall": found / int(y.sum()) if y.sum() else None,
    }


def evaluate(y, score, model):
    if model == "always_no_complaint":
        predict = np.zeros(len(y), dtype=bool)
    elif model == "inverse_stars":
        predict = score >= 2
    else:
        predict = score >= 0.5
    tn, fp, fn, tp = map(int, confusion_matrix(y, predict, labels=[0, 1]).ravel())
    return {
        "n": len(y), "complaint_n": int(y.sum()), "ap": average_precision(y, score),
        "accuracy": (tp + tn) / len(y),
        "macro_f1": float(f1_score(y, predict, labels=[0, 1], average="macro", zero_division=0)),
        "complaint_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "top_5pct": budget_result(y, score),
    }


def validate_fold(train, test, y, groups):
    if len(np.unique(y[train])) != 2:
        raise ValueError("A training fold has no examples of one target class.")
    if set(groups[train]) & set(groups[test]):
        raise ValueError("Leakage group crosses training/test.")


def all_metrics(y, scores, indices):
    return {model: evaluate(y[indices], scores[model][indices], model) for model in MODELS}


def cross_validate(folds, texts, y, groups, stars):
    scores = {model: np.full(len(y), np.nan) for model in MODELS}
    visits = np.zeros(len(y), dtype=int)
    reports = []
    for name, train, test, bridge_n in folds:
        validate_fold(train, test, y, groups)
        visits[test] += 1
        scores["always_no_complaint"][test] = 0
        scores["inverse_stars"][test] = 5 - stars[test]
        with threadpool_limits(limits=2):
            for model, values in fit_text_models(texts[train], y[train], texts[test]).items():
                scores[model][test] = values
        reports.append({
            "fold": name,
            "train_n": len(train),
            "train_complaint_n": int(y[train].sum()),
            "test_n": len(test),
            "test_complaint_n": int(y[test].sum()),
            "bridge_n": bridge_n,
            "metrics": all_metrics(y, scores, test),
        })
    if not np.all(visits == 1) or not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Expected exactly one out-of-fold score per review/model.")
    return scores, reports


def held_out_folds(strata, groups):
    for stratum in dict.fromkeys(strata):
        held = strata == stratum
        blocked = np.isin(groups, groups[held])
        yield stratum, np.flatnonzero(~held & ~blocked), np.flatnonzero(held), int((~held & blocked).sum())


def group_bootstrap(y, groups, scores):
    _, group_inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(group_inverse == group) for group in range(group_inverse.max() + 1)]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_ap = []
    for _ in range(BOOTSTRAP_DRAWS):
        sample = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if len(np.unique(y[sample])) != 2:
            continue
        sample_ap.append([average_precision(y[sample], scores[model][sample]) for model in MODELS])
    values = np.array(sample_ap)
    pair = values[:, MODELS.index("word_char_lr")] - values[:, MODELS.index("inverse_stars")]
    return {
        "seed": BOOTSTRAP_SEED,
        "draws": BOOTSTRAP_DRAWS,
        "usable_draws": len(values),
        "unit": "reconciled leakage group",
        "conditioning": "fixed out-of-fold scores; excludes variation from model fitting and venue sampling",
        "ap_percentile_95": {
            model: np.quantile(values[:, i], [0.025, 0.975]).tolist()
            for i, model in enumerate(MODELS)
        },
        "word_char_minus_inverse_stars_ap_percentile_95": np.quantile(pair, [0.025, 0.975]).tolist(),
    }


def pooled_report(y, scores, stars, locale):
    indices = {
        "all": np.arange(len(y)),
        "four_to_five_stars": np.flatnonzero(stars >= 4),
        "declared_english": np.flatnonzero(locale == "en"),
        "declared_non_english": np.flatnonzero((locale != "en") & (locale != "")),
        "unknown_locale": np.flatnonzero(locale == ""),
    }
    return {key: all_metrics(y, scores, values) for key, values in indices.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows, audit, raw_class_counts = read_data(args)
    texts = np.array([row["clean_text"] for row in rows], dtype=object)
    y = np.array([row["sentiment_4class"] in COMPLAINT for row in rows], dtype=int)
    stars = np.array([row["rating"] for row in rows], dtype=int)
    if not np.all(np.isin(stars, [1, 2, 3, 4, 5])):
        raise ValueError("Expected valid integer ratings in all rows for the stars comparator.")
    groups = np.array([row["ml_leakage_group"] for row in rows])
    locale = np.array([row.get("source_locale") or "" for row in rows])
    venues = np.array([row["venue_key"] for row in rows])
    codes = {venue: f"V{i}" for i, (venue, _) in enumerate(Counter(venues).most_common(), 1)}
    venue_codes = np.array([codes[venue] for venue in venues])
    batches = np.array([row["annotation_batch_proxy"] for row in rows])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [(f"F{i}", train, test, 0)
             for i, (train, test) in enumerate(splitter.split(texts, y, groups), 1)]
    if any(len(np.unique(y[test])) != 2 for _, _, test, _ in folds):
        raise ValueError("Each grouped-stratified test fold must contain both target classes.")
    scores, fold_metrics = cross_validate(folds, texts, y, groups, stars)
    venue_scores, venue_metrics = cross_validate(held_out_folds(venue_codes, groups), texts, y, groups, stars)
    batch_scores, batch_metrics = cross_validate(held_out_folds(batches, groups), texts, y, groups, stars)
    result = {
        "protocol": {
            "grouped_stratified_folds": 5,
            "seed": SEED,
            "training_only_features": True,
            "synthetic_reviews_used": 0,
            "word_tfidf": WORD_OPTIONS,
            "char_tfidf": CHAR_OPTIONS,
            "union": "concatenated word and character blocks, each L2-normalized separately",
            "text_classifier": {"C": 1.0, "class_weight": "balanced", "solver": "liblinear",
                                "max_iter": 1000, "threshold": 0.5},
            "stars": "score 5 minus stars, fixed prediction stars <= 3",
            "target": "complaint-bearing = mixed or negative; non-complaint = positive or neutral",
            "budget": "ceil(0.05 * n) with uniform tie-breaking in expectation",
            "holdouts": "hold out one venue/batch proxy at a time and remove train bridge rows",
            "score_definition": "average precision, non-interpolated",
        },
        "runtime": {
            "python": sys.version.split()[0], "scikit_learn": sklearn.__version__, "numpy": np.__version__,
        },
        "corpus": {
            "sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
            "input_n": audit["input_rows"],
            "input_class_counts": dict(raw_class_counts),
            "eligible_n": len(rows),
            "exclusions": audit["excluded"],
            "eligible_class_counts": dict(Counter(row["sentiment_4class"] for row in rows)),
            "groups": len(set(groups)),
            "source_counts": dict(Counter(row["source"] for row in rows)),
            "venue_by_batch": {
                venue: dict(sorted(Counter(batches[venue_codes == venue]).items()))
                for venue in sorted(set(venue_codes))
            },
            "stars_by_label": {
                label: dict(sorted(Counter(int(star) for star, row in zip(stars, rows)
                                           if row["sentiment_4class"] == label).items()))
                for label in LABELS
            },
        },
        "grouped_cv": {
            "pooled": pooled_report(y, scores, stars, locale),
            "folds": fold_metrics,
            "ap_bootstrap": group_bootstrap(y, groups, scores),
        },
        "leave_one_venue_out": {
            "pooled": pooled_report(y, venue_scores, stars, locale),
            "folds": sorted(venue_metrics, key=lambda fold: fold["fold"]),
        },
        "leave_one_batch_proxy_out": {
            "pooled": pooled_report(y, batch_scores, stars, locale),
            "folds": sorted(batch_metrics, key=lambda fold: fold["fold"]),
        },
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
