"""Reproduce the Batik reviewer diagnostics. Outputs contain aggregate counts and metrics only."""

import argparse
from collections import Counter
import csv
from itertools import groupby, permutations
from math import ceil
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import sentiment_benchmark as base


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grouped_folds(seed, texts, y, groups):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(f"F{i}", tr, te, 0) for i, (tr, te) in enumerate(splitter.split(texts, y, groups), 1)]


def rating_then_text(stars, text):
    # Equal (star, score) pairs stay tied. Lower stars precede all higher stars.
    pairs = np.column_stack((-stars, text))
    return np.unique(pairs, axis=0, return_inverse=True)[1].ravel()


def block_average_precision(n, p):
    """Threshold AP and mean of rank-AP over uniform orderings inside exact-score ties.

    In a tie of n items and p positives, position j is positive with probability p/n.
    Conditional on that event, it has (j-1)(p-1)/(n-1) expected earlier positives
    in this block. Summing conditional precision over positive positions gives the
    exact expectation, with no sampled tie order. n,p are in descending score order.
    """
    active = n > 0
    n, p = n[active].astype(int), p[active].astype(int)
    total = p.sum()
    if not total:
        return (np.nan, np.nan)
    end = n.cumsum()
    above_n, above_p = end - n, p.cumsum() - p
    threshold = (p * (above_p + p) / end).sum() / total
    harmonic = np.r_[0., np.cumsum(1. / np.arange(1, end[-1] + 1))]
    block_harmonic = harmonic[end] - harmonic[above_n]
    slope = np.divide(p - 1, n - 1, out=np.zeros_like(p, dtype=float), where=n > 1)
    conditional = (above_p + 1) * block_harmonic + slope * (n - (above_n + 1) * block_harmonic)
    expected = ((p / n) * conditional).sum() / total
    return float(threshold), float(expected)


def tie_index(scores):
    return np.unique(-scores, return_inverse=True)[1].ravel()


def both_ap(y, blocks, weights=None):
    if weights is None:
        weights = np.ones(len(y), dtype=int)
    return block_average_precision(np.bincount(blocks, weights=weights),
                                   np.bincount(blocks, weights=weights*y))


def self_test():
    """Check the closed form against all within-block orders for four toy rankings."""
    fixtures = [([1, 1, 0, 0], [1, 0, 1, 0]), ([0, 0, 0, 0], [1, 0, 0, 1]),
                ([3, 2, 1], [1, 0, 1]), ([2, 2, 1, 1, 1], [0, 0, 1, 1, 0])]
    from itertools import product
    for score, pos in fixtures:
        pair = sorted(zip(score, pos), reverse=True)
        orders = [set(permutations(y for _, y in block))
                  for _, block in groupby(pair, key=lambda row: row[0])]
        exact = []
        for ordered in product(*orders):
            ranked = np.asarray(sum(ordered, ()))
            exact.append((ranked * np.cumsum(ranked) / np.arange(1, len(ranked) + 1)).sum() / ranked.sum())
        th, ex = both_ap(np.asarray(pos), tie_index(np.asarray(score)))
        np.testing.assert_allclose(ex, np.mean(exact), atol=1e-12)
        np.testing.assert_allclose(th, base.average_precision(np.asarray(pos), np.asarray(score)), atol=1e-12)


def bootstrap(y, group, scores, out):
    groups, inv = np.unique(group, return_inverse=True)
    rows = []
    models = list(scores)
    blocks = [tie_index(scores[m]) for m in models]
    point = np.array([both_ap(y, b) for b in blocks])
    for m, b, values in zip(models, blocks, point):
        np.testing.assert_allclose(values[0], base.average_precision(y, scores[m]), atol=1e-10)
    rng = np.random.default_rng(base.BOOTSTRAP_SEED)
    draws = []
    for _ in range(base.BOOTSTRAP_DRAWS):
        counts = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        weights = counts[inv]
        if not weights[y == 1].sum() or not weights[y == 0].sum():
            continue
        draws.append([both_ap(y, b, weights) for b in blocks])
    draws = np.asarray(draws)
    def append(model, stat, interval, values):
        for i, convention in enumerate(("threshold", "expected_rank")):
            low, high = np.quantile(interval[:, i], [0.025, 0.975])
            rows.append(dict(model=model, statistic=stat, convention=convention, estimate=values[i],
                             lower=low, upper=high, draws=len(draws), skipped=base.BOOTSTRAP_DRAWS-len(draws)))
    for i, model in enumerate(models):
        append(model, "AP", draws[:, i], point[i])
    for a, b in [("word_char_lr", "inverse_stars"), ("char_lr", "word_char_lr")]:
        ai, bi = models.index(a), models.index(b)
        append(a + "_minus_" + b, "paired_AP_difference", draws[:, ai] - draws[:, bi], point[ai] - point[bi])
    write_rows(out / "ap_conventions.csv", rows)


def budget(y, s, k):
    threshold = np.partition(s, len(s)-k)[len(s)-k]
    above, tie = s > threshold, s == threshold
    slots = k - above.sum()
    p, n, baseline = y[tie].sum(), tie.sum(), y[above].sum()
    expected = baseline + slots*p/n
    return expected, baseline + max(0, slots-(n-p)), baseline + min(slots, p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detail-provenance", action="store_true",
                        help="also write finer locale strata for authorized local inspection only")
    args = parser.parse_args()
    self_test()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows, _, _ = base.read_data(args)
    texts = np.array([r["clean_text"] for r in rows], dtype=object)
    y = np.array([r["sentiment_4class"] in base.COMPLAINT for r in rows], dtype=int)
    stars = np.array([r["rating"] for r in rows], dtype=int)
    groups = np.array([r["ml_leakage_group"] for r in rows])
    venues = [r["venue_key"] for r in rows]
    codes = {v: f"V{i}" for i, (v, _) in enumerate(Counter(venues).most_common(), 1)}
    venue = np.array([codes[v] for v in venues])
    group_idx = [np.flatnonzero(groups == g) for g in set(groups)]
    size_hist = Counter(map(len, group_idx))
    linkage = [dict(measure=f"groups_of_size_{n}", count=c) for n, c in sorted(size_hist.items())]
    for key in ["venue_key", "annotation_batch_proxy", "source"]:
        crossing = sum(len({rows[i][key] for i in ids}) > 1 for ids in group_idx)
        linkage.append(dict(measure=f"groups_crossing_{key}", count=crossing))
    write_rows(out / "linkage.csv", linkage)
    locale = np.array([row.get("source_locale") or "" for row in rows])
    locale_bands = np.where(locale == "en", "en", np.where(locale != "", "other", "unknown"))

    def provenance_strata(locales):
        output = []
        strata = sorted((venue[i], row["source"], row["annotation_batch_proxy"],
                         locales[i], row.get("text_variant") or "unknown", i)
                        for i, row in enumerate(rows))
        for (code, source, batch, language, variant), members in groupby(
                strata, key=lambda item: item[:5]):
            indices = [member[-1] for member in members]
            output.append(dict(venue=code, platform=source, batch_proxy=batch,
                               declared_locale=language, text_variant=variant,
                               reviews=len(indices), critical=int(y[indices].sum())))
        return output

    write_rows(out / "provenance.csv", provenance_strata(locale_bands))
    if args.detail_provenance:
        detailed_locales = np.where(locale != "", locale, "unknown")
        write_rows(out / "provenance_fine_local.csv", provenance_strata(detailed_locales))
    locale_groups = {
        "declared_english": locale == "en",
        "declared_non_english": (locale != "en") & (locale != ""),
        "unknown": locale == "",
    }
    write_rows(out / "locale_counts.csv", [
        dict(declared_locale_group=name, reviews=int(mask.sum()), critical=int(y[mask].sum()))
        for name, mask in locale_groups.items()
    ])
    write_rows(out / "star_counts.csv", [dict(stars=s, reviews=int((stars==s).sum()),
               critical=int(y[stars==s].sum())) for s in range(1, 6)])
    scores, folds = base.cross_validate(grouped_folds(42, texts, y, groups), texts, y, groups, stars)
    _, venue_folds = base.cross_validate(base.held_out_folds(venue, groups), texts, y, groups, stars)
    reports = []
    for protocol, fs in [("grouped_seed42", folds), ("venue_holdout", venue_folds)]:
        for f in fs:
            for model in base.MODELS:
                result = f["metrics"][model]
                reports.append(dict(protocol=protocol, test=f["fold"], model=model, n=result["n"],
                                    critical=result["complaint_n"], prevalence=result["complaint_n"]/result["n"],
                                    ap=result["ap"], false_positives=result["confusion"]["fp"]))
    write_rows(out / "fold_and_venue.csv", reports)
    budgets, subsets = [], []
    augmented = dict(scores, stars_then_combined=rating_then_text(stars, scores["word_char_lr"]))
    grid = sorted({0, 16,31,76,152,303, *range(10, 301, 10)})
    figure_rows = []
    for k in grid:
        row = {"budget": k}
        for model, split in augmented.items():
            row[model] = budget(y, split, k)[0] if k else 0.
        figure_rows.append(row)
    write_rows(out / "budget_grid.csv", figure_rows)
    for name, mask in [("all", np.ones(len(y), dtype=bool)), ("five_stars", stars==5)]:
        labels = y[mask]
        for model, s in augmented.items():
            split = s[mask]
            th, expected = both_ap(labels, tie_index(split))
            subsets.append(dict(subset=name, n=mask.sum(), critical=labels.sum(), model=model,
                                threshold_ap=th, expected_rank_ap=expected))
            for fraction in [0.01, 0.02, 0.05, 0.10, 0.20]:
                k = ceil(fraction * len(labels))
                mean, low, high = budget(labels, split, k)
                budgets.append(dict(subset=name, model=model, fraction=fraction, budget=k, expected_yield=mean,
                                    minimum=low, maximum=high, expected_precision=mean/k))
    write_rows(out / "budget_curve.csv", budgets)
    write_rows(out / "subset_rankings.csv", subsets)
    bootstrap(y, groups, scores, out)
    sensitivity = []
    for seed in [42, 11, 23, 67, 89]:
        if seed != 42:
            rerun, _ = base.cross_validate(grouped_folds(seed, texts, y, groups), texts, y, groups, stars)
        else:
            rerun = scores
        for m, split in rerun.items():
            th, expected = both_ap(y, tie_index(split))
            found, _, _ = budget(y, split, 76)
            sensitivity.append(dict(split_seed=seed, model=m, threshold_ap=th, expected_rank_ap=expected,
                                    expected_top76_yield=found))
    write_rows(out / "split_sensitivity.csv", sensitivity)


if __name__ == "__main__":
    main()
