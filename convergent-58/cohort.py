"""Local-only cohort preparation from the archived TemaJelajah experiment.

Only the filters and linkage helpers used by the Batik benchmark are included.
See LICENSE for the original project's copyright and permission notice.
"""

from collections import Counter, defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import unicodedata


SENTIMENTS = ("positif", "negatif", "netral", "campuran")


def clean_text(raw: str) -> str:
    """Keep negation, emoji, punctuation, prices and language; normalize spacing only."""
    text = unicodedata.normalize("NFKC", html.unescape(raw))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove invisible formatting controls, not visible script or emoji joiners.
    text = text.replace("\ufeff", "").replace("\u200b", "")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def text_fingerprint(text: str) -> str:
    # Matching candidates only: identical words do not imply identical people.
    return hashlib.sha256(re.sub(r"\s+", " ", clean_text(text)).casefold().encode()).hexdigest()


AMBIGUOUS_ELLIPSIS_FLAG = "terminal_ellipsis_possible_truncation_or_style"


HARD_INCOMPLETE_FLAGS = frozenset({"suspected_truncation", "suspected_truncated", "text_incomplete",
    "incomplete_review_text", "known_truncated", "source_text_truncated", "confirmed_truncated"})


HARD_INCOMPLETE_EXTENTS = frozenset({"truncated", "truncated_review_body", "partial_review_body",
    "excerpt", "short_excerpt", "incomplete_review_body"})


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def read_records(path: Path) -> list[dict]:
    if path.stat().st_size > 100 * 1024 * 1024:
        raise ValueError("Input exceeds the 100 MiB local experiment bound")
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() == ".json":
            value = json.load(stream)
            rows = value if isinstance(value, list) else value.get("records", value.get("annotations"))
        else:
            rows = [json.loads(line) for line in stream if line.strip()]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected a JSON array or JSONL objects")
    return rows


def prepare_real_records(corpus: list[dict], annotations: list[dict] | None = None, *,
                         allow_legacy_supplement: bool = False,
                         exclude_ambiguous_ellipsis: bool = True) -> tuple[list[dict], dict]:
    """Join only explicit text annotations; never infer labels from ratings."""
    ids = [row.get("record_id") for row in corpus]
    if any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Corpus record IDs must be unique and nonempty")
    joined = {}
    for annotation in annotations or []:
        key = annotation.get("record_id")
        if key not in ids or key in joined:
            raise ValueError("Annotation has an unknown/repeated record_id")
        joined[key] = annotation
    real, excluded = [], Counter()
    for original in corpus:
        row = dict(original)
        ann = joined.get(row["record_id"], {})
        for field in ("clean_text", "raw_text", "leakage_group", "source", "source_review_id"):
            if field in ann and ann[field] != row.get(field):
                raise ValueError(f"Annotation cannot replace source field {field}")
        annotation_fields = {"sentiment_4class", "sentiment_3class", "sentiment_binary", "confidence", "relevance",
            "technique", "main_topic", "aspects", "rationale", "uncertainty_reason", "label_status",
            "annotation_method", "label_source", "training_eligible", "backend_model_id", "annotator_requested_alias",
            "expert_approved"}
        forbidden_changes = {key for key in ann if key not in annotation_fields and key != "record_id"
                             and key in original and ann[key] != original[key]}
        if forbidden_changes:
            raise ValueError(f"Annotation cannot replace audited metadata: {sorted(forbidden_changes)}")
        row.update({key: value for key, value in ann.items() if key in annotation_fields})
        if row.get("is_synthetic") or row.get("synthetic") or row.get("record_role") != "customer_text":
            excluded["not_real_customer_text"] += 1
            continue
        if row.get("training_eligible") is False or row.get("relevance") == "di_luar_topik":
            excluded["explicitly_ineligible_or_off_topic"] += 1
            continue
        flags = set(row.get("quality_flags", []))
        if (row.get("is_excerpt") or row.get("review_text_complete") is not True
                or str(row.get("text_extent", "")).casefold() in HARD_INCOMPLETE_EXTENTS
                or flags & HARD_INCOMPLETE_FLAGS):
            excluded["excerpt_or_incomplete"] += 1
            continue
        if exclude_ambiguous_ellipsis and AMBIGUOUS_ELLIPSIS_FLAG in flags:
            excluded["potential_terminal_ellipsis_uncertainty"] += 1
            continue
        legacy = (allow_legacy_supplement and row.get("supplement_scope_verified_venue") is True
            and row.get("dataset_cohort") == "legacy_verified_venue_broad_scope"
            and row.get("verified_workshop_venue") is True)
        if row.get("main_domain_eligible") is not True and not legacy:
            excluded["outside_verified_domain"] += 1
            continue
        label = row.get("sentiment_4class")
        if label is None or str(row.get("label_status", "")).startswith("pending"):
            excluded["pending_or_abstained"] += 1
            continue
        if label not in SENTIMENTS:
            raise ValueError("Only the four explicit text sentiment labels are supported")
        method = str(row.get("annotation_method", row.get("label_source", "")))
        if not method or method == "none" or any(term in method.casefold() for term in ("rating", "heuristic", "pseudo", "stars")):
            raise ValueError("Explicit non-rating text annotation provenance is required")
        if row.get("rating_used_for_annotation") is True:
            raise ValueError("Rating-derived annotations cannot evaluate text sentiment")
        if not row.get("label_status"):
            raise ValueError("Explicit annotation status is required")
        if not isinstance(row.get("clean_text"), str) or not row["clean_text"].strip():
            raise ValueError("Labeled customer records need nonempty clean_text")
        for field in ("source", "source_review_id", "leakage_group", "venue_key"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"Missing audited source/group field: {field}")
        if not str(row.get("source_identity_kind", "")).startswith("native_"):
            raise ValueError("Native review identity is required")
        row["annotation_method"] = method
        row["training_cohort"] = "legacy_verified_venue_broad_scope" if legacy else "strict_workshop_activity"
        real.append(row)
    if not real:
        raise ValueError("No eligible text annotations; pending reviews cannot train a supervised model")
    real = reconcile_leakage(real)
    return real, {"input_rows": len(corpus), "eligible_rows": len(real), "excluded": dict(excluded),
        "annotation_methods": dict(Counter(row["annotation_method"] for row in real)),
        "requested_aliases": sorted({str(row["annotator_requested_alias"]) for row in real if row.get("annotator_requested_alias")}),
        "backend_model_ids": sorted({str(row["backend_model_id"]) for row in real if row.get("backend_model_id")}),
        "cohort_counts": _counts(real, "training_cohort"),
        "completeness_counts": _counts(real, "completeness_status"),
        "text_variant_counts": _counts(real, "text_variant"),
        "expert_gold_verified": all(row.get("expert_approved") is True for row in real)}


def reconcile_leakage(rows: list[dict]) -> list[dict]:
    """Merge audited groups, exact normalized text and replayed native identities."""
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for key in (("group", row["leakage_group"]), ("text", text_fingerprint(row["clean_text"])),
                    ("native", row["source"], row["source_review_id"])):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    result = [dict(row) for row in rows]
    for indices in groups.values():
        # Conflicting exact/native labels require adjudication, not silent split repair.
        by_text, by_native = defaultdict(set), defaultdict(set)
        for i in indices:
            row = rows[i]
            by_text[text_fingerprint(row["clean_text"])].add(row["sentiment_4class"])
            by_native[(row["source"], row["source_review_id"])].add(row["sentiment_4class"])
        if any(len(labels) > 1 for labels in list(by_text.values()) + list(by_native.values())):
            raise ValueError("Conflicting labels for duplicate text/native ID require adjudication")
        key = "MLG_" + _digest(sorted(rows[i]["record_id"] for i in indices))[:24]
        for i in indices:
            result[i]["ml_leakage_group"] = key
    return result


def _counts(rows: list[dict], field: str) -> dict:
    return dict(sorted(Counter(str(row.get(field) or "unknown") for row in rows).items()))
