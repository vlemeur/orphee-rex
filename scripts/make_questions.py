"""Build the retrieval eval question set from interim docs (Mistral API, cached).

Question kinds, all self-contained (anchored) and checked deterministically,
with one strict retry before skipping:
- single-doc factoid questions (--n): one question per sampled doc, gold =
  that doc (measures "can we retrieve the right source for a citation");
- multi-doc topic questions (--topics): docs clustered by salient title
  keyword, gold = the whole cluster (measures coverage: recall@k with
  |R| > 1);
- enumeration questions (--enum): built FROM THE DOCUMENTS' METADATA — docs
  grouped by (source, publication year, INES level, site), gold = the exact
  filtered set; the generated question is verified DETERMINISTICALLY (its
  parsed filters must reproduce exactly the gold set), which replaces the
  hand review per question.

Only docs with max_freshness inside [--min-freshness, --cutoff] are eligible
(anti-leakage; pass --min-freshness 2025-01-01 with a later --cutoff to build
the sealed holdout from documents never seen during development).
Every chat call is disk-cached by payload hash, so re-runs are free.
Review the questions by hand before evaluating.
Examples:
    uv run python scripts/make_questions.py --n 40 --cutoff 2024-12-31
    uv run python scripts/make_questions.py --n 40 --topics 20 --cutoff 2024-12-31
    uv run python scripts/make_questions.py --enum 12 --cutoff 2024-12-31 \
        --out results/eval/enum-questions.jsonl
    uv run python scripts/make_questions.py --n 60 --topics 15 \
        --min-freshness 2025-01-01 --cutoff 2026-12-31 --out results/eval/holdout.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from orphee.data.chunk import iter_documents
from orphee.embed import MistralChat
from orphee.env import load_env
from orphee.evaluate.questions import (
    build_enum_messages,
    build_messages,
    build_topic_messages,
    cluster_docs_by_keyword,
    describe_enum_criteria,
    eligible_documents,
    extract_question,
    has_anchor,
    has_topic_anchor,
)
from orphee.router import (
    QueryFilters,
    known_sites,
    matches_filters,
    parse_filters,
    site_aliases,
)


def _ask_anchored(
    chat: MistralChat,
    build: Callable[[bool], list[dict[str, str]]],
    check: Callable[[str], bool],
) -> tuple[str | None, str, int]:
    """Ask the chat for a question; retry once strict; return (question|None,
    raw answer, n_api_calls). The check must verify the anchor."""
    calls = 0
    for strict in (False, True):
        answer = chat.complete(build(strict))
        calls += 1
        question = extract_question(answer)
        if question is not None and check(question):
            return question, answer, calls
    return None, answer, calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interim-dir", default="data/interim")
    parser.add_argument("--n", type=int, default=40, help="single-doc questions")
    parser.add_argument(
        "--topics", type=int, default=0, help="multi-doc topic questions"
    )
    parser.add_argument(
        "--enum",
        type=int,
        default=0,
        help="enumeration questions generated from document metadata "
        "(source, year, INES level, site); gold = the exact filtered set, "
        "verified deterministically against the parsed filters",
    )
    parser.add_argument(
        "--max-gold", type=int, default=8, help="max docs per topic question"
    )
    parser.add_argument(
        "--cutoff",
        type=date.fromisoformat,
        default=date(2024, 12, 31),
        help="only docs with max_freshness <= cutoff are eligible (anti-leakage)",
    )
    parser.add_argument(
        "--min-freshness",
        type=date.fromisoformat,
        default=None,
        metavar="YYYY-MM-DD",
        help="only docs with max_freshness >= this date (holdout: 2025-01-01)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-chars", type=int, default=400, help="skip docs with a too short body"
    )
    parser.add_argument("--out", default="results/eval/questions.jsonl")
    args = parser.parse_args()
    load_env()  # .env at project root, if present
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    paths = sorted(Path(args.interim_dir).glob("*.jsonl"))
    docs = eligible_documents(
        iter_documents(paths),
        cutoff=args.cutoff,
        min_freshness=args.min_freshness,
        min_chars=args.min_chars,
    )
    rng = random.Random(args.seed)
    shuffled = list(docs)
    rng.shuffle(shuffled)
    lo = args.min_freshness.isoformat() if args.min_freshness else "-inf"
    print(f"{len(docs)} docs with max_freshness in [{lo}, {args.cutoff}]")

    chat = MistralChat()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = retried = skipped = errors = 0

    def emit(out: Any, qid: str, question: str, doc_ids: list[str]) -> None:
        record = {"id": qid, "question": question, "doc_ids": doc_ids}
        out.write(json.dumps(record, ensure_ascii=False) + "\n")

    with out_path.open("w", encoding="utf-8") as out:
        # single-doc factoid questions
        for i, doc in enumerate(shuffled[: args.n], start=1):
            try:
                question, answer, calls = _ask_anchored(
                    chat,
                    lambda strict, d=doc: build_messages(d, strict=strict),
                    lambda q, d=doc: has_anchor(q, d),
                )
            except Exception as exc:
                errors += 1
                print(f"  [q{i:03d}] chat error ({doc.id}): {exc}")
                continue
            retried += calls - 1
            if question is None:
                skipped += 1
                print(f"  [q{i:03d}] skipped, still vague ({doc.id}): {answer[:100]!r}")
                continue
            emit(out, f"q{i:03d}", question, [doc.id])
            written += 1

        # multi-doc topic questions
        if args.topics > 0:
            clusters = sorted(cluster_docs_by_keyword(docs).items())
            rng.shuffle(clusters)
            for j, (keyword, cluster) in enumerate(clusters[: args.topics], start=1):
                members = cluster[: args.max_gold]
                try:
                    question, answer, calls = _ask_anchored(
                        chat,
                        lambda strict, k=keyword, m=members: build_topic_messages(
                            k, m, strict=strict
                        ),
                        lambda q, k=keyword: has_topic_anchor(q, k),
                    )
                except Exception as exc:
                    errors += 1
                    print(f"  [t{j:03d}] chat error ({keyword}): {exc}")
                    continue
                retried += calls - 1
                if question is None:
                    skipped += 1
                    print(f"  [t{j:03d}] skipped ({keyword}): {answer[:100]!r}")
                    continue
                emit(out, f"t{j:03d}", question, [d.id for d in members])
                written += 1

        # enumeration questions: groups of docs sharing metadata filters; the
        # gold set IS the filter predicate's result over the eligible docs
        # (self-consistent by construction), 2..max_gold docs per question
        if args.enum > 0:
            sites = known_sites(getattr(d, "site", None) for d in docs)
            groups: dict[tuple, QueryFilters] = {}
            for d in docs:
                key = (
                    d.source,
                    d.published.year,
                    getattr(d, "ines_level", None),
                    getattr(d, "site", None),
                )
                groups.setdefault(key, None)
            candidates = []
            for key in groups:
                source, year, ines_level, site = key
                aliases = site_aliases(site)
                alias = min(aliases, key=len) if aliases else None
                filters0 = QueryFilters(
                    years=frozenset({year}),
                    site=alias,
                    ines_level=ines_level,
                    sources=frozenset({source}),
                )
                gold = [d for d in docs if matches_filters(d, filters0)]
                if 2 <= len(gold) <= args.max_gold:
                    candidates.append((key, gold))
            rng.shuffle(candidates)
            for j, (key, members) in enumerate(candidates[: args.enum], start=1):
                source, year, ines_level, site = key
                criteria = describe_enum_criteria(
                    source=source, year=year, ines_level=ines_level, site=site
                )
                gold_ids = {d.id for d in members}

                def verified(q: str, gold: set = gold_ids) -> bool:
                    """The parsed filters must reproduce EXACTLY the gold set
                    over the eligible docs (deterministic check, no LLM)."""
                    filters = parse_filters(q, sites=sites)
                    matched = {d.id for d in docs if matches_filters(d, filters)}
                    return bool(filters.has_anchor()) and matched == gold

                try:
                    question, answer, calls = _ask_anchored(
                        chat,
                        lambda strict, c=criteria, m=members: build_enum_messages(
                            c, m, strict=strict
                        ),
                        verified,
                    )
                except Exception as exc:
                    errors += 1
                    print(f"  [e{j:03d}] chat error ({criteria}): {exc}")
                    continue
                retried += calls - 1
                if question is None:
                    skipped += 1
                    print(
                        f"  [e{j:03d}] skipped, filters not reproducible "
                        f"({criteria}): {answer[:120]!r}"
                    )
                    continue
                emit(out, f"e{j:03d}", question, sorted(gold_ids))
                written += 1

    print(
        f"questions written: {written} -> {out_path} "
        f"(retried: {retried}, skipped: {skipped}, errors: {errors})"
    )


if __name__ == "__main__":
    main()
