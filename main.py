import csv
import json
import os
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from crewai import Agent, Task, Crew, LLM
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"

load_dotenv(ROOT / ".env")

COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


class Evidence:
    def __init__(self):
        self.db = {
            p.stem: sqlite3.connect(p)
            for p in DATA.glob("*.sqlite")
        }

        for connection in self.db.values():
            connection.row_factory = sqlite3.Row

        self.briefs = {}

        for path in (DATA / "campaign_briefs").glob("*.md"):
            text = path.read_text(
                encoding="utf-8",
                errors="replace"
            )

            match = re.search(r"campaign_\d+", text)

            if match:
                self.briefs[match.group()] = text

    def query(self, database, sql, params=()):
        return [
            dict(row)
            for row in self.db[database].execute(sql, params)
        ]

    def gather(self, request):
        case_id = str(request["case_id"])
        campaign_id = str(request["campaign_id"])
        cutoff = str(request["as_of"])[:10]

        scopes = self.query(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ?",
            (case_id,)
        )

        scope_ids = [s["scope_id"] for s in scopes]

        ads = self.query(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ?",
            (campaign_id,)
        )

        deliveries = []

        if scope_ids:
            placeholders = ",".join("?" for _ in scope_ids)

            deliveries = self.query(
                "delivery_report",
                f"""
                SELECT *
                FROM delivery_report
                WHERE scope_id IN ({placeholders})
                AND delivery_date <= ?
                """,
                (*scope_ids, cutoff)
            )

        outcomes = {}
        secondary = {}
        limits = {}
        tests = []
        segments = []

        for delivery in deliveries:
            delivery_id = delivery["delivery_id"]

            reports = self.query(
                "outcome_reports",
                """
                SELECT *
                FROM outcome_reports
                WHERE delivery_id = ?
                AND reported_on <= ?
                ORDER BY reported_on DESC
                """,
                (delivery_id, cutoff)
            )

            seen = set()
            latest = []

            for report in reports:
                event = report["event"]

                if event not in seen:
                    latest.append(report)
                    seen.add(event)

            outcomes[delivery_id] = latest

            reports = self.query(
                "secondary_reports",
                """
                SELECT *
                FROM secondary_reports
                WHERE delivery_id = ?
                AND reported_on <= ?
                ORDER BY reported_on DESC
                """,
                (delivery_id, cutoff)
            )

            seen = set()
            latest = []

            for report in reports:
                metric = report["metric"]

                if metric not in seen:
                    latest.append(report)
                    seen.add(metric)

            secondary[delivery_id] = latest

            segments.extend(
                self.query(
                    "video_segment_metrics",
                    """
                    SELECT *
                    FROM video_segment_metrics
                    WHERE delivery_id = ?
                    AND reported_on <= ?
                    """,
                    (delivery_id, cutoff)
                )
            )

        for scope in scopes:
            for ad in ads:
                records = self.query(
                    "ad_limits",
                    """
                    SELECT *
                    FROM ad_limits
                    WHERE scope_id = ?
                    AND ad_id = ?
                    AND effective_on <= ?
                    AND reported_on <= ?
                    ORDER BY effective_on DESC, reported_on DESC
                    """,
                    (
                        scope["scope_id"],
                        ad["ad_id"],
                        cutoff,
                        cutoff
                    )
                )

                if records:
                    key = f"{scope['scope_id']}|{ad['ad_id']}"
                    limits[key] = records[0]

        if deliveries:
            delivery_ids = [
                delivery["delivery_id"]
                for delivery in deliveries
            ]

            placeholders = ",".join("?" for _ in delivery_ids)

            tests = self.query(
                "ab_tests",
                f"""
                SELECT *
                FROM ab_tests
                WHERE delivery_id IN ({placeholders})
                AND reported_on <= ?
                """,
                (*delivery_ids, cutoff)
            )

        return {
            "request": request,
            "brief": self.briefs.get(campaign_id, ""),
            "scopes": scopes,
            "ads": ads,
            "deliveries": deliveries,
            "outcomes": outcomes,
            "secondary": secondary,
            "limits": limits,
            "ab_tests": tests,
            "video_segments": segments,
        }


def calculate_candidates(evidence):
    request = evidence["request"]

    success_event = str(request["success_event"])
    secondary_metric = str(request["secondary_metric"])

    ads = {
        ad["ad_id"]: ad
        for ad in evidence["ads"]
        if ad["ad_source"] == "campaign"
    }

    scopes = {
        scope["scope_id"]: scope
        for scope in evidence["scopes"]
        if scope["eligible"] == 1
    }

    grouped = defaultdict(list)

    for delivery in evidence["deliveries"]:
        ad_id = delivery["ad_id"]
        scope_id = delivery["scope_id"]

        if ad_id in ads and scope_id in scopes:
            grouped[(ad_id, scope_id)].append(delivery)

    candidates = []

    for (ad_id, scope_id), deliveries in grouped.items():
        spend = sum(
            float(d["spend_usd"])
            for d in deliveries
        )

        outcomes = 0
        pending = False

        numerator = 0
        denominator = 0

        secondary_found = False
        secondary_pending = False

        sources = []

        for delivery in deliveries:
            delivery_id = delivery["delivery_id"]

            for report in evidence["outcomes"].get(delivery_id, []):
                if (
                    report["event"] == success_event
                    and report["stage"] == "outcome"
                ):
                    if report["count"] is None:
                        pending = True
                    else:
                        outcomes += int(report["count"])
                        sources.append(report["report_id"])

            for report in evidence["secondary"].get(delivery_id, []):
                if report["metric"] == secondary_metric:
                    if (
                        report["numerator"] is None
                        or report["denominator"] is None
                    ):
                        secondary_pending = True
                    else:
                        numerator += int(report["numerator"])
                        denominator += int(report["denominator"])
                        secondary_found = True
                        sources.append(report["report_id"])

        primary_value = (
            spend / outcomes
            if outcomes > 0
            else None
        )

        secondary_value = (
            100 * numerator / denominator
            if secondary_found and denominator > 0
            else None
        )

        operator = str(request["secondary_operator"])

        try:
            threshold = float(request["secondary_limit_pct"])
        except (ValueError, TypeError):
            threshold = None

        meets_limit = None

        if secondary_value is not None and threshold is not None:
            if operator == "<=":
                meets_limit = secondary_value <= threshold
            elif operator == ">=":
                meets_limit = secondary_value >= threshold
            elif operator == "<":
                meets_limit = secondary_value < threshold
            elif operator == ">":
                meets_limit = secondary_value > threshold
            elif operator == "==":
                meets_limit = secondary_value == threshold

        key = f"{scope_id}|{ad_id}"
        limit = evidence["limits"].get(key, {})

        scope_cap = scopes[scope_id]["max_spend_usd"]

        capacity = (
            float(scope_cap)
            if scope_cap is not None
            else float(request["budget_usd"])
        )

        if limit.get("max_spend_usd") is not None:
            capacity = min(
                capacity,
                float(limit["max_spend_usd"])
            )

        if limit.get("remaining_capacity") is not None:
            if limit["remaining_capacity"] <= 0:
                capacity = 0

        candidates.append({
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "spend": spend,
            "outcomes": outcomes,
            "primary_value": primary_value,
            "primary_status": (
                "pending" if pending
                else "confirmed" if outcomes > 0
                else "unavailable"
            ),
            "secondary_value": secondary_value,
            "secondary_status": (
                "pending" if secondary_pending
                else "confirmed" if secondary_value is not None
                else "unavailable"
            ),
            "meets_limit": meets_limit,
            "capacity_usd": max(0, capacity),
            "sources": sources,
            "delivery_ids": [
                d["delivery_id"]
                for d in deliveries
            ],
        })

    return candidates


def analyze_with_crewai(evidence, candidates):
    llm = LLM(
        model=os.getenv("MODEL", "gemini/gemini-3.5-flash-lite"),
        api_key=os.environ["GEMINI_API_KEY"],
        temperature=0.1
    )

    agent = Agent(
        role="Marketing Decision Analyst",
        goal="Generate evidence-grounded marketing recommendations",
        backstory=(
            "You analyze advertising performance, campaign constraints, "
            "and creative differences without inventing data."
        ),
        llm=llm,
        verbose=False
    )

    payload = {
        "request": evidence["request"],
        "brief": evidence["brief"][:1800],
        "candidates": candidates[:35],
        "ads": [
            {
                "ad_id": ad["ad_id"],
                "copy": (ad["ad_copy"] or "")[:350],
                "media_path": ad["media_path"]
            }
            for ad in evidence["ads"][:25]
        ],
        "tests": evidence["ab_tests"][:30],
        "video_segments": evidence["video_segments"][:20],
    }

    task = Task(
        description=f"""
Analyze this marketing campaign evidence.

Return ONLY a valid JSON object with these keys:

1. rationale: string
2. creative_recommendations: array
3. comparisons: array

For each creative recommendation include:
- ad_variant_id
- element
- proposed_change
- reference

Explain:
- Which campaign decisions are supported.
- Which outcomes remain pending.
- Which creative changes could improve results.
- What additional comparison or test is needed.

Do not invent numerical evidence.
Do not recommend spending outside client restrictions.

Evidence:
{json.dumps(payload, default=str)}
""",
        expected_output="A JSON object with marketing recommendations.",
        agent=agent
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        verbose=False
    )

    result = str(crew.kickoff())

    match = re.search(r"\{.*\}", result, re.S)

    try:
        return json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        return {"rationale": result[:1800]}


def create_plan(evidence, use_llm=True):
    request = evidence["request"]

    budget = max(0, float(request["budget_usd"]))
    candidates = calculate_candidates(evidence)

    valid = sorted(
        [
            candidate
            for candidate in candidates
            if candidate["meets_limit"] is True
            and candidate["primary_value"] is not None
            and candidate["primary_status"] == "confirmed"
            and candidate["capacity_usd"] > 0
        ],
        key=lambda x: x["primary_value"]
    )

    remaining = round(budget, 2)
    allocations = []

    for candidate in valid[:3]:
        amount = round(
            min(remaining, candidate["capacity_usd"]),
            2
        )

        if amount <= 0:
            continue

        allocations.append({
            "ad_variant_id": candidate["ad_variant_id"],
            "scope": candidate["scope"],
            "allocation_usd": amount
        })

        remaining = round(remaining - amount, 2)

        if remaining <= 0:
            break

    decision_metrics = []
    evidence_refs = []

    for candidate in candidates:
        decision_metrics.append({
            "ad_variant_id": candidate["ad_variant_id"],
            "scope": candidate["scope"],
            "primary": {
                "name": "cost_per_outcome",
                "value": (
                    round(candidate["primary_value"], 3)
                    if candidate["primary_value"] is not None
                    else None
                ),
                "unit": "USD",
                "status": candidate["primary_status"]
            },
            "secondary": {
                "name": request["secondary_metric"],
                "value": (
                    round(candidate["secondary_value"], 3)
                    if candidate["secondary_value"] is not None
                    else None
                ),
                "unit": "percent",
                "status": candidate["secondary_status"],
                "operator": request["secondary_operator"],
                "limit": request["secondary_limit_pct"],
                "meets_limit": candidate["meets_limit"]
            }
        })

        for source in candidate["sources"]:
            evidence_refs.append({
                "source_id": source,
                "detail": (
                    f"Supports {candidate['ad_variant_id']} "
                    f"in {candidate['scope']['scope_id']}."
                )
            })

    rationale = (
        "Conservative allocation to eligible placements with "
        "confirmed qualifying outcomes and passing secondary rates. "
        "Unsupported budget remains unallocated."
    )

    creative_recommendations = []
    comparisons = []

    if use_llm:
        try:
            result = analyze_with_crewai(evidence, candidates)

            rationale = result.get("rationale") or rationale

            creative_recommendations = result.get(
                "creative_recommendations", []
            )

            comparisons = result.get("comparisons", [])

            if not isinstance(creative_recommendations, list):
                creative_recommendations = []

            if not isinstance(comparisons, list):
                comparisons = []

        except Exception as error:
           print("GEMINI ERROR:", repr(error))

        rationale += (
        f" LLM analysis unavailable: "
        f"{type(error).__name__}"
    )
    return {
        "case_id": request["case_id"],
        "allocations_json": allocations,
        "unallocated_budget_usd": remaining,
        "decision_metrics_json": decision_metrics,
        "creative_recommendations_json": creative_recommendations,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence_refs,
        "rationale": rationale
    }


def evaluate_plan(plan, evidence):
    request = evidence["request"]

    candidates = calculate_candidates(evidence)

    permitted = {
        (
            candidate["ad_variant_id"],
            candidate["scope"]["scope_id"]
        ): candidate
        for candidate in candidates
    }

    allocated = sum(
        float(item["allocation_usd"])
        for item in plan["allocations_json"]
    )

    budget_valid = abs(
        allocated
        + float(plan["unallocated_budget_usd"])
        - float(request["budget_usd"])
    ) < 0.02

    eligibility_valid = True

    for allocation in plan["allocations_json"]:
        key = (
            allocation["ad_variant_id"],
            allocation["scope"]["scope_id"]
        )

        if key not in permitted:
            eligibility_valid = False
            break

        candidate = permitted[key]

        if (
            candidate["meets_limit"] is not True
            or allocation["allocation_usd"]
            > candidate["capacity_usd"]
        ):
            eligibility_valid = False
            break

    checks = {
        "budget": budget_valid,
        "eligibility": eligibility_valid,
        "evidence": (
            bool(plan["evidence_refs_json"])
            or not plan["allocations_json"]
        )
    }

    return {
        "case_id": request["case_id"],
        "passed": all(checks.values()),
        "checks": checks
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-llm", action="store_true")

    args = parser.parse_args()

    with (DATA / "marketing_requests.csv").open(
        newline="",
        encoding="utf-8-sig"
    ) as file:
        requests = list(csv.DictReader(file))

    if args.limit:
        requests = requests[:args.limit]

    evidence_loader = Evidence()

    evaluations = []
    started = time.time()

    output_path = ROOT / "output.csv"
    trace_path = ROOT / "agent_traces.jsonl"

    with (
        output_path.open("w", newline="", encoding="utf-8") as output_file,
        trace_path.open("w", encoding="utf-8") as trace_file
    ):
        writer = csv.DictWriter(
            output_file,
            fieldnames=COLUMNS
        )

        writer.writeheader()

        for index, request in enumerate(requests, 1):
            try:
                evidence = evidence_loader.gather(request)

                plan = create_plan(
                    evidence,
                    use_llm=not args.no_llm
                )

                evaluation = evaluate_plan(plan, evidence)

            except Exception as error:
                plan = {
                    "case_id": request["case_id"],
                    "allocations_json": [],
                    "unallocated_budget_usd": float(
                        request["budget_usd"]
                    ),
                    "decision_metrics_json": [],
                    "creative_recommendations_json": [],
                    "comparisons_json": [],
                    "evidence_refs_json": [],
                    "rationale": (
                        "No allocation: processing failed. "
                        + str(error)[:180]
                    )
                }

                evaluation = {
                    "case_id": request["case_id"],
                    "passed": False,
                    "error": repr(error)
                }

            writer.writerow({
                column: (
                    json.dumps(plan[column], ensure_ascii=False)
                    if column.endswith("_json")
                    else plan[column]
                )
                for column in COLUMNS
            })

            output_file.flush()

            trace_file.write(
                json.dumps({
                    "case_id": request["case_id"],
                    "plan": plan,
                    "evaluation": evaluation
                }, default=str) + "\n"
            )

            trace_file.flush()

            evaluations.append(evaluation)

            status = (
                "PASS" if evaluation["passed"]
                else "FAIL"
            )

            print(
                f"{index}/{len(requests)} "
                f"{request['case_id']} {status}",
                flush=True
            )

    evaluation_dir = ROOT / "code" / "evaluation"
    evaluation_dir.mkdir(exist_ok=True)

    evaluation_text = "# Evaluation Results\n\n"

    for result in evaluations:
        evaluation_text += (
            f"- {result['case_id']}: "
            f"{'PASS' if result['passed'] else 'FAIL'} "
            f"{result.get('checks', result.get('error'))}\n"
        )

    (evaluation_dir / "evaluation.md").write_text(
        evaluation_text,
        encoding="utf-8"
    )

    usage_text = f"""# Model Usage

Model: {os.getenv('MODEL', 'gemini/gemini-2.5-flash')}

Requests: {len(requests)}

Elapsed seconds: {round(time.time() - started, 1)}

Token counts and costs were not captured by this runner.
These must be instrumented before final submission.
"""

    (evaluation_dir / "usage_report.md").write_text(
        usage_text,
        encoding="utf-8"
    )

    print("\nGenerated:")
    print(output_path)
    print(trace_path)


if __name__ == "__main__":
    main()