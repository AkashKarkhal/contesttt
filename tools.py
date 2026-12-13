import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET = BASE_DIR / "dataset"


def read_database(database_name, query, params=()):
    db_path = DATASET / f"{database_name}.sqlite"

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_campaign_ads(campaign_id):
    query = """
        SELECT *
        FROM ads
        WHERE campaign_id = ?
    """

    return read_database("ads", query, (campaign_id,))


def get_campaign_brief(campaign_id):
    for file in (DATASET / "campaign_briefs").glob("*.md"):
        content = file.read_text(encoding="utf-8")

        if campaign_id in content:
            return content

    return "Campaign brief not found"


def get_case_scopes(case_id):
    query = """
        SELECT *
        FROM case_scopes
        WHERE case_id = ?
    """

    return read_database("case_scopes", query, (case_id,))


def get_ad_performance(ad_id):
    query = """
        SELECT *
        FROM delivery_report
        WHERE ad_id = ?
    """

    return read_database("delivery_report", query, (ad_id,))




def get_performance(ad_id, as_of):
    deliveries = get_ad_performance(ad_id)

    if deliveries.empty:
        return []

    deliveries = deliveries[
        deliveries["delivery_date"] <= as_of
    ]

    results = []

    for _, delivery in deliveries.iterrows():

        query = """
            SELECT *
            FROM outcome_reports
            WHERE delivery_id = ?
            AND reported_on <= ?
            ORDER BY reported_on DESC
        """

        outcomes = read_database(
            "outcome_reports",
            query,
            (delivery["delivery_id"], as_of)
        )

        results.append({
            "delivery_id": delivery["delivery_id"],
            "ad_id": ad_id,
            "scope_id": delivery["scope_id"],
            "spend_usd": float(delivery["spend_usd"]),
            "clicks": int(delivery["clicks"]),
            "outcomes": outcomes.to_dict("records")
        })

    return results



def get_secondary_metrics(delivery_id, as_of):

    query = """
        SELECT *
        FROM secondary_reports
        WHERE delivery_id = ?
        AND reported_on <= ?
        ORDER BY reported_on DESC
    """

    return read_database(
        "secondary_reports",
        query,
        (delivery_id, as_of)
    )
    
    
    
    
def get_eligible_scopes(case_id):
    query = """
        SELECT *
        FROM case_scopes
        WHERE case_id = ?
        AND eligible = 1
    """

    return read_database(
        "case_scopes",
        query,
        (case_id,)
    )


def get_ad_limits(scope_id, ad_id, as_of):
    query = """
        SELECT *
        FROM ad_limits
        WHERE scope_id = ?
        AND ad_id = ?
        AND effective_on <= ?
        AND reported_on <= ?
        ORDER BY effective_on DESC, reported_on DESC
    """

    return read_database(
        "ad_limits",
        query,
        (scope_id, ad_id, as_of, as_of)
    )    