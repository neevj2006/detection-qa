"""Fetch only weekly neighborhood aggregates from the city's 2024 311 snapshot."""
import json
from urllib.parse import quote
from urllib.request import urlopen

from src.data_prep import RESULTS

API = "https://data.boston.gov/api/3/action/datastore_search_sql"
TABLE = "dff4d804-5031-443a-8409-8344efd0e5c8"


def main():
    query = (
        "SELECT date_trunc('week', open_dt::timestamp)::date AS week, neighborhood, "
        f'count(*) AS reports FROM "{TABLE}" '
        "WHERE type ILIKE '%pothole%' GROUP BY 1,2 ORDER BY 1,2"
    )
    with urlopen(f"{API}?sql={quote(query)}", timeout=120) as response:
        result = json.load(response)["result"]
    if result.get("records_truncated"):
        raise ValueError("Boston API truncated the aggregate rows")
    weekly = [
        {"week": row["week"], "neighborhood": (row["neighborhood"] or "").strip() or "Unspecified",
         "reports": int(row["reports"])}
        for row in result["records"] if (row.get("week") or "").startswith("2024-")
    ]
    if not weekly:
        raise ValueError("Boston API returned no pothole aggregates")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "boston311.json").write_text(
        json.dumps({"year": 2024, "weekly": weekly}, indent=2), encoding="utf-8"
    )
    print(f"Boston 311: {sum(row['reports'] for row in weekly)} pothole-type reports")


if __name__ == "__main__":
    main()
