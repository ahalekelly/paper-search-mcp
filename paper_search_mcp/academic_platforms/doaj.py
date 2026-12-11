"""DOAJ: articles in open-access journals."""
from datetime import datetime
from typing import List
from urllib.parse import quote

import requests

from ..http_status import raise_for_status
from ..paper import Paper


class DOAJSearcher:
    SEARCH_URL = "https://doaj.org/api/search/articles/"

    def __init__(self):
        self.session = requests.Session()

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        url = self.SEARCH_URL + quote(query, safe="")
        response = self.session.get(url, params={"pageSize": max_results}, timeout=30)
        raise_for_status(response, "DOAJ search failed")
        return [self._parse(result) for result in response.json()["results"]]

    def _parse(self, result: dict) -> Paper:
        bib = result["bibjson"]
        doi = next((i["id"] for i in bib.get("identifier", []) if i["type"].lower() == "doi"), "")
        links = [link["url"] for link in bib.get("link", []) if link.get("type") == "fulltext"]
        month = str(bib.get("month", ""))  # DOAJ months include "12", "December" and "0"
        year = str(bib.get("year", ""))
        return Paper(
            paper_id=result["id"],
            title=bib["title"],
            authors=[a["name"] for a in bib.get("author", []) if "name" in a],
            abstract=bib.get("abstract", ""),
            doi=doi,
            published_date=datetime(int(year), int(month) if month.isdigit() and 1 <= int(month) <= 12 else 1, 1) if year.isdigit() else datetime.min,
            pdf_url="",
            url=links[0] if links else f"https://doaj.org/article/{result['id']}",
            source="doaj",
            keywords=bib.get("keywords", []),
            extra={"journal": bib.get("journal", {}).get("title", "")},
        )
