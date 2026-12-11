"""Zenodo: open repository for papers, reports, theses and preprints."""
from datetime import datetime
from typing import List

import requests

from ..http_status import raise_for_status
from ..paper import Paper


class ZenodoSearcher:
    SEARCH_URL = "https://zenodo.org/api/records"

    def __init__(self):
        self.session = requests.Session()

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        params = {"q": query, "size": max_results, "type": "publication"}
        response = self.session.get(self.SEARCH_URL, params=params, timeout=30)
        raise_for_status(response, "Zenodo search failed")
        return [self._parse(record) for record in response.json()["hits"]["hits"]]

    def _parse(self, record: dict) -> Paper:
        meta = record["metadata"]
        pdfs = [f["links"]["self"] for f in record.get("files", []) if f["key"].lower().endswith(".pdf")]
        return Paper(
            paper_id=str(record["id"]),
            title=meta["title"],
            authors=[c["name"] for c in meta["creators"]],
            abstract=meta.get("description", ""),
            doi=record.get("doi", ""),
            # Zenodo allows partial dates such as "2024" and "2024-05".
            published_date=datetime.strptime((meta["publication_date"] + "-01-01")[:10], "%Y-%m-%d"),
            pdf_url=pdfs[0] if pdfs else "",
            url=record["links"]["self_html"],
            source="zenodo",
            keywords=meta.get("keywords", []),
        )
