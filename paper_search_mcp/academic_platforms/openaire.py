"""OpenAIRE: European aggregator of publications from repositories, journals and funders."""
from datetime import datetime
from typing import List

import requests

from ..http_status import raise_for_status
from ..paper import Paper


class OpenAIRESearcher:
    SEARCH_URL = "https://api.openaire.eu/graph/v2/researchProducts"

    def __init__(self):
        self.session = requests.Session()

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        params = {"search": query, "pageSize": max_results, "type": "publication"}
        response = self.session.get(self.SEARCH_URL, params=params, timeout=30)
        raise_for_status(response, "OpenAIRE search failed")
        return [self._parse(product) for product in response.json()["results"]]

    def _parse(self, product: dict) -> Paper:
        doi = next((p["value"] for p in product.get("pids") or [] if p["scheme"] == "doi"), "")
        urls = [url for instance in product.get("instances") or [] for url in instance.get("urls") or []]
        date = product.get("publicationDate")
        return Paper(
            paper_id=product["id"],
            title=product.get("mainTitle", ""),
            authors=[a["fullName"] for a in product.get("authors") or []],
            abstract=" ".join(product.get("descriptions") or []),
            doi=doi,
            published_date=datetime.strptime((date + "-01-01")[:10], "%Y-%m-%d") if date else datetime.min,
            pdf_url="",
            url=f"https://doi.org/{doi}" if doi else (urls[0] if urls else ""),
            source="openaire",
        )
