"""OpenReview: ML conference and workshop papers, with reviews on openreview.net."""
from datetime import datetime
from typing import List
from urllib.parse import urljoin

import requests

from ..http_status import raise_for_status
from ..paper import Paper


class OpenReviewSearcher:
    SEARCH_URL = "https://api2.openreview.net/notes/search"

    def __init__(self):
        self.session = requests.Session()

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        params = {"term": query, "limit": max_results, "source": "forum"}
        response = self.session.get(self.SEARCH_URL, params=params, timeout=30)
        raise_for_status(response, "OpenReview search failed")
        return [self._parse(note) for note in response.json()["notes"]]

    def _parse(self, note: dict) -> Paper:
        content = {key: field.get("value") for key, field in note["content"].items()}
        url = f"https://openreview.net/forum?id={note['forum']}"
        return Paper(
            paper_id=note["id"],
            title=content["title"],
            # Native OpenReview notes list author names; notes imported from DBLP list {"fullname": ...}.
            authors=[a["fullname"] if isinstance(a, dict) else a for a in content.get("authors") or []],
            abstract=content.get("abstract") or "",
            doi="",
            published_date=datetime.fromtimestamp((note.get("pdate") or note["cdate"]) / 1000),
            pdf_url=urljoin(url, content["pdf"]) if content.get("pdf") else "",
            url=url,
            source="openreview",
            keywords=content.get("keywords") or [],
            extra={"venue": content.get("venue") or ""},
        )
