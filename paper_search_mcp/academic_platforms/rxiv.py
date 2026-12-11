"""bioRxiv and medRxiv preprints: keyword search through Europe PMC, PDFs from the preprint server."""
import os
from datetime import datetime
from typing import List

import requests
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader

from ..http_status import raise_for_status, raise_if_http_error, is_pdf_response, non_pdf_error
from ..paper import Paper

EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PREPRINT_DOI_PREFIXES = ("10.1101/", "10.64898/")


def _strip_html(text: str) -> str:
    """Europe PMC titles and abstracts carry inline HTML such as <i> and <h4>."""
    return BeautifulSoup(text, "html.parser").get_text().strip()


class RxivSearcher:
    """Searcher for one openRxiv server, named as Europe PMC spells its publisher ('bioRxiv' or 'medRxiv')."""

    max_retries = 3
    timeout = 30

    def __init__(self, server: str):
        if server not in ("bioRxiv", "medRxiv"):
            raise ValueError(f"Unknown preprint server: {server}")
        self.server = server
        self.host = f"https://www.{server.lower()}.org"
        self.session = requests.Session()
        self.session.proxies = {'http': None, 'https': None}

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        """Search the server's preprints by keyword, ranked by relevance."""
        params = {
            "query": f'SRC:PPR AND PUBLISHER:"{self.server}" AND ({query})',
            "format": "json",
            "resultType": "core",
            "pageSize": max_results,
        }
        response = self.session.get(EUROPE_PMC_SEARCH_URL, params=params, timeout=self.timeout)
        raise_for_status(response, f"{self.server} search failed")
        data = response.json()
        if "errMsg" in data:
            raise RuntimeError(f"Europe PMC error: {data['errMsg']}")
        return [self._parse(item) for item in data["resultList"]["result"]]

    def _parse(self, item: dict) -> Paper:
        doi = item["doi"]
        date = datetime.strptime(item["firstPublicationDate"], "%Y-%m-%d")
        return Paper(
            paper_id=doi,
            title=_strip_html(item["title"]),
            authors=[a["fullName"] for a in item.get("authorList", {}).get("author", []) if "fullName" in a],
            abstract=_strip_html(item.get("abstractText", "")),
            url=f"{self.host}/content/{doi}",
            pdf_url=f"{self.host}/content/{doi}v1.full.pdf",
            published_date=date,
            updated_date=date,
            source=self.server.lower(),
            doi=doi,
        )

    def download_pdf(self, paper_id: str, save_path: str) -> str:
        """Download the first version's PDF for a preprint DOI."""
        if not paper_id:
            return "Error: paper_id is empty"

        pdf_url = f"{self.host}/content/{paper_id}v1.full.pdf"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        last_error = None
        for _ in range(self.max_retries):
            try:
                response = self.session.get(pdf_url, timeout=self.timeout, headers=headers)
                response.raise_for_status()
                if not is_pdf_response(response):
                    return non_pdf_error(response)
                os.makedirs(save_path, exist_ok=True)
                output_file = f"{save_path}/{paper_id.replace('/', '_')}.pdf"
                with open(output_file, 'wb') as f:
                    f.write(response.content)
                return output_file
            except requests.exceptions.RequestException as e:
                last_error = e
        raise_if_http_error(last_error, f"{self.server} PDF download failed for {paper_id}")
        return f"Failed to download {self.server} PDF after {self.max_retries} attempts for {paper_id}: {type(last_error).__name__}: {last_error}"

    def read_paper(self, paper_id: str, save_path: str = "./downloads") -> str:
        """Extract the text of a preprint's PDF, downloading it first if needed."""
        pdf_path = f"{save_path}/{paper_id.replace('/', '_')}.pdf"
        if not os.path.exists(pdf_path):
            pdf_path = self.download_pdf(paper_id, save_path)
            if not os.path.isfile(pdf_path):
                raise RuntimeError(pdf_path)
        reader = PdfReader(pdf_path)
        return "\n".join(page.extract_text() for page in reader.pages).strip()
