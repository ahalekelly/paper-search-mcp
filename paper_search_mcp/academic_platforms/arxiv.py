# paper_search_mcp/sources/arxiv.py
from typing import List
from datetime import datetime
import threading
import time
import requests
import feedparser
from ..paper import Paper
from ..http_status import HttpStatusError, raise_for_status, raise_if_http_error, is_pdf_response, non_pdf_error
from pypdf import PdfReader
import os

class PaperSource:
    """Abstract base class for paper sources"""
    def search(self, query: str, **kwargs) -> List[Paper]:
        raise NotImplementedError

    def download_pdf(self, paper_id: str, save_path: str) -> str:
        raise NotImplementedError

    def read_paper(self, paper_id: str, save_path: str) -> str:
        raise NotImplementedError

class ArxivSearcher(PaperSource):
    """Searcher for arXiv papers"""
    BASE_URL = "https://export.arxiv.org/api/query"
    MIN_INTERVAL = 3.0  # arXiv API terms of use: at most one request every 3 seconds
    _last_request = 0.0
    _pace_lock = threading.Lock()

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        """Search arXiv for papers.

        Args:
            query: Search query string
            max_results: Maximum number of papers to return

        Returns:
            List of Paper objects
        """
        papers = []
        params = {
            'search_query': query,
            'max_results': max_results,
            'sortBy': 'relevance',
            'sortOrder': 'descending'
        }
        try:
            with ArxivSearcher._pace_lock:
                time.sleep(max(0.0, ArxivSearcher._last_request + self.MIN_INTERVAL - time.monotonic()))
                ArxivSearcher._last_request = time.monotonic()
            response = requests.get(self.BASE_URL, params=params, timeout=30)
            raise_for_status(response, "arXiv search failed")
            if response.content.startswith(b"Rate exceeded"):
                # arXiv signals its rate limit with HTTP 200 and this plain-text body, which parses as zero results.
                raise HttpStatusError("arXiv search failed: rate limited ('Rate exceeded.'). Try again in a few minutes.")
            feed = feedparser.parse(response.content)

            for entry in feed.entries:
                try:
                    authors = [author.name for author in entry.authors]
                    published = datetime.strptime(entry.published, '%Y-%m-%dT%H:%M:%SZ')
                    updated = datetime.strptime(entry.updated, '%Y-%m-%dT%H:%M:%SZ')
                    pdf_url = next((link.href for link in entry.links if link.type == 'application/pdf'), '')
                    papers.append(Paper(
                        paper_id=entry.id.split('/')[-1],
                        title=entry.title,
                        authors=authors,
                        abstract=entry.summary,
                        url=entry.id,
                        pdf_url=pdf_url,
                        published_date=published,
                        updated_date=updated,
                        source='arxiv',
                        categories=[tag.term for tag in entry.tags],
                        keywords=[],
                        doi=entry.get('doi', '')
                    ))
                except (AttributeError, ValueError) as e:
                    print(f"Error parsing arXiv entry: {e}")
                    continue
        except requests.RequestException as e:
            raise_if_http_error(e, "arXiv search failed")
            print(f"Error fetching from arXiv: {e}")
        return papers

    def download_pdf(self, paper_id: str, save_path: str) -> str:
        """Download PDF of an arXiv paper.

        Args:
            paper_id: arXiv paper ID
            save_path: Directory to save the PDF

        Returns:
            Path to downloaded PDF or error message
        """
        pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"
        try:
            response = requests.get(pdf_url, timeout=60)
            raise_for_status(response, f"arXiv PDF download failed for {paper_id}")

            if not is_pdf_response(response):
                return non_pdf_error(response)

            # Ensure directory exists
            os.makedirs(save_path, exist_ok=True)

            output_file = os.path.join(save_path, f"{paper_id}.pdf")
            with open(output_file, 'wb') as f:
                f.write(response.content)
            return output_file
        except requests.RequestException as e:
            raise_if_http_error(e, f"arXiv PDF download failed for {paper_id}")
            return f"Error downloading PDF: {e}"

    def read_paper(self, paper_id: str, save_path: str = "./downloads") -> str:
        """Read a paper and convert it to text format.

        Args:
            paper_id: arXiv paper ID
            save_path: Directory where the PDF is/will be saved

        Returns:
            str: The extracted text content of the paper
        """
        # First ensure we have the PDF
        pdf_path = os.path.join(save_path, f"{paper_id}.pdf")
        if not os.path.exists(pdf_path):
            download_result = self.download_pdf(paper_id, save_path)
            if download_result.startswith("Error"):
                return ""
            pdf_path = download_result

        # Read the PDF
        try:
            reader = PdfReader(pdf_path)
            text = ""

            # Extract text from each page
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"

            return text.strip()
        except Exception as e:
            print(f"Error reading PDF for paper {paper_id}: {e}")
            return ""

if __name__ == "__main__":
    # 测试 ArxivSearcher 的功能
    searcher = ArxivSearcher()
    
    # 测试搜索功能
    print("Testing search functionality...")
    query = "machine learning"
    max_results = 5
    try:
        papers = searcher.search(query, max_results=max_results)
        print(f"Found {len(papers)} papers for query '{query}':")
        for i, paper in enumerate(papers, 1):
            print(f"{i}. {paper.title} (ID: {paper.paper_id})")
    except Exception as e:
        print(f"Error during search: {e}")
    
    # 测试 PDF 下载功能
    if papers:
        print("\nTesting PDF download functionality...")
        paper_id = papers[0].paper_id
        save_path = "./downloads"  # 确保此目录存在
        try:
            os.makedirs(save_path, exist_ok=True)
            pdf_path = searcher.download_pdf(paper_id, save_path)
            print(f"PDF downloaded successfully: {pdf_path}")
        except Exception as e:
            print(f"Error during PDF download: {e}")

    # 测试论文阅读功能
    if papers:
        print("\nTesting paper reading functionality...")
        paper_id = papers[0].paper_id
        try:
            text_content = searcher.read_paper(paper_id)
            print(f"\nFirst 500 characters of the paper content:")
            print(text_content[:500] + "...")
            print(f"\nTotal length of extracted text: {len(text_content)} characters")
        except Exception as e:
            print(f"Error during paper reading: {e}")
