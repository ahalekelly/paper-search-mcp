import unittest
from datetime import datetime

from paper_search_mcp.academic_platforms.doaj import DOAJSearcher
from paper_search_mcp.academic_platforms.openaire import OpenAIRESearcher
from paper_search_mcp.academic_platforms.zenodo import ZenodoSearcher


class TestPartialDates(unittest.TestCase):
    def test_doaj_month_names_and_zero(self):
        for month, expected in [("12", 12), ("December", 1), ("0", 1), (None, 1)]:
            bib = {"title": "t", "year": "2020", "month": month}
            paper = DOAJSearcher()._parse({"id": "x", "bibjson": bib})
            self.assertEqual(paper.published_date, datetime(2020, expected, 1))

    def test_doaj_missing_year(self):
        paper = DOAJSearcher()._parse({"id": "x", "bibjson": {"title": "t"}})
        self.assertEqual(paper.published_date, datetime.min)

    def test_zenodo_partial_dates(self):
        for date, expected in [("2024", datetime(2024, 1, 1)), ("2024-05", datetime(2024, 5, 1)), ("2024-05-06", datetime(2024, 5, 6))]:
            record = {"id": 1, "metadata": {"title": "t", "creators": [], "publication_date": date}, "links": {"self_html": "u"}}
            self.assertEqual(ZenodoSearcher()._parse(record).published_date, expected)

    def test_openaire_partial_and_missing_dates(self):
        for date, expected in [("2019", datetime(2019, 1, 1)), (None, datetime.min)]:
            product = {"id": "x", "mainTitle": "t", "publicationDate": date}
            self.assertEqual(OpenAIRESearcher()._parse(product).published_date, expected)
