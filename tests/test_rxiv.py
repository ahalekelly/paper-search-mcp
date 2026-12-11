import unittest
from unittest.mock import patch

from paper_search_mcp.academic_platforms.rxiv import RxivSearcher


class TestRxivQueryValidation(unittest.TestCase):
    def test_rejects_queries_that_escape_the_publisher_filter(self):
        searcher = RxivSearcher("bioRxiv")
        for query in ["covid)) OR (cancer", "a) OR (b", "(covid", '"(" ) OR (cancer ")"', 'covid "OR']:
            with self.assertRaises(ValueError):
                searcher.search(query)

    def test_allows_quoted_and_escaped_parentheses(self):
        searcher = RxivSearcher("bioRxiv")
        with patch.object(searcher.session, "get", side_effect=RuntimeError("sent")):
            for query in ['TITLE:"COVID-19 (SARS-CoV-2"', "a \\) b", "(CRISPR OR Cas9) AND off-target"]:
                with self.assertRaisesRegex(RuntimeError, "sent"):
                    searcher.search(query)
