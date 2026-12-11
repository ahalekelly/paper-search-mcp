import unittest
from unittest.mock import Mock, patch

import requests

from paper_search_mcp.academic_platforms.rxiv import RxivSearcher
from paper_search_mcp.http_status import get_with_retry
from tests.test_http_status_reporting import status_response


def session_returning(*results) -> Mock:
    session = Mock()
    session.get.side_effect = list(results)
    return session


@patch("paper_search_mcp.http_status.time.sleep")
class TestGetWithRetry(unittest.TestCase):
    def test_returns_success_without_waiting(self, sleep):
        ok = status_response(200, "OK")
        self.assertIs(get_with_retry(session_returning(ok), "u"), ok)
        sleep.assert_not_called()

    def test_does_not_retry_other_4xx(self, sleep):
        missing = status_response(404, "Not Found")
        self.assertIs(get_with_retry(session_returning(missing), "u"), missing)
        sleep.assert_not_called()

    def test_backs_off_on_429_5xx_and_network_errors(self, sleep):
        ok = status_response(200, "OK")
        session = session_returning(status_response(429, "Too Many Requests"), requests.ConnectionError(), status_response(503, "Unavailable"), ok)
        self.assertIs(get_with_retry(session, "u"), ok)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [5, 15, 45])

    def test_returns_last_response_when_retries_run_out(self, sleep):
        limited = status_response(429, "Too Many Requests")
        session = session_returning(*[limited] * 4)
        self.assertIs(get_with_retry(session, "u"), limited)
        self.assertEqual(session.get.call_count, 4)

    def test_raises_last_network_error(self, sleep):
        session = session_returning(*[requests.Timeout()] * 4)
        with self.assertRaises(requests.Timeout):
            get_with_retry(session, "u")

    def test_honors_retry_after_within_budget(self, sleep):
        limited = status_response(429, "Too Many Requests")
        limited.headers = {"Retry-After": "2"}
        ok = status_response(200, "OK")
        get_with_retry(session_returning(limited, ok), "u")
        sleep.assert_called_once_with(2)

    def test_gives_up_when_retry_after_exceeds_budget(self, sleep):
        limited = status_response(429, "Too Many Requests")
        limited.headers = {"Retry-After": "3600"}
        self.assertIs(get_with_retry(session_returning(limited), "u"), limited)
        sleep.assert_not_called()


class TestRxivQueryValidation(unittest.TestCase):
    def test_rejects_queries_that_escape_the_publisher_filter(self):
        searcher = RxivSearcher("bioRxiv")
        for query in ["covid)) OR (cancer", "a) OR (b", "(covid"]:
            with self.assertRaises(ValueError):
                searcher.search(query)
