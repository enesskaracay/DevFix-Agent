import unittest

import app


class TestEnvironmentConfiguration(unittest.TestCase):
    def test_database_url_is_required(self):
        self.assertTrue(app.database_url)
