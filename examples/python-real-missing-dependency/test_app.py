import unittest

import app


class TestConfigLoading(unittest.TestCase):
    def test_loads_yaml_config(self):
        self.assertEqual(app.load_config("ready: true"), {"ready": True})
