import unittest

import pandas as pd

from coords_utils import looks_invalid_latlon


class GeographicCoordinateTests(unittest.TestCase):
    def test_incomplete_pairs_do_not_make_geographic_coordinates_projected(self):
        df = pd.DataFrame({"lat": [1.0, None, 900.0], "lon": [2.0, 900.0, None]})

        self.assertFalse(looks_invalid_latlon(df, "lat", "lon"))

    def test_all_pairs_missing_are_not_usable_geographic_coordinates(self):
        df = pd.DataFrame({"lat": [None, 1.0], "lon": [2.0, None]})

        self.assertTrue(looks_invalid_latlon(df, "lat", "lon"))

    def test_empty_table_is_not_usable_geographic_coordinates(self):
        df = pd.DataFrame(columns=["lat", "lon"])

        self.assertTrue(looks_invalid_latlon(df, "lat", "lon"))

    def test_complete_projected_coordinates_still_require_a_crs(self):
        df = pd.DataFrame({"lat": [4427757.0, None], "lon": [500000.0, None]})

        self.assertTrue(looks_invalid_latlon(df, "lat", "lon"))


if __name__ == "__main__":
    unittest.main()
