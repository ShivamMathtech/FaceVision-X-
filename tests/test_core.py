import unittest

import numpy as np

from core.descriptors import cosine_similarity
from core.tracker import CentroidTracker


class DescriptorTests(unittest.TestCase):
    def test_cosine_identity(self):
        vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        self.assertAlmostEqual(cosine_similarity(vec, vec), 1.0, places=5)


class TrackerTests(unittest.TestCase):
    def test_track_persists(self):
        tracker = CentroidTracker(max_missing=2, max_distance=50)
        first = tracker.update([(10, 10, 20, 20)])
        track_id = next(iter(first))
        second = tracker.update([(14, 12, 20, 20)])
        self.assertIn(track_id, second)


if __name__ == "__main__":
    unittest.main()
