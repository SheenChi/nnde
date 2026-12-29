import unittest
from nnde.forward import _time_major_features


class FeatureAxisTests(unittest.TestCase):
    def test_direct_unpack_only(self):
        def temporal(input_features):
            batch, frames, features = input_features.shape

        def channel_first(input_features):
            batch, features, frames = input_features.shape

        def ambiguous(input_features):
            batch, a, b = input_features.shape

        def transposed(input_features):
            input_features = input_features.transpose(1, 2)
            batch, frames, features = input_features.shape

        self.assertTrue(_time_major_features(temporal, "input_features"))
        for f in (channel_first, ambiguous, transposed):
            self.assertFalse(_time_major_features(f, "input_features"))
