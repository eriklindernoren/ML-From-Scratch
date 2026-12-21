import unittest

import numpy as np

from mlfromscratch.utils.data_operation import euclidean_distance


class EuclideanDistanceTest(unittest.TestCase):
    def test_unsigned_pixel_distance_is_symmetric(self):
        black = np.array([0], dtype=np.uint8)
        white = np.array([255], dtype=np.uint8)
        self.assertEqual(euclidean_distance(black, white), 255)
        self.assertEqual(euclidean_distance(white, black), 255)

    def test_signed_integer_distance(self):
        low = np.array([-128], dtype=np.int8)
        high = np.array([127], dtype=np.int8)
        self.assertEqual(euclidean_distance(low, high), 255)

    def test_float_coordinates(self):
        self.assertEqual(euclidean_distance([0.5, 1.5], [3.5, 5.5]), 5)

    def test_adjacent_large_integers(self):
        a = np.array([2 ** 60], dtype=np.uint64)
        b = np.array([2 ** 60 + 1], dtype=np.uint64)
        self.assertEqual(euclidean_distance(a, b), 1)
