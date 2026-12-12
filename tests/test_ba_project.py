import unittest
import numpy as np
import cv2
import pycalib


class TestBaProject(unittest.TestCase):
    """ba.project() must agree with cv2.projectPoints() for the full 8-coeff model."""

    def _check(self, dist):
        rng = np.random.default_rng(0)
        rvec = np.array([0.2, -0.3, 0.1])
        R = cv2.Rodrigues(rvec)[0]
        t = np.array([[0.5], [-0.2], [3.0]])
        K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
        X = rng.normal(scale=0.5, size=(200, 3))
        X[:, 2] = np.abs(X[:, 2]) + 0.5

        uv_cv = cv2.projectPoints(X, rvec, t, K, dist)[0].reshape(-1, 2)
        p17 = pycalib.ba.encode_camera_param(R, t, K, dist)
        uv_ba = pycalib.ba.project(X, np.tile(p17, (len(X), 1)))
        np.testing.assert_allclose(uv_ba, uv_cv, rtol=0, atol=1e-8)

    def test_no_tangential(self):
        self._check(np.array([0.1, -0.02, 0, 0, 0.01, 0.001, 0.0, 0.0]))

    def test_p1_only(self):
        self._check(np.array([0.1, -0.02, 0.001, 0, 0.01, 0.001, 0.0, 0.0]))

    def test_p2_only(self):
        self._check(np.array([0.1, -0.02, 0, -0.002, 0.01, 0.001, 0.0, 0.0]))

    def test_full(self):
        self._check(np.array([0.1, -0.02, 0.001, -0.002, 0.01, 0.001, 0.002, 0.0005]))


if __name__ == '__main__':
    unittest.main()
