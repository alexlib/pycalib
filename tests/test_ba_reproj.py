import unittest
import numpy as np
import cv2
import pycalib


class TestBaReprojectionError(unittest.TestCase):
    """The reprojection error returned by bundle_adjustment() must be the RMSE in pixels."""

    def setUp(self):
        rng = np.random.default_rng(0)
        K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
        self.Nc, self.Np = 4, 20
        X = rng.uniform(-1, 1, (self.Np, 3))
        cams = []
        for c in range(self.Nc):
            th = 2 * np.pi * c / self.Nc
            R, t = pycalib.calib.lookat(np.array([5 * np.cos(th), 0.5, 5 * np.sin(th)]), np.zeros(3), np.array([0, 1, 0]))
            cams.append(pycalib.ba.encode_camera_param(R, t, K, np.zeros(5)))
        self.cams = np.array(cams)
        self.X = X
        self.cidx = np.repeat(np.arange(self.Nc), self.Np)
        self.pidx = np.tile(np.arange(self.Np), self.Nc)
        x = pycalib.ba.project(X[self.pidx], self.cams[self.cidx])
        self.x = x + rng.normal(0, 0.5, x.shape)
        # cameras are fixed, only the 3D points are optimized
        self.mask = pycalib.ba.make_mask(False, False)

    def _rmse(self, X, sel):
        r = pycalib.ba.project(X[self.pidx[sel]], self.cams[self.cidx[sel]]) - self.x[sel]
        return np.sqrt(np.mean(np.sum(r**2, axis=1)))

    def test_rmse(self):
        _, X_opt, e, res = pycalib.ba.bundle_adjustment(self.cams, self.X, self.cidx, self.pidx, self.x, mask=self.mask)
        sel = np.ones(len(self.x), dtype=bool)
        self.assertAlmostEqual(e, self._rmse(X_opt, sel))
        self.assertAlmostEqual(e, np.sqrt(2 * res.cost / len(self.x)))

    def test_rmse_ignores_zero_weight(self):
        x = self.x.copy()
        x[0] += 100  # outlier
        self.x = x
        w = np.ones(len(x))
        w[0] = 0
        _, X_opt, e, _ = pycalib.ba.bundle_adjustment(self.cams, self.X, self.cidx, self.pidx, x, mask=self.mask, weights=w)
        self.assertAlmostEqual(e, self._rmse(X_opt, w > 0))
        self.assertLess(e, 1.0)

    def test_rmse_ignores_cov(self):
        cov = np.tile(4 * np.eye(2), (len(self.x), 1, 1))
        _, X_opt, e, _ = pycalib.ba.bundle_adjustment(self.cams, self.X, self.cidx, self.pidx, self.x, mask=self.mask, cov=cov)
        self.assertAlmostEqual(e, self._rmse(X_opt, np.ones(len(self.x), dtype=bool)))


if __name__ == '__main__':
    unittest.main()
