import unittest
import numpy as np
import pycalib


class TestPoseRegistration(unittest.TestCase):

    def _make_pairs(self, N, seed=0):
        rng = np.random.default_rng(seed)
        R_all, t_all = [], []
        for _ in range(N):
            eye = rng.normal(size=3)
            eye = eye / np.linalg.norm(eye) * (3 + rng.random())
            R, t = pycalib.calib.lookat(eye, np.zeros(3), np.array([0, 1, 0]))
            R_all.append(R)
            t_all.append(t.reshape(3))

        # x_j = R_ij x_i + t_ij, with |t_ij| = 1 as given by essential matrix decomposition
        pairs = {}
        for i in range(N):
            for j in range(i + 1, N):
                Rij = R_all[j] @ R_all[i].T
                tij = t_all[j] - Rij @ t_all[i]
                Rt = np.eye(4)
                Rt[:3, :3] = Rij
                Rt[:3, 3] = tij / np.linalg.norm(tij)
                pairs[i, j] = Rt
        return pairs

    def _check_directions(self, N, pairs_gt, R_w2c, T_w2c):
        T_w2c = T_w2c.reshape(-1)
        for (i, j), Rt in pairs_gt.items():
            Ri = R_w2c[3*i:3*i+3]
            Rj = R_w2c[3*j:3*j+3]
            tij = - Rj @ Ri.T @ T_w2c[3*i:3*i+3] + T_w2c[3*j:3*j+3]
            tij = tij / np.linalg.norm(tij)
            np.testing.assert_allclose(tij, Rt[:3, 3], atol=1e-6)

    def test_noiseless(self):
        N = 5
        pairs = self._make_pairs(N)
        R_w2c, T_w2c, _, _ = pycalib.calib.pose_registration(N, pairs)
        self._check_directions(N, pairs, R_w2c, T_w2c)

    def test_sign_robust_to_flipped_first_pair(self):
        # The translation sign is decided by all pairs, not only by the first one.
        # Flipping t_ij of the first pair does not change the linear system
        # (it uses skew(t_ij)), but must not flip the global sign either.
        N = 5
        pairs_gt = self._make_pairs(N)
        pairs = {k: v.copy() for k, v in pairs_gt.items()}
        first = next(iter(pairs))
        pairs[first][:3, 3] *= -1
        R_w2c, T_w2c, _, _ = pycalib.calib.pose_registration(N, pairs)
        self._check_directions(N, pairs_gt, R_w2c, T_w2c)


if __name__ == '__main__':
    unittest.main()
