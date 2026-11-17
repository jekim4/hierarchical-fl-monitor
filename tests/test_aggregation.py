"""집계 계산 검증 예제: 수작업 계산값과 코드 계산값을 비교합니다.

    python -m unittest tests.test_aggregation -v

예제 (파라미터 2개짜리 작은 모델)
  엣지 E1: C1 (표본 100, [1, 2]), C2 (표본 300, [3, 6])
  엣지 E2: C3 (표본 200, [5, 0])

  1차 집계 (엣지)
    E1 = (100*[1, 2] + 300*[3, 6]) / 400 = [1000/400, 2000/400] = [2.5, 5.0]   (표본 400)
    E2 = (200*[5, 0]) / 200 = [5.0, 0.0]                                        (표본 200)
  2차 집계 (중앙, 엣지별 전체 표본 수로 가중)
    공동 = (400*[2.5, 5.0] + 200*[5.0, 0.0]) / 600 = [2000/600, 2000/600] = [3.3333, 3.3333]
  비교: 6개를 한 번에 평균해도 같음
    (100*[1, 2] + 300*[3, 6] + 200*[5, 0]) / 600 = [3.3333, 3.3333]

마지막 성질 때문에 엣지 배정을 바꿔도 공동 모델은 (계산 오차 수준을 빼면) 달라지지 않습니다.
"""

import unittest

import numpy as np

from server.common import bytes_to_params, params_to_bytes, weighted_average


def vec(*values):
    return [np.array(values, dtype=np.float32)]


class HandCalculationTest(unittest.TestCase):
    def test_edge_level(self):
        e1 = weighted_average([(100, vec(1, 2)), (300, vec(3, 6))])
        np.testing.assert_allclose(e1[0], [2.5, 5.0])
        e2 = weighted_average([(200, vec(5, 0))])
        np.testing.assert_allclose(e2[0], [5.0, 0.0])

    def test_central_level(self):
        e1 = weighted_average([(100, vec(1, 2)), (300, vec(3, 6))])
        e2 = weighted_average([(200, vec(5, 0))])
        central = weighted_average([(400, e1), (200, e2)])
        np.testing.assert_allclose(central[0], [2000.0 / 600, 2000.0 / 600])

    def test_two_level_equals_flat_average(self):
        flat = weighted_average([(100, vec(1, 2)), (300, vec(3, 6)), (200, vec(5, 0))])
        e1 = weighted_average([(100, vec(1, 2)), (300, vec(3, 6))])
        e2 = weighted_average([(200, vec(5, 0))])
        central = weighted_average([(400, e1), (200, e2)])
        np.testing.assert_allclose(central[0], flat[0], rtol=0, atol=1e-12)

    def test_regrouping_does_not_change_result(self):
        """같은 6개 모델을 다른 엣지 묶음으로 집계해도 결과가 같음 (배정 비교의 근거)."""
        rng = np.random.RandomState(0)
        models = [(1200, [rng.randn(784, 10).astype(np.float32), rng.randn(10).astype(np.float32)]) for _ in range(6)]
        def two_level(groups):
            edges = [(sum(models[i][0] for i in g), weighted_average([models[i] for i in g])) for g in groups]
            return weighted_average(edges)
        a = two_level([[0, 1, 4], [2, 3, 5]])
        b = two_level([[0, 3, 5], [1, 2, 4]])
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            weighted_average([])
        with self.assertRaises(ValueError):
            weighted_average([(0, vec(1, 2))])
        with self.assertRaises(ValueError):
            weighted_average([(1, vec(1, 2)), (1, vec(1, 2, 3))])


class TransportTest(unittest.TestCase):
    def test_round_trip_keeps_values_and_dtype(self):
        params = [np.arange(7840, dtype=np.float32).reshape(784, 10), np.ones(10, dtype=np.float64)]
        back = bytes_to_params(params_to_bytes(params))
        self.assertEqual([p.dtype for p in back], [np.float32, np.float64])
        for a, b in zip(params, back):
            np.testing.assert_array_equal(a, b)

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            bytes_to_params(params_to_bytes([np.array([1.0, np.nan])]))


if __name__ == "__main__":
    unittest.main()
