from oref_py import offload_fit_v3


def test_solve_recovers_two_known_coefficients():
    x = [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [3.0, 0.5]]
    y = [0.9 * a + 0.25 * b for a, b in x]
    a, b = offload_fit_v3.solve(x, y)
    assert abs(a - 0.9) < 1e-12 and abs(b - 0.25) < 1e-12
