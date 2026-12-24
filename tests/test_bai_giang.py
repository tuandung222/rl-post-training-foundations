"""Mỗi định lý có một test số, mọi đoạn code trong bài chạy được, văn phong theo quy ước."""

import contextlib
import io
import re
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [p for p in sorted((ROOT / "docs").rglob("*.md")) if p.name != "de-cuong.md"]
AVOID = "hậu nghiệm|tiên nghiệm|hợp lý cực đại|tất định|đồ chơi|góc nhìn|hiệu dụng|sụp đổ|khớp"


def softmax(z):
    weight = np.exp(z - z.max())
    return weight / weight.sum()


def test_0_1_dao_ham_cua_diem_trung_binh():
    rng = np.random.default_rng(0)
    for size in (3, 7):
        z, r, h = rng.normal(size=size), rng.normal(size=size), 1e-6
        numeric = [
            (softmax(z + h * e) @ r - softmax(z - h * e) @ r) / (2 * h) for e in np.eye(size)
        ]
        pi = softmax(z)
        np.testing.assert_allclose(numeric, pi * (r - pi @ r), atol=1e-8)


def test_A1_1_trung_binh_cua_n_mau():
    for n in (1, 2, 4, 16, 100):
        k = np.arange(n + 1)
        prob = np.array([comb(n, i) * 0.3**i * 0.7 ** (n - i) for i in k])
        mean = prob @ (k / n)
        assert mean == pytest.approx(0.3)
        assert prob @ (k / n - mean) ** 2 == pytest.approx(0.21 / n)


def test_A1_2_chebyshev():
    def far(n):
        return sum(
            comb(n, k) * 0.3**k * 0.7 ** (n - k)
            for k in range(n + 1)
            if abs(k - 0.3 * n) > 0.1 * n - 1e-9
        )

    assert far(100) == pytest.approx(0.037, abs=5e-4)
    assert far(400) == pytest.approx(2e-5, abs=5e-6)
    for n in (10, 100, 400):
        assert far(n) <= 0.21 / (n * 0.01)


def num_grad(f, z, h=1e-6):
    return np.array([(f(z + h * e) - f(z - h * e)) / (2 * h) for e in np.eye(len(z))])


def kl(p, q):
    return float((p * np.log(p / q)).sum())


def random_dist(rng, size):
    return rng.dirichlet(np.ones(size))


def test_A2_1_dao_ham_log_softmax():
    z = np.random.default_rng(1).normal(size=5)
    for a in range(5):
        numeric = num_grad(lambda x, a=a: np.log(softmax(x)[a]), z)
        np.testing.assert_allclose(numeric, np.eye(5)[a] - softmax(z), atol=1e-8)


def test_A2_2_trung_binh_bang_khong_voi_tham_so_bat_ky():
    rng = np.random.default_rng(2)
    matrix, theta = rng.normal(size=(5, 3)), rng.normal(size=3)

    def policy(t):
        return softmax(np.tanh(matrix @ t) * 2)

    score = [num_grad(lambda t, a=a: np.log(policy(t)[a]), theta) for a in range(5)]
    np.testing.assert_allclose(policy(theta) @ np.array(score), 0, atol=1e-8)


def test_A2_3_hiep_phuong_sai_va_dao_ham_bac_hai():
    z = np.random.default_rng(3).normal(size=4)
    pi = softmax(z)
    fisher = np.diag(pi) - np.outer(pi, pi)
    score = np.eye(4) - pi
    np.testing.assert_allclose((score.T * pi) @ score, fisher, atol=1e-12)
    hessian = num_grad(lambda x: np.eye(4)[0] - softmax(x), z)
    np.testing.assert_allclose(-hessian, fisher, atol=1e-8)


def test_A3_1_control_variate():
    rng = np.random.default_rng(4)
    p, x, y = random_dist(rng, 6), rng.normal(size=6), rng.normal(size=6)

    def mean(v):
        return p @ v

    cov = mean(x * y) - mean(x) * mean(y)
    var_y = mean(y**2) - mean(y) ** 2
    var_x = mean(x**2) - mean(x) ** 2

    def variance(c):
        new = x - c * (y - mean(y))
        assert mean(new) == pytest.approx(mean(x))
        return mean(new**2) - mean(new) ** 2

    best = cov / var_y
    assert variance(best) == pytest.approx(var_x - cov**2 / var_y)
    assert all(variance(best) < variance(best + d) for d in (-1, -0.1, 0.1, 1))


def test_A3_2_ky_vong_va_phuong_sai_toan_phan():
    rng = np.random.default_rng(5)
    joint, x = random_dist(rng, 12).reshape(3, 4), rng.normal(size=4)
    group = joint.sum(axis=1)
    mean = joint @ x / group
    var = joint @ x**2 / group - mean**2
    total = joint.sum(axis=0)
    assert group @ mean == pytest.approx(total @ x)
    between = group @ mean**2 - (group @ mean) ** 2
    assert total @ x**2 - (total @ x) ** 2 == pytest.approx(group @ var + between)


def test_A4_1_kl_khong_am():
    rng = np.random.default_rng(6)
    for _ in range(500):
        p, q = random_dist(rng, 4), random_dist(rng, 4)
        assert kl(p, q) > 0
        assert kl(p, p) == 0


def test_A4_2_quy_tac_chuoi():
    rng = np.random.default_rng(7)
    p, q = (random_dist(rng, 12).reshape(3, 4) for _ in range(2))
    px, qx = p.sum(axis=1), q.sum(axis=1)
    rest = sum(px[i] * kl(p[i] / px[i], q[i] / qx[i]) for i in range(3))
    assert kl(p, q) == pytest.approx(kl(px, qx) + rest)


def penalised(rng):
    ref, r, beta = random_dist(rng, 4), rng.normal(size=4), rng.uniform(0.2, 2)
    weight = ref * np.exp(r / beta)
    return ref, r, beta, weight / weight.sum(), beta * np.log(weight.sum())


def test_A5_1_nghiem_co_phat_kl():
    rng = np.random.default_rng(8)
    for _ in range(20):
        ref, r, beta, best, value = penalised(rng)
        assert best @ r - beta * kl(best, ref) == pytest.approx(value)
        for _ in range(100):
            other = random_dist(rng, 4)
            gap = value - (other @ r - beta * kl(other, ref))
            assert gap == pytest.approx(beta * kl(other, best))
            assert gap > 0


def test_A5_2_tu_phat_sang_gioi_han():
    rng = np.random.default_rng(9)
    inside = 0
    for _ in range(20):
        ref, r, _, best, _ = penalised(rng)
        limit = kl(best, ref)
        for other in rng.dirichlet(30 * best + 0.5, size=300):
            if other.min() > 0 and kl(other, ref) <= limit:
                inside += 1
                assert other @ r <= best @ r + 1e-12
    assert inside > 500


def test_A6_1_importance_sampling():
    rng = np.random.default_rng(10)
    old, new, f = random_dist(rng, 5), random_dist(rng, 5), rng.normal(size=5)
    assert old @ (new / old * f) == pytest.approx(new @ f)
    assert old @ (new / old) == pytest.approx(1)


def test_A6_2_phuong_sai_cua_tich():
    for length in (1, 3, 10):
        k = np.arange(length + 1)
        prob = np.array([comb(length, i) for i in k]) / 2**length
        weight = 1.2**k * 0.8 ** (length - k)
        assert prob @ weight == pytest.approx(1)
        assert prob @ weight**2 - 1 == pytest.approx(1.04**length - 1)


def test_dinh_ly_va_test_di_cung_nhau():
    docs = "\n".join(p.read_text() for p in PAGES)
    stated = re.findall(r'!!! theorem "(?:Định lý|Mệnh đề) (\w+)\.(\d+)', docs)
    tested = re.findall(r"def test_(0|[A-G]\d)_(\d+)_", Path(__file__).read_text())
    assert sorted(stated) == sorted(tested)
    assert docs.count("!!! theorem") == docs.count("??? proof")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_code_va_van_phong(page):
    text = page.read_text()
    for block in re.findall(r"^```python\n(.*?)^```", text, re.S | re.M):
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(block, str(page), "exec"), {})
    assert "\u2014" not in text
    assert not re.search(r"\btôi\b", text, re.I)
    assert not re.search(AVOID, text, re.I)
    exercises = re.findall(r"^\d\. \*\*\((?:Cơ bản|Trung bình|Khó)[^)]*\)\*\*", text, re.M)
    assert len(exercises) == text.count('??? success "Lời giải"') > 0
