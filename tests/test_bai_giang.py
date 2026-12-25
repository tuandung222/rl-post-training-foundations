"""Mỗi định lý có một test số, mọi đoạn code trong bài chạy được, văn phong theo quy ước."""

import contextlib
import io
import re
from functools import lru_cache
from itertools import product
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


def test_B1_1_regret_cua_greedy():
    p, total = (0.6, 0.4, 0.2), 14

    @lru_cache(None)
    def regret(state, left):
        if left == 0:
            return 0.0
        mean = [s / n for n, s in state]
        tied = [a for a in range(3) if mean[a] == max(mean)]
        value = 0.0
        for a in tied:
            for point, prob in ((1, p[a]), (0, 1 - p[a])):
                n, s = state[a]
                after = state[:a] + ((n + 1, s + point),) + state[a + 1 :]
                value += prob * regret(after, left - 1)
            value += 0.6 - p[a]
        return value / len(tied)

    stuck = 0.4 * (1 - 0.6 * 0.8)
    assert stuck == pytest.approx(0.208)
    for left in range(total - 2):
        exact = 0.6
        for first in product((0, 1), repeat=3):
            prob = np.prod([q if x else 1 - q for q, x in zip(p, first, strict=True)])
            exact += prob * regret(tuple((1, x) for x in first), left)
        assert exact >= stuck * 0.2 * left


def random_mdp(rng, states=4, actions=3):
    move = rng.dirichlet(np.ones(states), size=(states, actions))
    return move, rng.normal(size=(states, actions))


def random_policy(rng, states=4, actions=3):
    return rng.dirichlet(np.ones(actions), size=states)


def follow(move, reward, policy):
    """Ma trận chuyển và điểm trung bình mỗi bước khi đi theo policy."""
    return np.einsum("sa,sat->st", policy, move), (policy * reward).sum(axis=1)


def discounted_sum(matrix, reward, gamma, steps=400):
    """Cộng thẳng từng bước, không dùng phương trình Bellman."""
    total, state = np.zeros(len(reward)), np.eye(len(reward))
    for t in range(steps):
        total += gamma**t * state @ reward
        state = state @ matrix
    return total


def test_B2_1_phuong_trinh_bellman():
    rng = np.random.default_rng(11)
    (move, reward), policy, gamma = random_mdp(rng), random_policy(rng), 0.8
    value = discounted_sum(*follow(move, reward, policy), gamma)
    bellman = (policy * (reward + gamma * move @ value)).sum(axis=1)
    np.testing.assert_allclose(value, bellman, atol=1e-10)


def test_B2_2_nghiem_ma_tran():
    rng = np.random.default_rng(12)
    for gamma in (0, 0.5, 0.95):
        matrix, reward = follow(*random_mdp(rng), random_policy(rng))
        solved = np.linalg.solve(np.eye(4) - gamma * matrix, reward)
        np.testing.assert_allclose(solved, discounted_sum(matrix, reward, gamma, 900), atol=1e-8)
    matrix = np.array([[0.5, 0.5], [1, 0]])
    solved = np.linalg.solve(np.eye(2) - 0.5 * matrix, [1, 0])
    np.testing.assert_allclose(solved, [1.6, 0.8])


def update(move, reward, gamma, value):
    return (reward + gamma * move @ value).max(axis=1)


def test_B3_1_anh_xa_co():
    rng = np.random.default_rng(13)
    for _ in range(200):
        (move, reward), gamma = random_mdp(rng), rng.uniform(0, 1)
        v, w = rng.normal(size=4) * 3, rng.normal(size=4) * 3
        after = abs(update(move, reward, gamma, v) - update(move, reward, gamma, w)).max()
        assert after <= gamma * abs(v - w).max() + 1e-12


def test_B3_2_policy_tot_nhat():
    rng = np.random.default_rng(14)
    (move, reward), gamma = random_mdp(rng), 0.9
    best, other = np.zeros(4), rng.normal(size=4) * 10
    for _ in range(400):
        best, other = (update(move, reward, gamma, v) for v in (best, other))
    np.testing.assert_allclose(best, other, atol=1e-10)

    def value(policy):
        matrix, points = follow(move, reward, policy)
        return np.linalg.solve(np.eye(4) - gamma * matrix, points)

    every = [value(np.eye(3)[list(choice)]) for choice in product(range(3), repeat=4)]
    np.testing.assert_allclose(np.max(every, axis=0), best, atol=1e-9)
    for _ in range(100):
        assert (value(random_policy(rng)) <= best + 1e-9).all()
    greedy = (reward + gamma * move @ best).argmax(axis=1)
    np.testing.assert_allclose(value(np.eye(3)[greedy]), best, atol=1e-9)


def test_B4_1_tong_cac_td_error():
    rng, gamma, steps = np.random.default_rng(15), 0.9, 6
    reward, value = rng.normal(size=steps), np.append(rng.normal(size=steps), 0)
    delta = reward + gamma * value[1:] - value[:-1]
    weight = gamma ** np.arange(steps)
    for t in range(steps):
        gain = reward[t:] @ weight[: steps - t]
        assert gain - value[t] == pytest.approx(delta[t:] @ weight[: steps - t])


def test_B4_2_chech_va_dao_dong():
    rng, gamma, steps = np.random.default_rng(16), 0.9, 4
    matrix, reward = rng.dirichlet(np.ones(3), size=3), rng.normal(size=3)

    def outcomes(state, left):
        """Mọi đường đi từ một trạng thái: xác suất và return."""
        pairs = []
        for path in product(range(3), repeat=left - 1):
            route = (state, *path)
            prob = np.prod([matrix[a, b] for a, b in zip(route[:-1], route[1:], strict=True)])
            pairs.append((prob, sum(gamma**t * reward[s] for t, s in enumerate(route))))
        return np.array(pairs).T

    def mean_var(prob, x):
        return prob @ x, prob @ x**2 - (prob @ x) ** 2

    later = np.array([mean_var(*outcomes(s, steps - 1)) for s in range(3)])
    guess = later[:, 0] + rng.normal(size=3)
    for s in range(3):
        value, variance = mean_var(*outcomes(s, steps))
        target_mean, target_var = mean_var(matrix[s], reward[s] + gamma * later[:, 0])
        assert target_mean == pytest.approx(value)
        assert variance == pytest.approx(target_var + gamma**2 * matrix[s] @ later[:, 1])
        bias = matrix[s] @ (reward[s] + gamma * guess) - value
        assert bias == pytest.approx(gamma * matrix[s] @ (guess - later[:, 0]))


def advantage(move, reward, policy, gamma):
    value = discounted_sum(*follow(move, reward, policy), gamma)
    return reward + gamma * move @ value - value[:, None], value


def test_B5_1_advantage_trung_binh_bang_khong():
    rng = np.random.default_rng(17)
    policy = random_policy(rng)
    adv, _ = advantage(*random_mdp(rng), policy, 0.8)
    np.testing.assert_allclose((policy * adv).sum(axis=1), 0, atol=1e-10)


def test_B5_2_performance_difference():
    rng, gamma = np.random.default_rng(18), 0.8
    move, reward = random_mdp(rng)
    old, new, start = random_policy(rng), random_policy(rng), random_dist(rng, 4)
    adv, value = advantage(move, reward, old, gamma)
    matrix, points = follow(move, reward, new)
    gain = start @ (discounted_sum(matrix, points, gamma) - value)
    along_new = start @ discounted_sum(matrix, (new * adv).sum(axis=1), gamma)
    assert gain == pytest.approx(along_new)
    assert abs(gain) > 1e-3


def test_B5_3_td_error_uoc_luong_advantage():
    rng, gamma = np.random.default_rng(19), 0.8
    (move, reward), policy = random_mdp(rng), random_policy(rng)
    matrix, points = follow(move, reward, policy)
    value = discounted_sum(matrix, points, gamma)
    for s, a in product(range(4), range(3)):
        state, q = move[s, a], reward[s, a]
        for t in range(1, 400):
            q += gamma**t * state @ points
            state = state @ matrix
        delta = reward[s, a] + gamma * value - value[s]
        assert move[s, a] @ delta == pytest.approx(q - value[s])


def test_C1_1_policy_gradient_mot_buoc():
    rng = np.random.default_rng(20)
    matrix, theta, r = rng.normal(size=(5, 3)), rng.normal(size=3), rng.normal(size=5)

    def policy(t):
        return softmax(np.tanh(matrix @ t) * 2)

    score = np.array([num_grad(lambda t, a=a: np.log(policy(t)[a]), theta) for a in range(5)])
    exact = num_grad(lambda t: policy(t) @ r, theta)
    np.testing.assert_allclose((policy(theta) * r) @ score, exact, atol=1e-8)


def layered(rng, steps=3):
    """MDP mà mỗi bước sang một lớp trạng thái mới: 2 trạng thái, 2 hành động mỗi lớp."""
    move = rng.dirichlet(np.ones(2), size=(steps, 2, 2))
    return move, rng.normal(size=(steps, 2, 2)), rng.normal(size=(steps, 2, 2))


def episodes(move, policy, first, prob=1.0, t=0):
    """Mọi episode đi từ một trạng thái: xác suất và danh sách (trạng thái, hành động)."""
    for a in range(2):
        chance = prob * policy[t, first, a]
        if t == len(move) - 1:
            yield chance, [(first, a)]
            continue
        for after in range(2):
            for p, rest in episodes(move, policy, after, chance * move[t, first, a, after], t + 1):
                yield p, [(first, a), *rest]


def test_C1_2_policy_gradient_nhieu_buoc():
    rng, gamma, steps = np.random.default_rng(21), 0.9, 3
    move, reward, logits = layered(rng, steps)

    def policy(z):
        return np.apply_along_axis(softmax, 2, z.reshape(steps, 2, 2))

    def rewards(path):
        return [reward[t, s, a] for t, (s, a) in enumerate(path)]

    def objective(z):
        runs = episodes(move, policy(z), 0)
        return sum(p * sum(gamma**t * r for t, r in enumerate(rewards(x))) for p, x in runs)

    now = policy(logits.ravel())
    to_go, whole = np.zeros((steps, 2, 2)), np.zeros((steps, 2, 2))
    for prob, path in episodes(move, now, 0):
        r = rewards(path)
        total = sum(gamma**k * r[k] for k in range(steps))
        for t, (s, a) in enumerate(path):
            score = np.eye(2)[a] - now[t, s]
            later = sum(gamma ** (k - t) * r[k] for k in range(t, steps))
            to_go[t, s] += prob * gamma**t * later * score
            whole[t, s] += prob * total * score
    exact = num_grad(objective, logits.ravel())
    np.testing.assert_allclose(to_go.ravel(), exact, atol=1e-8)
    np.testing.assert_allclose(whole.ravel(), exact, atol=1e-8)


def test_C2_1_baseline_theo_cau_hoi():
    rng = np.random.default_rng(22)
    matrix = rng.normal(size=(5, 3))

    def policy(t):
        return softmax(np.tanh(matrix @ t) * 2)

    for _ in range(20):
        theta, r, b = rng.normal(size=3), rng.normal(size=5), rng.normal() * 10
        pi = policy(theta)
        score = np.array([num_grad(lambda t, a=a: np.log(policy(t)[a]), theta) for a in range(5)])
        np.testing.assert_allclose((pi * (r - b)) @ score, (pi * r) @ score, atol=1e-7)
    assert abs((pi * (r - r)) @ score - (pi * r) @ score).max() > 1e-3


def test_C2_2_binh_phuong_sai_so_day_ra_trung_binh():
    rng = np.random.default_rng(23)
    p, gain = random_dist(rng, 6), rng.normal(size=6)

    def loss(c):
        return p @ (gain - c) ** 2

    best = p @ gain
    assert all(loss(best) < loss(best + d) for d in (-1, -0.01, 0.01, 1))
    assert loss(best + 0.3) == pytest.approx(loss(best) + 0.09)


def test_C2_3_critic_sai_lam_lech_dao_ham():
    rng, gamma = np.random.default_rng(24), 0.8
    (move, reward), policy = random_mdp(rng), random_policy(rng)
    adv, value = advantage(move, reward, policy, gamma)
    error = rng.normal(size=4)
    delta = reward + gamma * move @ (value + error) - (value + error)[:, None]
    for s in range(4):
        score = np.eye(3) - policy[s]
        used, right = (policy[s] * delta[s]) @ score, (policy[s] * adv[s]) @ score
        bias = gamma * (policy[s] * (move[s] @ error)) @ score
        np.testing.assert_allclose(used, right + bias, atol=1e-10)
        assert abs(bias).max() > 1e-4


def test_C3_1_hai_cach_viet_gae():
    rng, gamma = np.random.default_rng(25), 0.9
    for lam in (0, 0.5, 0.95, 1):
        reward, value = rng.normal(size=6), np.append(rng.normal(size=6), 0)
        delta = reward + gamma * value[1:] - value[:-1]
        power = gamma ** np.arange(7)
        n_step = np.cumsum(power[:6] * reward) + power[1:] * value[1:] - value[0]
        weight = np.append((1 - lam) * lam ** np.arange(5.0), lam**5)
        assert weight.sum() == pytest.approx(1)
        backward = 0.0
        for d in delta[::-1]:
            backward = d + gamma * lam * backward
        assert weight @ n_step == pytest.approx((gamma * lam) ** np.arange(6.0) @ delta)
        assert weight @ n_step == pytest.approx(backward)


def test_C3_2_phan_chech_cua_gae():
    rng, gamma, steps = np.random.default_rng(26), 0.9, 4
    move, reward, logits = layered(rng, steps)
    policy = np.apply_along_axis(softmax, 2, logits)
    value = np.zeros((steps + 1, 2))
    for t in reversed(range(steps)):
        value[t] = (policy[t] * (reward[t] + gamma * move[t] @ value[t + 1])).sum(axis=1)
    error = np.vstack([rng.normal(size=(steps, 2)), np.zeros(2)])
    critic = value + error
    for lam, first, begin in product((0, 0.6, 1), (0, 1), (0, 1, 3)):
        got, want = np.zeros(2), np.zeros(2)
        for prob, path in episodes(move, policy, first, t=begin):
            state, action = [s for s, _ in path] + [0], path[0][1]
            prob = prob / policy[begin, first, action]
            for k, (s, a) in enumerate(path):
                t = begin + k
                delta = reward[t, s, a] + gamma * critic[t + 1, state[k + 1]] - critic[t, s]
                got[action] += prob * (gamma * lam) ** k * delta
                if k > 0:
                    want[action] += prob * (1 - lam) * gamma**k * lam ** (k - 1) * error[t, s]
        adv = reward[begin, first] + gamma * move[begin, first] @ value[begin + 1]
        adv = adv - value[begin, first]
        np.testing.assert_allclose(got, adv - error[begin, first] + want, atol=1e-10)
        score = np.eye(2) - policy[begin, first]
        used, right = ((policy[begin, first] * x) @ score for x in (got, adv))
        unbiased = np.allclose(used, right, atol=1e-10)
        assert unbiased == (lam == 1 or begin == steps - 1)


def test_bang_so_o_bai_C3():
    k = np.arange(20)
    for lam, critic, luck in ((0.5, 1.33, 0.33), (0.8, 0.44, 0.69), (0.95, 0.09, 2.23)):
        assert 4 * ((1 - lam) ** 2 * lam ** (2 * k[:19])).sum() == pytest.approx(critic, abs=5e-3)
        assert 0.25 * (lam ** (2 * k)).sum() == pytest.approx(luck, abs=5e-3)


def test_C4_1_fisher_la_do_cong_cua_kl():
    rng = np.random.default_rng(27)
    matrix, theta = rng.normal(size=(5, 3)), rng.normal(size=3)

    def policy(t):
        return softmax(np.tanh(matrix @ t) * 2)

    score = np.array([num_grad(lambda t, a=a: np.log(policy(t)[a]), theta) for a in range(5)])
    fisher = (score.T * policy(theta)) @ score
    step = rng.normal(size=3)

    def gap(size):
        d = size * step
        return abs(kl(policy(theta), policy(theta + d)) - d @ fisher @ d / 2)

    assert gap(1e-2) < 0.1 * (1e-4 * step @ fisher @ step)
    assert gap(2e-2) / gap(1e-2) == pytest.approx(8, rel=0.15)


def test_C4_2_buoc_tot_nhat_trong_gioi_han_kl():
    rng, delta = np.random.default_rng(28), 0.01
    half, pi = rng.normal(size=(4, 4)), random_dist(rng, 4)
    singular = np.diag(pi) - np.outer(pi, pi)
    assert np.linalg.matrix_rank(singular) == 3
    for fisher in (half @ half.T, singular):
        h = rng.normal(size=4)
        g = fisher @ h
        best = np.sqrt(2 * delta / (g @ h)) * h
        assert best @ fisher @ best / 2 == pytest.approx(delta)
        for _ in range(500):
            d = rng.normal(size=4)
            d *= np.sqrt(2 * delta / (d @ fisher @ d))
            assert g @ d <= g @ best + 1e-12


def test_C4_3_natural_gradient_tren_logit():
    rng, eta = np.random.default_rng(29), 0.7
    z, r = rng.normal(size=5), rng.normal(size=5)
    pi = softmax(z)
    fisher = np.diag(pi) - np.outer(pi, pi)
    np.testing.assert_allclose(fisher @ r, num_grad(lambda x: softmax(x) @ r, z), atol=1e-8)
    new = softmax(z + eta * r)
    np.testing.assert_allclose(new, pi * np.exp(eta * r) / (pi @ np.exp(eta * r)))

    def penalised_reward(q):
        return q @ r - kl(q, pi) / eta

    assert all(penalised_reward(random_dist(rng, 5)) <= penalised_reward(new) for _ in range(300))


def ppo_objective(w, adv, eps=0.2):
    return np.minimum(w * adv, np.clip(w, 1 - eps, 1 + eps) * adv)


def test_C5_1_ham_muc_tieu_cua_ppo():
    w = np.linspace(0.005, 3, 600)
    for adv in (0.7, -0.3):
        value = ppo_objective(w, adv)
        assert (value <= w * adv + 1e-12).all()
        inside = (w >= 0.8) & (w <= 1.2)
        np.testing.assert_allclose(value[inside], w[inside] * adv)
        smooth = (abs(w - 0.8) > 1e-3) & (abs(w - 1.2) > 1e-3)
        slope = (ppo_objective(w + 1e-6, adv) - ppo_objective(w - 1e-6, adv)) / 2e-6
        done = w > 1.2 if adv > 0 else w < 0.8
        np.testing.assert_allclose(slope[smooth], np.where(done, 0, adv)[smooth], atol=1e-6)


def test_C5_2_trong_so_cua_ppo():
    rng = np.random.default_rng(30)
    clipped = 0
    for _ in range(50):
        old, z, adv = random_dist(rng, 4), rng.normal(size=4), rng.normal(size=4)
        w = softmax(z) / old
        done = ((adv > 0) & (w > 1.2)) | ((adv < 0) & (w < 0.8))
        clipped += done.sum()
        weight = np.where(done, 0, w * adv)
        exact = num_grad(lambda x, o=old, d=adv: o @ ppo_objective(softmax(x) / o, d), z)
        np.testing.assert_allclose((old * weight) @ (np.eye(4) - softmax(z)), exact, atol=1e-6)
    assert clipped > 20


def sentence_policy(rng, words=3, longest=3, width=4):
    """Policy viết từng token, token cuối của từ vựng nghĩa là hết câu.

    Câu dài ngắn khác nhau. Mọi chỗ viết dở dùng chung một vector tham số.
    """
    end = words - 1
    prefixes = [p for t in range(longest) for p in product(range(end), repeat=t)]
    feature = {p: rng.normal(size=(words, width)) for p in prefixes}
    sentences = [
        (*p, a) for p in prefixes for a in range(words) if a == end or len(p) == longest - 1
    ]

    def token(theta, prefix):
        return softmax(feature[prefix] @ theta)

    def whole(theta):
        return np.array(
            [np.prod([token(theta, y[:t])[y[t]] for t in range(len(y))]) for y in sentences]
        )

    def scores(theta):
        """Đạo hàm của log xác suất từng token: câu x vị trí x tham số, câu ngắn thêm số 0."""
        out = np.zeros((len(sentences), longest, width))
        for i, y in enumerate(sentences):
            for t in range(len(y)):
                here = feature[y[:t]]
                out[i, t] = here[y[t]] - token(theta, y[:t]) @ here
        return out

    return sentences, token, whole, scores, rng.normal(size=width)


def test_D1_1_ca_cau_hay_tung_token():
    rng = np.random.default_rng(31)
    sentences, _, whole, scores, theta = sentence_policy(rng)
    prob, r = whole(theta), rng.normal(size=len(sentences))
    assert prob.sum() == pytest.approx(1)
    assert {len(y) for y in sentences} == {1, 2, 3}
    for i in range(len(sentences)):
        numeric = num_grad(lambda t, i=i: np.log(whole(t)[i]), theta)
        np.testing.assert_allclose(scores(theta)[i].sum(axis=0), numeric, atol=1e-7)
    exact = num_grad(lambda t: whole(t) @ r, theta)
    np.testing.assert_allclose((prob * r) @ scores(theta).sum(axis=1), exact, atol=1e-7)


def test_D1_2_sft_hoc_ra_tan_suat():
    rng = np.random.default_rng(32)
    q = np.append(random_dist(rng, 4), 0.0)

    def loss(p):
        return -(q[:4] * np.log(p[:4])).sum()

    assert all(loss(random_dist(rng, 5)) > loss(q) for _ in range(500))
    z = np.zeros(5)
    for _ in range(20_000):
        z += 0.5 * (q - softmax(z))
    np.testing.assert_allclose(softmax(z), q, atol=1e-3)


def test_D1_3_dao_dong_cong_don_theo_token():
    rng = np.random.default_rng(33)
    _, _, whole, scores, theta = sentence_policy(rng)
    prob, each = whole(theta), scores(theta)
    together = prob @ (each.sum(axis=1) ** 2).sum(axis=1)
    assert together == pytest.approx((prob @ (each**2).sum(axis=2)).sum())


def win(gap):
    return 1 / (1 + np.exp(-gap))


def test_D2_1_diem_chi_xac_dinh_toi_hang_so():
    r = np.random.default_rng(34).normal(size=5)

    def table(x):
        return win(x[:, None] - x[None, :])

    np.testing.assert_allclose(table(r), table(r + 7.3), atol=1e-12)
    gap = np.log(table(r) / (1 - table(r)))
    np.testing.assert_allclose(gap[:, 0], r - r[0], atol=1e-9)


def test_D2_2_hoc_diem_tu_so_sanh():
    rng = np.random.default_rng(35)
    wins = rng.integers(1, 9, size=(4, 4)) * (1.0 - np.eye(4))

    def loss(r):
        return -(wins * np.log(win(r[:, None] - r[None, :]))).sum()

    def push(r):
        return (wins - (wins + wins.T) * win(r[:, None] - r[None, :])).sum(axis=1)

    r = rng.normal(size=4)
    np.testing.assert_allclose(-num_grad(loss, r), push(r), atol=1e-6)
    for _ in range(5000):
        r = r + 0.02 * push(r)
    np.testing.assert_allclose(push(r), 0, atol=1e-8)
    assert all(loss(r + rng.normal(size=4)) > loss(r) for _ in range(200))
    for _ in range(200):
        a, b = rng.normal(size=4) * 3, rng.normal(size=4) * 3
        assert loss((a + b) / 2) <= (loss(a) + loss(b)) / 2 + 1e-9


def test_D2_3_gumbel_cho_ra_bradley_terry():
    x = np.linspace(-15, 40, 200_001)
    for first, second in ((0.0, 0.0), (1.5, 0.2), (-1.0, 2.0)):
        density = np.exp(-(x - first) - np.exp(-(x - first)))
        below = np.exp(-np.exp(-(x - second)))
        assert np.trapezoid(density * below, x) == pytest.approx(win(first - second), abs=1e-8)


def after_fee(pi, ref, r, beta):
    return r - beta * np.log(pi / ref)


def test_D3_1_diem_sau_khi_tru_phi():
    for seed in range(5):
        rng = np.random.default_rng(36 + seed)
        ref, r, beta, best, value = penalised(rng)
        z = rng.normal(size=4)
        pi = softmax(z)

        def objective(x, ref=ref, r=r, beta=beta):
            return softmax(x) @ after_fee(softmax(x), ref, r, beta)

        exact = num_grad(objective, z)
        got = (pi * after_fee(pi, ref, r, beta)) @ (np.eye(4) - pi)
        np.testing.assert_allclose(got, exact, atol=1e-7)
        np.testing.assert_allclose(after_fee(best, ref, r, beta), value, atol=1e-10)
        others = [random_dist(rng, 4) for _ in range(100)]
        assert min(np.ptp(after_fee(p, ref, r, beta)) for p in others) > 1e-3


def test_D3_2_gia_tri_nam_giua_trung_binh_va_max():
    rng = np.random.default_rng(41)
    ref, r = random_dist(rng, 5), rng.normal(size=5)
    betas = np.geomspace(0.02, 500, 60)
    value = np.array([b * np.log(ref @ np.exp((r - r.max()) / b)) + r.max() for b in betas])
    assert (value >= ref @ r - 1e-9).all()
    assert (value <= r.max() + 1e-9).all()
    assert (np.diff(value) <= 1e-12).all()
    assert value[0] == pytest.approx(r.max(), abs=0.1)
    assert value[-1] == pytest.approx(ref @ r, abs=0.01)


def test_D3_3_thay_doi_khi_noi_muc_phat():
    rng = np.random.default_rng(42)
    ref, r, f, eta, h = random_dist(rng, 5), rng.normal(size=5), rng.normal(size=5), 1.3, 1e-5

    def tilted(x):
        return softmax(np.log(ref) + x * r)

    def slope(g):
        return (g(tilted(eta + h)) - g(tilted(eta - h))) / (2 * h)

    pi = tilted(eta)
    var = pi @ r**2 - (pi @ r) ** 2
    assert slope(lambda p: p @ f) == pytest.approx(pi @ (f * r) - (pi @ f) * (pi @ r), abs=1e-7)
    assert slope(lambda p: p @ r) == pytest.approx(var, abs=1e-7)
    assert slope(lambda p: kl(p, ref)) == pytest.approx(eta * var, abs=1e-7)


def test_D4_1_phat_kl_theo_tung_token():
    rng, beta = np.random.default_rng(43), 0.7
    sentences, token, whole, scores, theta = sentence_policy(rng)
    old, r = rng.normal(size=4), rng.normal(size=len(sentences))
    ref, prob = whole(old), whole(theta)

    def objective(t):
        return whole(t) @ r - beta * kl(whole(t), ref)

    fee = np.zeros((len(sentences), 3))
    for i, y in enumerate(sentences):
        for t in range(len(y)):
            fee[i, t] = -beta * np.log(token(theta, y[:t])[y[t]] / token(old, y[:t])[y[t]])
        fee[i, len(y) - 1] += r[i]
    assert prob @ fee.sum(axis=1) == pytest.approx(objective(theta))
    later = fee[:, ::-1].cumsum(axis=1)[:, ::-1]
    got = (prob[:, None, None] * later[:, :, None] * scores(theta)).sum(axis=(0, 1))
    np.testing.assert_allclose(got, num_grad(objective, theta), atol=1e-7)


def test_D4_2_tot_nhat_o_tung_token():
    rng, beta = np.random.default_rng(44), 0.7
    sentences, token, whole, _, theta = sentence_policy(rng)
    r = dict(zip(sentences, rng.normal(size=len(sentences)), strict=True))

    def value(prefix):
        if prefix in r:
            return r[prefix]
        after = np.array([value((*prefix, a)) for a in range(3)])
        return beta * np.log(token(theta, prefix) @ np.exp(after / beta))

    def best_token(prefix):
        after = np.array([value((*prefix, a)) for a in range(3)])
        return token(theta, prefix) * np.exp((after - value(prefix)) / beta)

    assert best_token(()).sum() == pytest.approx(1)
    by_token = [np.prod([best_token(y[:t])[y[t]] for t in range(len(y))]) for y in sentences]
    weight = whole(theta) * np.exp(np.array(list(r.values())) / beta)
    np.testing.assert_allclose(by_token, weight / weight.sum(), atol=1e-10)
    assert value(()) == pytest.approx(beta * np.log(weight.sum()))


def test_D5_1_best_of_n():
    rng = np.random.default_rng(45)
    for n in (2, 3, 4):
        ref = random_dist(rng, 4)
        exact = np.zeros(4)
        for draw in product(range(4), repeat=n):
            exact[max(draw)] += np.prod(ref[list(draw)])
        top = np.cumsum(ref)
        np.testing.assert_allclose(exact, top**n - np.append(0, top[:-1]) ** n, atol=1e-12)
    ref, score = random_dist(rng, 5), np.array([2.0, 0.0, 1.0, 2.0, 1.0])
    order = np.lexsort((np.arange(5), score))
    for n in (2, 3, 4):
        fixed, random_tie = np.zeros(5), np.zeros(5)
        for draw in product(range(5), repeat=n):
            p, s = np.prod(ref[list(draw)]), score[list(draw)]
            fixed[max(draw, key=lambda y: (score[y], y))] += p
            tied = [y for y, x in zip(draw, s, strict=True) if x == s.max()]
            for y in tied:
                random_tie[y] += p / len(tied)
        top = np.append(0, np.cumsum(ref[order]))
        np.testing.assert_allclose(fixed[order], np.diff(top**n), atol=1e-12)
        ratio = random_tie / ref
        assert ratio[0] == pytest.approx(ratio[3])
        assert ratio[2] == pytest.approx(ratio[4])
        assert abs(fixed - random_tie).max() > 1e-3
        for chosen in (fixed, random_tie):
            assert kl(chosen, ref) <= np.log(n) - (n - 1) / n
    for n in (2, 5, 40):
        for size in (2, 6, 2000):
            top = np.append(0, np.cumsum(random_dist(rng, size)))
            chosen = np.diff(top**n)
            keep = chosen > 1e-300
            gap = (chosen[keep] * np.log(chosen[keep] / np.diff(top)[keep])).sum()
            assert gap <= np.log(n) - (n - 1) / n + 1e-9
        assert gap == pytest.approx(np.log(n) - (n - 1) / n, abs=0.02)


def test_D5_2_khi_nao_chat_luong_giam():
    rng, h = np.random.default_rng(46), 1e-5
    ref, q, e = random_dist(rng, 6), rng.normal(size=6), rng.normal(size=6)

    def quality(eta, base, good, wrong):
        return softmax(np.log(base) + eta * (good + wrong)) @ good

    pi = softmax(np.log(ref) + 0.8 * (q + e))
    var, cov = pi @ q**2 - (pi @ q) ** 2, pi @ (q * e) - (pi @ q) * (pi @ e)
    numeric = (quality(0.8 + h, ref, q, e) - quality(0.8 - h, ref, q, e)) / (2 * h)
    assert numeric == pytest.approx(var + cov, abs=1e-7)
    p_good, p_wrong = random_dist(rng, 3), random_dist(rng, 4)
    good, wrong = np.meshgrid(rng.normal(size=3), rng.normal(size=4) * 3, indexing="ij")
    base = np.outer(p_good, p_wrong)
    curve = [quality(x, base.ravel(), good.ravel(), wrong.ravel()) for x in np.linspace(0, 8, 50)]
    assert (np.diff(curve) >= -1e-12).all()
    base, good, wrong = (np.array(x) for x in ([0.5, 0.49, 0.01], [0, 1, 0], [0, 0, 2]))
    curve = [quality(x, base, good, wrong) for x in np.linspace(0, 8, 401)]
    assert np.argmax(curve) * 8 / 400 == pytest.approx(np.log(50) / 2, abs=0.02)
    assert curve[-1] < 0.05 < curve[0]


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
