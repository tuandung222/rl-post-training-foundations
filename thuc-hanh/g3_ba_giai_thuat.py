"""Bài G3: PPO, DPO, GRPO trên một mô hình token nhỏ, so với nghiệm chính xác.

Chạy: uv run python thuc-hanh/g3_ba_giai_thuat.py
"""

import numpy as np

SO_TOKEN, DAI = 3, 3
TAT_CA = np.array(list(np.ndindex(3, 3, 3)))  # 27 câu, token 0, 1, 2 là chữ số 1, 2, 3
DIEM = ((TAT_CA + 1).sum(axis=1) == 6).astype(float)  # đúng khi tổng ba chữ số bằng 6
BETA = 0.5

# Câu đang viết dở được đánh số: rỗng là 0, sau một token là 1 tới 3, sau hai token là 4 tới 12.
VI_TRI = np.stack(
    [np.zeros(27, int), 1 + TAT_CA[:, 0], 4 + 3 * TAT_CA[:, 0] + TAT_CA[:, 1]], axis=1
)


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def logp_token(z):
    """Log xác suất từng token của cả 27 câu, mảng 27 x 3."""
    return np.log(softmax(z))[VI_TRI, TAT_CA]


def xac_suat(z):
    return np.exp(logp_token(z).sum(axis=1))


def cap_nhat(z, cau, trong_so, eta):
    """Cộng eta * trung bình của (trọng số * đạo hàm log xác suất từng token)."""
    vi_tri, token = VI_TRI[cau].ravel(), TAT_CA[cau].ravel()
    day = np.zeros_like(z)
    np.add.at(day, vi_tri, trong_so.ravel()[:, None] * (np.eye(3)[token] - softmax(z)[vi_tri]))
    return z + eta * day / len(cau)


def dpo(z_ref, so_cap=20_000, so_buoc=1500, lo=256, eta=4.0, seed=0):
    rng = np.random.default_rng(seed)
    cap = rng.choice(27, size=(so_cap, 2), p=xac_suat(z_ref))
    thang = 1 / (1 + np.exp(-(DIEM[cap[:, 0]] - DIEM[cap[:, 1]])))
    dao = rng.random(so_cap) > thang
    cap[dao] = cap[dao][:, ::-1]  # cột 0 là câu được chọn
    z, logp_ref = z_ref.copy(), logp_token(z_ref).sum(axis=1)
    for _ in range(so_buoc):
        chon, loai = cap[rng.integers(so_cap, size=lo)].T
        diem_ngam = BETA * (logp_token(z).sum(axis=1) - logp_ref)
        w = BETA * (1 - 1 / (1 + np.exp(-(diem_ngam[chon] - diem_ngam[loai]))))
        cau = np.concatenate([chon, loai])
        z = cap_nhat(z, cau, np.concatenate([w, -w])[:, None] * np.ones(DAI), eta)
    return z


def grpo(z_ref, so_buoc=3000, so_nhom=8, G=8, eta=0.5, eps=0.2, luot=2, chia_std=False, seed=0):
    rng = np.random.default_rng(seed)
    z, logp_ref = z_ref.copy(), logp_token(z_ref)
    for _ in range(so_buoc):
        cau = rng.choice(27, size=(so_nhom, G), p=xac_suat(z))
        A = DIEM[cau] - DIEM[cau].mean(axis=1, keepdims=True)
        if chia_std:
            A = A / (DIEM[cau].std(axis=1, keepdims=True) + 1e-8)
        cau, A = cau.ravel(), A.ravel()[:, None]
        cu = logp_token(z)[cau]
        for _ in range(luot):
            moi = logp_token(z)[cau]
            w = np.exp(moi - cu)
            du_xa = ((A > 0) & (w > 1 + eps)) | ((A < 0) & (w < 1 - eps))
            rho = np.exp(logp_ref[cau] - moi)
            z = cap_nhat(z, cau, np.where(du_xa, 0, w * A) - BETA * (1 - rho), eta)
    return z


def ppo(z_ref, so_buoc=3000, lo=64, eta=0.5, eta_v=0.3, eps=0.2, lam=0.95, luot=2, seed=0):
    rng = np.random.default_rng(seed)
    z, logp_ref, V = z_ref.copy(), logp_token(z_ref), np.zeros(13)
    for _ in range(so_buoc):
        cau = rng.choice(27, size=lo, p=xac_suat(z))
        cu, vi_tri = logp_token(z)[cau], VI_TRI[cau]
        thuong = -BETA * (cu - logp_ref[cau])  # phí KL ở từng token
        thuong[:, -1] += DIEM[cau]  # điểm chỉ có ở token cuối
        sau = np.concatenate([V[vi_tri][:, 1:], np.zeros((lo, 1))], axis=1)
        delta = thuong + sau - V[vi_tri]
        A, cong_don = np.zeros_like(delta), np.zeros(lo)
        for t in reversed(range(DAI)):  # GAE
            cong_don = delta[:, t] + lam * cong_don
            A[:, t] = cong_don
        dich = A + V[vi_tri]
        for _ in range(luot):
            w = np.exp(logp_token(z)[cau] - cu)
            du_xa = ((A > 0) & (w > 1 + eps)) | ((A < 0) & (w < 1 - eps))
            z = cap_nhat(z, cau, np.where(du_xa, 0, w * A), eta)
            tong, dem = np.zeros(13), np.zeros(13)
            np.add.at(tong, vi_tri, dich - V[vi_tri])
            np.add.at(dem, vi_tri, 1)
            V = V + eta_v * tong / np.maximum(dem, 1)
    return z


def bao_cao(ten, p, ref, tot_nhat):
    kl = p @ np.log(p / ref)
    cach_dich = p @ np.log(p / tot_nhat)
    print(
        f"{ten:16s} đúng {p @ DIEM:.3f}   KL với bản gốc {kl:.3f}   "
        f"F {p @ DIEM - BETA * kl:.3f}   cách đích {cach_dich:.4f}"
    )


if __name__ == "__main__":
    z_ref = np.random.default_rng(1).normal(scale=0.7, size=(13, 3))
    ref = xac_suat(z_ref)
    tot_nhat = ref * np.exp(DIEM / BETA)
    tot_nhat /= tot_nhat.sum()
    bao_cao("bản gốc", ref, ref, tot_nhat)
    bao_cao("nghiệm bài D3", tot_nhat, ref, tot_nhat)
    for ten, thuat_toan in (("DPO", dpo), ("GRPO", grpo), ("PPO", ppo)):
        bao_cao(ten, xac_suat(thuat_toan(z_ref)), ref, tot_nhat)
