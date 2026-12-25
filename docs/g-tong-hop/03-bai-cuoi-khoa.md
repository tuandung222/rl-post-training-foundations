# G3. Bài cuối khóa: tự viết PPO, DPO, GRPO

!!! abstract "Học xong bài này"
    - Tự viết được ba giải thuật bằng numpy, trên một mô hình viết từng token.
    - Kiểm tra được code của mình bằng nghiệm **chính xác**, thay vì chỉ thấy điểm tăng là mừng.
    - Thấy tận mắt ba giải thuật dừng ở đâu, và giải thích được vì sao chúng không dừng cùng một chỗ.

    **Cần biết trước:** [bài C3](../c-policy-gradient/03-gae.md), [bài D3](../d-rl-cho-llm/03-phat-kl.md), [bài D4](../d-rl-cho-llm/04-ppo-cho-llm.md), [bài E1](../e-dpo/01-dpo.md), [bài F2](../f-grpo/02-grpo.md) kể cả mục 6, và mục 6 của [bài G1](01-mot-khung-chung.md).

    **Cách làm:** chép phần khung ở mục 1 và 2 vào một file, rồi tự viết ba hàm. Mỗi hàm có con số cần đạt để tự kiểm tra. Lời giải gập lại ở dưới, và cả file nằm ở [`thuc-hanh/g3_ba_giai_thuat.py`](https://github.com/tuandung222/rl-post-training-foundations/blob/main/thuc-hanh/g3_ba_giai_thuat.py).

!!! predict "Dự đoán trước khi làm"
    1. Ba giải thuật, cùng bản gốc, cùng $\beta$, cùng cách chấm. Giải thuật nào sẽ tới sát nghiệm chính xác nhất?
    2. Đặt $\beta=0$ cho GRPO. Có 7 câu trả lời đúng. Sau khi huấn luyện, mô hình viết mấy câu trong số đó?

## 1. Bài toán

Mô hình viết một số có ba chữ số, mỗi chữ số là 1, 2 hoặc 3. Câu trả lời **đúng khi tổng ba chữ số bằng 6**: 123, 222, 312 và vài số khác.

Có $3^3=27$ câu trả lời, 7 câu đúng. Vừa đủ nhỏ để cộng qua mọi câu, vừa đủ lớn để có token, có phần đang viết dở, và có chuyện chấm điểm cho từng token.

Mô hình có một bộ ba logit cho mỗi phần đang viết dở: 1 bộ khi chưa viết gì, 3 bộ sau chữ số đầu, 9 bộ sau hai chữ số. Tổng cộng $13\times3=39$ tham số. Mỗi bộ logit có vai trò như đầu ra của một LLM tại một vị trí.

```python
import numpy as np

DAI = 3
TAT_CA = np.array(list(np.ndindex(3, 3, 3)))  # 27 câu, token 0, 1, 2 là chữ số 1, 2, 3
DIEM = ((TAT_CA + 1).sum(axis=1) == 6).astype(float)
BETA = 0.5

# phần đang viết dở: rỗng là 0, sau một token là 1 tới 3, sau hai token là 4 tới 12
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
    """Một bước theo khung chung của bài G1, viết theo từng token."""
    vi_tri, token = VI_TRI[cau].ravel(), TAT_CA[cau].ravel()
    day = np.zeros_like(z)
    np.add.at(day, vi_tri, trong_so.ravel()[:, None] * (np.eye(3)[token] - softmax(z)[vi_tri]))
    return z + eta * day / len(cau)


z_ref = np.random.default_rng(1).normal(scale=0.7, size=(13, 3))
print("bản gốc trả lời đúng:", (xac_suat(z_ref) @ DIEM).round(3))
```

Hàm `cap_nhat` là hướng đi ở mục 6 của bài G1: mỗi token có một trọng số, nhân với $e_{\text{token}}-\pi$ tại vị trí của nó. **Cả ba giải thuật đều gọi hàm này.** Việc còn lại chỉ là tính trọng số.

## 2. Nghiệm chính xác

Chỉ có 27 câu, nên công thức của bài D3 tính thẳng được: $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$. Lấy $\beta=0.5$. Hàm báo cáo dưới đây đo bốn con số cho một mô hình:

- tỉ lệ đúng, cũng là điểm trung bình;
- KL so với bản gốc;
- $F(\pi)=\mathbb E_\pi[r]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$, con số cần làm lớn ở bài D3;
- khoảng cách tới đích, $\mathrm{KL}(\pi\,\|\,\pi^*)$.

Đoạn code nối tiếp đoạn ở mục 1.

```python
ref = xac_suat(z_ref)
tot_nhat = ref * np.exp(DIEM / BETA)
tot_nhat /= tot_nhat.sum()


def bao_cao(ten, p):
    kl, cach_dich = p @ np.log(p / ref), p @ np.log(p / tot_nhat)
    print(f"{ten:14s} đúng {p @ DIEM:.3f}  KL {kl:.3f}", end="  ")
    print(f"F {p @ DIEM - BETA * kl:.3f}  cách đích {cach_dich:.4f}")


bao_cao("bản gốc", ref)
bao_cao("nghiệm bài D3", tot_nhat)
for i in np.flatnonzero(DIEM):
    print(TAT_CA[i] + 1, ref[i].round(3), "->", tot_nhat[i].round(3))
```

| | Đúng | KL so với bản gốc | $F$ | Cách đích |
|---|---:|---:|---:|---:|
| Bản gốc | 0.233 | 0 | 0.233 | 0.446 |
| Nghiệm bài D3 | 0.692 | 0.472 | 0.456 | 0 |

Kiểm tra nhanh bằng Mệnh đề F6.2: $0.456-0.5\times0.446=0.233$, đúng bằng $F$ của bản gốc.

Đích không phải là đúng 100%. Với $\beta=0.5$, đi thêm nữa thì phí nhiều hơn lợi.

## 3. DPO

**Việc cần làm.** Bốc 20 nghìn cặp câu từ bản gốc. Với mỗi cặp, cho người chấm chọn theo Bradley-Terry: câu có điểm $r_1$ thắng câu có điểm $r_2$ với xác suất $\sigma(r_1-r_2)$. Rồi chạy DPO trên các cặp đó, mỗi bước 256 cặp.

**Trọng số.** Mọi token của câu được chọn nhận $+\beta(1-\hat p)$, mọi token của câu bị loại nhận $-\beta(1-\hat p)$ (bài E2).

**Tự kiểm tra.** Ở bước đầu, loss phải bằng $0.693$. Chạy xong, tỉ lệ đúng khoảng $0.70$, cách đích dưới $0.02$.

??? success "Lời giải: hàm DPO"
    ```python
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
    ```

## 4. GRPO

**Việc cần làm.** Mỗi bước, sinh 8 nhóm, mỗi nhóm 8 câu, từ mô hình **hiện tại**. Trừ trung bình của từng nhóm. Đi 2 lượt trên cùng batch, với tỉ số từng token và phép clip.

**Trọng số.** Với mỗi token: $w\hat A$, bằng 0 khi đã đi đủ xa theo hướng đang đẩy, trừ đi $\beta(1-\rho)$ với $\rho=\frac{\pi_{\text{ref}}}{\pi}$ tại token đó (bài F2, mục 6). Bản đầu tiên không chia cho độ lệch chuẩn. Mọi câu dài bằng nhau nên khỏi lo phép chia cho độ dài.

**Tự kiểm tra.** Ở lượt đầu của mỗi batch, mọi tỉ số phải bằng 1. Chạy xong, tỉ lệ đúng khoảng $0.62$.

??? success "Lời giải: hàm GRPO"
    ```python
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
    ```

## 5. PPO

**Việc cần làm.** Mỗi bước, sinh 64 câu. Trừ phí KL vào điểm ở từng token (bài D4). Critic là một bảng 13 con số, mỗi phần đang viết dở một số. Tính GAE với $\gamma=1$, $\lambda=0.95$. Đi 2 lượt với phép clip, và cập nhật critic về phía $\hat A_t+V_t$.

**Trọng số.** $w_t\hat A_t$, bằng 0 khi đã đi đủ xa. Không có khoản phạt nào trong loss, vì nó đã nằm trong điểm.

**Tự kiểm tra.** Critic ở phần rỗng phải tiến về $F(\pi)$, cuối cùng là $0.456$. Cách đích dưới $0.001$.

??? success "Lời giải: hàm PPO"
    ```python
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
    ```

## 6. So kết quả

Chạy cả ba, seed 0:

| | Đúng | KL so với bản gốc | $F$ | Cách đích |
|---|---:|---:|---:|---:|
| Nghiệm bài D3 | 0.692 | 0.472 | 0.456 | 0 |
| PPO | 0.692 | 0.472 | 0.456 | 0.0000 |
| DPO | 0.703 | 0.501 | 0.452 | 0.0074 |
| GRPO | 0.619 | 0.357 | 0.440 | 0.0312 |

Đáp án câu dự đoán đầu: **PPO**, tới đúng nghiệm ở mọi chữ số in ra. Ba dòng, ba câu chuyện:

**PPO tới đúng đích, và đứng yên ở đó.** Tại $\pi^*$, điểm cả câu sau khi trừ phí bằng nhau ở mọi câu (Định lý D3.1). Điều tương tự đúng ở từng chỗ viết dở: điểm sau khi trừ phí của một token, cộng với giá trị ở chỗ tiếp theo, luôn bằng giá trị ở chỗ hiện tại. Critic học được các giá trị đó, nên mọi TD error, và vì vậy mọi advantage, đều bằng 0, và mẫu nào bốc trúng cũng không làm mô hình nhúc nhích. Dao động tự tắt ở đích.

**DPO tới gần, và lệch theo dữ liệu.** Đích của DPO là $\pi^*$ khi có vô hạn cặp. Ở đây có 20 nghìn cặp, tỉ lệ thắng trong dữ liệu không đúng hẳn $\sigma(1)$, nên đích lệch theo: mô hình tốt nhất theo đúng bộ dữ liệu này cách $\pi^*$ khoảng $0.004$. Phần còn lại là dao động. Mỗi bước chỉ bốc 256 cặp, và trọng số $\beta(1-\hat p)$ không về 0 ở đích như advantage của PPO, nên mô hình cứ rung quanh đích. Bài tập 1 cho thấy ít cặp hơn thì sao.

**GRPO dừng ở chỗ khác, một cách có hệ thống.** Hai lý do. Khoản phạt KL nằm trong loss nên kéo theo chiều ngược lại (Định lý F2.2). Và trừ trung bình cả nhóm làm advantage nhỏ đi $\frac78$ (Định lý F2.1), trong khi khoản phạt thì không nhỏ đi, nên thành ra bị phạt nặng hơn. 

Có thể kiểm tra lời giải thích này. Cho mô hình đi theo hướng **trung bình chính xác**, cộng qua cả 27 câu thay vì bốc mẫu, tới khi dừng:

| | Tỉ lệ đúng khi dừng |
|---|---:|
| Nghiệm bài D3 | 0.692 |
| Chỉ có hệ số $\frac78$ | 0.636 |
| Chỉ đổi chiều KL | 0.661 |
| Cả hai | 0.625 |

Dòng cuối gần với $0.619$ đo được. Phần chênh còn lại là do bốc mẫu.

![Khoảng cách tới đích của ba giải thuật](../assets/g3-cach-dich.svg)

*Trục dọc theo thang log. PPO tiến mãi về đích. DPO và GRPO dừng lại ở một khoảng cách, vì hai lý do khác nhau.*

Đừng đọc bảng này thành "PPO tốt nhất". Ở đây critic chỉ có 13 con số và học được chính xác, điều không xảy ra với LLM. Còn "đích" là nghiệm của **một** cách đặt bài toán. GRPO chỉ đang giải một bài toán hơi khác.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Ba giải thuật dùng chung một hàm cập nhật. Khác nhau ở cách lấy mẫu và cách tính trọng số.
    2. Có nghiệm chính xác trên bài toán nhỏ thì tìm lỗi dễ hơn nhiều. Nên làm bước này trước khi chạy trên LLM.
    3. Dừng ở chỗ khác không có nghĩa là code sai. Phải biết giải thuật của mình **đáng lẽ** dừng ở đâu.

## 7. Thí nghiệm tiếp theo

1. **(Cơ bản)** Giảm số cặp so sánh của DPO xuống 1000, rồi 100. Khoảng cách tới đích thay đổi ra sao? Vì sao với 100 cặp thì $F$ còn thấp hơn cả bản gốc?

    ??? success "Lời giải"
        Seed 0: cách đích $0.0855$ với 1000 cặp, $1.19$ với 100 cặp, và $F=-0.140$, thấp hơn $0.233$ của bản gốc.

        Với 100 cặp trên 27 câu, nhiều câu chỉ được so vài lần, và có câu thắng hay thua mọi lần. DPO đuổi theo các đích ở xa vô tận đó (bài E3), nên KL lên tới $1.49$ mà tỉ lệ đúng chỉ $0.60$. Dừng sớm hoặc dùng IPO sẽ đỡ hơn.

2. **(Cơ bản)** Bật `chia_std=True` cho GRPO. Tỉ lệ đúng và KL thay đổi thế nào? Muốn so công bằng với bản không chia thì phải chỉnh gì?

    ??? success "Lời giải"
        Đúng $0.822$, KL $0.813$, $F=0.415$. Chia cho độ lệch chuẩn (không quá $0.5$) làm advantage to lên ít nhất 2 lần, nên khoản phạt nhẹ đi tương đối, và mô hình đi xa hơn.

        Tỉ lệ đúng cao hơn, nhưng $F$ thấp hơn: đó là $F$ tính với $\beta=0.5$, mà bản này đang tối ưu theo một mức phạt nhẹ hơn. Muốn so công bằng thì chỉnh $\beta$ sao cho hai bản có cùng KL, rồi so tỉ lệ đúng.

3. **(Trung bình)** Đặt `BETA = 0` rồi chạy GRPO với vài seed khác nhau. Khi đó $\pi^*$ không tính được nữa vì phải chia cho 0, nên bỏ qua `bao_cao` và in thẳng `xac_suat(grpo(z_ref, seed=0))[DIEM > 0].round(3)`. Trong 7 câu đúng, mô hình còn viết những câu nào? So với bài F5.

    ??? success "Lời giải"
        Tỉ lệ đúng trên $0.99$, nhưng mỗi lần chạy mô hình dồn gần hết vào **một** câu, và câu nào thì tùy seed: 231 ở seed 0, 222 ở seed 1, 123 ở seed 2, 222 ở seed 3, với xác suất từ $0.93$ tới $0.99$. Đây là đáp án câu dự đoán thứ hai: gần như chỉ **một** câu.

        Entropy giảm từ $3.09$ xuống còn $0.08$ tới $0.30$. Hai chuyện cộng lại. Câu đúng nào đang được viết nhiều hơn thì được đẩy nhiều hơn, nên ngay cả khi tính trung bình chính xác, xác suất vẫn dồn dần về một câu (F5, mục 2). Việc bốc mẫu thêm may rủi vào, nên mỗi seed dồn về một câu khác nhau (F5, mục 6). Với $\beta=0.5$ thì khác: ở đích $\pi^*$, bảy câu đúng giữ nguyên tỉ lệ giữa chúng như trong bản gốc.

4. **(Khó)** Viết thêm on-policy distillation, với thầy là $\pi^*$. Trọng số mỗi token là $\ln\frac{\pi^*(y_t\mid\dots)}{\pi(y_t\mid\dots)}$, cộng tới cuối câu. Muốn vậy phải tính xác suất từng token của thầy từ 27 xác suất cả câu. Nó có tới đích nhanh hơn PPO không?

    ??? success "Lời giải"
        Xác suất từng token của thầy: cộng $\pi^*$ qua mọi câu có cùng phần đầu, rồi chia. Chẳng hạn $\pi^*(y_1=a)=\sum_{y:\,y_1=a}\pi^*(y)$, và $\pi^*(y_2=b\mid y_1=a)$ là tổng qua các câu bắt đầu bằng $ab$, chia cho tổng đó.

        Theo Mệnh đề F6.2, hướng đi trung bình giống RL có phạt KL chia cho $\beta$. Với $\beta=0.5$ thì bước đi dài gấp đôi, nên ở cùng learning rate nó nhanh hơn. Chạy thử với 64 câu mỗi bước, learning rate $0.5$, cả hai chỉ đi một lượt mỗi batch (`luot=1`): sau 50 bước, distillation cách đích $0.045$, PPO còn cách $0.137$.

        Nhưng tăng learning rate của PPO lên $1.0$ thì PPO cũng còn $0.045$. Vậy nhanh hơn ở đây chỉ là do bước dài gấp đôi. Cái được thật là không cần critic. Đổi lại, phải có sẵn $\pi^*$, thứ mà ngoài đời không ai đưa cho ta.

## 8. Học tiếp gì

Bạn đã đi hết 35 bài. Ba hướng tự nhiên từ đây:

- **Đọc bài báo gốc.** Danh sách ở mục 9 của [đề cương](../de-cuong.md). Dùng ba câu hỏi ở bài G1, và [phụ lục](../phu-luc.md) để tra ký hiệu.
- **Chạy trên một LLM nhỏ thật**, bằng một thư viện có sẵn như TRL hoặc verl. Bắt đầu với bài toán chấm được bằng máy, và bật các con số theo dõi ở bài F5 và G2.
- **Quay lại phần đọc lần hai** của những bài bạn đã bỏ qua. Lần này các chứng minh sẽ dễ hơn nhiều.

Thử làm lại câu hỏi của bài 0: hỏi mô hình thủ đô của Úc, và sửa nó để nói Canberra nhiều hơn. Giờ bạn có ít nhất sáu cách, và biết mỗi cách trả giá ở đâu.
