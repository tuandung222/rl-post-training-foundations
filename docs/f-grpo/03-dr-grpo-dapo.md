# F3. Các chỗ lệch của GRPO: Dr. GRPO và DAPO

!!! abstract "Học xong bài này"
    - Chỉ ra được hai phép chia trong GRPO làm mô hình học lệch khỏi mục tiêu "trả lời đúng nhiều hơn", và lệch về phía nào.
    - Biết Dr. GRPO và DAPO sửa mỗi chỗ ra sao.
    - Đọc được một bảng thí nghiệm thêm dần từng thành phần mà không kết luận quá tay.

    **Cần biết trước:** [bài F2](02-grpo.md). Mục 6 và 7 dùng thêm [bài D1](../d-rl-cho-llm/01-llm-la-policy.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 và 7 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Hai câu trả lời cùng **sai**, một câu dài 10 token, một câu dài 100 token. GRPO chia lực đẩy cho số token. Câu nào bị phạt mạnh hơn trên mỗi token? Học lâu thì câu sai sẽ dài ra hay ngắn đi?
    2. Câu hỏi A mô hình đúng 50%, câu hỏi B đúng 99%. Có một bước đi làm A tăng 1 điểm phần trăm, nhưng B giảm 0.4 điểm phần trăm. Tính theo tỉ lệ đúng trung bình thì nên đi. GRPO với nhóm 64 câu có đi không?

## 1. Hai phép chia không có trong policy gradient

Theo bài C1, muốn tăng điểm trung bình thì nhân điểm với $\nabla\log\pi$ của **cả câu**, tức tổng qua mọi token. GRPO làm thêm hai phép chia:

$$
\underbrace{\frac1{|y_i|}}_{\text{chia cho độ dài}}\sum_{t}\;\frac{r_i-\bar r}{\underbrace{\operatorname{std}(r_1,\dots,r_G)}_{\text{chia cho độ lệch chuẩn}}}\;\nabla_\theta\log\pi_\theta(y_{i,t}\mid\dots) .
$$

Trừ $\bar r$ thì bài F2 đã chứng minh là vô hại. Còn một hệ số chung cho **mọi** câu trả lời của **mọi** câu hỏi cũng vô hại, vì nó chỉ như đổi learning rate. Hai phép chia trên thì khác nhau giữa các câu trả lời, và giữa các câu hỏi. Vì vậy chúng đổi luôn thứ đang được tối ưu.

Liu và cộng sự (2025) phân tích hai chỗ này trong bài báo về **Dr. GRPO**.

## 2. Chia cho độ dài

Trong một nhóm có câu đúng câu sai, giả sử câu sai có advantage $-0.58$ và câu đúng có $1.73$ như ở bài F2. Lực đẩy lên **mỗi token** là:

| | Câu 10 token | Câu 100 token |
|---|---:|---:|
| Sai | $-0.058$ | $-0.0058$ |
| Đúng | $+0.173$ | $+0.017$ |

Đọc dòng "sai": câu sai ngắn bị phạt nặng gấp 10 lần trên mỗi token. Với mô hình, sai thì nên sai **dài** để đỡ bị phạt. Đọc dòng "đúng": câu đúng ngắn được thưởng gấp 10 lần trên mỗi token, nên câu đúng thì được khuyến khích **ngắn**.

Chuyện này đổi luôn cách mô hình chọn hướng. Giả sử token đầu tiên chọn một trong ba hướng: **đúng** (xác suất 0.25, dài 40 token), **sai ngắn** (0.375, dài 10 token), **sai dài** (0.375, dài 100 token). Advantage là $1.73$ cho hướng đúng, $-0.58$ cho hai hướng sai. Hai hướng sai có điểm như nhau, nên đáng lẽ phải bị đẩy xuống như nhau:

| Thay đổi trung bình của logit | Đúng | Sai ngắn | Sai dài |
|---|---:|---:|---:|
| Chia cho một hằng số, ở đây là 40 | $+0.011$ | $-0.005$ | $-0.005$ |
| Chia cho độ dài | $+0.014$ | $-0.017$ | $\mathbf{+0.003}$ |

Khi chia cho độ dài, hướng sai dài không những không bị đẩy xuống mà còn được đẩy **lên**: hướng sai ngắn bị phạt nặng quá, phần xác suất nó nhả ra rơi một ít vào hướng sai dài. Đáp án câu dự đoán đầu: câu **ngắn** bị phạt mạnh hơn, và câu sai sẽ **dài ra**.

!!! theorem "Mệnh đề F3.1 (chia cho độ dài tạo ra thiên vị)"
    Token đầu tiên chọn một trong các hướng $k$, mỗi hướng có một logit riêng, xác suất $\pi_k$, độ dài câu $T_k$ và advantage $a_k$. Khi chia cho độ dài, logit $k$ thay đổi trung bình là

    $$
    \Delta_k=\pi_k\Big(\frac{a_k}{T_k}-m\Big),\qquad m=\sum_j\pi_j\frac{a_j}{T_j} .
    $$

    Vì vậy, với hai hướng $k$, $l$ có **cùng** advantage $a$:

    $$
    \frac{\Delta_k}{\pi_k}-\frac{\Delta_l}{\pi_l}=a\Big(\frac1{T_k}-\frac1{T_l}\Big) .
    $$

    Không chia thì hiệu này bằng 0. Khi $a<0$, hướng dài hơn được lợi. Khi $a>0$ thì ngược lại.

??? proof "Chứng minh"
    Bốc trúng hướng $j$ thì logit $k$ nhận trọng số $\frac{a_j}{T_j}$ nhân với $\mathbf 1[j=k]-\pi_k$ (Định lý A2.1). Trung bình là $\sum_j\pi_j\frac{a_j}{T_j}(\mathbf 1[j=k]-\pi_k)=\pi_k\frac{a_k}{T_k}-\pi_k\,m$.

    Chia cho $\pi_k$ rồi trừ hai hướng, $m$ triệt tiêu. Không chia thì $\frac{a_k}{T_k}$ thay bằng $a_k$, và hiệu là $a-a=0$. $\blacksquare$

Đây là một trong các lý do **câu sai** dài dần khi huấn luyện bằng GRPO. Với câu đúng thì phép chia này kéo theo chiều ngược lại. Nó cũng không phải lý do duy nhất khiến câu trả lời dài ra: suy nghĩ dài hơn có khi thật sự giúp trả lời đúng.

**Cách sửa.** Dr. GRPO bỏ hẳn $\frac1{|y_i|}$, thay bằng một **hằng số** chung. DAPO cộng mọi token của cả nhóm rồi chia cho **tổng số token** (nhiều bản code làm vậy trên cả batch). Càng gộp nhiều câu thì tổng này càng ít phụ thuộc một câu cụ thể, nên phần lệch nhỏ dần. Trong ví dụ trên, hai hướng sai chênh nhau $0.019$ khi chia từng câu. Gộp 16 câu thì chỉ còn chênh $0.0005$.

## 3. Chia cho độ lệch chuẩn

Với điểm 0 và 1, độ lệch chuẩn của nhóm phụ thuộc câu hỏi khó hay dễ. Câu hỏi đúng 50% thì điểm phân tán, độ lệch chuẩn lớn. Câu hỏi đúng 1% hay 99% thì điểm gần như giống nhau, độ lệch chuẩn nhỏ. Chia cho số nhỏ là phóng to.

Hướng đi của từng câu hỏi vẫn đúng, chỉ độ dài bị nhân lên. Bảng dưới là hệ số nhân, so với policy gradient:

| Tỉ lệ đúng $p$ | $G=4$ | $G=16$ | $G=64$ |
|---:|---:|---:|---:|
| 0.5 | 1.62 | 1.93 | 1.98 |
| 0.1 hoặc 0.9 | 1.69 | 2.85 | 3.25 |
| 0.01 hoặc 0.99 | 1.73 | 3.73 | 6.74 |

Với $G=4$ thì cột gần như phẳng, coi như một hệ số chung. Với $G=64$, câu hỏi rất khó và câu hỏi rất dễ nặng gấp 3.4 lần câu hỏi vừa sức.

Trả lời câu dự đoán thứ hai, với $G=64$:

- Tỉ lệ đúng trung bình: A được $+1$, B mất $-0.4$. Tổng $+0.6$, nên đi.
- GRPO: $1.984\times1-6.736\times0.4=-0.71$. **Không đi**, thậm chí đi ngược lại.

Với nhóm 16 câu thì tổng là $1.93-3.73\times0.4=+0.44$, vẫn đi. Nhóm càng lớn, chỗ lệch này càng rõ.

!!! theorem "Định lý F3.2 (hệ số do phép chia cho độ lệch chuẩn)"
    Điểm là 0 hoặc 1, câu hỏi có tỉ lệ đúng $p$ với $0<p<1$, nhóm $G\ge2$ câu sinh độc lập. Gọi $s$ là độ lệch chuẩn của nhóm (chia cho $G$), và coi advantage bằng 0 khi $s=0$. Khi đó

    $$
    \mathbb E\Big[\frac1G\sum_i\frac{r_i-\bar r}s\,\nabla_\theta\log\pi_\theta(y_i)\Big]=\underbrace{\frac{\mathbb E[s]}{p(1-p)}}_{c_G(p)}\;\nabla_\theta p .
    $$

    Hệ số này không vượt quá $\sqrt{G-1}$, và tiến tới $\frac1{\sqrt{p(1-p)}}$ khi $G$ lớn dần.

??? proof "Chứng minh"
    Gọi $g=\nabla_\theta\log\pi_\theta(y)$. Vì $\nabla_\theta p=\mathbb E[r\,g]=p\,\mathbb E[g\mid\text{đúng}]$ và $\mathbb E[g]=0$ nên

    $$
    \mathbb E[g\mid\text{đúng}]=\frac{\nabla_\theta p}p,\qquad\mathbb E[g\mid\text{sai}]=-\frac{\nabla_\theta p}{1-p} .
    $$

    Xét các nhóm có đúng $k$ câu đúng, $0<k<G$, và đặt $q=\frac kG$. Khi đó $\bar r=q$ và $s=\sqrt{q(1-q)}$. Biết nhóm có $k$ câu đúng thì mỗi câu đúng vẫn là một mẫu từ các câu đúng, tương tự với câu sai. Vậy trung bình là

    $$
    q\cdot\frac{1-q}s\cdot\frac{\nabla_\theta p}p+(1-q)\cdot\frac{-q}s\cdot\Big(-\frac{\nabla_\theta p}{1-p}\Big)=\frac{q(1-q)}s\Big(\frac1p+\frac1{1-p}\Big)\nabla_\theta p=\frac{s}{p(1-p)}\nabla_\theta p .
    $$

    Lấy trung bình theo $k$ thì được công thức. Với $k=0$ hoặc $k=G$, cả hai vế bằng 0.

    **Chặn trên.** Khi $0<k<G$, $q(1-q)\ge\frac{G-1}{G^2}$ nên $s\ge\frac{\sqrt{G-1}}G$, suy ra $s=\frac{s^2}s\le\frac G{\sqrt{G-1}}s^2$. Mà $\mathbb E[s^2]=\frac{G-1}Gp(1-p)$. Vậy $\mathbb E[s]\le\sqrt{G-1}\;p(1-p)$.

    **Giới hạn.** $G$ lớn thì $q$ tiến tới $p$, nên $\mathbb E[s]$ tiến tới $\sqrt{p(1-p)}$. $\blacksquare$

![Hệ số nhân theo tỉ lệ đúng](../assets/f3-he-so.svg)

*Policy gradient đúng nghĩa là một đường nằm ngang. Nhóm càng lớn, GRPO càng ưu tiên câu hỏi quá khó và quá dễ.*

**Cách sửa.** Dr. GRPO bỏ luôn phép chia này: advantage chỉ là $r_i-\bar r$. DAPO thì vẫn giữ. Phép chia có mặt lợi: nó làm thang điểm hết quan trọng, và câu hỏi khó có tiếng nói lớn hơn. Với điểm 0 và 1 thì thang điểm đã cố định sẵn, nên bỏ đi cũng không mất gì nhiều.

## 4. DAPO sửa thêm gì

DAPO (Yu và cộng sự, 2025) sửa GRPO ở vài chỗ cho việc học suy luận dài. Ngoài cách chia token ở mục 2:

**Nới giới hạn trên của phép clip.** GRPO dùng cùng một $\varepsilon=0.2$ cho cả hai phía. Hãy xem nó nghĩa là gì với một token hiếm và một token phổ biến:

| Token | Xác suất cũ | Hết được đẩy lên khi tới | Hết bị đẩy xuống khi tới |
|---|---:|---:|---:|
| hiếm | 0.01 | 0.012 | 0.008 |
| phổ biến | 0.9 | 1.08, tức không bao giờ | 0.72 |

Token càng **hiếm** thì giới hạn trên càng chặt, còn token trên $0.83$ thì không bị kìm. Mà token hiếm xuất hiện trong câu đúng có thể là một hướng đi mới, đáng được thử nhiều hơn. DAPO nới riêng phía trên lên $0.28$, giữ phía dưới ở $0.2$. Khác biệt có vẻ nhỏ, nhưng dồn qua 10 batch, nếu batch nào cũng đẩy tới giới hạn, thì là $1.2^{10}=6$ lần so với $1.28^{10}=12$ lần.

**Bỏ câu hỏi không dạy được gì.** Nhóm cùng đúng hoặc cùng sai có advantage bằng 0 (bài F1). DAPO sinh thêm câu trả lời cho câu hỏi khác, tới khi batch đầy những nhóm có cả đúng lẫn sai.

**Xử lý câu quá dài.** Câu trả lời chạm giới hạn độ dài sẽ bị cắt cụt và chấm là sai, dù có thể đang đi đúng hướng. Họ thử hai cách. *Lọc*: câu bị cắt cụt thì không tính vào loss. *Phạt nhẹ*: thay vì phạt đột ngột ở giới hạn, trừ điểm tăng dần khi câu gần tới đó.

**Bỏ khoản phạt KL**, vì với suy luận dài, mô hình tốt thường phải khác xa bản gốc.

## 5. Dùng ngay: đọc bảng thí nghiệm của DAPO

Họ thêm từng thành phần một, đo tỉ lệ đúng trên AIME 2024:

| Thêm vào | Tỉ lệ đúng (%) |
|---|---:|
| GRPO ban đầu | 30 |
| + lọc câu quá dài | 36 |
| + nới giới hạn trên của clip | 38 |
| + phạt nhẹ khi quá dài | 41 |
| + chia theo tổng số token | 42 |
| + bỏ câu hỏi không dạy được gì | 50 |

Ba điều nên nhớ khi đọc bảng kiểu này:

- **Thứ tự thêm vào có ảnh hưởng.** Dòng cuối tăng 8 điểm khi các thứ khác đã có sẵn. Thêm nó đầu tiên thì có thể ra con số khác.
- **AIME có 30 câu hỏi.** Mỗi câu là 3.3 điểm phần trăm. Chênh lệch 1 hay 2 điểm là rất nhỏ, dù mỗi câu được hỏi nhiều lần.
- **Lý do đúng không có nghĩa là tác dụng lớn.** Chia theo tổng số token sửa một chỗ lệch có thật, nhưng ở bảng này chỉ được 1 điểm.

Nên chọn gì khi tự làm? Nếu mỗi câu hỏi có thang điểm giống nhau, bắt đầu từ bản đơn giản nhất: trừ trung bình nhóm, không chia độ lệch chuẩn, chia cho một hằng số. Rồi thêm từng thứ khi thấy đúng triệu chứng của nó.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Hệ số nào **khác nhau** giữa các câu trả lời hay câu hỏi thì đổi luôn thứ đang được tối ưu.
    2. Chia cho độ dài: câu sai được khuyến khích dài ra, câu đúng được khuyến khích ngắn lại.
    3. Chia cho độ lệch chuẩn: câu hỏi quá khó và quá dễ nặng hơn câu hỏi vừa sức, nhất là khi nhóm lớn.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [F4](04-gspo.md): tính tỉ số xác suất theo từng token hay theo cả câu.

---

## 6. Khi chia độ lệch chuẩn, đang tối ưu cái gì

*Đọc thêm.*

GRPO có phép chia này không tối đa hóa tỉ lệ đúng trung bình. Vậy nó tối đa hóa cái gì? Với nhóm rất lớn, hướng đi cho một câu hỏi là $\frac{\nabla p}{\sqrt{p(1-p)}}$. Đó là đạo hàm của

$$
\varphi(p)=2\arcsin\sqrt p,\qquad\varphi'(p)=\frac1{\sqrt{p(1-p)}} .
$$

Vậy GRPO đang tăng **trung bình của $\varphi(p)$** qua các câu hỏi:

| $p$ | 0 | 0.01 | 0.5 | 0.51 | 0.99 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| $\varphi(p)$ | 0 | 0.200 | 1.571 | 1.591 | 2.941 | 3.142 |

Đi từ 0 lên 1% được $0.2$, gấp 10 lần đi từ 50% lên 51%. Hàm này coi trọng hai đầu.

$\varphi$ luôn tăng theo $p$, nên nếu mỗi câu hỏi được học **độc lập**, đích cuối vẫn như nhau: đúng 100%. Khác biệt chỉ hiện ra khi các câu hỏi phải **giành nhau** tham số chung, như câu dự đoán thứ hai. Với LLM thì chúng luôn giành nhau.

Có thể ai đó thật sự muốn ưu tiên câu hỏi khó. Khi đó phép chia này là một lựa chọn, miễn là biết mình đang chọn.

## 7. Không chia thì có cái giá gì

*Đọc thêm, cần bài D1.*

Bỏ $\frac1{|y_i|}$ thì hướng trung bình đúng, nhưng dao động lớn hơn. Mệnh đề D1.3 nói rằng dao động của một câu trả lời cộng dồn theo số token. Trong batch có câu 100 token và câu 10 nghìn token, câu dài sẽ át hết các câu ngắn. Chia cho độ dài thì câu dài không còn át câu ngắn, nhưng hơi quá tay: lực đẩy tăng như $\sqrt T$ mà lại bị chia cho $T$, nên giờ câu 10 nghìn token nhẹ hơn câu 100 token 10 lần. Và còn phần lệch ở mục 2.

Đây lại là đánh đổi quen thuộc giữa chệch và dao động. Không có bên nào thắng trong mọi trường hợp. Câu trả lời dài xấp xỉ nhau thì hai cách gần như một.

## 8. Tự chạy thử

Đoạn code chạy tiếp ví dụ ba hướng ở mục 2, theo hướng trung bình, và xem trong các câu sai thì bao nhiêu phần là câu dài. Rồi tính lại bảng hệ số ở mục 3. Thử đổi độ dài câu sai thành 50 và 100.

```python
from math import comb, sqrt

import numpy as np

dai = np.array([40, 10, 100])  # đúng, sai ngắn, sai dài
r = np.array([1.0, 0.0, 0.0])
for cach, chia in (("chia cho độ dài", dai), ("chia cho hằng số", np.array([40, 40, 40]))):
    z = np.log([0.25, 0.375, 0.375])
    for buoc in range(201):
        pi = np.exp(z) / np.exp(z).sum()
        J = pi @ r
        if buoc in (0, 50, 200):
            print(f"{cach:17s} bước {buoc:3d}  đúng {J:.2f}", end="  ")
            print(f"trong các câu sai, câu dài chiếm {pi[2] / (1 - J):.2f}")
        a = (r - J) / sqrt(J * (1 - J))  # advantage của GRPO khi nhóm rất lớn
        z = z + pi * (a / chia - pi @ (a / chia))


def he_so(p, G):
    s = sum(comb(G, k) * p**k * (1 - p) ** (G - k) * sqrt(k * (G - k)) / G for k in range(G + 1))
    return s / (p * (1 - p))


for p in (0.5, 0.1, 0.01):
    print(p, [round(he_so(p, G), 2) for G in (4, 16, 64)])
```

## 9. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"GRPO bị sai nên không nên dùng."** Hai chỗ lệch là có thật, nhưng GRPO vẫn dạy được nhiều mô hình tốt. Biết chỗ lệch là để hiểu triệu chứng khi gặp.
    - **"Câu trả lời dài ra nghĩa là mô hình suy nghĩ kỹ hơn."** Một phần có thể chỉ do phép chia cho độ dài. Nên tách riêng độ dài của câu đúng và câu sai khi theo dõi.
    - **"Dr. GRPO là một giải thuật mới."** Nó là policy gradient với baseline của nhóm, tức gần như RLOO, đặt trong khung của PPO.

## 10. Bài tập

1. **(Cơ bản)** Một nhóm có câu đúng dài 200 token và câu đúng dài 1000 token, cùng advantage $1$. Tính lực đẩy lên mỗi token khi chia cho độ dài, và khi chia cho hằng số 1000.

    ??? success "Lời giải"
        Chia cho độ dài: $0.005$ và $0.001$. Chia cho 1000: $0.001$ ở cả hai câu.

        Cách sau cho câu dài tổng lực lớn gấp 5, vì có nhiều token hơn. Nhưng tại token rẽ nhánh giữa hai hướng, hai bên bằng nhau.

2. **(Cơ bản)** Với $G=16$, câu hỏi A có $p=0.5$, câu hỏi B có $p=0.99$. Một bước đi làm A tăng $1$ điểm phần trăm. B được phép giảm nhiều nhất bao nhiêu để tỉ lệ đúng trung bình còn tăng? Để GRPO còn chịu đi?

    ??? success "Lời giải"
        Tỉ lệ đúng trung bình: B giảm dưới $1$ điểm phần trăm.

        GRPO: $1.93\times1>3.73\times x$, nên $x<0.52$ điểm phần trăm.

3. **(Trung bình)** Với $G=2$, tính hệ số $c_2(p)$ ở Định lý F3.2. Có điều gì đặc biệt?

    ??? success "Lời giải"
        Nhóm có một đúng một sai với xác suất $2p(1-p)$, khi đó $s=0.5$. Ngoài ra $s=0$. Vậy $\mathbb E[s]=p(1-p)$ và $c_2(p)=1$ với mọi $p$.

        Nhóm 2 câu thì phép chia không gây lệch gì cả. Mọi nhóm dạy được đều có cùng một độ lệch chuẩn. Hệ số 1 cũng bằng đúng $\sqrt{G-1}$.

4. **(Khó)** Một người đề nghị: "chia cho độ dài gây lệch thì ta trừ điểm theo độ dài, $r'=r-\lambda T$, để bù lại". Xét hai hướng **sai** ở mục 2, dài 10 và 100, cùng $a=-0.58$, và vẫn chia cho độ dài. Coi advantage là $a-\lambda(T-55)$. Có $\lambda$ nào làm hết lệch không? Cách này có ổn không?

    ??? success "Lời giải"
        Cần trọng số hai hướng bằng nhau: $\frac{a+45\lambda}{10}=\frac{a-45\lambda}{100}$. Suy ra $100a+4500\lambda=10a-450\lambda$, nên $\lambda=-\frac{90a}{4950}=0.0105$.

        Có, nhưng $\lambda$ tỉ lệ với $a$. Với câu đúng, $a=1.73$, cần $\lambda=-0.031$, tức **thưởng** thêm cho câu dài. Một $\lambda$ chung không sửa được cả hai phía. Bỏ phép chia thì gọn hơn nhiều.
