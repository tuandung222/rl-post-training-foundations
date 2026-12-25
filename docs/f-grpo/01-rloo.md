# F1. Bỏ critic: RLOO

!!! abstract "Học xong bài này"
    - Biết cách tạo mức so sánh từ chính các câu trả lời, không cần nuôi thêm mạng nào.
    - Tính tay được advantage của RLOO cho một nhóm câu trả lời bất kỳ.
    - Chọn được số câu trả lời cho mỗi câu hỏi, và biết khi nào cả nhóm không dạy được gì.

    **Cần biết trước:** [bài C2](../c-policy-gradient/02-baseline-critic.md) và [bài D1](../d-rl-cho-llm/01-llm-la-policy.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Hỏi cùng một câu 4 lần, đúng 1 lần. Lấy điểm của mỗi câu trừ đi trung bình của ba câu kia. Câu đúng được mấy điểm, mỗi câu sai được mấy điểm?
    2. Bạn đủ tiền sinh 64 câu trả lời mỗi bước. Nên hỏi 32 câu hỏi, mỗi câu 2 lần, hay 4 câu hỏi, mỗi câu 16 lần?

## 1. Khi điểm chấm được bằng máy

Có những câu hỏi mà máy chấm được câu trả lời:

- Toán: so đáp số với đáp án.
- Lập trình: chạy thử, xem có qua hết test không.
- Định dạng: câu trả lời có đúng mẫu yêu cầu không.

Khi đó không cần **reward model**, tức một mạng được huấn luyện để chấm điểm thay người. Điểm là 1 hoặc 0, và chấm gần như miễn phí. Phần F nói về trường hợp này.

Còn **critic** thì sao? Ở bài C2, critic là một mạng đoán điểm trung bình, để biết câu trả lời này hơn hay kém mức thường. Với LLM, nó thường to ngang mô hình chính, tốn bộ nhớ ngang mô hình chính, và phải huấn luyện song song. Lúc đầu nó đoán sai, và nếu lấy số nó đoán thay cho kết quả thật thì đạo hàm bị lệch (bài C2, mục 6).

Bài C2 đã liệt kê một cách khác để có mức so sánh: *hỏi cùng một câu nhiều lần*. Bài này làm cách đó cho cẩn thận.

## 2. Lấy các câu còn lại làm mức so sánh

Hỏi *thủ đô của Úc* 4 lần, được: Sydney, Canberra, Sydney, Melbourne. Điểm là $0,\ 1,\ 0,\ 0$.

Với mỗi câu, lấy trung bình của **ba câu còn lại** làm mức so sánh:

| Câu trả lời | Điểm | Trung bình ba câu kia | Advantage |
|---|---:|---:|---:|
| Sydney | 0 | $\frac{1+0+0}3=0.33$ | $-0.33$ |
| Canberra | 1 | $\frac{0+0+0}3=0$ | $+1$ |
| Sydney | 0 | 0.33 | $-0.33$ |
| Melbourne | 0 | 0.33 | $-0.33$ |

Đáp án câu dự đoán đầu: **$+1$ và $-0.33$**. Cộng lại vừa đúng bằng 0: câu tốt được bao nhiêu thì các câu kém trả bấy nhiêu.

Cách này gọi là **RLOO** (REINFORCE leave-one-out: REINFORCE, mỗi lần để một câu ra ngoài). Hướng cập nhật cho một câu hỏi là

$$
\hat g=\frac1G\sum_{i=1}^G\Big(\underbrace{r_i}_{\text{điểm câu }i}-\underbrace{\frac1{G-1}\sum_{j\ne i}r_j}_{\text{trung bình các câu kia}}\Big)\nabla_\theta\log\pi_\theta(y_i),
$$

với $G$ là số câu trả lời trong nhóm. Mỗi câu làm hai việc cùng lúc: vừa là mẫu để học, vừa là mốc so sánh cho các câu khác. Không câu nào bị phí.

## 3. Vì sao phải để câu đang xét ra ngoài

Lấy luôn trung bình cả bốn câu thì đỡ phải tính nhiều lần. Sao không làm vậy?

Định lý C2.1 đòi mức so sánh phải được chốt **trước khi** thấy câu trả lời. Trung bình của cả nhóm có chứa điểm của chính câu đang xét, nên vi phạm điều kiện đó. Trung bình của ba câu kia thì không: bốn câu được bốc độc lập, và ba câu kia không biết gì về câu này.

!!! theorem "Định lý F1.1 (để một câu ra ngoài thì không chệch)"
    Cho một câu hỏi, và $G\ge2$ câu trả lời $y_1,\dots,y_G$ được sinh độc lập từ $\pi_\theta$, với điểm $r_i=r(y_i)$ hữu hạn. Khi đó

    $$
    \mathbb E[\hat g]=\nabla_\theta\,\mathbb E_{y\sim\pi_\theta}[r(y)] .
    $$

??? proof "Chứng minh"
    Xét số hạng thứ $i$, và đặt $b_i$ là trung bình điểm của các câu kia. $b_i$ chỉ phụ thuộc các $y_j$ với $j\ne i$, nên độc lập với $y_i$. Vậy

    $$
    \mathbb E\big[b_i\,\nabla_\theta\log\pi_\theta(y_i)\big]=\mathbb E[b_i]\;\underbrace{\mathbb E\big[\nabla_\theta\log\pi_\theta(y_i)\big]}_{0,\text{ Định lý A2.2}}=0 .
    $$

    Còn lại $\mathbb E[r_i\nabla_\theta\log\pi_\theta(y_i)]$, đúng là policy gradient (Định lý C1.1). Trung bình của $G$ số hạng như nhau thì vẫn là nó. $\blacksquare$

Còn nếu lỡ dùng trung bình cả nhóm thì sai bao nhiêu? Câu trả lời khá bất ngờ, và nó chính là GRPO. Bài F2 tính chuyện đó.

## 4. Bớt dao động được bao nhiêu

Trừ mức so sánh là để bớt dao động. Đo trên ba đáp án, với bốn câu trả lời mỗi lần. Các con số là tổng phương sai của hướng cập nhật theo ba logit:

| Cách | Thang 0 và 1 | Thang 10 và 11 |
|---|---:|---:|
| Không trừ gì | 0.041 | 16.7 |
| RLOO | 0.037 | 0.037 |
| Trừ đúng điểm trung bình $J$ | 0.020 | 0.020 |

Cột bên phải cho thấy lợi ích chính: cộng thêm 10 điểm cho mọi câu thì RLOO **không hề hấn gì**, vì hiệu giữa các câu không đổi. Cột bên trái thì khiêm tốn hơn. Với điểm 0 và 1 vốn đã nhỏ, RLOO chỉ hơn một chút so với không trừ.

RLOO kém hơn việc trừ đúng $J$, vì trung bình của ba câu chỉ là **ước lượng** của $J$, và ước lượng đó cũng dao động. Cái giá phải trả tính được chính xác:

!!! theorem "Định lý F1.2 (cái giá của việc ước lượng mức so sánh)"
    Gọi $\operatorname{Var}$ là tổng phương sai theo mọi tham số, $J=\mathbb E[r]$, và $\hat g_J$ là hướng cập nhật khi trừ đúng $J$ thay cho trung bình các câu kia. Với các giả thiết của Định lý F1.1:

    $$
    \operatorname{Var}(\hat g)=\underbrace{\operatorname{Var}(\hat g_J)}_{\text{giảm như }1/G}+\underbrace{\frac{\operatorname{Var}(r)\;\mathbb E\|\nabla_\theta\log\pi_\theta(y)\|^2+\|\nabla_\theta J\|^2}{G(G-1)}}_{\text{cái giá, giảm như }1/G^2} .
    $$

??? proof "Chứng minh"
    Đặt $\delta_i=r_i-J$ và $g_i=\nabla_\theta\log\pi_\theta(y_i)$. Cả hai có trung bình bằng 0. Vì $r_i-b_i=\delta_i-\frac1{G-1}\sum_{j\ne i}\delta_j$ nên

    $$
    \hat g=\underbrace{\frac1G\sum_i\delta_ig_i}_{\hat g_J}-\underbrace{\frac1{G(G-1)}\sum_{i\ne j}\delta_jg_i}_{R} .
    $$

    **$\hat g_J$ và $R$ không tương quan.** Trung bình của $\delta_kg_k\cdot\delta_jg_i$ với $i\ne j$: nếu $k\ne j$ thì $\delta_j$ đứng riêng và có trung bình 0. Nếu $k=j$ thì $g_i$ đứng riêng và có trung bình 0. Vậy phương sai của $\hat g$ là tổng hai phương sai.

    **Phương sai của $R$.** $R$ có trung bình 0. Trong $\mathbb E\|\sum_{i\ne j}\delta_jg_i\|^2$, chỉ hai loại tích khác 0:

    - Cặp $(i,j)$ với chính nó: $\mathbb E[\delta_j^2]\,\mathbb E\|g_i\|^2=\operatorname{Var}(r)\,\mathbb E\|g\|^2$.
    - Cặp $(i,j)$ với cặp đảo $(j,i)$: $\mathbb E[\delta_jg_i\cdot\delta_ig_j]=\mathbb E[\delta_ig_i]\cdot\mathbb E[\delta_jg_j]=\|\nabla_\theta J\|^2$.

    Mỗi loại có $G(G-1)$ tích. Chia cho $G^2(G-1)^2$ là xong. $\blacksquare$

Thay số cho $G=4$: $\operatorname{Var}(r)=0.21$, trung bình $\|\nabla\log\pi\|^2$ là $0.62$, và $\|\nabla J\|^2=0.0702$. Cái giá là $\frac{0.1302+0.0702}{12}=0.0167$. Cộng với $0.0198$ được $0.0365$, đúng con số trong bảng.

![Phương sai theo số câu trong nhóm](../assets/f1-phuong-sai.svg)

*Thang điểm 0 và 1. Phương sai đã nhân với số câu trong nhóm, để so cho cùng một lượng câu trả lời. Nhóm càng lớn, RLOO càng gần với việc biết đúng điểm trung bình. Với nhóm 2 hoặc 3 câu, nó còn tệ hơn không trừ gì.*

## 5. Dùng ngay: mỗi câu hỏi mấy câu trả lời

**Đủ lớn để có cả câu đúng lẫn câu sai.** Nếu cả nhóm cùng đúng hoặc cùng sai thì mọi hiệu bằng 0, và câu hỏi đó không dạy gì:

| Số câu đúng trong 4 câu | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Advantage của câu đúng | | $+1$ | $+0.67$ | $+0.33$ | 0 |
| Advantage của câu sai | 0 | $-0.33$ | $-0.67$ | $-1$ | |

Xác suất để nhóm có cả hai loại là $1-p^G-(1-p)^G$, với $p$ là xác suất trả lời đúng:

| $p$ | $G=4$ | $G=8$ | $G=16$ | $G=64$ |
|---:|---:|---:|---:|---:|
| 0.5 | 0.88 | 0.99 | 1.00 | 1.00 |
| 0.1 | 0.34 | 0.57 | 0.81 | 1.00 |
| 0.01 | 0.04 | 0.08 | 0.15 | 0.47 |

Câu hỏi càng khó thì càng cần nhóm lớn. Còn câu hỏi mà mô hình chưa bao giờ trả lời đúng thì nhóm lớn tới đâu cũng vô ích.

**Nhưng tổng số câu trả lời có hạn.** Cùng 64 câu trả lời, chia thế nào thì ít dao động nhất? Tính cho trường hợp mọi câu hỏi đều giống câu về nước Úc:

| Cách chia | 32 câu hỏi × 2 | 16 × 4 | 8 × 8 | 4 × 16 | 1 × 64 |
|---|---:|---:|---:|---:|---:|
| Phương sai | 0.0044 | 0.0023 | 0.0017 | 0.0014 | 0.0013 |

Từ 2 lên 8 thì được lợi nhiều, sau đó gần như không thêm gì. Nhưng bảng này coi mọi câu hỏi giống hệt nhau, nên chưa tính phần dao động do **bốc trúng câu hỏi nào** (Định lý A3.2). Phần đó tăng khi số câu hỏi giảm. Giả sử ngược lại: mỗi câu hỏi đẩy mô hình theo một hướng chẳng liên quan gì tới nhau, mạnh như câu về nước Úc. Khi đó thứ tự đảo lại:

| Cách chia | 32 câu hỏi × 2 | 16 × 4 | 8 × 8 | 4 × 16 |
|---|---:|---:|---:|---:|
| Phương sai | 0.0066 | 0.0067 | 0.0105 | 0.0190 |

Vậy đáp án câu dự đoán thứ hai: **tùy các câu hỏi giống nhau tới đâu**. Cùng một dạng bài thì nghiêng về nhóm lớn, khác hẳn nhau thì nghiêng về nhiều câu hỏi. Trong thực tế người ta hay chọn 8 tới 16 câu trả lời mỗi câu hỏi, và tăng thêm khi câu hỏi rất khó, vì nhóm nhỏ hiếm khi có câu đúng.

**Bỏ được bao nhiêu thứ của PPO?** Ahmadian và cộng sự (2024) làm thí nghiệm này cho RLHF (RL với điểm do một mạng học từ đánh giá của con người), với $G=2$ và $G=4$. Lập luận của họ: mô hình đã được huấn luyện sẵn, nên đi từng bước nhỏ và ít khi lệch xa. Trong các lần chạy của họ, phép clip của PPO chỉ thật sự cắt dưới 5% số lần. Họ bỏ critic, bỏ GAE, bỏ clip, và RLOO cho kết quả tốt hơn PPO.

Kết quả đó không có nghĩa là critic luôn thừa. Critic chấm được cho **từng token**, còn RLOO chấm cả câu một điểm: trong câu "41" cho phép tính $17+25$, token "4" bị phạt oan cùng với "1" (bài C2). Câu trả lời càng dài thì phần oan này càng nhiều.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Hỏi cùng một câu nhiều lần thì các câu trả lời làm mức so sánh cho nhau, không cần critic.
    2. Để câu đang xét ra ngoài thì mức so sánh không phụ thuộc nó, nên đạo hàm không chệch.
    3. Cả nhóm cùng đúng hoặc cùng sai thì không học được gì. Câu hỏi khó cần nhóm lớn hơn.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [F2](02-grpo.md): lấy trung bình cả nhóm, và thêm phép clip của PPO.

---

## 6. RLOO là so từng cặp

*Nối với phần E, và dùng lại ở bài G1.*

Trong nhóm bốn câu ở mục 2, viết ra mọi cặp có điểm khác nhau: Canberra với Sydney thứ nhất, với Sydney thứ hai, với Melbourne. Với mỗi cặp, đẩy câu hơn lên và câu kém xuống. Cộng lại, Canberra được đẩy lên 3 lần, mỗi câu kia bị đẩy xuống 1 lần. Chia cho 3 thì được $+1$ và $-0.33$, đúng bảng của RLOO.

!!! theorem "Mệnh đề F1.3 (RLOO viết theo từng cặp)"
    Với mọi nhóm $G\ge2$ câu trả lời:

    $$
    \hat g=\frac1{G(G-1)}\sum_{i<j}(r_i-r_j)\Big(\nabla_\theta\log\pi_\theta(y_i)-\nabla_\theta\log\pi_\theta(y_j)\Big) .
    $$

??? proof "Chứng minh"
    Gọi $g_i=\nabla_\theta\log\pi_\theta(y_i)$. Trong tổng ở vế phải, $g_i$ có mặt ở mọi cặp chứa $i$, luôn với hệ số $r_i-r_j$ (nếu $i$ đứng sau thì cả hai hiệu cùng đổi dấu). Vậy hệ số của $g_i$ là

    $$
    \sum_{j\ne i}(r_i-r_j)=(G-1)r_i-\sum_{j\ne i}r_j=(G-1)\Big(r_i-\frac1{G-1}\sum_{j\ne i}r_j\Big) .
    $$

    Chia cho $G(G-1)$ thì được đúng $\hat g$. $\blacksquare$

Có $\frac{G(G-1)}2$ cặp, nên vế phải là một nửa của trung bình qua mọi cặp. Mỗi số hạng có dạng *câu hơn trừ câu kém*, giống đạo hàm của DPO ở bài E2. Khác nhau ở trọng số: RLOO nhân với hiệu điểm $r_i-r_j$, DPO nhân với $\beta(1-\hat p)$. Và một bên dùng câu vừa sinh ra, một bên dùng dữ liệu có sẵn.

## 7. Tự chạy thử

Đoạn code ước lượng phương sai trong bảng ở mục 4 bằng cách lặp lại 100 nghìn lần. Thử đổi `G` thành `2` rồi `16`, và đổi `cong` thành `0`.

```python
import numpy as np

rng = np.random.default_rng(0)
pi, dung = np.array([0.5, 0.3, 0.2]), np.array([0.0, 1.0, 0.0])
G, cong, lan = 4, 10.0, 100_000
diem = dung + cong

y = rng.choice(3, size=(lan, G), p=pi)
r = diem[y]
nabla = np.eye(3)[y] - pi  # đạo hàm của log pi theo ba logit
kia = (r.sum(axis=1, keepdims=True) - r) / (G - 1)
cach = {"không trừ gì": r, "RLOO": r - kia, "trừ đúng J": r - pi @ diem}
for ten, w in cach.items():
    huong = (w[..., None] * nabla).mean(axis=1)
    print(f"{ten:13s} trung bình", huong.mean(axis=0).round(2), end="   ")
    print("tổng phương sai", huong.var(axis=0).sum().round(3))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"RLOO luôn ít dao động hơn REINFORCE."** Không phải lúc nào cũng vậy. Với nhóm 2 câu và điểm 0, 1 ở ví dụ trên, phương sai của nó cao hơn ($0.140$ so với $0.082$).
    - **"Cả 4 câu đều sai thì mô hình bị phạt."** Mọi advantage bằng 0, nên không có gì xảy ra. Mô hình không biết mình đang tệ, nó chỉ biết câu nào hơn câu nào.
    - **"Nhóm càng lớn càng tốt."** Tổng số câu trả lời có hạn. Nhóm lớn hơn thì ít câu hỏi hơn.

## 9. Bài tập

1. **(Cơ bản)** Năm câu trả lời được chấm $1,\ 0,\ 1,\ 1,\ 0$. Tính advantage của RLOO cho từng câu.

    ??? success "Lời giải"
        Câu đúng: bốn câu kia có hai câu đúng, trung bình $0.5$, advantage $+0.5$. Câu sai: bốn câu kia có ba câu đúng, trung bình $0.75$, advantage $-0.75$.

        Tổng: $3\times0.5-2\times0.75=0$.

2. **(Cơ bản)** Bốn câu trả lời, có hai câu đúng, là một nhóm. Người viết code nhân nhầm mọi điểm với 5 rồi cộng thêm 2. Advantage đổi thế nào? Muốn huấn luyện ra kết quả y như cũ thì chỉnh gì?

    ??? success "Lời giải"
        Điểm thành 7 và 2. Hiệu giữa các câu gấp 5 lần, số 2 triệt tiêu. Advantage thành $\pm3.33$ thay vì $\pm0.67$.

        Hướng đi giống hệt, dài gấp 5. Với SGD thường, chia learning rate cho 5 là như cũ. Bài F2 có một cách để khỏi phải lo chuyện thang điểm.

3. **(Trung bình)** Dùng Định lý F1.2 để kiểm tra con số $0.140$ của nhóm 2 câu, biết phương sai khi trừ đúng $J$ với **một** câu trả lời là $0.0792$.

    ??? success "Lời giải"
        Với $G=2$, phần thứ nhất là $\frac{0.0792}2=0.0396$. Cái giá là $\frac{0.1302+0.0702}{2\times1}=0.1002$. Tổng $0.1398$.

        Cái giá lớn hơn hẳn phần chính. Chỉ có một câu làm mốc thì mốc đó dao động ngang với chính câu đang xét.

4. **(Khó)** Sinh $G$ câu, rồi chỉ học từ **câu điểm cao nhất**: tăng $\log\pi$ của nó, như SFT. Với điểm 0 và 1, và nếu cả nhóm cùng sai thì bỏ qua, hướng đi trung bình là gì? So với policy gradient.

    ??? success "Lời giải"
        Gọi $p=J$ là xác suất trả lời đúng. Nhóm có ít nhất một câu đúng với xác suất $1-(1-p)^G$. Khi đó câu được chọn là một câu đúng, phân phối theo $\pi$ khi biết là đúng. Hướng đi trung bình:

        $$
        \big(1-(1-p)^G\big)\;\mathbb E[\nabla\log\pi(y)\mid\text{đúng}]=\frac{1-(1-p)^G}p\;\nabla J,
        $$

        vì $\nabla J=\mathbb E[r\nabla\log\pi]=p\,\mathbb E[\nabla\log\pi\mid\text{đúng}]$.

        Cùng hướng với policy gradient, chỉ khác độ dài. Khi $p$ rất nhỏ, hệ số gần bằng $G$: câu hỏi khó được đẩy mạnh gấp $G$ lần. Khi $p$ gần 1, hệ số gần 1. Cách này đơn giản và khá bền, nhưng câu sai chỉ bị bỏ qua chứ không bị đẩy xuống trực tiếp.
