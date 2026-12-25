# G1. Một khung cho mọi giải thuật

!!! abstract "Học xong bài này"
    - Viết được bước cập nhật của SFT, REINFORCE, PPO, GRPO, DPO và on-policy distillation theo cùng một công thức.
    - Hiểu mỗi bước RL là một bước SFT trên dữ liệu đã được cân lại.
    - Gặp một giải thuật mới thì biết hỏi ba câu để hiểu nó đang làm gì và sẽ dừng ở đâu.

    **Cần biết trước:** [bài A2](../a-on-toan/02-softmax-log.md), [bài C5](../c-policy-gradient/05-ppo.md), [bài E2](../e-dpo/02-gradient-dpo.md), [bài F2](../f-grpo/02-grpo.md) và [bài F6](../f-grpo/06-distillation.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Cho bản gốc viết thật nhiều câu, nhân mỗi câu với trọng số $e^{r/\beta}$, rồi làm SFT có trọng số trên các câu đó. Mô hình thu được có tên gọi quen thuộc nào trong repo này?
    2. REINFORCE, RLOO, GRPO và online DPO, đều bắt đầu từ $(0.5,\ 0.3,\ 0.2)$ với Canberra được 1 điểm. Bước đi trung bình đầu tiên của chúng chỉ theo **mấy** hướng khác nhau?

## 1. Đặt mọi bước đi cạnh nhau

Cả repo xoay quanh một dạng cập nhật:

$$
\text{hướng đi}=\mathbb E_{y\sim\mu}\Big[\,\underbrace{w(y)}_{\text{trọng số}}\;\nabla_\theta\log\pi_\theta(y)\Big],
$$

với $\mu$ là nơi lấy câu trả lời. Tính bước đầu tiên của từng giải thuật trên ba đáp án, mỗi đáp án một logit, bắt đầu từ $(0.5,\ 0.3,\ 0.2)$. Hầu hết các con số đã gặp ở các bài trước:

| Giải thuật | Sydney | Canberra | Melbourne |
|---|---:|---:|---:|
| SFT trên câu "Canberra" | $-0.50$ | $+0.70$ | $-0.20$ |
| REINFORCE, RLOO | $-0.15$ | $+0.21$ | $-0.06$ |
| PPO, critic đoán đúng, chưa bị clip | $-0.15$ | $+0.21$ | $-0.06$ |
| GRPO, nhóm 4 câu, có chia độ lệch chuẩn | $-0.25$ | $+0.34$ | $-0.10$ |
| Online DPO, $\beta=1$ | $-0.15$ | $+0.21$ | $-0.06$ |
| DPO, một cặp Canberra thắng Sydney, $\beta=1$ | $-0.50$ | $+0.50$ | 0 |
| On-policy distillation, thầy $(0.05,\ 0.9,\ 0.05)$ | $-0.60$ | $+0.66$ | $-0.06$ |

Dòng GRPO tính từ Định lý F3.2: hệ số $c_4(0.3)=1.63$ nhân với $(-0.15,\ 0.21,\ -0.06)$.

Năm dòng đầu **cùng một hướng**, chỉ dài ngắn khác nhau: $(-0.5,\ 0.7,\ -0.2)$ nhân với $1$, $0.3$, $0.3$, $0.49$ và $0.3$. Đáp án câu dự đoán thứ hai: bốn giải thuật đó đi theo **một** hướng duy nhất. Hai dòng cuối có thông tin khác nên đi hướng khác.

![Bước đi của các giải thuật trên tam giác xác suất](../assets/g1-tam-giac.svg)

*Mỗi điểm trong tam giác là một mô hình, càng gần đỉnh nào thì càng hay nói đáp án đó. Mũi tên chỉ hướng xác suất thay đổi, vẽ dài bằng nhau để so hướng.*

## 2. Mỗi bước là một bước SFT

Vì sao RL lại cùng hướng với SFT? Lấy REINFORCE với điểm $(0,\ 1,\ 0)$. Trong các câu mô hình viết ra, chỉ câu "Canberra" có trọng số khác 0. Nhân với trọng số rồi cộng lại thì cũng như làm SFT trên một bộ dữ liệu toàn "Canberra", chỉ yếu hơn $0.3$ lần, vì mô hình chỉ viết câu đó 30% số lần.

Làm tổng quát. Bước cập nhật SFT trên dữ liệu có phân phối $q$, tính trên logit, là $q-\pi$. Trọng số bất kỳ thì:

!!! theorem "Định lý G1.1 (mỗi bước là SFT trên dữ liệu đã cân lại)"
    Hữu hạn câu trả lời, mỗi câu một logit. Đặt $c=\mathbb E_{y\sim\mu}[w(y)]$. Hướng đi trên logit của câu $a$ là

    $$
    \Delta z_a=\mu(a)\,w(a)-c\,\pi(a) .
    $$

    Nếu mọi $w\ge0$ và $c>0$, thì

    $$
    \Delta z=c\,(q-\pi),\qquad q(a)=\frac{\mu(a)\,w(a)}c,
    $$

    tức $c$ lần bước SFT trên dữ liệu có phân phối $q$.

??? proof "Chứng minh"
    Theo Định lý A2.1, đạo hàm của $\log\pi(y)$ theo logit $a$ là $\mathbf 1[y=a]-\pi(a)$. Vậy $\Delta z_a=\sum_y\mu(y)w(y)\big(\mathbf 1[y=a]-\pi(a)\big)=\mu(a)w(a)-\pi(a)\,c$.

    Khi $w\ge0$ và $c>0$, các số $q(a)$ không âm và có tổng bằng 1, nên $q$ là một phân phối. Rút $c$ ra ngoài được công thức thứ hai. Với SFT thì $\mu=q$, $w=1$, $c=1$, hướng đi là $q-\pi$. $\blacksquare$

Trọng số âm thì sao? Nếu mẫu lấy từ chính mô hình ($\mu=\pi$), cộng một hằng số vào mọi $w$ không làm đổi hướng đi trung bình (Định lý C2.1). Cứ cộng cho tới khi mọi $w\ge0$ là áp dụng được.

Thử với on-policy distillation: $w=\ln\frac{\pi_T}{\pi}=(-2.30,\ 1.10,\ -1.39)$. Cộng $2.30$: $(0,\ 3.40,\ 0.92)$. Vậy $c=0.3\times3.40+0.2\times0.92=1.20$, và $q=(0,\ 0.85,\ 0.15)$. Bước đi này giống hệt SFT với learning rate gấp $1.2$, trên dữ liệu gồm 85% Canberra và 15% Melbourne.

**Trường hợp $c=0$ với mẫu có sẵn** là DPO trên một cặp: trọng số hai câu bằng nhau và trái dấu. Khi đó $\Delta z_a=\mu(a)w(a)$, và câu không có mặt trong cặp có logit đứng yên. Đó là vì sao Melbourne nhận đúng số 0 trong bảng.

## 3. Từng giải thuật trong khung

| Giải thuật | Mẫu $\mu$ | Trọng số $w$ của mỗi câu | Bài |
|---|---|---|---|
| SFT | dữ liệu có sẵn | $1$ | D1 |
| REINFORCE | $\pi$ | $r-b$ | C1, C2 |
| RLOO | $\pi$ | $r_i-\text{trung bình các câu kia}$ | F1 |
| PPO | $\pi_{\text{cũ}}$ | $\frac{\pi}{\pi_{\text{cũ}}}\hat A$, bằng 0 khi bị clip | C5 |
| GRPO | $\pi_{\text{cũ}}$ | như PPO, với $\hat A=\frac{r-\bar r}{\text{std}}$, rồi trừ $\beta\big(1-\frac{\pi_{\text{ref}}}\pi\big)$ | F2 |
| DPO | cặp có sẵn | $+2\beta(1-\hat p)$ cho câu được chọn, $-2\beta(1-\hat p)$ cho câu bị loại (số 2 vì mỗi cặp có hai câu, mà $\mu$ bốc từng câu) | E2 |
| Online DPO | $\pi$ | $2\beta\,(W-\hat W)$, tỉ lệ thắng thật trừ tỉ lệ thắng mô hình đoán | E4 |
| RL có phạt KL | $\pi$ | $r-\beta\ln\frac\pi{\pi_{\text{ref}}}$ | D3 |
| On-policy distillation | $\pi$ | $\ln\frac{\pi_T}\pi$ | F6 |

Bảng này chỉ có hai cột thật sự. Các giải thuật khác nhau ở một cột, hoặc cả hai: **lấy mẫu từ đâu**, và **trọng số là gì**. Riêng TRPO (bài C4) không nằm trong bảng, vì nó còn nhân hướng đi với nghịch đảo của ma trận Fisher.

## 4. Trọng số cho biết điểm dừng

Bước đi đầu tiên cho biết hướng. Còn chạy mãi thì tới đâu? Khi mẫu lấy từ chính mô hình, có một điều kiện rất gọn.

!!! theorem "Mệnh đề G1.2 (điểm dừng khi mẫu lấy từ mô hình)"
    Hữu hạn câu trả lời, mỗi câu một logit, $\pi(y)>0$ với mọi $y$, và $\mu=\pi$. Hướng đi trung bình bằng 0 khi và chỉ khi $w(y)$ **bằng nhau** ở mọi câu trả lời.

??? proof "Chứng minh"
    Theo Định lý G1.1 với $\mu=\pi$: $\Delta z_a=\pi(a)\big(w(a)-c\big)$. Vì $\pi(a)>0$ nên nó bằng 0 với mọi $a$ khi và chỉ khi $w(a)=c$ với mọi $a$. $\blacksquare$

Chỉ cần cho trọng số bằng một hằng số rồi giải ra $\pi$:

| Trọng số | Cho bằng hằng số thì được | Tên quen thuộc |
|---|---|---|
| $r-b$ | không được, trừ khi mọi câu cùng điểm | không dừng ở giữa: dồn dần vào câu điểm cao |
| $r-\beta\ln\frac\pi{\pi_{\text{ref}}}$ | $\pi\propto\pi_{\text{ref}}\,e^{r/\beta}$ | $\pi^*$ của bài D3 |
| $\ln\frac{\pi_T}\pi$ | $\pi=\pi_T$ | trò giống hệt thầy |
| $r-J-\beta\big(1-\frac{\pi_{\text{ref}}}\pi\big)$ | $\pi=\frac{\beta\,\pi_{\text{ref}}}{\beta+J-r}$ | chỗ dừng của GRPO khi chỉ trừ trung bình và nhóm rất lớn, bài F2. $J$ cũng phụ thuộc $\pi$ nên còn phải giải tiếp |

Ba dòng dưới có điểm dừng ở giữa nhờ một điều chung: câu nào **được viết nhiều lên thì trọng số của chính nó giảm xuống**, đủ để bù phần hơn điểm. Không có phần đó thì không gì cản mô hình dồn hết vào các câu điểm cao nhất.

## 5. Dùng ngay: đọc một giải thuật mới

Gặp một giải thuật lạ, hỏi ba câu:

1. **Mẫu từ đâu?** Có sẵn thì không thấy được lỗi mới (E4). Từ mô hình cũ thì cần tỉ số (A6). Từ mô hình hiện tại thì tốn công sinh.
2. **Trọng số là gì, và phụ thuộc vào những gì?** Có chia cho thứ gì khác nhau giữa các câu không (F3)? Lúc nào thì bằng 0?
3. **Dừng ở đâu?** Mẫu từ chính mô hình thì cho trọng số bằng hằng số rồi giải (Mệnh đề G1.2). Mẫu cố định thì cho $\mu(a)\,w(a)=c\,\pi(a)$ rồi giải (Định lý G1.1). Không giải được thì thứ gì đang giữ mô hình lại?

Thử với cách ở câu dự đoán đầu: lấy mẫu từ bản gốc, trọng số $e^{r/\beta}$, làm SFT.

- **Mẫu:** từ $\pi_{\text{ref}}$, cố định. Sinh một lần là xong.
- **Trọng số:** luôn dương. Theo Định lý G1.1, đây là SFT trên dữ liệu có phân phối $q\propto\pi_{\text{ref}}\,e^{r/\beta}$. Trên ba đáp án với $\beta=1$: trọng số $(1,\ e,\ 1)$, $q=(0.330,\ 0.538,\ 0.132)$.
- **Dừng ở đâu:** SFT dừng khi $\pi=q$. Mà $q$ chính là **$\pi^*$**, mô hình tốt nhất của bài D3.

Không critic, không tỉ số, mà tới đúng đích. Cách này có thật, tên là *reward-weighted regression*, và một họ hàng gần của nó là sinh nhiều câu, giữ câu tốt, rồi SFT. Vì sao nó không thay được PPO? Nhìn lại câu hỏi 1: mẫu **mãi mãi** chỉ từ bản gốc. Bản gốc giải đúng một bài toán khó 1 trên 1000 lần, thì trong mỗi nghìn câu chỉ có khoảng một câu đáng học, sinh thêm bao nhiêu cũng vậy. Và với $\beta=0.1$, trọng số lớn nhất là $e^{10}=22026$, nên một câu may mắn quyết định cả bước đi. Đó là giới hạn của importance sampling ở bài A6. RL cũng phải tự thấy được vài câu đúng đầu tiên. Nhưng từ đó trở đi, mỗi chặng lấy mẫu mới từ mô hình đã khá hơn, nên câu đúng ngày càng dễ gặp, và không phải nhảy một bước quá xa.

**Khung này không nói gì về ba chuyện**, và đều là chuyện lớn:

- **Dao động.** Hai giải thuật cùng hướng trung bình có thể dao động khác nhau rất nhiều. REINFORCE và RLOO là một ví dụ (F1).
- **Tham số dùng chung.** Mỗi câu một logit là lý tưởng hóa. Với LLM, đẩy câu này kéo theo câu khác (E2).
- **Điểm chấm sai.** Khung nhận $r$ làm đầu vào, không hỏi $r$ có đáng tin không (D5).

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Gần như mọi giải thuật cập nhật policy trong repo đều là $\mathbb E_\mu[w\,\nabla\log\pi]$. Khác nhau ở mẫu lấy từ đâu và trọng số là gì.
    2. Khi trọng số không âm, hoặc mẫu lấy từ chính mô hình, mỗi bước là một bước SFT trên dữ liệu đã cân lại.
    3. Mẫu lấy từ chính mô hình thì điểm dừng là nơi mọi trọng số bằng nhau. Chỉ có điểm thưởng thì mô hình dồn hết vào các câu điểm cao nhất, phải có thêm thứ gì đó giữ lại.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [G2](02-chon-giai-thuat.md): từ khung chung tới việc chọn giải thuật cho một bài toán cụ thể.

---

## 6. Viết lại theo từng token

*Đọc thêm, cần bài D1 và F4.*

LLM viết từng token, và theo Định lý D1.1, $\nabla\log\pi$ của cả câu là tổng qua các token. Vậy khung chung có bản chi tiết hơn, trong đó mỗi token có trọng số riêng:

$$
\text{hướng đi}=\mathbb E_{y\sim\mu}\Big[\sum_{t}w_t\,\nabla_\theta\log\pi_\theta(y_t\mid y_{<t})\Big] .
$$

| Giải thuật | Trọng số $w_t$ của token $t$ | Khác nhau giữa các token trong câu? |
|---|---|---|
| PPO | $\frac{\pi_t}{\pi_{\text{cũ},t}}\hat A_t$, từ critic và GAE | có |
| GRPO | $\frac1{\lvert y\rvert}\cdot\frac{\pi_t}{\pi_{\text{cũ},t}}\hat A$ | chỉ do tỉ số |
| Dr. GRPO | $\frac{\pi_t}{\pi_{\text{cũ},t}}(r-\bar r)$, chia cho một hằng số | chỉ do tỉ số |
| GSPO | $\frac{s}{\lvert y\rvert}\hat A$ | không |
| DPO | $\pm2\beta(1-\hat p)$ | không |
| SimPO | $\pm\frac{2\beta}{\lvert y\rvert}(1-\hat p)$ | không |
| On-policy distillation | $\ln\frac{\pi_T(y_t\mid\dots)}{\pi(y_t\mid\dots)}$ | có |

Bảng này chưa kể khoản phạt KL trong loss. Khoản đó khác nhau ở từng token, nhưng nó chỉ nói token nào đã lệch xa bản gốc, không nói token nào đúng hay sai.

Cột cuối trả lời câu hỏi quan trọng nhất khi câu trả lời rất dài: **giải thuật có chỉ ra được token nào đáng khen, token nào đáng chê không?** Chỉ có hai cách trong bảng làm được: PPO nhờ critic, và distillation nhờ thầy. Các cách còn lại khen chê cả câu, rồi trông vào việc lấy trung bình qua nhiều câu.

## 7. Tự chạy thử

Đoạn code tính bước đầu tiên của sáu giải thuật từ đúng hai thứ, mẫu và trọng số, rồi kiểm lại Định lý G1.1. Thử thêm giải thuật của riêng bạn vào `bang`.

```python
import numpy as np

pi = np.array([0.5, 0.3, 0.2])
r = np.array([0.0, 1.0, 0.0])
thay = np.array([0.05, 0.9, 0.05])
J = pi @ r


def buoc(mu, w):
    """Trung bình theo mu của w * đạo hàm log pi, trên logit."""
    return mu * w - pi * (mu @ w)


thang = 0.5 + (r[:, None] - r[None, :]) / 2  # ai điểm cao hơn thì thắng, ngang thì 0.5
bang = {
    "SFT": (np.array([0.0, 1.0, 0.0]), np.ones(3)),
    "REINFORCE": (pi, r - J),
    "online DPO": (pi, 2 * (thang @ pi - 0.5)),
    "DPO, một cặp": (np.array([0.5, 0.5, 0.0]), np.array([-1.0, 1.0, 0.0])),
    "distillation": (pi, np.log(thay / pi)),
    "SFT với trọng số e^r": (pi, np.exp(r)),
}
for ten, (mu, w) in bang.items():
    print(f"{ten:21s}", buoc(mu, w).round(3))

w = np.log(thay / pi)
w = w - w.min()  # mẫu lấy từ pi nên cộng hằng số không đổi hướng
c = pi @ w
q = pi * w / c
print("distillation = SFT trên", q.round(2), "với hệ số", c.round(2), (c * (q - pi)).round(3))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Vậy RL chỉ là SFT."** Từng bước thì có thể viết như vậy. Nhưng dữ liệu $q$ phải được tạo lại ở mỗi bước, từ mô hình vừa đổi. Phần khó của RL nằm ở đó.
    - **"Cùng hướng trung bình thì như nhau."** Mỗi lần chạy chỉ thấy vài mẫu. Độ dao động quyết định có dùng được hay không.
    - **"DPO không thuộc khung này vì nó không có điểm."** Nó có trọng số, và chỉ cần vậy. Điểm chỉ là một trong các cách tạo ra trọng số.

## 9. Bài tập

1. **(Cơ bản)** Chấm câu đúng 1, câu sai 0, hay câu đúng $+1$, câu sai $-1$: bước đi trung bình có khác nhau không? Xét hai trường hợp: mẫu từ mô hình $(0.5,\ 0.3,\ 0.2)$, và mẫu cố định chia đều cho ba đáp án.

    ??? success "Lời giải"
        Mẫu từ mô hình: $(-0.15,\ 0.21,\ -0.06)$ và $(-0.30,\ 0.42,\ -0.12)$. Cùng hướng, gấp đôi. Trừ 1 vào mọi điểm không đổi gì, còn nhân 2 thì chỉ đổi độ dài.

        Mẫu cố định: $(-0.167,\ 0.233,\ -0.067)$ và $(-0.167,\ 0.433,\ -0.267)$. **Khác hướng.** Baseline chỉ vô hại khi mẫu lấy từ chính mô hình.

2. **(Cơ bản)** Trọng số là $r-\beta\ln\pi$, không có bản gốc. Dùng Mệnh đề G1.2 tìm điểm dừng. Bạn đã gặp nó ở bài nào?

    ??? success "Lời giải"
        $r-\beta\ln\pi=\text{hằng số}$ cho $\pi\propto e^{r/\beta}$. Đây là bài toán cộng thêm entropy ở bài tập 4 của F5, và cũng là đích của DPO khi bỏ bản gốc ở Mệnh đề E1.3.

3. **(Trung bình)** Một giải thuật lạ cho bước đi $(-0.2,\ +0.3,\ -0.1)$ trên logit, tại $\pi=(0.5,\ 0.3,\ 0.2)$. Tìm phân phối $q$ và hệ số $c$ nhỏ nhất để viết nó thành một bước SFT.

    ??? success "Lời giải"
        Cần $q=\pi+\frac{\Delta z}c$ không âm. Sydney: $0.5-\frac{0.2}c\ge0$, tức $c\ge0.4$. Melbourne: $0.2-\frac{0.1}c\ge0$, tức $c\ge0.5$. Vậy $c=0.5$ và $q=(0.1,\ 0.9,\ 0)$.

        Mọi bước đi có tổng bằng 0 đều viết được như vậy, với $c$ đủ lớn. Viết thành SFT không có nghĩa là giải thuật đó tốt.

4. **(Khó)** Natural gradient (Mệnh đề C4.3) cộng thẳng advantage vào logit: $\Delta z=A$. Viết nó thành dạng $\mathbb E_{y\sim\pi}[w\,\nabla\log\pi]$. Trọng số là gì? Nếu ước lượng từ mẫu thì gặp chuyện gì với câu hiếm? Tính $\mathbb E_\pi[w^2]$ trên ba đáp án, so với REINFORCE có baseline.

    ??? success "Lời giải"
        Theo Định lý G1.1 với $\mu=\pi$, hướng đi là $\pi\,w-c\,\pi$. Gọi $m$ là trung bình cộng của $A$ trên các đáp án, và lấy $w=\frac{A-m}\pi$. Khi đó $c=\sum_a\big(A(a)-m\big)=0$, nên $\Delta z=A-m$. Nó chỉ khác $A$ một hằng số cộng vào mọi logit, tức cho ra cùng một mô hình.

        Với $A=(-0.3,\ 0.7,\ -0.3)$, $m=\frac{0.1}3=0.033$, nên $w=(-0.667,\ 2.222,\ -1.667)$ và $\mathbb E_\pi[w^2]=0.222+1.481+0.556=2.26$. REINFORCE có baseline: $0.21$.

        Trọng số có $\pi$ ở mẫu số, nên câu càng hiếm thì trọng số càng lớn: bốc trúng một câu hiếm là bước đi rất dài. Hướng thì tốt, nhưng ước lượng từ mẫu dao động gấp hơn 10 lần.

        Giải hệ với ma trận Fisher như TRPO cũng không tránh được chuyện này. Với một mẫu $a$, nghiệm của $Fh=A(a)(e_a-\pi)$ chính là $\frac{A(a)}{\pi(a)}e_a$, không kể một hằng số cộng vào mọi logit. Muốn bớt dao động thì phải lấy batch lớn.
