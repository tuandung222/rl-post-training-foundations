# Phụ lục: ký hiệu và toán nền

Trang này để tra cứu, không cần đọc từ đầu tới cuối. Mục 1 và 2 giúp chuyển từ ký hiệu của repo sang ký hiệu của từng bài báo. Mục 3 nhắc lại phần toán năm 2 mà các bài hay dùng.

## 1. Ký hiệu trong repo

| Ký hiệu | Nghĩa | Gặp lần đầu |
|---|---|---|
| $\pi$, $\pi_\theta$ | mô hình đang học, tức phân phối xác suất trên các câu trả lời | 0 |
| $z$ | logit | 0 |
| $\pi_{\text{ref}}$ | bản gốc, mô hình trước khi chạy RL hay DPO | A5 |
| $\pi_{\text{cũ}}$ | mô hình đã sinh ra batch đang dùng | A6, C5 |
| $\pi^*$ | mô hình tốt nhất của bài toán có phạt KL, $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$ | A5, D3 |
| $r$ | điểm (reward) | 0 |
| $J$ | điểm trung bình, $\mathbb E_{y\sim\pi}[r(y)]$ | 0 |
| $\beta$ | mức phạt KL | A5 |
| $F$ | điểm trung bình trừ phí KL, $\mathbb E_\pi[r]-\beta\,\mathrm{KL}(\pi\,\Vert\,\pi_{\text{ref}})$ | A5, D3 |
| $\eta$ | learning rate | 0 |
| $V$, $Q$, $A$ | giá trị trung bình từ một chỗ, giá trị của một lựa chọn, và $A=Q-V$ | B2, B5 |
| $\hat A$ | advantage ước lượng được | C2 |
| $w$ | trọng số hoặc tỉ số xác suất mới trên cũ | A6 |
| $\varepsilon$ | nửa bề rộng của khoảng clip | C5 |
| $\gamma$, $\lambda$ | hệ số chiết khấu, hệ số của GAE | B2, C3 |
| $G$ | số câu trả lời cho mỗi câu hỏi | F1 |
| $\hat r_\pi$ | điểm ngầm của mô hình, $\beta\log\frac{\pi}{\pi_{\text{ref}}}$ | E1 |
| $\hat p$ | xác suất mà mô hình đang gán cho việc câu được chọn tốt hơn | E2 |
| $\sigma(x)$ | hàm sigmoid, $\frac1{1+e^{-x}}$ | D2 |

## 2. Cùng một thứ, mỗi bài báo viết một kiểu

| Ý | Repo | Bài báo |
|---|---|---|
| Câu hỏi, câu trả lời | $x$, $y$ | $x,y$ ở DPO, RLOO, GSPO; $q,o$ ở DeepSeekMath và DAPO; ở PPO là trạng thái $s_t$ và hành động $a_t$ |
| Câu được chọn, bị loại | $y^+$, $y^-$ | $y_w$, $y_l$ ở DPO (win, lose) |
| Tỉ số xác suất từng token | $w_t$ | $r_t(\theta)$ ở PPO, $r_{i,t}(\theta)$ ở DAPO; $w_{i,t}(\theta)$ ở GSPO; viết thẳng phân số ở DeepSeekMath |
| Tỉ số cả câu, lấy căn bậc $\lvert y\rvert$ | $s$ | $s_i(\theta)$ ở GSPO |
| Số câu trả lời mỗi câu hỏi | $G$ | $G$ ở GRPO; $k$ ở RLOO |
| Mô hình đã sinh mẫu | $\pi_{\text{cũ}}$ | $\pi_{\theta_{\text{old}}}$ |

**Coi chừng các chữ cái dùng cho nhiều nghĩa.** Đây là chỗ hay nhầm nhất khi đọc nhiều bài báo:

| Chữ | Các nghĩa |
|---|---|
| $r$ | điểm; nhưng trong bài báo PPO và DAPO, $r_t(\theta)$ là **tỉ số xác suất** |
| $\beta$ | mức phạt KL so với **bản gốc** ở RLHF, DPO, GRPO; mức phạt KL so với **mô hình cũ** ở bài báo PPO; ở SimPO chỉ là hệ số nhân vào log xác suất trung bình mỗi token, không phạt KL gì cả |
| $\gamma$ | hệ số chiết khấu trong RL; khoảng cách tối thiểu ở SimPO |
| $\lambda$ | hệ số của GAE; trọng số của phần so sánh ở ORPO; trọng số từng nhóm câu ở KTO |
| $\tau$ | mức phạt ở IPO; một chuỗi hành động (trajectory) trong sách RL; nhiệt độ khi sinh mẫu |
| $V$ | giá trị của một trạng thái; ở bài D3 là giá trị tốt nhất của bài toán có phạt KL |
| $F$ | điểm trung bình trừ phí KL (D3, G3); ma trận Fisher (A2, C4) |
| $G$ | số câu trả lời trong một nhóm (F1); return, tức tổng điểm từ một chỗ trở đi (B2, B4) |
| $s$ | trạng thái; tỉ số của GSPO (F4); độ lệch chuẩn của nhóm (F3) |
| $\mu$ | trung bình (A1); phân phối đã sinh ra mẫu (F5, G1) |
| $\rho$ | $\frac{\pi_{\text{ref}}}{\pi_\theta}$ ở F2, tức **ngược** với tỉ số trong khoản phạt KL thường gặp |

**Dấu của loss.** Repo viết theo hướng *làm lớn* mục tiêu và đi **theo** đạo hàm. Phần lớn code và một số bài báo viết loss để *làm nhỏ*, nên có thêm dấu trừ ở đầu. Hai cách cho cùng một bước đi.

**Trung bình hay tổng qua token.** Mỗi bài báo và mỗi thư viện chọn một kiểu. Hai kiểu không tương đương khi các câu dài ngắn khác nhau (bài F3).

## 3. Toán nền hay dùng

### Log và mũ

$$
\ln(ab)=\ln a+\ln b,\qquad\ln\frac ab=\ln a-\ln b,\qquad\ln a^k=k\ln a,\qquad e^{\ln a}=a .
$$

Với $x$ gần 0: $e^x\approx1+x$ và $\ln(1+x)\approx x$. Chẳng hạn $\ln1.03\approx0.03$: log xác suất lệch $0.03$ nghĩa là xác suất lệch khoảng 3%.

Hai bất đẳng thức đúng với mọi $x$ trong miền xác định: $e^x\ge1+x$ và $\ln x\le x-1$. Bài A4 dùng cái thứ hai để chứng minh $\mathrm{KL}\ge0$.

### Đạo hàm

| Hàm | Đạo hàm |
|---|---|
| $\ln x$ | $\frac1x$ |
| $e^x$ | $e^x$ |
| $\sigma(x)$ | $\sigma(x)\big(1-\sigma(x)\big)$ |
| $\ln\sigma(x)$ | $1-\sigma(x)$ |
| $x\ln x$ | $\ln x+1$ |

**Đạo hàm của hàm hợp:** $\frac d{dx}f\big(g(x)\big)=f'\big(g(x)\big)\,g'(x)$. Cả repo dùng nó ở một dạng: $\nabla_\theta\ln\pi_\theta=\frac{\nabla_\theta\pi_\theta}{\pi_\theta}$, tức $\nabla_\theta\pi_\theta=\pi_\theta\,\nabla_\theta\ln\pi_\theta$.

**Gradient** $\nabla_\theta f$ là vector gồm các đạo hàm riêng. Nó chỉ hướng làm $f$ tăng nhanh nhất. Đi một bước $\Delta\theta$ nhỏ thì

$$
f(\theta+\Delta\theta)\approx f(\theta)+\underbrace{\nabla f\cdot\Delta\theta}_{\text{bậc nhất}}+\underbrace{\tfrac12\,\Delta\theta^\top H\,\Delta\theta}_{\text{bậc hai}},
$$

với $H$ là ma trận đạo hàm bậc hai. Tại chỗ $\nabla f=0$, số hạng bậc hai quyết định hình dạng. Đó là lý do KL gần 0 trông như một parabol (bài C4).

### Vector và ma trận

- **Tích vô hướng:** $u\cdot v=\sum_iu_iv_i$. Dương khi góc giữa hai vector nhỏ hơn 90 độ, bằng 0 khi vuông góc.
- **Độ dài:** $\|u\|^2=u\cdot u$.
- **Ma trận nhân vector:** $(Mv)_i=\sum_jM_{ij}v_j$.
- **Nghịch đảo:** $M^{-1}M=I$. Với ma trận $2\times2$:

$$
\begin{pmatrix}a&b\\c&d\end{pmatrix}^{-1}=\frac1{ad-bc}\begin{pmatrix}d&-b\\-c&a\end{pmatrix} .
$$

- **Tích ngoài:** $uv^\top$ là ma trận có ô $(i,j)$ bằng $u_iv_j$. Ma trận Fisher của softmax là $\operatorname{diag}(\pi)-\pi\pi^\top$ (bài A2).

### Tối ưu có ràng buộc

Muốn làm lớn $f(x)$ với ràng buộc $g(x)=0$: đặt $L=f(x)-\lambda\,g(x)$, cho mọi đạo hàm riêng của $L$ theo $x$ bằng 0, rồi dùng ràng buộc để tìm $\lambda$. Trong repo, ràng buộc gần như luôn là *tổng xác suất bằng 1* (bài A5).

### Xác suất

- **Kỳ vọng:** $\mathbb E_{y\sim\pi}[f(y)]=\sum_y\pi(y)f(y)$.
- **Cộng được:** $\mathbb E[X+Y]=\mathbb E[X]+\mathbb E[Y]$, kể cả khi $X$ và $Y$ phụ thuộc nhau.
- **Nhân thì cần độc lập:** $\mathbb E[XY]=\mathbb E[X]\,\mathbb E[Y]$ khi $X$, $Y$ độc lập.
- **Phương sai:** $\operatorname{Var}(X)=\mathbb E[X^2]-(\mathbb E[X])^2$, và $\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)+2\operatorname{Cov}(X,Y)$.
- **Trung bình của $n$ mẫu độc lập** có phương sai nhỏ đi $n$ lần, nên sai số chuẩn nhỏ đi $\sqrt n$ lần (bài A1).

### Vài con số nên thuộc

| Con số | Ý nghĩa |
|---|---|
| $\ln2=0.693$ | loss của DPO và reward model ở bước đầu, khi chưa phân biệt được hai câu |
| $\ln3=1.099$ | entropy khi chia đều cho ba đáp án |
| $\sigma(1)=0.731$ | hơn nhau 1 điểm thì thắng 73% số lần |
| $e=2.718$ | với $\beta=1$, hơn 1 điểm thì được nhân thêm $2.7$ lần |
| $\frac3p$ | số câu trả lời cần sinh để gần như chắc chắn thấy một câu đúng |

## 4. Tên tiếng Anh và cách repo gọi

| Tiếng Anh | Trong repo |
|---|---|
| reward | điểm |
| reference model | bản gốc |
| gradient | đạo hàm |
| unbiased, biased | không chệch, chệch |
| variance (nói nôm na) | dao động |
| implicit reward | điểm ngầm |
| chosen, rejected | câu được chọn, câu bị loại |
| importance weight, probability ratio | trọng số, tỉ số xác suất |
| teacher, student | thầy, trò |

Các từ còn lại giữ nguyên tiếng Anh, vì bạn sẽ gặp chúng như vậy trong bài báo và trong code: policy, token, logit, softmax, baseline, critic, advantage, batch, learning rate, entropy, clip, on-policy, off-policy, reward hacking, distillation.
