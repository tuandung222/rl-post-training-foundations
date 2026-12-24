# A5. Tối ưu có ràng buộc

!!! abstract "Học xong bài này"
    - Biết mô hình **tốt nhất** trông thế nào khi vừa muốn điểm cao, vừa bị phạt vì rời xa bản gốc.
    - Tự suy ra công thức $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$, công thức quan trọng nhất của repo.
    - Hiểu nhân tử Lagrange bằng một ý đơn giản: ở chỗ tốt nhất, chuyển xác suất từ đâu sang đâu cũng không lợi thêm.

    **Cần biết trước:** [bài A4](04-kl.md) (KL). Nhân tử Lagrange sẽ được nhắc lại từ đầu.

    **Cách đọc:** mục 1 đến 6 là phần chính. Mục 7 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Chỉ cần điểm trung bình cao nhất, không đòi gì thêm. Mô hình tốt nhất trả lời ba đáp án với xác suất bao nhiêu?
    2. Thêm khoản phạt KL. Ban đầu Sydney gấp $2.5$ lần Melbourne, và cả hai đều được 0 điểm. Ở mô hình tốt nhất, Sydney còn gấp $2.5$ lần Melbourne không?

## 1. Điểm cao nhất chưa chắc là tốt nhất

Bài 0 đẩy Canberra lên tới $0.96$ sau 20 bước, và cứ đẩy tiếp thì tiến về 1. Nếu chỉ đòi $J$ lớn nhất thì đáp án câu dự đoán đầu rất đơn giản: **dồn hết vào Canberra**, $(0,1,0)$.

Với một LLM thật thì không ai muốn vậy. Điểm số thường do một mô hình khác chấm, và nó có thể chấm sai. Dồn hết vào câu được chấm cao nhất là tin tuyệt đối vào người chấm. Vì vậy ta thêm một khoản phạt khi mô hình rời xa bản gốc:

$$
F(\pi)=\underbrace{\mathbb E_{a\sim\pi}[r_a]}_{\text{điểm trung bình}}-\beta\,\underbrace{\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})}_{\text{độ lệch khỏi bản gốc}} .
$$

$\beta$ là mức phạt. Thử dò bằng tay với $\beta=1$: tăng dần xác suất của Canberra, phần còn lại chia cho Sydney và Melbourne theo tỉ lệ $5:2$ như cũ.

| Canberra | Điểm | KL | $F$ |
|---:|---:|---:|---:|
| 0.3 | 0.3 | 0 | 0.300 |
| 0.4 | 0.4 | 0.023 | 0.377 |
| 0.5 | 0.5 | 0.087 | 0.413 |
| **0.54** | 0.54 | 0.124 | **0.416** |
| 0.6 | 0.6 | 0.192 | 0.408 |
| 0.8 | 0.8 | 0.534 | 0.266 |
| 1 | 1 | 1.204 | $-0.204$ |

Điểm tăng đều, nhưng khoản phạt tăng ngày càng nhanh. Đỉnh nằm quanh $0.54$, không phải ở 1.

Cách dò này có hai chỗ chưa ổn. Ta đã **giả sử** Sydney và Melbourne giữ tỉ lệ $5:2$, mà chưa biết có đúng là tốt nhất không. Và với LLM thì không dò được. Ta cần công thức.

## 2. Chuyển một chút xác suất

Các xác suất phải cộng lại bằng 1. Vì vậy không thể tăng một đáp án mà không giảm đáp án khác. Mọi thay đổi đều là **chuyển** xác suất từ chỗ này sang chỗ kia.

Hỏi: thêm một chút xác suất cho đáp án $a$ thì $F$ tăng bao nhiêu? Đó là đạo hàm của $F$ theo $\pi_a$, tạm gọi là **giá trị cận biên** $m_a$. Trong $F$, phần dính tới $\pi_a$ là $\pi_ar_a-\beta\,\pi_a\ln\frac{\pi_a}{\pi_{\text{ref},a}}$. Lấy đạo hàm từng số hạng:

- $\pi_ar_a$ có đạo hàm là $r_a$.
- $\pi_a\ln\frac{\pi_a}{\pi_{\text{ref},a}}$ là một tích. Đạo hàm của thừa số đầu là $1$, nhân với log, được $\ln\frac{\pi_a}{\pi_{\text{ref},a}}$. Đạo hàm của log theo $\pi_a$ là $\frac1{\pi_a}$, nhân với $\pi_a$, được $1$.

Ghép lại:

$$
m_a=r_a-\beta\Big(\ln\frac{\pi_a}{\pi_{\text{ref},a}}+1\Big) .
$$

Tại bản gốc, mọi tỉ số bằng 1 nên log bằng 0. Với $\beta=1$: Sydney $0-1=-1$, Canberra $1-1=0$, Melbourne $-1$.

Chuyển $0.01$ từ Sydney sang Canberra thì $F$ tăng khoảng $0.01\times\big(0-(-1)\big)=0.01$. Tính thật với $\pi=(0.49,\ 0.31,\ 0.20)$: $F=0.3097$, tức tăng $0.0097$. Đúng như ước tính.

Vậy còn chuyển được tiếp khi nào? Khi hai giá trị cận biên còn **khác nhau**: cứ chuyển từ chỗ thấp sang chỗ cao thì $F$ còn tăng. Ta dừng khi không còn chỗ nào để lợi thêm, tức là khi **mọi giá trị cận biên bằng nhau**.

$$
r_a-\beta\Big(\ln\frac{\pi_a}{\pi_{\text{ref},a}}+1\Big)=\lambda\qquad\text{với mọi đáp án }a .
$$

Lập luận này cần mọi xác suất đều dương, để chỗ nào cũng còn bớt đi được. Có khoản phạt KL thì điều đó tự đúng: khi $\pi_a$ tiến về 0, $\ln\pi_a$ tiến về $-\infty$, nên $m_a$ tăng vô hạn, và chuyển xác suất vào đó luôn có lợi.

Con số chung $\lambda$ chính là **nhân tử Lagrange**. Sách thường trình bày như sau:

1. Lập hàm $L=F+\lambda\,(1-\sum_a\pi_a)$. Phần thêm vào bằng 0 khi ràng buộc được thỏa.
2. Lấy đạo hàm theo $\pi_a$: được $m_a-\lambda$.
3. Cho bằng 0: $m_a=\lambda$ với mọi $a$, đúng phương trình trên.
4. Dùng điều kiện tổng bằng 1 để tìm $\lambda$.

Ý nghĩa thì vẫn là câu vừa rồi: chuyển đi đâu cũng không lợi hơn.

Thử với một bài quen thuộc: tìm $xy$ lớn nhất khi $x+y=10$. Lập $L=xy+\lambda\,(10-x-y)$. Đạo hàm theo $x$ cho $y=\lambda$, theo $y$ cho $x=\lambda$. Vậy $x=y$, và tổng bằng 10 nên $x=y=5$.

## 3. Giải phương trình đó

Chuyển vế để tìm $\pi_a$:

$$
\ln\frac{\pi_a}{\pi_{\text{ref},a}}=\frac{r_a}\beta-\underbrace{\Big(\frac\lambda\beta+1\Big)}_{\text{như nhau ở mọi đáp án}} .
$$

Lấy $e$ mũ hai vế. Phần "như nhau ở mọi đáp án" trở thành một hằng số nhân chung, nên

$$
\pi_a=\text{hằng số}\times\pi_{\text{ref},a}\,e^{r_a/\beta} .
$$

Hằng số đó không cần tính riêng. Nó chỉ có nhiệm vụ làm tổng bằng 1, nên ta cứ tính trọng số rồi chia cho tổng. Với $\beta=1$:

| Đáp án | $\pi_{\text{ref}}$ | $e^{r/\beta}$ | Trọng số | Xác suất tốt nhất |
|---|---:|---:|---:|---:|
| Sydney | 0.5 | 1 | 0.5 | 0.330 |
| Canberra | 0.3 | 2.718 | 0.815 | 0.538 |
| Melbourne | 0.2 | 1 | 0.2 | 0.132 |
| **Tổng** | | | **1.515** | **1** |

Canberra là $0.538$, đúng chỗ đỉnh mà ta dò được. Và $0.330/0.132=2.5$: đáp án câu dự đoán thứ hai là **vẫn gấp 2.5 lần**. Hai đáp án có cùng điểm thì được nhân cùng một số, nên tỉ lệ giữa chúng giữ nguyên như bản gốc. RL có phạt KL chỉ sửa chỗ mà điểm số phân biệt được.

Công thức có "hằng số nhân chung" như trên thường được viết gọn bằng dấu $\propto$, đọc là *tỉ lệ với*: $\pi_a\propto\pi_{\text{ref},a}\,e^{r_a/\beta}$.

## 4. Công thức tổng quát

!!! theorem "Định lý A5.1 (nghiệm của bài toán có phạt KL)"
    Cho $\pi_{\text{ref},a}>0$ với mọi đáp án và $\beta>0$. Đặt $Z=\sum_a\pi_{\text{ref},a}\,e^{r_a/\beta}$. Trong mọi phân phối $\pi$, hàm $F(\pi)=\mathbb E_\pi[r]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$ lớn nhất tại đúng một chỗ:

    $$
    \pi^*_a=\frac1Z\;\underbrace{\pi_{\text{ref},a}}_{\text{bản gốc}}\;\underbrace{e^{r_a/\beta}}_{\text{thưởng theo điểm}},\qquad\text{và}\qquad F(\pi^*)=\beta\log Z .
    $$

??? proof "Chứng minh"
    Cách "giá trị cận biên" cho ta ứng viên. Để chắc chắn đó là chỗ cao nhất, ta viết lại $F$ qua $\pi^*$.

    Từ công thức của $\pi^*$, lấy log: $r_a=\beta\log\frac{\pi^*_a}{\pi_{\text{ref},a}}+\beta\log Z$. Thay vào $F$:

    $$
    F(\pi)=\sum_a\pi_a\Big(\beta\log\frac{\pi^*_a}{\pi_{\text{ref},a}}+\beta\log Z\Big)-\beta\sum_a\pi_a\log\frac{\pi_a}{\pi_{\text{ref},a}} .
    $$

    Vì $\sum_a\pi_a=1$, số hạng $\beta\log Z$ tách ra ngoài. Hai số hạng log còn lại gộp thành một, và $\pi_{\text{ref}}$ triệt tiêu:

    $$
    F(\pi)=\beta\log Z-\beta\sum_a\pi_a\log\frac{\pi_a}{\pi^*_a}=\beta\log Z-\beta\,\mathrm{KL}(\pi\,\|\,\pi^*) .
    $$

    Theo Định lý A4.1, KL không âm và chỉ bằng 0 khi $\pi=\pi^*$. Vậy $F$ lớn nhất tại đúng $\pi^*$, với giá trị $\beta\log Z$. $\blacksquare$

Kiểm tra bằng số với $\beta=1$: $\ln1.5155=0.416$, đúng bằng giá trị $F$ ở đỉnh trong bảng mục 1.

Định lý này sẽ quay lại nhiều lần. Bài D3 lấy chính hàm $F$ này làm mục tiêu của RLHF. Bài E1 đọc ngược công thức nghiệm để ra DPO.

## 5. Nhìn trên logit

Lấy log của $\pi_{\text{ref},a}\,e^{r_a/\beta}$ ta được $\log\pi_{\text{ref},a}+\frac{r_a}\beta$. Mà softmax chỉ là lấy $e$ mũ rồi chia cho tổng, nên đây chính là các logit của mô hình tốt nhất.

Theo bài A2, $\log\pi_{\text{ref},a}$ bằng logit gốc trừ một số chung cho mọi đáp án. Cộng hay trừ cùng một số vào mọi logit thì softmax không đổi, nên bỏ qua số chung đó được. Vậy nghiệm tối ưu nói một điều rất đơn giản:

$$
\text{logit tốt nhất}=\text{logit gốc}+\frac{\text{điểm}}\beta .
$$

Với $\beta=1$, Canberra được cộng $1$ vào logit, hai đáp án kia giữ nguyên. Không cần đi nhiều bước như ở bài 0.

Vậy còn huấn luyện làm gì? Vì công thức này đòi biết điểm của **mọi** câu trả lời để tính tổng $Z$, và một LLM có tới $10^{470}$ câu. Công thức cho biết **đích đến**. Các giải thuật PPO và DPO là những cách khác nhau để đi tới đó.

## 6. Dùng ngay: chọn mức phạt

$\beta$ quyết định mô hình đi xa tới đâu. Tính lại bảng ở mục 3 cho bốn mức phạt:

| $\beta$ | Sydney | Canberra | Melbourne | KL khỏi bản gốc |
|---:|---:|---:|---:|---:|
| 5 (phạt nặng) | 0.469 | 0.344 | 0.188 | 0.004 |
| 1 | 0.330 | 0.538 | 0.132 | 0.122 |
| 0.5 | 0.171 | 0.760 | 0.069 | 0.450 |
| 0.2 (phạt nhẹ) | 0.011 | 0.985 | 0.004 | 1.111 |

![Giá trị F theo xác suất của Canberra, với ba mức phạt](../assets/a5-muc-phat.svg)

*Phạt càng nhẹ, đỉnh càng dịch sang phải, tức mô hình càng dồn vào Canberra.*

Phạt rất nặng thì mô hình gần như đứng yên. Phạt rất nhẹ thì quay về "dồn hết vào Canberra". Điều quyết định là tỉ số $r/\beta$: nhân đôi thang điểm cũng giống như giảm $\beta$ một nửa. Vì vậy, một giá trị $\beta$ tốt ở paper này có thể vô nghĩa ở bài toán khác có thang điểm khác.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Ở chỗ tốt nhất, mọi giá trị cận biên bằng nhau: chuyển xác suất đi đâu cũng không lợi thêm. Đó là ý nghĩa của nhân tử Lagrange.
    2. $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$. Trên logit, đó là cộng thêm $r/\beta$.
    3. Đáp án có cùng điểm thì giữ nguyên tỉ lệ như bản gốc.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là A6: dùng câu trả lời của mô hình cũ để đánh giá mô hình mới. Nếu bạn đi đường DPO trong [đề cương](../de-cuong.md) thì sang thẳng [B1](../b-nen-tang-rl/01-bandit.md).

---

## 7. Phạt và giới hạn là hai cách nói của một việc

*Dùng lại ở bài C4, khi học TRPO.*

Thay vì phạt, ta có thể đặt **giới hạn**: tìm mô hình có điểm cao nhất trong số các mô hình có KL không quá $\delta$. Hai bài toán trông khác nhau, nhưng khi giới hạn đủ chặt thì chúng cho cùng một họ nghiệm.

TRPO cũng dùng giới hạn, nhưng với chiều KL ngược lại và so với mô hình ngay trước đó. Công thức nghiệm vì thế khác đi, còn ý "phạt hay giới hạn" thì vẫn vậy.

Ví dụ, đặt giới hạn $\delta=0.122$. Theo bảng ở mục 6, nghiệm với $\beta=1$ có KL đúng bằng mức đó, và điểm $0.538$. Có mô hình nào trong giới hạn mà điểm cao hơn không?

!!! theorem "Mệnh đề A5.2 (từ phạt sang giới hạn)"
    Gọi $\pi^*$ là nghiệm của bài toán phạt với mức $\beta>0$, và $\delta=\mathrm{KL}(\pi^*\,\|\,\pi_{\text{ref}})$. Khi đó $\pi^*$ cũng có điểm trung bình cao nhất trong mọi $\pi$ thỏa $\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})\le\delta$.

??? proof "Chứng minh"
    Lấy $\pi$ bất kỳ thỏa giới hạn. Vì $\pi^*$ làm $F$ lớn nhất:

    $$
    \mathbb E_\pi[r]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})\le\mathbb E_{\pi^*}[r]-\beta\delta .
    $$

    Chuyển vế: $\mathbb E_\pi[r]\le\mathbb E_{\pi^*}[r]-\beta\big(\delta-\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})\big)$. Phần trong ngoặc không âm, nên $\mathbb E_\pi[r]\le\mathbb E_{\pi^*}[r]$. $\blacksquare$

Vậy trong ví dụ, không có mô hình nào hơn. Mỗi mức phạt $\beta$ ứng với một giới hạn $\delta$. Khác biệt nằm ở chỗ dùng: đặt giới hạn thì biết trước mô hình đi xa tối đa bao nhiêu, còn đặt mức phạt thì dễ tính đạo hàm hơn. PPO bản gốc có thử cả cách phạt lẫn cách clip, ta sẽ gặp ở bài C5.

## 8. Tự chạy thử

Đoạn code tính nghiệm bằng công thức, rồi thử 100 000 phân phối ngẫu nhiên xem có cái nào cho $F$ cao hơn. Thử đổi `beta`.

```python
import numpy as np

rng = np.random.default_rng(0)
ref = np.array([0.5, 0.3, 0.2])
r = np.array([0.0, 1.0, 0.0])
beta = 1.0


def F(pi):
    return pi @ r - beta * (pi * np.log(pi / ref)).sum(axis=-1)


trong_so = ref * np.exp(r / beta)
tot_nhat = trong_so / trong_so.sum()
print("công thức:", tot_nhat.round(3), "F =", F(tot_nhat).round(4))
print("beta * log Z =", (beta * np.log(trong_so.sum())).round(4))

thu = rng.dirichlet(np.ones(3), size=100_000)
print("tốt nhất khi thử ngẫu nhiên:", thu[F(thu).argmax()].round(3), F(thu).max().round(4))
```

## 9. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Phạt KL làm mô hình học chậm lại."** Nó đổi luôn **đích đến**. Dù huấn luyện bao lâu, với $\beta=1$ Canberra cũng dừng ở $0.538$.
    - **"Đáp án sai sẽ bị xóa khỏi mô hình."** Với $\beta>0$, mọi đáp án có trong bản gốc vẫn giữ xác suất dương.
    - **"$\beta$ là hằng số dùng chung được cho mọi bài toán."** Chỉ tỉ số $r/\beta$ có ý nghĩa. Đổi thang điểm thì phải đổi $\beta$.

## 10. Bài tập

1. **(Cơ bản)** Như bài tập 1 của bài 0, Sydney được $0.2$ điểm, Canberra $1$, Melbourne $0$. Tính nghiệm tối ưu với $\beta=1$. Sydney còn gấp $2.5$ lần Melbourne không?

    ??? success "Lời giải"
        Trọng số: $0.5e^{0.2}=0.611$, $0.3e=0.815$, $0.2$. Tổng: $1.626$. Xác suất: $(0.376,\ 0.501,\ 0.123)$.

        Không. Tỉ lệ mới là $0.611/0.2=2.5\times e^{0.2}\approx3.05$. Sydney được điểm cao hơn Melbourne nên tỉ lệ tăng.

2. **(Cơ bản)** Cộng 10 điểm cho mọi đáp án. Nghiệm tối ưu và giá trị $F(\pi^*)$ thay đổi thế nào?

    ??? success "Lời giải"
        Mọi trọng số nhân với $e^{10/\beta}$, tổng cũng vậy, nên $\pi^*$ không đổi. Còn $F(\pi^*)=\beta\log Z$ tăng đúng $10$.

        Lại một lần nữa, chỉ chênh lệch điểm giữa các đáp án là quan trọng.

3. **(Trung bình)** Nhiều giải thuật RL dùng **thưởng entropy** thay cho phạt KL: tìm $\pi$ để $\mathbb E_\pi[r]+\beta H(\pi)$ lớn nhất, nhằm giữ sự đa dạng. Tìm nghiệm, rồi tính với $\beta=1$.

    ??? success "Lời giải"
        Lấy $\pi_{\text{ref}}$ là phân phối chia đều trên $K$ đáp án thì $\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})=\log K-H(\pi)$. Vậy thưởng entropy giống hệt phạt KL so với phân phối chia đều, chỉ sai khác một hằng số.

        Theo Định lý A5.1, $\pi^*_a\propto e^{r_a/\beta}$. Với $\beta=1$: trọng số $1,\ e,\ 1$, xác suất $(0.212,\ 0.576,\ 0.212)$.

        Khác với phạt KL, ở đây Sydney và Melbourne **bằng nhau**: thông tin trong bản gốc bị quên mất. Đó là một lý do RLHF dùng KL so với bản gốc.

4. **(Khó)** Muốn mô hình tốt nhất trả lời Canberra đúng 90% số lần thì đặt $\beta$ bằng bao nhiêu? Tổng quát cho xác suất ban đầu $p_0$ và mục tiêu $p$, khi chỉ một đáp án được 1 điểm.

    ??? success "Lời giải"
        Đặt $x=e^{1/\beta}$. Cần $\frac{0.3x}{0.7+0.3x}=0.9$, suy ra $0.03x=0.63$, $x=21$, và $\beta=\frac1{\ln21}=0.328$.

        Tổng quát, chia xác suất đúng cho xác suất sai: $\frac p{1-p}=\frac{p_0}{1-p_0}\,x$. Vậy

        $$
        \frac1\beta=\log\frac p{1-p}-\log\frac{p_0}{1-p_0} .
        $$

        Khởi đầu càng thấp thì $\beta$ phải càng nhỏ, tức phải nới lỏng khoản phạt càng nhiều.
