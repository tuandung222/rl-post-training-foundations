# A3. Kỳ vọng có điều kiện và giảm phương sai

!!! abstract "Học xong bài này"
    - Hiểu vì sao trừ đi một con số cố định có thể làm một ước lượng bớt dao động hàng trăm lần, mà vẫn đúng về trung bình.
    - Tính được nên trừ bao nhiêu thì tốt nhất.
    - Tách được dao động thành hai phần: do câu hỏi khó hay dễ, và do may rủi khi trả lời.

    **Cần biết trước:** [bài A1](01-ky-vong.md) (phương sai) và [bài A2](02-softmax-log.md) (đạo hàm của log xác suất).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Cộng thêm 10 điểm cho mọi đáp án. Bài 0 cho biết đạo hàm không đổi. Nhưng nếu chỉ **ước lượng** đạo hàm từ một câu trả lời, thì kết quả có dao động nhiều hơn không?
    2. Kho câu hỏi có một nửa câu dễ, một nửa câu khó. Bạn chấm được 16 câu trả lời. Nên hỏi 16 câu hỏi, mỗi câu một lần, hay 4 câu hỏi, mỗi câu 4 lần?

## 1. Cùng một trung bình, dao động khác hẳn nhau

Bài A1 kết luận: sai số là $\sigma/\sqrt n$. Tăng $n$ thì tốn tiền. Bài này tìm cách giảm $\sigma$.

Lấy đúng thứ mà RL phải ước lượng: đạo hàm của $J$ theo logit của Canberra, giá trị thật là $0.21$. Theo bài A2, mỗi câu trả lời $a$ cho một con số để đoán nó:

$$
\underbrace{r_a}_{\text{điểm}}\times\underbrace{s_a}_{\text{đạo hàm của }\log\pi_a\text{ theo }z_{\text{Can}}} .
$$

Cột Canberra trong bảng ở bài A2 cho $s=-0.3$ với Sydney, $0.7$ với Canberra, $-0.3$ với Melbourne. So hai thang điểm: thang $0/1$ như cũ, và thang $10/11$ khi cộng thêm 10 cho mọi đáp án.

| Câu trả lời | Xác suất | $s_a$ | Thang $0/1$: $r_as_a$ | Thang $10/11$: $r_as_a$ |
|---|---:|---:|---:|---:|
| Sydney | 0.5 | $-0.3$ | 0 | $-3$ |
| Canberra | 0.3 | $+0.7$ | 0.7 | $+7.7$ |
| Melbourne | 0.2 | $-0.3$ | 0 | $-3$ |
| **Trung bình** | | | **0.21** | **0.21** |
| **Phương sai** | | | **0.10** | **24.04** |

Cách tính nhanh phương sai, dùng trong cả bài này: khai triển bình phương trong định nghĩa ở bài A1 thì được

$$
\operatorname{Var}(X)=\underbrace{\mathbb E[X^2]}_{\text{trung bình của bình phương}}-\underbrace{\mathbb E[X]^2}_{\text{bình phương của trung bình}} .
$$

Với thang $10/11$: $\mathbb E[X^2]=0.5\times3^2+0.3\times7.7^2+0.2\times3^2=24.087$, trừ đi $0.21^2=0.044$ còn $24.04$. Với thang $0/1$: $0.3\times0.7^2-0.21^2=0.103$.

Trung bình giống nhau, đúng như bài 0 nói. Nhưng phương sai gấp hơn 200 lần. Với thang $10/11$, một câu trả lời cho kết quả $-3$ hoặc $+7.7$, trong khi con số cần tìm là $0.21$. Đó là đáp án câu dự đoán đầu: **có, và nhiều hơn rất nhiều**.

Theo bài A1, muốn có cùng sai số thì phải lấy số mẫu gấp hơn 200 lần. Chỉ vì cách chọn thang điểm.

## 2. Trừ đi thì trung bình không đổi

Nếu cộng 10 làm mọi thứ tệ đi, thì trừ đi có làm tốt lên không? Thử trừ một số $c$ khỏi điểm trước khi nhân:

$$
(r_a-c)\,s_a=r_as_a-c\,s_a .
$$

Trung bình của phần bị trừ là $c\cdot\mathbb E[s_a]$. Mà theo Định lý A2.2, $\mathbb E[s_a]=0$. Vậy **trừ bao nhiêu cũng không làm lệch kết quả**.

Số $c$ này trong RL gọi là **baseline**. Thử vài giá trị với thang $10/11$:

| Trừ $c$ | Sydney | Canberra | Melbourne | Trung bình | Phương sai |
|---:|---:|---:|---:|---:|---:|
| 0 | $-3$ | 7.7 | $-3$ | 0.21 | 24.04 |
| 10 | 0 | 0.7 | 0 | 0.21 | 0.103 |
| 10.3 | 0.09 | 0.49 | 0.09 | 0.21 | 0.034 |
| 10.7 | 0.21 | 0.21 | 0.21 | 0.21 | 0 |
| 12 | 0.6 | $-0.7$ | 0.6 | 0.21 | 0.355 |

Cột trung bình không nhúc nhích. Cột phương sai giảm rồi lại tăng, và thấp nhất ở $c=10.7$.

Giá trị $c=10.3$ chính là điểm trung bình $J$ của mô hình. Trừ nó đi thì phương sai giảm từ $24.04$ xuống $0.034$, khoảng 700 lần. Ở ví dụ này nó chưa phải tốt nhất, nhưng rất gần, và dễ có trong tay.

!!! note "Đừng mong phương sai bằng 0 trong thực tế"
    Ở $c=10.7$, ba câu trả lời cho cùng một con số, nên phương sai bằng 0. Đó là do ví dụ quá nhỏ: chỉ có hai trường hợp khác nhau là đúng và sai, và ta chỉ xét một logit. Với logit của Sydney, mức tốt nhất là $c=10.3$ và phương sai còn $0.03$. Một baseline chung không thể tốt nhất cho mọi logit cùng lúc.

## 3. Nên trừ bao nhiêu

Vẽ phương sai theo $c$, ta được một parabol:

![Phương sai của ước lượng theo mức trừ c](../assets/a3-parabol.svg)

*Trung bình luôn là $0.21$ dù trừ bao nhiêu. Chỉ có độ dao động thay đổi.*

Vì sao là parabol? Đặt $X$ là đại lượng ta có, $Y$ là đại lượng có trung bình đã biết. Ở đây $X=r_as_a$, $Y=s_a$.

Nhắc lại, **hiệp phương sai** $\operatorname{Cov}(X,Y)=\mathbb E[XY]-\mathbb E[X]\,\mathbb E[Y]$ đo mức độ hai đại lượng cùng tăng cùng giảm. Nếu chúng độc lập thì nó bằng 0. Ở đây chúng không độc lập, nên khi tính phương sai của hiệu phải giữ lại số hạng này. Làm lại chứng minh Định lý A1.1 mà không bỏ số hạng $2\,\mathbb E[UV]$ thì được

$$
\operatorname{Var}(X-cY)=\operatorname{Var}(X)-2c\operatorname{Cov}(X,Y)+c^2\operatorname{Var}(Y) .
$$

Vế phải là hàm bậc hai theo $c$. Đạo hàm theo $c$ bằng 0 tại $c=\frac{\operatorname{Cov}(X,Y)}{\operatorname{Var}(Y)}$.

Thay số với thang $10/11$, dùng $\mathbb E[Y]=0$:

- $\operatorname{Cov}(X,Y)=\mathbb E[r_as_a^2]=0.5\times10\times0.09+0.3\times11\times0.49+0.2\times10\times0.09=2.247$.
- $\operatorname{Var}(Y)=\mathbb E[s_a^2]=0.21$.
- $c=2.247/0.21=10.7$, đúng như bảng.

!!! theorem "Định lý A3.1 (control variate)"
    Cho $X$ là ước lượng đang có, và $Y$ là đại lượng đo cùng lúc, có kỳ vọng đã biết, $\operatorname{Var}(Y)>0$. Với mọi hằng số $c$, đặt

    $$
    X_c=X-c\,\underbrace{(Y-\mathbb E[Y])}_{\text{phần biết chắc là lệch}} .
    $$

    Khi đó $\mathbb E[X_c]=\mathbb E[X]$. Phương sai nhỏ nhất đạt tại $c^*=\frac{\operatorname{Cov}(X,Y)}{\operatorname{Var}(Y)}$, và bằng

    $$
    \operatorname{Var}(X_{c^*})=\operatorname{Var}(X)-\frac{\operatorname{Cov}(X,Y)^2}{\operatorname{Var}(Y)} .
    $$

??? proof "Chứng minh"
    **Trung bình.** $\mathbb E[X_c]=\mathbb E[X]-c\,(\mathbb E[Y]-\mathbb E[Y])=\mathbb E[X]$.

    **Phương sai.** Trừ hằng số $\mathbb E[Y]$ không làm đổi phương sai, nên $\operatorname{Var}(X_c)=\operatorname{Var}(X-cY)$, là hàm bậc hai ở trên. Hệ số của $c^2$ là $\operatorname{Var}(Y)>0$ nên điểm đạo hàm bằng 0 là cực tiểu. Thay $c^*$ vào:

    $$
    \operatorname{Var}(X)-2\frac{\operatorname{Cov}^2}{\operatorname{Var}(Y)}+\frac{\operatorname{Cov}^2}{\operatorname{Var}(Y)}=\operatorname{Var}(X)-\frac{\operatorname{Cov}^2}{\operatorname{Var}(Y)}. \qquad\blacksquare
    $$

Ý tưởng bằng lời: $Y$ là một "nhân chứng". Ta biết trung bình thật của $Y$. Nếu lần này $Y$ ra cao hơn mức đó, và $X$ thường cao cùng với $Y$, thì chắc $X$ cũng đang cao quá. Ta trừ bớt.

## 4. Dao động đến từ đâu

Tới giờ ta mới xét một câu hỏi. Thực tế có cả một kho câu hỏi, câu dễ câu khó. Giả sử một nửa là câu **dễ** (mô hình đúng 90%), một nửa là câu **khó** (đúng 10%).

**Kỳ vọng có điều kiện** là trung bình khi đã biết trước một điều gì đó. Ở đây, điều biết trước là loại câu hỏi $Q$:

$$
\mathbb E[r\mid Q=\text{dễ}]=0.9,\qquad\mathbb E[r\mid Q=\text{khó}]=0.1 .
$$

Để ý $\mathbb E[r\mid Q]$ không phải một con số cố định. Nó phụ thuộc vào $Q$, mà $Q$ là ngẫu nhiên, nên bản thân nó cũng ngẫu nhiên: một nửa số lần là $0.9$, một nửa số lần là $0.1$. Vì vậy ta lấy trung bình của nó được: $\frac12(0.9+0.1)=0.5$, đúng bằng điểm trung bình toàn kho.

Giờ tính dao động. Chọn ngẫu nhiên một câu hỏi rồi trả lời một lần, xác suất đúng là $0.5$, nên phương sai là $0.5\times0.5=0.25$. Con số này gồm hai nguồn:

- **May rủi khi trả lời.** Đã biết câu hỏi rồi, điểm vẫn dao động. Câu dễ: $0.9\times0.1=0.09$. Câu khó: $0.1\times0.9=0.09$. Trung bình: $0.09$.
- **Bốc trúng câu dễ hay câu khó.** Mức $0.9$ và $0.1$ đều cách trung bình $0.5$ một khoảng $0.4$. Phương sai: $0.4^2=0.16$.

Cộng lại: $0.09+0.16=0.25$. Vừa đủ.

!!! theorem "Định lý A3.2 (kỳ vọng và phương sai toàn phần)"
    Với mọi $X$ có phương sai hữu hạn và mọi $Q$:

    $$
    \mathbb E[X]=\mathbb E\big[\mathbb E[X\mid Q]\big],\qquad
    \operatorname{Var}(X)=\underbrace{\mathbb E\big[\operatorname{Var}(X\mid Q)\big]}_{\text{dao động bên trong từng nhóm}}+\underbrace{\operatorname{Var}\big(\mathbb E[X\mid Q]\big)}_{\text{chênh lệch giữa các nhóm}} .
    $$

??? proof "Chứng minh"
    Viết $m(Q)=\mathbb E[X\mid Q]$.

    **Kỳ vọng.** Với $Q$ nhận hữu hạn giá trị: $\sum_qP(q)\,m(q)=\sum_qP(q)\sum_xx\,P(x\mid q)=\sum_xx\sum_qP(x,q)=\sum_xx\,P(x)=\mathbb E[X]$.

    **Phương sai.** Trong từng nhóm, $\mathbb E[X^2\mid Q]=\operatorname{Var}(X\mid Q)+m(Q)^2$. Lấy trung bình qua $Q$, dùng kết quả vừa chứng minh cho $X^2$:

    $$
    \mathbb E[X^2]=\mathbb E[\operatorname{Var}(X\mid Q)]+\mathbb E[m(Q)^2] .
    $$

    Trừ $\mathbb E[X]^2=\mathbb E[m(Q)]^2$ ở cả hai vế. Vế trái thành $\operatorname{Var}(X)$, còn $\mathbb E[m(Q)^2]-\mathbb E[m(Q)]^2=\operatorname{Var}(m(Q))$. $\blacksquare$

## 5. Dùng ngay: 16 câu hỏi hay 4 câu hỏi

Bạn chấm được 16 câu trả lời. Chia thế nào thì điểm trung bình đáng tin nhất?

Hỏi $m$ câu hỏi, mỗi câu $k$ lần. Trung bình $k$ lần trả lời chỉ làm giảm phần may rủi, từ $0.09$ xuống $0.09/k$. Phần khó dễ $0.16$ không giảm, vì cả $k$ lần đều cùng một câu hỏi. Sau đó lấy trung bình $m$ câu hỏi độc lập, mọi thứ chia cho $m$:

$$
\operatorname{Var}=\frac1m\Big(0.16+\frac{0.09}k\Big) .
$$

| Cách chia | Phương sai | Sai số |
|---|---:|---:|
| 16 câu hỏi × 1 lần | $(0.16+0.09)/16=0.0156$ | 0.125 |
| 4 câu hỏi × 4 lần | $(0.16+0.0225)/4=0.0456$ | 0.214 |

Đáp án câu dự đoán thứ hai: **16 câu hỏi khác nhau**. Muốn biết mô hình giỏi tới đâu thì nên hỏi rộng.

Vậy sao GRPO lại lấy nhiều câu trả lời cho **cùng một** câu hỏi? Vì mục đích khác. Khi huấn luyện, ta cần đạo hàm, và ở đó được phép trừ baseline. Có nhiều câu trả lời cho một câu hỏi thì tính được trung bình của riêng câu hỏi đó. Trừ nó đi thì điểm chỉ còn cho biết câu trả lời này hơn hay kém mức thường của **chính câu hỏi đó**, không còn lẫn chuyện câu hỏi dễ hay khó.

Có một điểm cần cẩn thận: trung bình nhóm có chứa cả điểm của câu đang xét. Bài F1 và F2 cho thấy điều đó chỉ làm đạo hàm nhỏ đi theo một hệ số cố định, không làm lệch hướng.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Trừ một baseline khỏi điểm không làm lệch đạo hàm ước lượng, vì trung bình của $\nabla\log\pi$ bằng 0. Nó chỉ thay đổi độ dao động.
    2. Điểm trung bình $J$ là baseline dễ có, và giúp rất nhiều khi điểm nằm xa 0. Nó thường không phải mức tốt nhất.
    3. Dao động gồm hai phần: bên trong từng câu hỏi, và giữa các câu hỏi. Hỏi lại cùng một câu chỉ giảm phần thứ nhất.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là A4: làm sao đo hai mô hình khác nhau bao nhiêu. Nếu bạn đi đường GRPO trong [đề cương](../de-cuong.md) thì sang thẳng [A6](06-importance-sampling.md).

---

## 6. So hai mô hình trên cùng một bộ câu hỏi

*Hữu ích mỗi khi bạn đọc một bảng benchmark.*

Bài A1 kết luận 36% so với 30% trên 100 câu là chưa đủ, và cần khoảng 490 câu cho mỗi bên. Phép tính đó giả sử hai mô hình làm hai bộ câu hỏi **khác nhau**. Thông thường ta cho chúng làm **cùng** một bộ. Khi đó có thêm thông tin để dùng.

Giả sử kết quả trên 100 câu hỏi chung như sau:

| | Bản mới đúng | Bản mới sai |
|---|---:|---:|
| **Bản cũ đúng** | 27 | 3 |
| **Bản cũ sai** | 9 | 61 |

Bản cũ đúng $27+3=30$ câu, bản mới đúng $27+9=36$ câu, như trước. Nhưng hầu hết các câu cho cùng kết quả ở cả hai bên. Chúng dễ cho cả hai hoặc khó cho cả hai.

Với mỗi câu hỏi, đặt $D$ là điểm bản mới trừ điểm bản cũ. $D$ bằng $+1$ ở 9 câu, $-1$ ở 3 câu, và $0$ ở 88 câu còn lại:

- Trung bình của $D$: $0.09-0.03=0.06$.
- Phương sai của $D$: $(0.09+0.03)-0.06^2=0.1164$.
- Độ lệch chuẩn của trung bình 100 câu: $\sqrt{0.1164/100}=0.034$.

Ở bài A1, độ lệch chuẩn là $0.066$. Giờ chỉ còn một nửa, với cùng số câu hỏi. Lý do nằm ở số hạng hiệp phương sai:

$$
\operatorname{Var}(D)=\underbrace{0.21}_{\text{bản cũ}}+\underbrace{0.2304}_{\text{bản mới}}-2\times\underbrace{0.162}_{\operatorname{Cov}}=0.1164,\qquad\operatorname{Cov}=0.27-0.3\times0.36 .
$$

Câu hỏi khó làm cả hai cùng sai, câu dễ làm cả hai cùng đúng. Khi trừ, phần dao động chung đó mất đi. Đây chính là ý control variate: mô hình cũ làm "nhân chứng" cho mô hình mới.

Chênh lệch $0.06$ giờ bằng khoảng $1.8$ lần độ lệch chuẩn. Vẫn chưa tới mốc hai lần, nhưng để đạt mốc đó chỉ cần khoảng $0.1164/0.03^2\approx130$ câu, thay vì 490 câu cho mỗi bên.

## 7. Tự chạy thử

Đoạn code chạy 200 000 lượt lấy mẫu một câu trả lời, rồi in trung bình và phương sai của ước lượng với từng mức trừ. Thử đổi `r` thành `[0, 1, 0]`, đổi các mức trừ thành `(0, 0.3, 0.7, 1)`, rồi tìm lại mức tốt nhất.

```python
import numpy as np

rng = np.random.default_rng(0)
pi = np.array([0.5, 0.3, 0.2])
r = np.array([10.0, 11.0, 10.0])
s = np.array([-0.3, 0.7, -0.3])  # đạo hàm của log xác suất theo logit Canberra
a = rng.choice(3, size=200_000, p=pi)
for c in (0, 10, 10.3, 10.7, 12):
    uoc_luong = (r[a] - c) * s[a]
    print(c, uoc_luong.mean().round(3), uoc_luong.var().round(3))
```

Dòng $c=0$ có trung bình lệch khỏi $0.21$ nhiều nhất, dù đã lấy 200 000 mẫu. Đó là phương sai lớn nhìn thấy bằng mắt.

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Baseline làm đạo hàm lệch đi một chút để đổi lấy ổn định."** Không lệch chút nào, miễn là baseline không phụ thuộc vào câu trả lời đang xét. Nếu nó phụ thuộc thì mới có thể lệch.
    - **"Trừ càng nhiều càng tốt."** Bảng ở mục 2 cho thấy trừ $12$ tệ hơn trừ $10$.
    - **"Trừ điểm trung bình thì luôn hơn không trừ."** Không phải luôn luôn. Lấy thang $0/1$ và mô hình đã đúng 90%. Với logit của đáp án đúng, không trừ thì phương sai là $0.0009$, còn trừ $J=0.9$ thì là $0.0576$. Mức tốt nhất ở đây là $0.1$.
    - **"Chấm 16 câu trả lời là có 16 mẫu độc lập."** Chỉ đúng khi 16 câu hỏi được chọn độc lập.

## 9. Bài tập

1. **(Cơ bản)** Với thang $10/11$, trừ $c=10.5$. Tính ba giá trị $(r_a-c)s_a$, trung bình và phương sai.

    ??? success "Lời giải"
        Sydney: $-0.5\times(-0.3)=0.15$. Canberra: $0.5\times0.7=0.35$. Melbourne: $0.15$.

        Trung bình: $0.7\times0.15+0.3\times0.35=0.105+0.105=0.21$.

        Phương sai: $0.7\times0.15^2+0.3\times0.35^2-0.21^2=0.01575+0.03675-0.0441=0.0084$.

2. **(Cơ bản)** Kho có 80% câu dễ (luôn đúng) và 20% câu khó (đúng 50%). Tính điểm trung bình toàn kho, rồi tách phương sai thành hai phần.

    ??? success "Lời giải"
        Trung bình: $0.8\times1+0.2\times0.5=0.9$. Phương sai tổng: $0.9\times0.1=0.09$.

        - Bên trong: câu dễ $0$, câu khó $0.25$. Trung bình: $0.2\times0.25=0.05$.
        - Giữa các nhóm: $0.8\times(1-0.9)^2+0.2\times(0.5-0.9)^2=0.008+0.032=0.04$.

        Cộng lại: $0.05+0.04=0.09$.

3. **(Trung bình)** Làm lại mục 3 cho logit của **Sydney**, nơi $s=(0.5,\ -0.5,\ -0.5)$. Mức trừ tốt nhất là bao nhiêu? Vì sao lần này nó đúng bằng $J$?

    ??? success "Lời giải"
        $s_a^2=0.25$ với mọi đáp án, nên $\operatorname{Cov}(X,Y)=\mathbb E[r_as_a^2]=0.25\,\mathbb E[r_a]$ và $\operatorname{Var}(Y)=0.25$. Vậy $c^*=\mathbb E[r_a]=J=10.3$.

        Tổng quát, $c^*=\frac{\mathbb E[r_as_a^2]}{\mathbb E[s_a^2]}$ là một trung bình của điểm, với trọng số $s_a^2$. Khi trọng số đó như nhau ở mọi đáp án thì nó thành trung bình thường.

4. **(Khó)** Soạn một câu hỏi mới tốn 4 phút, chấm một câu trả lời tốn 1 phút. Bạn có 30 phút, và kho câu hỏi như ở mục 4. Trong ba cách, mỗi câu hỏi trả lời $k=1$, $2$ hay $6$ lần, cách nào cho sai số nhỏ nhất?

    ??? success "Lời giải"
        Mỗi câu hỏi tốn $4+k$ phút, nên hỏi được $m=30/(4+k)$ câu.

        | $k$ | $m$ | Phương sai $\frac1m(0.16+0.09/k)$ |
        |---:|---:|---:|
        | 1 | 6 | 0.0417 |
        | 2 | 5 | 0.0410 |
        | 6 | 3 | 0.0583 |

        Cách $k=2$ nhỉnh hơn một chút. Khi câu hỏi mới đắt, hỏi lại một lần cũng đáng. Nhưng hỏi lại 6 lần thì phí, vì phần $0.16$ không giảm.
