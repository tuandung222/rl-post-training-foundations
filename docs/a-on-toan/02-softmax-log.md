# A2. Softmax và đạo hàm của log xác suất

!!! abstract "Học xong bài này"
    - Biết vì sao các giải thuật RL luôn làm việc với **log** xác suất chứ không phải xác suất.
    - Tự suy ra được đạo hàm của $\log\pi_a$ theo mọi logit, chỉ trong hai dòng.
    - Tính tay được một bước SFT, và thấy một bước RL khác nó đúng ở một con số.

    **Cần biết trước:** [bài 0](../index.md), và đạo hàm của $\ln x$ là $1/x$.

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Tăng logit của Canberra một chút. Sydney ($0.5$) và Melbourne ($0.2$) đều mất xác suất. Đáp án nào mất **phần trăm** nhiều hơn so với chính nó?
    2. Đạo hàm của $\log\pi$ là một vector. Lấy trung bình vector này qua mọi đáp án, có trọng số là xác suất, thì được gì?

## 1. Đổi theo tỉ lệ, không theo lượng

Ở bài 0, ta tăng logit của Canberra thêm $0.1$ và nhìn ba xác suất thay đổi. Xem lại bảng đó, lần này thêm hai cột:

| Đáp án | Cũ | Mới | Mới trừ cũ | Mới chia cũ |
|---|---:|---:|---:|---:|
| Sydney | 0.5 | 0.4847 | $-0.0153$ | 0.969 |
| Canberra | 0.3 | 0.3214 | $+0.0214$ | 1.071 |
| Melbourne | 0.2 | 0.1939 | $-0.0061$ | 0.969 |

Nhìn cột "mới trừ cũ" thì Sydney mất nhiều hơn Melbourne. Nhìn cột "mới chia cũ" thì hai đáp án mất **cùng một tỉ lệ**: mỗi đáp án giảm khoảng 3.1% so với chính nó.

Điều này không phải ngẫu nhiên. Trọng số $5$ của Sydney và $2$ của Melbourne không đổi. Chỉ có tổng tăng từ $10$ lên $10.316$. Cả hai cùng bị chia cho một số lớn hơn, nên cùng nhân với $10/10.316=0.969$.

Đó là đáp án câu dự đoán đầu: **bằng nhau**. Với softmax, đo thay đổi bằng tỉ lệ thì mọi thứ gọn hơn đo bằng hiệu. Và công cụ để đo tỉ lệ là logarit.

## 2. Log biến phép nhân thành phép cộng

Bài này dùng log cơ số $e$, viết là $\log$ hay $\ln$ đều được. Ta cần hai tính chất quen thuộc.

**Tính chất 1: thay đổi nhỏ của $\log x$ chính là thay đổi tương đối của $x$.** Vì đạo hàm của $\ln x$ là $1/x$, nên

$$
\text{thay đổi của }\ln x\approx\frac{\text{thay đổi của }x}{x} .
$$

Kiểm tra với Sydney: $\ln0.4847-\ln0.5=-0.031$, đúng là khoảng $-3.1\%$. Với Melbourne, $\ln0.1939-\ln0.2=-0.031$, cũng vậy.

**Tính chất 2: log của tích bằng tổng các log.** Xác suất của một câu trả lời là tích xác suất của từng token. Ví dụ một câu ba token:

$$
0.9\times0.5\times0.8=0.36,\qquad\underbrace{-0.105}_{\ln0.9}\;\underbrace{-\,0.693}_{\ln0.5}\;\underbrace{-\,0.223}_{\ln0.8}=-1.02=\ln0.36 .
$$

Cộng dễ lấy đạo hàm hơn nhân. Nó cũng dễ cho máy tính hơn: một câu 200 token, mỗi token có xác suất $0.5$, thì cả câu có xác suất khoảng $6\times10^{-61}$. Số này nhỏ hơn mọi số dương mà kiểu float32 lưu được, nên máy ghi thành 0. Còn log của nó là $-138.6$, một con số bình thường.

## 3. Đạo hàm của log xác suất

Giờ lấy log của công thức softmax. Phép chia thành phép trừ:

$$
\pi_a=\frac{e^{z_a}}T\quad\Longrightarrow\quad\log\pi_a=z_a-\log T,\qquad T=\sum_be^{z_b} .
$$

Có hai số hạng, lấy đạo hàm từng cái theo logit $z_b$:

- **Số hạng $z_a$.** Đạo hàm là $1$ nếu $b$ chính là $a$, và $0$ nếu không.
- **Số hạng $\log T$.** Đạo hàm là $\frac1T\cdot\frac{\partial T}{\partial z_b}=\frac{e^{z_b}}T=\pi_b$.

Trừ hai kết quả cho nhau là xong. Viết cho cả ba đáp án, mỗi dòng là một vector đạo hàm:

| Đạo hàm của | theo $z_{\text{Syd}}$ | theo $z_{\text{Can}}$ | theo $z_{\text{Mel}}$ |
|---|---:|---:|---:|
| $\log\pi_{\text{Syd}}$ | $1-0.5=0.5$ | $-0.3$ | $-0.2$ |
| $\log\pi_{\text{Can}}$ | $-0.5$ | $1-0.3=0.7$ | $-0.2$ |
| $\log\pi_{\text{Mel}}$ | $-0.5$ | $-0.3$ | $1-0.2=0.8$ |

Để viết gọn, gọi $e_a$ là vector có số $1$ ở vị trí $a$ và $0$ ở mọi chỗ khác. Với Canberra, $e_{\text{Can}}=(0,1,0)$. Ký hiệu $\nabla_z$ là vector gồm các đạo hàm riêng theo từng logit, tức là một dòng của bảng.

!!! theorem "Định lý A2.1 (đạo hàm của log xác suất)"
    Với $\pi$ tính bằng softmax từ các logit $z$:

    $$
    \nabla_z\log\pi_a=\underbrace{e_a}_{\text{đáp án đang xét}}-\underbrace{\pi}_{\text{xác suất hiện tại}} .
    $$

??? proof "Chứng minh"
    Hai gạch đầu dòng ở trên cho $\frac{\partial\log\pi_a}{\partial z_b}=[b=a]-\pi_b$, trong đó $[b=a]$ bằng $1$ khi $b=a$ và bằng $0$ khi khác. Ghép mọi $b$ thành vector thì $[b=a]$ thành $e_a$, còn $\pi_b$ thành $\pi$. $\blacksquare$

Đọc dòng Canberra, $(-0.5,\ 0.7,\ -0.2)$, như một mệnh lệnh: *muốn Canberra dễ xuất hiện hơn thì đẩy logit của nó lên $0.7$, đẩy hai logit kia xuống*. Mức đẩy có hai điều đáng nhớ:

- Con số $0.7$ là phần Canberra **còn thiếu** để đạt xác suất 1. Khi nó đã gần 1 thì gần như không đẩy nữa.
- Mỗi dòng cộng lại bằng 0. Đẩy một đáp án lên thì luôn kéo các đáp án khác xuống.

## 4. Trung bình của nó bằng 0

Mô hình trả lời Sydney 50% số lần, Canberra 30%, Melbourne 20%. Lấy trung bình ba dòng của bảng trên theo đúng trọng số đó. Cột thứ nhất:

$$
0.5\times0.5+0.3\times(-0.5)+0.2\times(-0.5)=0.25-0.15-0.10=0 .
$$

Cột thứ hai: $-0.15+0.21-0.06=0$. Cột thứ ba: $-0.10-0.06+0.16=0$. Cả ba đều bằng 0, và đó là đáp án câu dự đoán thứ hai.

Trong định lý dưới đây, $a\sim\pi$ nghĩa là đáp án $a$ được chọn ngẫu nhiên theo các xác suất $\pi$. Còn $\theta$ là mọi tham số của mô hình, gom thành một vector.

!!! theorem "Định lý A2.2 (trung bình của đạo hàm log xác suất)"
    Với mọi mô hình có tham số $\theta$, không chỉ softmax trên logit:

    $$
    \mathbb E_{a\sim\pi}\big[\nabla_\theta\log\pi(a)\big]=0 .
    $$

??? proof "Chứng minh"
    Vì $\nabla\log\pi(a)=\frac{\nabla\pi(a)}{\pi(a)}$, nên khi nhân với xác suất thì mẫu số bị triệt tiêu:

    $$
    \sum_a\pi(a)\,\nabla\log\pi(a)=\sum_a\nabla\pi(a)=\nabla\underbrace{\sum_a\pi(a)}_{\text{luôn bằng }1}=\nabla1=0 .
    $$

    Ta đổi được chỗ tổng và đạo hàm vì tổng có hữu hạn số hạng. $\blacksquare$

Lý do nằm ở một câu: **tổng xác suất luôn bằng 1, nên không thể đẩy mọi đáp án cùng lên**. Nếu thưởng cho mọi câu trả lời như nhau, thì các lực đẩy triệt tiêu nhau, và mô hình không đi đâu cả.

Kết quả này trông nhỏ, nhưng là lý do ta được phép trừ baseline ở bài A3 và C2.

## 5. Dùng ngay: một bước SFT và một bước RL

**SFT** (supervised fine-tuning) cho mô hình xem lời giải mẫu "Canberra" và bảo nó tăng $\log\pi_{\text{Can}}$. Hướng đẩy là đúng dòng thứ hai của bảng. Lấy learning rate bằng 1:

| Đáp án | Logit cũ | Cộng thêm | Logit mới | Trọng số mới | Xác suất mới |
|---|---:|---:|---:|---:|---:|
| Sydney | 1.609 | $-0.5$ | 1.109 | 3.03 | 0.283 |
| Canberra | 1.099 | $+0.7$ | 1.799 | 6.04 | 0.564 |
| Melbourne | 0.693 | $-0.2$ | 0.493 | 1.64 | 0.153 |

Một bước SFT đưa Canberra từ $0.3$ lên $0.564$. Còn một bước RL ở bài 0 chỉ lên được $0.374$. Đặt hai hướng đẩy cạnh nhau:

| | Sydney | Canberra | Melbourne |
|---|---:|---:|---:|
| SFT | $-0.5$ | $+0.7$ | $-0.2$ |
| RL (bài 0) | $-0.15$ | $+0.21$ | $-0.06$ |

Hai hướng **giống hệt nhau**, chỉ khác độ dài: RL bằng đúng $0.3$ lần SFT. Con số $0.3$ là xác suất mô hình tự trả lời đúng. (Hai hướng trùng nhau vì ở đây chỉ một đáp án có điểm. Khi nhiều đáp án cùng có điểm thì chúng có thể khác nhau.)

Hiểu vì sao cũng dễ. SFT luôn được cho xem đáp án đúng. Còn RL chỉ học được từ Canberra khi mô hình **tự** nói ra Canberra, và chuyện đó chỉ xảy ra 30% số lần.

Viết thành công thức. Từ $\nabla\pi_a=\pi_a\nabla\log\pi_a$, đạo hàm của điểm trung bình là

$$
\nabla J=\sum_ar_a\nabla\pi_a=\sum_a\underbrace{\pi_a}_{\text{xác suất}}\cdot\underbrace{r_a\,\nabla\log\pi_a}_{\text{tính được cho từng câu}}=\mathbb E_{a\sim\pi}\big[r_a\nabla\log\pi_a\big] .
$$

Hãy để ý dạng của vế phải: nó là một **kỳ vọng**. Mà bài A1 đã dạy cách đoán kỳ vọng, đó là lấy vài mẫu rồi tính trung bình. Vậy ta không cần cộng qua $10^{470}$ câu trả lời nữa. Đây là ý chính của bài C1, và là lý do log xác suất có mặt trong REINFORCE, PPO và GRPO.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. $\nabla_z\log\pi_a=e_a-\pi$: đẩy đáp án đang xét lên phần còn thiếu, kéo các đáp án khác xuống theo xác suất của chúng.
    2. Trung bình của vector này bằng 0, vì tổng xác suất luôn bằng 1.
    3. Nhờ log, đạo hàm của điểm trung bình trở thành một kỳ vọng, nên ước lượng được từ vài mẫu.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là A3: ước lượng từ vài mẫu thì dao động mạnh, và cách làm nó bớt dao động mà không cần thêm mẫu.

---

## 6. Đạo hàm này dao động bao nhiêu

*Dùng lại ở bài C4, khi đi tìm độ dài bước an toàn.*

Trung bình của $e_a-\pi$ bằng 0. Vậy nó dao động quanh 0 mạnh tới đâu? Với một vector, câu trả lời là một ma trận: phương sai của từng thành phần nằm trên đường chéo, hiệp phương sai của từng cặp nằm ngoài đường chéo.

Tính thử hai ô cho ví dụ của ta:

- Ô (Canberra, Canberra): $0.5\times0.3^2+0.3\times0.7^2+0.2\times0.3^2=0.21$.
- Ô (Sydney, Canberra): $0.5\times(0.5)(-0.3)+0.3\times(-0.5)(0.7)+0.2\times(-0.5)(-0.3)=-0.15$.

Làm nốt các ô còn lại:

$$
F=\begin{pmatrix}0.25&-0.15&-0.10\\-0.15&0.21&-0.06\\-0.10&-0.06&0.16\end{pmatrix} .
$$

Đường chéo là $\pi_a(1-\pi_a)$, các ô khác là $-\pi_a\pi_b$. Đó cũng chính là những con số ta gặp khi lấy đạo hàm của xác suất ở bài 0.

!!! theorem "Mệnh đề A2.3 (hai cách ra cùng một ma trận)"
    Với softmax, ký hiệu $\operatorname{diag}(\pi)$ là ma trận có $\pi$ trên đường chéo:

    $$
    \underbrace{\mathbb E_{a\sim\pi}\big[(e_a-\pi)(e_a-\pi)^\top\big]}_{\text{mức dao động của đạo hàm bậc nhất}}=\operatorname{diag}(\pi)-\pi\pi^\top=\underbrace{-\nabla_z^2\log\pi_a}_{\text{đạo hàm bậc hai, đổi dấu}} .
    $$

??? proof "Chứng minh"
    **Vế trái.** Khai triển tích: $e_ae_a^\top-e_a\pi^\top-\pi e_a^\top+\pi\pi^\top$. Lấy trung bình với $\mathbb E[e_a]=\pi$ và $\mathbb E[e_ae_a^\top]=\operatorname{diag}(\pi)$, ta còn $\operatorname{diag}(\pi)-\pi\pi^\top-\pi\pi^\top+\pi\pi^\top$.

    **Vế phải.** Lấy đạo hàm của $e_a-\pi$ thêm một lần. Vector $e_a$ là hằng số, nên chỉ còn $-\frac{\partial\pi_b}{\partial z_c}$. Theo chứng minh Mệnh đề 0.1, $\frac{\partial\pi_b}{\partial z_c}$ bằng $\pi_b-\pi_b^2$ khi $b=c$ và bằng $-\pi_b\pi_c$ khi $b\ne c$, tức là đúng ô $(b,c)$ của $\operatorname{diag}(\pi)-\pi\pi^\top$. $\blacksquare$

Ma trận này tên là **ma trận Fisher**. Hiện giờ chỉ cần nhớ nó xuất hiện từ hai phía khác nhau: độ dao động của đạo hàm bậc nhất, và độ cong của log xác suất.

## 7. Tự chạy thử

Đoạn code kiểm tra bảng ở mục 3 bằng cách vặn thử từng logit, rồi tính trung bình ở mục 4. Thử đổi `z` thành ba số bất kỳ.

```python
import numpy as np


def log_softmax(z):
    return z - np.log(np.exp(z).sum())


z = np.log([5.0, 3.0, 2.0])
pi = np.exp(log_softmax(z))
h = 1e-5
bang = np.zeros((3, 3))
for b in range(3):
    buoc = h * np.eye(3)[b]
    bang[:, b] = (log_softmax(z + buoc) - log_softmax(z - buoc)) / (2 * h)
print(bang.round(3))
print("công thức e_a - pi:\n", (np.eye(3) - pi).round(3))
print("trung bình:", (pi @ bang).round(6))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Dùng log chỉ để máy tính khỏi bị tràn số."** Đó là một lợi ích, nhưng lý do chính là $\nabla\pi=\pi\nabla\log\pi$. Nhờ nó, đạo hàm của $J$ mới viết được thành kỳ vọng.
    - **"Trung bình của đạo hàm bằng 0 thì không học được gì."** Nó bằng 0 khi mọi đáp án được nhân với cùng một điểm. Khi điểm $r_a$ khác nhau thì trung bình thường khác 0, và đó là hướng học.
    - **"$\nabla\log\pi$ cho biết đáp án nào tốt."** Nó chỉ cho biết phải làm gì để một đáp án **dễ xuất hiện hơn**. Đáp án tốt hay xấu do điểm $r$ quyết định.

## 9. Bài tập

1. **(Cơ bản)** Mô hình có $\pi=(0.7,\ 0.2,\ 0.1)$. Viết ba vector $\nabla_z\log\pi_a$, rồi kiểm tra trung bình của cột thứ nhất.

    ??? success "Lời giải"
        - Đáp án 1: $(0.3,\ -0.2,\ -0.1)$
        - Đáp án 2: $(-0.7,\ 0.8,\ -0.1)$
        - Đáp án 3: $(-0.7,\ -0.2,\ 0.9)$

        Cột thứ nhất: $0.7\times0.3+0.2\times(-0.7)+0.1\times(-0.7)=0.21-0.14-0.07=0$.

2. **(Cơ bản)** Mô hình đã trả lời Canberra với xác suất $0.99$. Một bước SFT sẽ đẩy logit của Canberra lên bao nhiêu, với learning rate bằng 1? So với lúc xác suất là $0.3$.

    ??? success "Lời giải"
        Đẩy $1-0.99=0.01$, so với $0.7$ lúc trước, tức yếu hơn 70 lần. SFT gần như dừng lại khi mô hình đã thuộc đáp án.

3. **(Trung bình)** Một mô hình thật không có ba logit riêng, mà tính logit từ tham số chung. Giả sử chỉ có **một** tham số $\theta$, với $z_{\text{Syd}}=\theta+c_1$, $z_{\text{Can}}=2\theta+c_2$, $z_{\text{Mel}}=c_3$ ($c_1,c_2,c_3$ là hằng số). Ở thời điểm xác suất là $(0.5,0.3,0.2)$, tính $\frac{d}{d\theta}\log\pi_a$ cho từng đáp án, rồi kiểm tra Định lý A2.2.

    ??? success "Lời giải"
        Dùng đạo hàm hàm hợp: nhân mỗi vector $e_a-\pi$ với tốc độ thay đổi của ba logit theo $\theta$, là $(1,2,0)$.

        - Sydney: $0.5\times1-0.3\times2=-0.1$
        - Canberra: $-0.5\times1+0.7\times2=0.9$
        - Melbourne: $-0.5\times1-0.3\times2=-1.1$

        Trung bình: $0.5\times(-0.1)+0.3\times0.9+0.2\times(-1.1)=-0.05+0.27-0.22=0$.

        Để ý: tăng $\theta$ làm logit của Sydney tăng, mà $\log\pi_{\text{Syd}}$ lại giảm, vì Canberra tăng nhanh hơn. Khi dùng chung tham số, không thể nhìn từng logit riêng lẻ.

4. **(Khó)** Nhiều hệ thống lấy mẫu với **temperature** $\tau$: $\pi_a\propto e^{z_a/\tau}$. Suy ra $\nabla_z\log\pi_a$, rồi tính cho Canberra khi $\tau=0.5$ với logit của ví dụ.

    ??? success "Lời giải"
        Đặt $u=z/\tau$. Theo Định lý A2.1, đạo hàm theo $u$ là $e_a-\pi$. Đạo hàm hàm hợp thêm thừa số $\frac1\tau$:

        $$
        \nabla_z\log\pi_a=\frac{e_a-\pi}\tau .
        $$

        Với $\tau=0.5$ thì trọng số là $e^{2z}$, tức bình phương trọng số cũ: $25,\ 9,\ 4$, tổng $38$. Xác suất: $(0.658,\ 0.237,\ 0.105)$. Đạo hàm cho Canberra: $2\times(-0.658,\ 0.763,\ -0.105)\approx(-1.32,\ 1.53,\ -0.21)$.

        Temperature thấp làm phân phối nhọn hơn, và làm log xác suất nhạy hơn với logit.
