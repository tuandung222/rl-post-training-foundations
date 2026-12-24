# A1. Kỳ vọng và lấy mẫu

!!! abstract "Học xong bài này"
    - Biết điểm trung bình của vài câu trả lời đáng tin tới đâu, và tính được sai số của nó.
    - Tự suy ra được vì sao muốn sai số giảm một nửa thì phải chấm gấp **bốn** lần số câu.
    - Nhìn hai con số 30% và 36% mà biết đã đủ cơ sở để nói mô hình tốt lên hay chưa.

    **Cần biết trước:** [bài 0](../index.md). Kỳ vọng và phương sai sẽ được nhắc lại từ đầu.

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Chấm 4 câu trả lời rồi lấy trung bình. Muốn sai số giảm một nửa thì cần chấm bao nhiêu câu?
    2. Phiên bản cũ trả lời đúng 30 trên 100 câu. Phiên bản mới đúng 36 trên 100 câu. Đã đủ để nói bản mới tốt hơn chưa?

## 1. Chỉ được chấm vài câu

Ở bài 0, ta tính điểm trung bình $J=0.3$ bằng cách cộng qua mọi đáp án. Với một LLM thật thì không làm được, vì có quá nhiều câu trả lời. Ta chỉ có thể hỏi vài lần, chấm từng câu, rồi lấy trung bình.

Thử với mô hình ở bài 0: Sydney 0.5, Canberra 0.3, Melbourne 0.2, và chỉ Canberra được 1 điểm. Hỏi 4 lần rồi lấy trung bình, sau đó làm lại từ đầu, tổng cộng 8 lượt. Đây là kết quả của một lần chạy trên máy (S, C, M là chữ cái đầu của ba đáp án):

| Lượt | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 4 câu trả lời | SSMC | SSSS | CSSC | SCCM | SCCS | SMSS | MCSC | SCSS |
| Trung bình | 0.25 | 0 | 0.5 | 0.5 | 0.5 | 0 | 0.5 | 0.25 |

Cùng một mô hình, mà lúc được $0$, lúc được $0.5$. Không lượt nào ra đúng $0.3$. Mà cũng không thể ra được, vì trung bình của 4 số 0 hoặc 1 chỉ có thể là $0$, $0.25$, $0.5$, $0.75$ hoặc $1$.

Vậy con số này còn dùng được không? Để trả lời, ta cần hai công cụ: một cái cho biết nó **nhắm vào đâu**, một cái cho biết nó **dao động bao nhiêu**.

## 2. Kỳ vọng: nhắm vào đâu

**Kỳ vọng** của một đại lượng ngẫu nhiên $X$ là trung bình có trọng số của các giá trị, với trọng số là xác suất:

$$
\mathbb E[X]=\sum_x x\cdot P(X=x) .
$$

Điểm $r$ của một câu trả lời có $\mathbb E[r]=0\times0.7+1\times0.3=0.3$. Đó chính là $J$ ở bài 0.

Còn **trung bình của 4 câu** thì có kỳ vọng bằng bao nhiêu? Hãy liệt kê mọi khả năng, giả sử 4 câu **độc lập**, tức kết quả câu này không ảnh hưởng câu kia.

Lấy trường hợp đúng một câu làm mẫu. Nếu câu đúng là câu đầu tiên, xác suất là $0.3\times0.7\times0.7\times0.7=0.1029$. Câu đúng có thể nằm ở 4 vị trí, nên tổng cộng là $4\times0.1029=0.4116$. Các trường hợp khác đếm tương tự (đây là phân phối nhị thức ở môn xác suất):

| Số câu đúng | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Trung bình | 0 | 0.25 | 0.5 | 0.75 | 1 |
| Xác suất | 0.2401 | 0.4116 | 0.2646 | 0.0756 | 0.0081 |
| Nhân lại | 0 | 0.1029 | 0.1323 | 0.0567 | 0.0081 |

Cộng dòng cuối: $0.1029+0.1323+0.0567+0.0081=0.3$. Đúng bằng $J$.

Từng lượt thì lệch, nhưng **tính trung bình qua mọi kết quả có thể, theo đúng xác suất của chúng, thì đúng**. (Riêng 8 lượt ở trên có trung bình $0.3125$: gần đúng, vì mới có 8 lượt.) Một cách đoán có tính chất này được gọi là **không chệch** (*unbiased*).

Từ này sẽ gặp lại rất nhiều. Nhiều mẹo trong RL là đổi cách đoán để bớt dao động. Có mẹo vẫn giữ được không chệch (bài C2), có mẹo chấp nhận chệch một chút để đổi lấy ổn định (bài B4 và C3).

Ta không cần liệt kê như trên mỗi lần, nhờ một tính chất rất tiện: **kỳ vọng của tổng bằng tổng các kỳ vọng**.

$$
\mathbb E[X+Y]=\mathbb E[X]+\mathbb E[Y],\qquad\mathbb E[cX]=c\,\mathbb E[X] .
$$

Vậy trung bình của 4 câu có kỳ vọng $\frac14(0.3+0.3+0.3+0.3)=0.3$. Với $n$ câu bất kỳ cũng thế.

## 3. Phương sai: dao động bao nhiêu

Chỉ biết "đúng về trung bình" thì chưa đủ. Chấm một câu rồi lấy luôn điểm của nó cũng là cách đoán không chệch, mà kết quả chỉ có thể là 0 hoặc 1.

**Phương sai** đo mức dao động: lấy khoảng cách tới kỳ vọng, bình phương lên, rồi tính trung bình.

$$
\operatorname{Var}(X)=\mathbb E\big[(X-\mathbb E[X])^2\big] .
$$

Với điểm của **một** câu:

| Kết quả | Xác suất | Cách $0.3$ bao xa | Bình phương | Nhân với xác suất |
|---|---:|---:|---:|---:|
| 1 điểm | 0.3 | $+0.7$ | 0.49 | 0.147 |
| 0 điểm | 0.7 | $-0.3$ | 0.09 | 0.063 |

Cộng lại: phương sai là $0.21$. Con số này không cùng đơn vị với điểm, vì đã bình phương. Lấy căn để trở về đơn vị cũ: $\sqrt{0.21}\approx0.46$. Đó là **độ lệch chuẩn**, cho biết một lần chấm thường lệch khỏi $0.3$ cỡ nào.

Làm lại phép tính với tỉ lệ đúng $p$ bất kỳ, ta được một công thức gọn đáng nhớ:

$$
\operatorname{Var}=p\,(1-p)^2+(1-p)\,p^2=p(1-p)\underbrace{\big[(1-p)+p\big]}_{1}=p(1-p) .
$$

Với $p=0.3$: $0.3\times0.7=0.21$, đúng như trên.

**Hai câu thì sao?** Cộng điểm của hai câu trả lời độc lập:

| Tổng điểm | Xác suất | Cách $0.6$ bao xa | Bình phương × xác suất |
|---:|---:|---:|---:|
| 0 | $0.7\times0.7=0.49$ | $-0.6$ | 0.1764 |
| 1 | $2\times0.3\times0.7=0.42$ | $+0.4$ | 0.0672 |
| 2 | $0.3\times0.3=0.09$ | $+1.4$ | 0.1764 |

Cộng lại: $0.42$, đúng **gấp đôi** $0.21$. Khi các câu độc lập, phương sai cộng lại được:

$$
\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y).
$$

Nhưng ta cần phương sai của **trung bình**, không phải của tổng. Chia tổng cho 2 thì mọi khoảng cách giảm một nửa, nên **bình phương** khoảng cách giảm 4 lần: $0.42/4=0.105$. So với $0.21$ của một câu, phương sai còn một nửa.

Đó là toàn bộ bí mật của việc lấy mẫu. Cộng $n$ câu làm phương sai tăng $n$ lần. Chia cho $n$ làm phương sai giảm $n^2$ lần. Gộp lại, phương sai giảm $n$ lần.

## 4. Sai số giảm theo căn bậc hai

!!! theorem "Định lý A1.1 (trung bình của n mẫu)"
    Cho $X_1,\dots,X_n$ độc lập, cùng kỳ vọng $\mu$ và cùng phương sai $\sigma^2$. Trung bình $\bar X=\frac1n(X_1+\dots+X_n)$ thỏa

    $$
    \underbrace{\mathbb E[\bar X]=\mu}_{\text{nhắm đúng chỗ}},\qquad\underbrace{\operatorname{Var}(\bar X)=\frac{\sigma^2}n}_{\text{dao động ít dần}},\qquad\text{độ lệch chuẩn của }\bar X=\frac{\sigma}{\sqrt n} .
    $$

??? proof "Chứng minh"
    **Kỳ vọng.** Kỳ vọng của tổng bằng tổng kỳ vọng: $\mathbb E[\bar X]=\frac1n\cdot n\mu=\mu$. Bước này không cần các mẫu độc lập.

    **Phương sai của tổng hai biến.** Đặt $U=X-\mathbb E[X]$ và $V=Y-\mathbb E[Y]$, cả hai có kỳ vọng 0. Khi đó

    $$
    \operatorname{Var}(X+Y)=\mathbb E[(U+V)^2]=\mathbb E[U^2]+2\,\mathbb E[UV]+\mathbb E[V^2] .
    $$

    Khi $X$ và $Y$ độc lập, $\mathbb E[UV]=\mathbb E[U]\,\mathbb E[V]=0$, chỉ còn tổng hai phương sai. Lặp lại cho $n$ biến được $\operatorname{Var}(X_1+\dots+X_n)=n\sigma^2$.

    **Chia cho $n$.** Vì $\operatorname{Var}(cX)=c^2\operatorname{Var}(X)$, ta có $\operatorname{Var}(\bar X)=\frac1{n^2}\cdot n\sigma^2=\frac{\sigma^2}n$. $\blacksquare$

Từ đây, *sai số* được hiểu là độ lệch chuẩn của trung bình. Áp dụng cho mô hình của ta, $\sigma=\sqrt{0.21}\approx0.458$:

| Số câu $n$ | 1 | 4 | 16 | 100 | 400 | 10 000 |
|---|---:|---:|---:|---:|---:|---:|
| Sai số | 0.458 | 0.229 | 0.115 | 0.046 | 0.023 | 0.0046 |

![Phân phối của điểm trung bình khi chấm 4, 16 và 100 câu](../assets/a1-trung-binh.svg)

*Vạch cam là giá trị thật $0.3$. Chấm càng nhiều câu, các kết quả càng tụ lại quanh nó.*

Đáp án câu dự đoán đầu: muốn sai số giảm một nửa phải chấm **16 câu**, gấp bốn lần, không phải gấp đôi. Vì sai số chia cho $\sqrt n$, mà $\sqrt4=2$.

Quy luật này rất tốn kém. Từ 100 câu lên $10\,000$ câu, chi phí gấp 100 lần mà sai số chỉ giảm 10 lần. Vì vậy, ngoài việc lấy thêm mẫu, RL còn tìm cách làm chính $\sigma$ nhỏ đi. Bài A3 và C2 đi theo hướng đó.

## 5. Dùng ngay: 36% có hơn 30% không

Phiên bản cũ đúng 30 trên 100 câu, phiên bản mới đúng 36 trên 100 câu. Giả sử hai lần chấm độc lập, mỗi lần dùng 100 câu hỏi khác nhau. Gọi $X$ là tỉ lệ đúng đo được của bản cũ, $Y$ là của bản mới.

**Bước 1. Phương sai của mỗi con số.** Theo mục 3 và 4, phương sai là $\frac{p(1-p)}n$. Ta không biết $p$ thật, nên dùng tạm tỉ lệ đo được:

- Bản cũ: $\frac{0.3\times0.7}{100}=0.0021$.
- Bản mới: $\frac{0.36\times0.64}{100}\approx0.0023$.

**Bước 2. Phương sai của hiệu.** Hiệu $Y-X$ cũng là một tổng, $Y+(-X)$. Đổi dấu không làm đổi bình phương khoảng cách, nên phương sai vẫn **cộng**, không trừ: $0.0021+0.0023=0.0044$.

**Bước 3. So sánh.** Độ lệch chuẩn của hiệu là $\sqrt{0.0044}\approx0.066$. Chênh lệch ta thấy là $0.06$, còn nhỏ hơn cả một lần độ lệch chuẩn.

Đáp án câu dự đoán thứ hai: **chưa đủ**. Dù hai phiên bản giỏi y như nhau, chênh nhau cỡ 6 câu trên 100 vẫn là chuyện thường gặp.

**Vậy cần bao nhiêu câu?** Một quy ước phổ biến là chênh lệch phải vượt **hai lần** độ lệch chuẩn. Muốn vậy, độ lệch chuẩn của hiệu phải xuống còn $0.03$:

$$
\sqrt{\frac{0.21+0.23}{n}}\le0.03\quad\Longrightarrow\quad n\ge\frac{0.44}{0.0009}\approx490 .
$$

Khoảng 490 câu cho **mỗi** phiên bản, nếu chênh lệch đo được vẫn đúng 6 điểm phần trăm. Nhưng con số 6 đó cũng dao động. Nếu bản mới thật sự hơn 6 điểm, thì với 490 câu, chỉ khoảng một nửa số lần đo vượt được ngưỡng. Muốn khoảng 80% số lần đo vượt ngưỡng thì cần cỡ 1000 câu. Đây là phép tính nhanh để biết cỡ, không thay cho một kiểm định thống kê đầy đủ.

Nếu hai phiên bản làm **cùng** một bộ câu hỏi thì cần ít câu hơn nhiều. Bài [A3](03-giam-phuong-sai.md) giải thích ở mục 6.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Trung bình của vài mẫu nhắm đúng giá trị thật. Từng lần thì lệch, nhưng kỳ vọng của nó thì đúng.
    2. Sai số giảm theo $1/\sqrt n$. Muốn giảm một nửa phải lấy gấp bốn lần mẫu.
    3. Trước khi tin một chênh lệch, hãy so nó với độ lệch chuẩn của chính nó.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là A2: đạo hàm của softmax và của **log** xác suất, công cụ dùng trong mọi giải thuật về sau.

---

## 6. Vì sao lấy thật nhiều mẫu thì khó lệch xa

*Dùng lại ở bài B1, khi hỏi phải thử bao nhiêu lần mới đủ tin.*

Độ lệch chuẩn nhỏ thì kết quả "thường" gần đúng. "Thường" là bao nhiêu phần trăm? Có một câu trả lời đúng với **mọi** phân phối, không cần biết hình dạng của nó.

Ý tưởng: phương sai là trung bình của bình phương khoảng cách. Nếu kết quả hay lệch xa thì trung bình đó phải lớn. Vậy khi phương sai nhỏ, kết quả không thể hay lệch xa.

!!! theorem "Mệnh đề A1.2 (bất đẳng thức Chebyshev cho trung bình mẫu)"
    Với các giả thiết của Định lý A1.1 và mọi $\epsilon>0$:

    $$
    P\big(\underbrace{|\bar X-\mu|\ge\epsilon}_{\text{lệch xa hơn }\epsilon}\big)\le\frac{\sigma^2}{n\,\epsilon^2} .
    $$

??? proof "Chứng minh"
    Gọi $D=(\bar X-\mu)^2$. Khi $|\bar X-\mu|\ge\epsilon$ thì $D\ge\epsilon^2$. Khi không thì $D\ge0$. Vậy

    $$
    \mathbb E[D]\ge\epsilon^2\,P\big(|\bar X-\mu|\ge\epsilon\big)+0 .
    $$

    Vế trái là $\operatorname{Var}(\bar X)=\frac{\sigma^2}n$. Chia hai vế cho $\epsilon^2$. $\blacksquare$

**Thử bằng số.** Mô hình đúng 30%, và "lệch xa" nghĩa là lệch từ $0.1$ trở lên:

| Số câu | Chebyshev bảo đảm không quá | Xác suất thật |
|---:|---:|---:|
| 100 | 0.21 | 0.037 |
| 400 | 0.053 | 0.00002 |

Chebyshev khá rộng rãi: con số thật nhỏ hơn nhiều. Bù lại, nó đúng trong mọi trường hợp. Cho $n\to\infty$, vế phải tiến về 0 với bất kỳ $\epsilon$ nào. Đó là **luật số lớn**: lấy đủ nhiều mẫu thì trung bình mẫu gần kỳ vọng tới mức nào cũng được, với xác suất gần 1 tùy ý.

Khi $n$ đủ lớn, phân phối của trung bình mẫu có hình gần giống quả chuông (central limit theorem, định lý giới hạn trung tâm). Khi đó khoảng 95% kết quả nằm trong hai lần độ lệch chuẩn. Con số "hai lần" ở mục 5 từ đây mà ra.

## 7. Tự chạy thử

Đoạn code lặp lại thí nghiệm "chấm $n$ câu rồi lấy trung bình" $20\,000$ lần, rồi so độ dao động đo được với công thức. Thử thêm `n = 1600`.

```python
import numpy as np

rng = np.random.default_rng(0)
for n in (4, 16, 100, 400):
    diem = rng.random((20_000, n)) < 0.3  # mỗi hàng là một lượt chấm n câu
    trung_binh = diem.mean(axis=1)
    print(n, trung_binh.mean().round(3), trung_binh.std().round(4), round((0.21 / n) ** 0.5, 4))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Không chệch nghĩa là chính xác."** Chấm một câu rồi lấy luôn điểm đó cũng không chệch, mà gần như vô dụng.
    - **"Cứ nhiều câu là sai số nhỏ."** Các câu phải độc lập. Lấy một câu trả lời, chép ra 100 bản rồi chấm cả 100, thì vẫn chỉ là một mẫu.
    - **"Lấy hiệu thì sai số cũng trừ đi."** Với hai đại lượng độc lập, phương sai của hiệu là **tổng** hai phương sai.

## 9. Bài tập

1. **(Cơ bản)** Một mô hình trả lời đúng 50%. Tính phương sai điểm của một câu, và độ lệch chuẩn của trung bình 25 câu.

    ??? success "Lời giải"
        Phương sai: $0.5\times0.5=0.25$, độ lệch chuẩn của một câu là $0.5$. Với 25 câu: $\frac{0.5}{\sqrt{25}}=0.1$.

        Vậy trung bình của 25 câu thường lệch khỏi $0.5$ khoảng $0.1$.

2. **(Cơ bản)** Tỉ lệ đúng $p$ bằng bao nhiêu thì khó đo nhất, tức phương sai của điểm lớn nhất?

    ??? success "Lời giải"
        Phương sai là $p(1-p)$ (mục 3), lớn nhất tại $p=\frac12$ (bài tập 4 của bài 0). Khi mô hình gần như luôn sai hoặc luôn đúng thì vài câu đã đủ biết. Khi nó đúng một nửa thì phải chấm nhiều nhất để đạt cùng một sai số.

3. **(Trung bình)** Có 4 câu hỏi, mỗi câu lấy 4 câu trả lời, tổng cộng 16 điểm số. Hai câu hỏi rất dễ (luôn đúng), hai câu rất khó (luôn sai). Trung bình của 16 điểm có dao động không? Nếu 4 câu hỏi được chọn **ngẫu nhiên** từ một kho có một nửa câu dễ, một nửa câu khó, thì độ lệch chuẩn là bao nhiêu?

    ??? success "Lời giải"
        Khi 4 câu hỏi cố định, mọi điểm đều biết trước: trung bình luôn là $0.5$, không dao động.

        Khi câu hỏi được chọn ngẫu nhiên, 4 câu trả lời của cùng một câu hỏi luôn giống nhau, nên chỉ có **4** mẫu độc lập, không phải 16. Độ lệch chuẩn là $\frac{0.5}{\sqrt4}=0.25$, không phải $\frac{0.5}{\sqrt{16}}=0.125$.

        Bài học: đếm số mẫu độc lập, không đếm số điểm.

4. **(Khó)** Thay vì trung bình đều, ta dùng $w_1X_1+w_2X_2$ với $w_1+w_2=1$. Hai mẫu độc lập, cùng kỳ vọng $\mu$, nhưng phương sai khác nhau: $\sigma_1^2=1$ và $\sigma_2^2=4$. Chứng minh cách đoán này không chệch với mọi $w_1$, rồi tìm $w_1$ cho phương sai nhỏ nhất.

    ??? success "Lời giải"
        Kỳ vọng: $w_1\mu+w_2\mu=\mu$, nên không chệch với mọi $w_1$.

        Phương sai: $w_1^2\cdot1+(1-w_1)^2\cdot4$. Đạo hàm theo $w_1$: $2w_1-8(1-w_1)=0$, suy ra $w_1=0.8$. Phương sai nhỏ nhất là $0.64+0.04\times4=0.8$, tốt hơn cả việc chỉ dùng mẫu thứ nhất ($1$), và tốt hơn trung bình đều ($\frac{1+4}4=1.25$).

        Trong vô số cách đoán không chệch, ta chọn được cách dao động ít nhất. Bài A3 và C2 dùng lại đúng ý này để tìm baseline.
