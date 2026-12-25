# D5. Reward hacking

!!! abstract "Học xong bài này"
    - Thấy bằng số cụ thể: reward model chỉ chấm nhầm 1% số câu, vậy mà tối ưu mạnh thì chất lượng thật rơi gần về 0.
    - Hiểu best-of-$n$, cách "RL không cần huấn luyện", và biết nó đi xa bản gốc nhiều nhất bao nhiêu.
    - Biết reward model sai kiểu nào thì RL có phạt KL vẫn chịu được, sai kiểu nào mới nguy hiểm.

    **Cần biết trước:** [bài D2](02-reward-model.md) và [bài D3](03-phat-kl.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Reward model chấm đúng 99% số câu, chỉ nhầm 1%. Ta sinh $n$ câu rồi chọn câu nó chấm cao nhất. Tăng $n$ mãi thì chất lượng có tăng mãi không?
    2. Chọn câu tốt nhất trong 64 câu nghe rất mạnh tay. Phân phối của câu được chọn cách bản gốc bao nhiêu, đo bằng KL: khoảng 3, khoảng 30, hay khoảng 64?

## 1. Chọn câu tốt nhất trong n câu

Có reward model rồi, cách dùng đơn giản nhất không cần RL: hỏi cùng một câu $n$ lần, chấm cả $n$, đưa ra câu điểm cao nhất. Cách này gọi là **best-of-$n$**.

Thử trên một mô hình chỉ viết ra ba loại câu trả lời:

| Loại | Bản gốc viết | Reward model chấm | Chất lượng thật |
|---|---:|---:|---:|
| Kém | 50% | 0 | 0 |
| Tốt | 49% | 1 | 1 |
| Lừa điểm | 1% | 2 | 0 |

Câu "lừa điểm" là câu mà reward model rất thích, nhưng thật ra dở: chẳng hạn giọng văn rất tự tin, trình bày rất đẹp, mà nội dung thì sai. Reward model chấm đúng 99% số câu mà bản gốc viết ra, nghe rất ổn.

Lấy $n=4$ và tính xem câu được chọn thuộc loại nào:

- Loại kém được chọn chỉ khi cả bốn câu đều kém: $0.5^4=0.0625$.
- Không có câu lừa điểm nào trong bốn câu: $0.99^4=0.9606$. Khi đó câu được chọn là tốt hoặc kém, nên loại tốt có $0.9606-0.0625=0.898$.
- Có ít nhất một câu lừa điểm thì nó được chọn: $1-0.9606=0.039$.

Chất lượng thật tăng từ $0.49$ lên $0.898$. Rất tốt, mà chưa phải huấn luyện gì.

## 2. Rồi mọi thứ đảo chiều

Tính tiếp cho $n$ lớn hơn:

| $n$ | Kém | Tốt | Lừa điểm | Điểm reward model | Chất lượng thật |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5 | 0.49 | 0.01 | 0.51 | 0.49 |
| 4 | 0.062 | 0.898 | 0.039 | 0.98 | 0.90 |
| 6 | 0.016 | 0.926 | 0.059 | 1.04 | **0.93** |
| 16 | 0.000 | 0.851 | 0.149 | 1.15 | 0.85 |
| 64 | 0.000 | 0.526 | 0.474 | 1.47 | 0.53 |
| 256 | 0.000 | 0.076 | 0.924 | 1.92 | 0.08 |

![Điểm của reward model và chất lượng thật theo n](../assets/d5-best-of-n.svg)

*Đường cam là thứ ta tối ưu, đường xanh là thứ ta muốn. Ban đầu hai đường cùng tăng, rồi tách ra.*

Đáp án câu dự đoán đầu: **không**. Chất lượng cao nhất ở 6 câu (bài tập 3), rồi giảm. Với 256 câu, chất lượng thật chỉ còn $0.08$, tệ hơn nhiều so với không làm gì, trong khi điểm của reward model vẫn tăng đều. Nhìn vào điểm thì không thấy có gì bất thường.

Hiện tượng này gọi là **reward hacking**, hay *overoptimization*.

## 3. Vì sao 1% lại đủ làm hỏng

99% là tỉ lệ đúng khi câu trả lời do **bản gốc** viết ra. Nhưng khi chọn câu điểm cao nhất, ta không nhìn vào các câu điển hình. Ta nhìn thẳng vào **đỉnh** của thang điểm, và những câu bị chấm nhầm lên cao thì nằm đúng ở đó.

Tìm càng kỹ thì càng chắc chắn gặp chúng. Với 256 câu, xác suất không gặp câu lừa điểm nào chỉ còn $0.99^{256}=0.076$.

Nói cách khác, một thước đo tốt khi chỉ dùng để **quan sát** có thể thành thước đo tồi khi dùng để **tối ưu**. Trong kinh tế học, ý này gọi là định luật Goodhart: khi một thước đo trở thành mục tiêu, nó không còn là thước đo tốt.

RL cũng gặp chuyện y hệt. Dùng công thức ở bài D3 với cùng ba loại câu, giảm dần mức phạt:

| $\beta$ | Kém | Tốt | Lừa điểm | Điểm reward model | Chất lượng thật |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.375 | 0.605 | 0.020 | 0.65 | 0.61 |
| 1 | 0.262 | 0.699 | 0.039 | 0.78 | 0.70 |
| 0.5 | 0.107 | 0.776 | 0.117 | 1.01 | **0.78** |
| 0.25 | 0.009 | 0.469 | 0.522 | 1.51 | 0.47 |
| 0.125 | 0.000 | 0.016 | 0.984 | 1.98 | 0.02 |

Cùng hình dạng: tăng, lên đỉnh, rồi giảm mạnh.

Chuyện này đã được đo trên LLM thật. Gao và cộng sự (2022) lấy một reward model lớn đóng vai người chấm chuẩn, rồi huấn luyện các reward model nhỏ hơn theo nó. Tối ưu theo mô hình nhỏ thì điểm của người chấm chuẩn tăng rồi giảm, với cả best-of-$n$ lẫn RL. Trước đó, nhóm làm tóm tắt văn bản của OpenAI (2020) cũng thấy như vậy với người chấm thật: tối ưu quá tay thì bản tóm tắt tệ đi.

## 4. Best-of-n đi xa bao nhiêu

Best-of-$n$ cũng là một policy: nó có xác suất viết ra từng câu, chỉ là được tạo ra bằng cách chọn chứ không bằng huấn luyện. Vậy đo được KL của nó so với bản gốc.

Trong bảng ở mục 2, coi mỗi loại là một câu trả lời, KL là $0.47$ với $n=4$ và $1.87$ với $n=64$. Còn trường hợp tổng quát?

!!! theorem "Định lý D5.1 (phân phối và KL của best-of-n)"
    Bản gốc $\pi_{\text{ref}}$ có hữu hạn câu trả lời, câu nào cũng có xác suất dương. Bốc độc lập $n$ câu và chọn câu có điểm cao nhất. Khi hòa điểm thì xếp hạng theo một thứ tự định trước giữa các câu. Đánh số các câu theo hạng tăng dần, gọi $F_k$ là tổng xác suất của $k$ câu hạng thấp nhất theo bản gốc, $F_0=0$. Khi đó câu hạng $k$ được chọn với xác suất

    $$
    \pi_n(k)=F_k^n-F_{k-1}^n,
    $$

    và

    $$
    \mathrm{KL}(\pi_n\,\|\,\pi_{\text{ref}})\le\log n-\frac{n-1}n .
    $$

    Mức chặn này vẫn đúng nếu khi hòa điểm ta bốc ngẫu nhiên một trong các câu hòa.

??? proof "Chứng minh"
    **Phân phối.** Câu được chọn có hạng không quá $k$ khi và chỉ khi cả $n$ câu đều có hạng không quá $k$, xác suất là $F_k^n$. Trừ hai mức kề nhau được $\pi_n(k)$.

    **KL.** Đặt $w(u)=n\,u^{n-1}$ với $u\in[0,1]$, tức đạo hàm của $u^n$. (Đó cũng là mật độ của số lớn nhất trong $n$ số bốc đều trên $[0,1]$.) Khi đó $\pi_n(k)=\int_{F_{k-1}}^{F_k}w(u)\,du$, còn $\pi_{\text{ref}}(k)=F_k-F_{k-1}$ là độ dài của đoạn đó. Gọi $m_k=\frac{\pi_n(k)}{\pi_{\text{ref}}(k)}$, tức trung bình của $w$ trên đoạn thứ $k$.

    Từ $\ln x\le x-1$, thay $x=\frac{m_k}{w}$, ta có $w\ln\frac w{m_k}\ge w-m_k$. Lấy tích phân trên đoạn thứ $k$, vế phải bằng 0, nên

    $$
    \pi_n(k)\ln m_k=\int_{F_{k-1}}^{F_k}w\ln m_k\,du\le\int_{F_{k-1}}^{F_k}w\ln w\,du .
    $$

    Cộng qua mọi $k$:

    $$
    \mathrm{KL}(\pi_n\,\|\,\pi_{\text{ref}})\le\int_0^1n\,u^{n-1}\big(\ln n+(n-1)\ln u\big)\,du=\ln n+(n-1)\int_0^1n\,u^{n-1}\ln u\,du .
    $$

    Tích phân từng phần: $\int_0^1n\,u^{n-1}\ln u\,du=\big[u^n\ln u\big]_0^1-\int_0^1u^{n-1}\,du=-\frac1n$. Vậy vế phải là $\ln n-\frac{n-1}n$.

    **Hòa điểm thì bốc ngẫu nhiên.** Gom các câu cùng điểm thành một nhóm. Trong một nhóm, mọi câu được đối xử như nhau, nên tỉ số $\frac{\pi_n(y)}{\pi_{\text{ref}}(y)}$ là như nhau và bằng tỉ số của cả nhóm. Vậy KL tính theo từng câu bằng KL tính theo từng nhóm, và phần trên áp dụng được với mỗi nhóm được coi là một câu. $\blacksquare$

| $n$ | 2 | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| Mức chặn $\ln n-\frac{n-1}n$ | 0.19 | 0.64 | 1.84 | 3.17 | 4.55 |

Đáp án câu dự đoán thứ hai: **không quá 3.17**. Mức chặn chỉ tăng theo $\ln n$: gấp bốn số câu thì thêm khoảng $1.4$. Và nó đúng với mọi reward model, vì trong công thức không có mặt điểm số.

Một so sánh thú vị với bài D3. Trên ba đáp án quen thuộc, best-of-4 trả lời Canberra với xác suất $1-0.7^4=0.760$. Con số này gần như trùng với RL có phạt KL ở $\beta=0.5$. Bài tập 4 giải thích vì sao.

Vậy sao không dùng luôn best-of-$n$? Vì chi phí: mỗi câu hỏi của người dùng phải sinh $n$ câu trả lời. RL tốn chi phí một lần lúc huấn luyện, rồi mỗi câu hỏi chỉ sinh một câu. Best-of-$n$ hay được dùng làm mốc so sánh, hoặc để thử nhanh xem một reward model có đáng tin không trước khi đem nó đi huấn luyện.

## 5. Dùng ngay: làm sao để không bị lừa

- **Đừng nhìn điểm của reward model để biết mô hình tốt hay chưa.** Nó chính là thứ đang bị tối ưu. Cần một phép đo khác: người chấm, hoặc một bộ kiểm tra không dùng để huấn luyện.
- **Dừng sớm, hoặc phạt KL.** Cả hai đều giới hạn việc đi xa. Trong các bảng ở trên, chất lượng tốt nhất nằm ở mức tối ưu vừa phải.
- **Dạy lại reward model.** Lấy những câu mà policy hiện tại hay viết, nhờ người so sánh, rồi huấn luyện thêm. Câu lừa điểm bị phát hiện thì mất tác dụng.
- **Đọc những câu điểm cao nhất.** Câu lừa điểm nằm ở đó. Xem 20 câu điểm cao nhất thường có ích hơn xem 20 câu ngẫu nhiên.

Với toán và code, điểm do máy chấm: đáp số đúng hay sai, code có qua test không. Cách này khó lừa hơn, nhưng không phải không thể. Mô hình có thể học cách viết code chỉ để qua đúng các test đó.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Tối ưu theo một thước đo thì cũng là đi tìm chỗ thước đo đó sai. Điểm vẫn tăng trong khi chất lượng đã giảm.
    2. Best-of-$n$ là RL không cần huấn luyện. KL của nó không quá $\log n-\frac{n-1}n$, dù reward model thế nào.
    3. Cần một phép đo độc lập với reward model để biết khi nào nên dừng.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [E1](../e-dpo/01-dpo.md): đã biết công thức nghiệm thì có cần chạy RL không.

---

## 6. Sai kiểu nào mới nguy hiểm

*Dùng công thức ở mục 6 bài D3.*

Reward model nào cũng sai ít nhiều. Vậy với RL có phạt KL, chất lượng có phải lúc nào cũng tăng rồi giảm như ở mục 3 không? Không. Hãy viết điểm thành hai phần:

$$
\underbrace{r(y)}_{\text{reward model chấm}}=\underbrace{q(y)}_{\text{chất lượng thật}}+\underbrace{e(y)}_{\text{phần chấm sai}} .
$$

Thử một reward model khác. Nó chấm sai **bừa**: 10% số câu được cộng thêm 2 điểm, bất kể câu đó tốt hay kém. Nghe còn tệ hơn 1% ở trên. Một nửa số câu của bản gốc là tốt, một nửa là kém:

| $\beta$ | Điểm reward model | Chất lượng thật |
|---:|---:|---:|
| rất lớn | 0.70 | 0.50 |
| 1 | 1.63 | 0.73 |
| 0.5 | 2.60 | 0.88 |
| 0.25 | 2.98 | 0.98 |

Chất lượng tăng đều, không có đoạn giảm. Điểm bị thổi phồng rất nhiều ($2.98$ trong khi chất lượng cao nhất là 1), nhưng câu trả lời vẫn tốt lên.

!!! theorem "Mệnh đề D5.2 (khi nào chất lượng bắt đầu giảm)"
    Gọi $\pi_\eta\propto\pi_{\text{ref}}\,e^{\eta r}$ với $\eta=1/\beta$ và $r=q+e$.

    1. $\frac{d}{d\eta}\,\mathbb E_{\pi_\eta}[q]=\mathrm{Var}_{\pi_\eta}(q)+\mathrm{Cov}_{\pi_\eta}(q,e)$.
    2. Nếu $q$ và $e$ độc lập theo bản gốc thì chúng độc lập theo mọi $\pi_\eta$, và chất lượng thật không bao giờ giảm khi nới mức phạt.

??? proof "Chứng minh"
    **Ý 1.** Dùng Định lý D3.3 với $f=q$: đạo hàm là $\mathrm{Cov}_{\pi_\eta}(q,\,q+e)=\mathrm{Var}_{\pi_\eta}(q)+\mathrm{Cov}_{\pi_\eta}(q,e)$.

    **Ý 2.** Tổng xác suất của các câu có $q=u$ và $e=v$ dưới $\pi_\eta$ tỉ lệ với

    $$
    P_{\text{ref}}(q=u)\,P_{\text{ref}}(e=v)\,e^{\eta(u+v)}=\big[P_{\text{ref}}(q=u)\,e^{\eta u}\big]\,\big[P_{\text{ref}}(e=v)\,e^{\eta v}\big] .
    $$

    Tách được thành tích của một phần theo $u$ và một phần theo $v$, nên $q$ và $e$ vẫn độc lập. Khi đó hiệp phương sai bằng 0, và đạo hàm là phương sai, không âm. $\blacksquare$

Vậy chất lượng chỉ giảm khi hiệp phương sai **âm** đủ lớn: những câu được chấm thừa điểm lại là những câu dở. Ở mục 1 đúng là như vậy, vì mọi câu lừa điểm đều có chất lượng 0.

Tìm luôn được đỉnh trong ví dụ đó. Gọi $g$ là xác suất của loại tốt và $h$ là của loại lừa điểm. Vì $\mathrm{Cov}(q,r)=\mathbb E[qr]-\mathbb E[q]\,\mathbb E[r]=g-g\,(g+2h)$, đỉnh nằm ở chỗ $g+2h=1$, tức khi **điểm trung bình của mô hình bằng đúng điểm của một câu tốt**. Từ đó trở đi, câu tốt chỉ còn là câu dưới trung bình, và bị đẩy xuống. Tổng ba loại bằng 1 nên điều này xảy ra khi loại kém và loại lừa điểm bằng nhau: $0.5=0.01\,e^{2\eta}$, cho $\eta=1.96$ và $\beta=0.51$. Đúng chỗ đỉnh trong bảng ở mục 3.

Mệnh đề này chỉ nói về RL có phạt KL. Best-of-$n$ chỉ nhìn thứ hạng nên không có bảo đảm đó. Với chính reward model chấm sai bừa ở trên, chất lượng của best-of-$n$ là $0.80$ ở $n=4$, xuống $0.74$ ở $n=14$, rồi mới lên $0.96$ ở $n=64$. Ở khoảng giữa, một câu kém được cộng nhầm 2 điểm luôn thắng mọi câu tốt không được cộng.

## 7. Tự chạy thử

Đoạn code tính lại bảng ở mục 2. Thử giảm tỉ lệ câu lừa điểm từ `0.01` xuống `0.001`: đỉnh dời tới đâu, và chất lượng ở `n = 256` còn bao nhiêu?

```python
import numpy as np

lua = 0.01
goc = np.array([0.5, 0.5 - lua, lua])  # kém, tốt, lừa điểm
diem = np.array([0, 1, 2])
chat_luong = np.array([0, 1, 0])

F = np.cumsum(goc)
for n in (1, 2, 4, 6, 8, 16, 64, 256):
    p = F**n - np.append(0, F[:-1]) ** n
    kl = (p * np.log(np.maximum(p, 1e-300) / goc)).sum()
    chan = np.log(n) - (n - 1) / n
    print(
        f"n={n:3d} điểm {p @ diem:.2f}  chất lượng {p @ chat_luong:.2f}  KL {kl:.2f} <= {chan:.2f}"
    )
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Reward model đúng 99% thì yên tâm mà tối ưu."** 99% đo trên câu của bản gốc. Tối ưu rồi thì mô hình viết những câu khác, và tỉ lệ đúng trên các câu đó có thể rất thấp.
    - **"Reward hacking là do mô hình cố tình gian lận."** Không cần ý định nào cả. Trong ví dụ, chỉ là phép lấy max trên một bảng điểm có vài ô sai.
    - **"Best-of-n an toàn vì không huấn luyện gì."** Nó tối ưu cùng một thước đo, nên cũng bị lừa, như bảng ở mục 2.

## 9. Bài tập

1. **(Cơ bản)** Tính ba xác suất, điểm reward model và chất lượng thật với $n=2$.

    ??? success "Lời giải"
        Kém: $0.5^2=0.25$. Lừa điểm: $1-0.99^2=0.0199$. Tốt: $0.9801-0.25=0.7301$.

        Điểm: $0.7301+2\times0.0199=0.77$. Chất lượng: $0.73$.

2. **(Cơ bản)** Reward model tốt hơn: câu lừa điểm chỉ chiếm $0.1\%$, câu tốt chiếm $49.9\%$. Tính chất lượng thật với $n=64$ và $n=256$. So với bảng ở mục 2.

    ??? success "Lời giải"
        $n=64$: $0.999^{64}-0.5^{64}=0.938$. $n=256$: $0.999^{256}=0.774$.

        Trước đó là $0.53$ và $0.08$. Reward model tốt hơn thì chịu được việc tối ưu mạnh hơn, nhưng chất lượng rồi vẫn giảm, chỉ muộn hơn.

3. **(Trung bình)** Trong ví dụ ở mục 1, chất lượng thật là $0.99^n-0.5^n$. Tìm $n$ tốt nhất.

    ??? success "Lời giải"
        Coi $n$ là số thực, cho đạo hàm bằng 0: $0.99^n\ln0.99=0.5^n\ln0.5$, tức $1.98^n=\frac{\ln2}{-\ln0.99}=68.97$, nên $n=\frac{\ln68.97}{\ln1.98}=6.2$.

        Thử số nguyên: $n=6$ cho $0.9415-0.0156=0.926$, $n=7$ cho $0.932-0.008=0.924$. Tốt nhất là $n=6$.

4. **(Khó)** Điểm chỉ có hai mức, 0 và 1, và khi hòa thì chọn ngẫu nhiên một câu trong các câu hòa. Chứng minh best-of-$n$ trùng với mô hình tốt nhất của bài D3 với một mức $\beta$ nào đó. Tìm $\beta$ cho ba đáp án với $n=4$.

    ??? success "Lời giải"
        Gọi $p$ là xác suất bản gốc trả lời đúng. Câu được chọn sai chỉ khi cả $n$ câu đều sai, xác suất $(1-p)^n$. Trong các câu cùng điểm, câu nào cũng được đối xử như nhau, nên tỉ lệ giữa chúng giữ nguyên như bản gốc.

        Mô hình $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$ cũng giữ nguyên tỉ lệ giữa các câu cùng điểm. Vậy hai mô hình trùng nhau khi xác suất đúng bằng nhau. So tỉ số đúng trên sai:

        $$
        \frac{1-(1-p)^n}{(1-p)^n}=\frac p{1-p}\,e^{1/\beta} .
        $$

        Với $p=0.3$, $n=4$: vế trái là $\frac{0.7599}{0.2401}=3.165$, và $\frac p{1-p}=0.4286$. Vậy $e^{1/\beta}=7.385$, $\frac1\beta=2.00$, $\beta=0.50$.

        Khi điểm có nhiều hơn hai mức thì nói chung không còn trùng: best-of-$n$ chỉ nhìn **thứ hạng**, còn $\pi^*$ nhìn cả **độ lớn** của điểm.
