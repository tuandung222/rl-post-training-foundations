# F5. Khi huấn luyện dài: entropy và máy sinh mẫu

!!! abstract "Học xong bài này"
    - Hiểu vì sao mô hình càng học càng ít thử cái mới, và khi nào chuyện đó đáng lo.
    - Biết vì sao "sinh mẫu từ chính mô hình đang học" trong thực tế không hoàn toàn đúng, và hậu quả của nó.
    - Đọc được hai con số nên theo dõi suốt quá trình huấn luyện: entropy, và độ lệch giữa máy sinh mẫu với máy huấn luyện.

    **Cần biết trước:** [bài A6](../a-on-toan/06-importance-sampling.md), [bài F1](01-rloo.md) và [bài F2](02-grpo.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Một câu hỏi có hai cách giải đều đúng, mô hình đang dùng cách A nhiều gấp 3 lần cách B. Điểm hai cách như nhau. Sau khi huấn luyện, tỉ lệ A so với B sẽ giữ nguyên, thu hẹp, hay rộng ra?
    2. Máy sinh mẫu dùng số thực kém chính xác hơn máy huấn luyện, nên xác suất mỗi token lệch khoảng 3%. Với câu dài 1000 token, xác suất cả câu lệch khoảng bao nhiêu?

## 1. Mô hình dần chỉ còn một câu trả lời

**Entropy** đo mức phân tán của một phân phối:

$$
H(\pi)=-\sum_y\pi(y)\ln\pi(y) .
$$

Luôn nói một câu thì $H=0$. Chia đều cho ba câu thì $H=\ln3=1.10$, cao nhất có thể.

Chạy policy gradient chính xác trên ba đáp án, learning rate 1, và ghi lại entropy:

| Bước | Sydney | Canberra | Melbourne | Entropy |
|---:|---:|---:|---:|---:|
| 0 | 0.500 | 0.300 | 0.200 | 1.030 |
| 1 | 0.435 | 0.374 | 0.190 | 1.046 |
| 5 | 0.171 | 0.726 | 0.103 | 0.769 |
| 20 | 0.024 | 0.957 | 0.019 | 0.209 |
| 50 | 0.008 | 0.985 | 0.007 | 0.088 |

Ở bước đầu, entropy **tăng** nhẹ: Canberra đang ít được nói, đẩy nó lên thì phân phối đều hơn. Về sau, Canberra đã đứng đầu mà vẫn được đẩy lên, và entropy giảm mãi.

Với câu hỏi chỉ có một đáp án đúng thì không có gì phải tiếc. Vấn đề nằm ở hai chỗ:

- **Hết cái để học.** Bài F1 cho thấy nhóm câu trả lời giống nhau thì advantage bằng 0. Mô hình luôn viết một kiểu thì mọi nhóm đều như vậy, kể cả khi kiểu đó sai.
- **Mất các cách trả lời khác** cũng đúng, có thể cần cho câu hỏi khác. Mục 2 nói về chỗ này.

## 2. Hai cách đúng, chỉ còn một

Một câu hỏi có bốn cách trả lời. Cách A và B đều đúng, được 1 điểm. Hai cách kia sai, đang có xác suất $0.4$ và $0.2$. Mô hình đang viết A gấp 3 lần B:

| Bước | A (đúng) | B (đúng) | Tổng hai cách sai | A gấp mấy lần B |
|---:|---:|---:|---:|---:|
| 0 | 0.300 | 0.100 | 0.600 | 3 |
| 5 | 0.634 | 0.105 | 0.261 | 6 |
| 20 | 0.906 | 0.046 | 0.048 | 20 |
| 200 | 0.988 | 0.009 | 0.004 | 111 |

B cũng đúng, cũng được 1 điểm, mà gần như biến mất. Đáp án câu dự đoán đầu: **rộng ra**.

Vì sao? Theo bài A2, logit của mỗi câu được cộng $\pi(y)\big(r(y)-J\big)$. A và B có cùng $r-J$, nhưng A có $\pi$ lớn gấp 3, nên được cộng gấp 3. Ai đang mạnh thì mạnh thêm. Về phía mục tiêu thì chẳng có gì sai: $J$ chỉ cần tổng của A và B tiến tới 1, chia thế nào cũng được.

Khoản phạt KL thay đổi hẳn chuyện này. Đích của bài D3 là $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$. Hai câu cùng điểm thì được nhân cùng một hệ số, nên **tỉ lệ 3:1 giữ nguyên**. Với $\beta=0.2$: A được $0.742$, B được $0.247$, hai cách sai còn $0.010$.

## 3. Entropy giảm nhanh khi nào

Có một công thức gọn cho biết một bước đi làm entropy thay đổi thế nào. Gọi $\Delta z_a$ là lượng cộng vào logit của $a$:

!!! theorem "Định lý F5.1 (entropy thay đổi sau một bước nhỏ)"
    Phân phối softmax $\pi$ với logit $z$, mỗi câu một logit. Khi cộng vào logit một lượng nhỏ $\Delta z$:

    $$
    \Delta H\approx-\operatorname{Cov}_{a\sim\pi}\big(\underbrace{\ln\pi(a)}_{\text{đang phổ biến tới đâu}},\ \underbrace{\Delta z_a}_{\text{được cộng bao nhiêu}}\big) .
    $$

    Sai số có cỡ $\|\Delta z\|^2$.

??? proof "Chứng minh"
    Vì $\frac{\partial\pi_a}{\partial z_j}=\pi_a(\mathbf 1[a=j]-\pi_j)$ nên

    $$
    \frac{\partial H}{\partial z_j}=-\sum_a\pi_a\big(\mathbf 1[a=j]-\pi_j\big)\big(\ln\pi_a+1\big)=-\pi_j\Big(\ln\pi_j-\sum_a\pi_a\ln\pi_a\Big),
    $$

    số 1 triệt tiêu vì $\sum_a\pi_a(\mathbf 1[a=j]-\pi_j)=0$. Nhân với $\Delta z_j$ rồi cộng lại:

    $$
    \Delta H\approx-\sum_j\pi_j\big(\ln\pi_j-\mathbb E_\pi[\ln\pi]\big)\Delta z_j=-\operatorname{Cov}_\pi(\ln\pi,\Delta z) .
    $$

    Phần còn lại của khai triển Taylor có cỡ $\|\Delta z\|^2$. $\blacksquare$

Đọc thành lời: đẩy câu **đang phổ biến** lên, hoặc đẩy câu **đang hiếm** xuống, thì entropy giảm. Làm ngược lại thì entropy tăng.

Kiểm tra trên bảng ở mục 1. Ở bước 5, công thức cho $-0.098$, tính thật được $-0.099$. Ở bước 0, công thức cho $+0.029$ mà tính thật chỉ được $+0.016$: bước này quá dài so với chữ "nhỏ" trong định lý. Giảm learning rate xuống $0.1$ thì được $+0.0029$ và $+0.0028$.

Với LLM, công thức này áp dụng cho từng vị trí token. Cui và cộng sự (2025) dựa vào đó để tìm thủ phạm: chỉ một số ít token làm mất phần lớn entropy, là token đã phổ biến mà được đẩy lên mạnh, hoặc token hiếm mà bị đẩy xuống mạnh. Họ bỏ đạo hàm của một phần các token đó, hoặc phạt KL ở riêng chúng, so với mô hình vừa sinh mẫu.

**Các cách giữ entropy:**

- Giảm learning rate, hoặc dừng sớm hơn.
- Giữ một khoản phạt KL nhẹ, tính so với bản gốc. Trong thí nghiệm của Cui và cộng sự, cách này giữ được entropy nhưng tỉ lệ đúng lại **giảm**, nên phải theo dõi cả hai con số.
- Hạn chế các token kể trên, hoặc nới giới hạn trên của phép clip như DAPO (bài F3).
- Cộng thẳng $H$ vào mục tiêu. Cách này đơn giản nhất, nhưng khó chỉnh. Trong cùng bài báo, hệ số nhỏ thì gần như không có tác dụng, hệ số lớn thì entropy tăng vọt. Một lý do dễ hiểu: với bảng từ vựng hàng chục nghìn token, tăng entropy có nghĩa là cho token vô nghĩa thêm chút xác suất ở **mọi** vị trí.

## 4. Máy sinh mẫu và máy huấn luyện

Sinh mẫu là phần tốn thời gian nhất, nên người ta tối ưu nó riêng. Phần mềm sinh mẫu và phần mềm huấn luyện thường khác nhau, dùng độ chính xác số khác nhau, xếp batch khác nhau. **Cùng bộ tham số**, hai bên vẫn cho xác suất hơi khác nhau.

Gọi $\mu$ là phân phối của máy sinh mẫu, $\pi$ là của máy huấn luyện. GRPO tưởng rằng mẫu đến từ $\pi$, nhưng thật ra đến từ $\mu$.

Lệch bao nhiêu thì đáng kể? Nếu log xác suất của mỗi token lệch cỡ $0.03$, tức khoảng 3%, độc lập với nhau, thì tổng qua 1000 token lệch cỡ $0.03\times\sqrt{1000}=0.95$. Mà $e^{0.95}=2.6$. Đáp án câu dự đoán thứ hai: xác suất cả câu thường lệch **cỡ 2.6 lần**, lên hoặc xuống.

Ta tưởng đang học từ mẫu của **chính mô hình đang học** (*on-policy*), mà thật ra đang học từ mẫu của một mô hình hơi khác (*off-policy*), đúng tình huống ở bài A6. Nhóm Thinking Machines (2025) thử ba cách trên cùng một bài toán RL:

| Cách làm | Kết quả |
|---|---|
| Mặc kệ độ lệch | điểm tụt hẳn giữa chừng |
| Sửa bằng importance weight | chạy êm, KL giữa hai bên nhỏ nhưng thỉnh thoảng vọt lên |
| Làm cho hai bên tính giống nhau tới từng bit | chạy êm, KL đúng bằng 0 |

Cách thứ ba tốt nhất về mặt toán, nhưng khó làm và chậm hơn. Cách thứ hai phổ biến hơn, và có một chi tiết cần bàn.

## 5. Dùng ngay: chặn trọng số

Theo bài A6, sửa độ lệch bằng cách nhân với $w=\frac{\pi}{\mu}$. Nhưng $w$ có thể rất lớn ở những token mà $\mu$ gần như không viết. Người ta **chặn trên** nó:

$$
\bar w=\min\Big(\frac{\pi}{\mu},\ C\Big) .
$$

Cách này gọi là *truncated importance sampling*. Thư viện verl có sẵn tùy chọn này, với mức mặc định $C=2$. Nó còn cho chia trọng số cho trung bình của cả batch, giống mục 6 bài A6.

Ở đây $w$ thường được tính cho **từng token**. Theo Mệnh đề F4.1, nó chỉ sửa đúng token đó, phần trước và phần sau vẫn theo $\mu$. Khi hai máy lệch ít thì chấp nhận được. Tính cho cả câu thì đúng hơn, nhưng dao động mạnh như ở mục 3 bài F4.

Chặn thì mất gì, được gì? Lấy ví dụ cực đoan ở bài A6: $\mu=(0.79,\ 0.01,\ 0.2)$, $\pi=(0.2,\ 0.6,\ 0.2)$. Muốn ước lượng tỉ lệ nói Canberra theo $\pi$, đúng ra là $0.6$, từ 100 mẫu của $\mu$. Trọng số thật của Canberra là 60:

| Chặn ở | Trung bình ước lượng được | Lệch | Dao động (độ lệch chuẩn) |
|---:|---:|---:|---:|
| 60, tức không chặn | 0.6 | 0 | 0.60 |
| 10 | 0.1 | $-0.5$ | 0.10 |
| 2 | 0.02 | $-0.58$ | 0.02 |

Chặn mạnh thì ít dao động nhưng lệch hẳn. Bảng này nói rõ: **hai phân phối cách nhau xa thì chặn không cứu được**, nó chỉ giấu vấn đề đi. Với độ lệch nhỏ giữa hai máy thì khác: đa số token có $w$ sát 1, phép chặn chỉ đụng tới vài token bất thường.

!!! theorem "Mệnh đề F5.2 (cái được và cái mất khi chặn trọng số)"
    Cho $\mu(a)>0$ với mọi $a$ có $\pi(a)>0$, $C>0$, $\bar w=\min(\frac\pi\mu,C)$, và $f$ là một hàm bất kỳ trên hữu hạn lựa chọn. Khi đó

    $$
    \mathbb E_\mu[\bar w\,f]=\mathbb E_\pi[f]-\underbrace{\sum_a\big(\pi(a)-C\mu(a)\big)_+f(a)}_{\text{phần chệch}},\qquad\underbrace{\mathbb E_\mu\big[(\bar w\,f)^2\big]\le C\;\mathbb E_\pi[f^2]}_{\text{dao động bị giới hạn}},
    $$

    với $(x)_+=\max(x,0)$.

??? proof "Chứng minh"
    $\mu(a)\bar w(a)=\min(\pi(a),C\mu(a))=\pi(a)-(\pi(a)-C\mu(a))_+$. Nhân với $f(a)$ rồi cộng lại được vế thứ nhất.

    $\mu\,\bar w^2=(\mu\bar w)\,\bar w\le\pi\cdot C$. Nhân với $f^2$ rồi cộng lại được vế thứ hai. $\blacksquare$

**Theo dõi gì khi chạy lâu:**

| Con số | Dấu hiệu đáng lo | Nên kiểm tra |
|---|---|---|
| Entropy | giảm rất nhanh trong giai đoạn đầu | learning rate quá lớn, hoặc điểm quá dễ kiếm |
| Tỉ lệ nhóm có cả đúng lẫn sai | tiến về 0 | câu hỏi quá dễ hoặc quá khó so với mô hình hiện tại |
| KL giữa máy sinh mẫu và máy huấn luyện | tăng dần, hoặc vọt lên | sai khác phần mềm, hoặc máy sinh mẫu đang dùng tham số cũ |
| Tỉ lệ token bị chặn trọng số | không còn nhỏ | đừng nới $C$, đi tìm nguyên nhân gây lệch |

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Policy gradient làm câu đang mạnh mạnh thêm. Hai cách cùng đúng thì cách hiếm hơn dần biến mất, trừ khi có khoản phạt KL.
    2. Entropy giảm khi lựa chọn phổ biến được đẩy lên, hoặc lựa chọn hiếm bị đẩy xuống.
    3. Máy sinh mẫu và máy huấn luyện lệch nhau một chút ở mỗi token, dồn lại thành nhiều ở cả câu. Phải đo độ lệch đó.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [F6](06-distillation.md): thay người chấm bằng một mô hình giỏi hơn.

---

## 6. Ngay cả khi hai cách ngang nhau

*Đọc thêm.*

Ở mục 2, A mạnh hơn B từ đầu. Nếu A và B bắt đầu **bằng nhau** thì sao? Tính trung bình chính xác thì hai cách luôn bằng nhau, vì không có gì phân biệt chúng.

Nhưng khi huấn luyện thật thì ta bốc mẫu. Batch này tình cờ có A nhiều hơn, A được đẩy lên một chút, batch sau A lại dễ được bốc hơn. Chạy 2000 lần độc lập, bắt đầu từ $(0.3,\ 0.3,\ 0.2,\ 0.2)$ với hai câu đầu đúng, mỗi bước 4 câu trả lời, learning rate 1, 400 bước:

- Tổng xác suất của hai câu đúng: $0.998$, học rất tốt.
- Câu mạnh hơn trong hai câu đúng: một nửa số lần chạy, nó chiếm từ **92%** trở lên.

Vậy sự đa dạng mất đi ngay cả khi không ai muốn, chỉ do ngẫu nhiên của việc bốc mẫu. Lần chạy này thì còn lại A, lần khác thì còn lại B. Batch lớn hơn và learning rate nhỏ hơn làm chuyện này chậm lại.

## 7. Tự chạy thử

Đoạn code chạy lại bảng ở mục 2, rồi thí nghiệm bốc mẫu ở mục 6. Thử đổi `eta` ở phần sau thành `0.1`: hai cách đúng giữ được cân bằng lâu hơn.

```python
import numpy as np

z, r = np.log([0.4, 0.3, 0.1, 0.2]), np.array([0.0, 1.0, 1.0, 0.0])
for buoc in range(201):
    pi = np.exp(z) / np.exp(z).sum()
    if buoc in (0, 5, 20, 200):
        H = -(pi * np.log(pi)).sum()
        print(buoc, "A", pi[1].round(3), "B", pi[2].round(3), "entropy", H.round(3))
    z = z + pi * (r - pi @ r)

rng = np.random.default_rng(0)
lan, G, eta = 2000, 4, 1.0
z, r = np.tile(np.log([0.3, 0.3, 0.2, 0.2]), (lan, 1)), np.array([1.0, 1.0, 0.0, 0.0])
for buoc in range(400):
    pi = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    y = (rng.random((lan, G, 1)) > pi.cumsum(axis=1)[:, None, :3]).sum(axis=2)
    A = r[y] - r[y].mean(axis=1, keepdims=True)
    for i in range(G):  # tổng advantage trong nhóm bằng 0 nên không cần trừ pi
        z[np.arange(lan), y[:, i]] += eta * A[:, i] / (G - 1)
pi = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
print("hai câu đúng cộng lại:", pi[:, :2].sum(axis=1).mean().round(3))
print("câu mạnh hơn, trung vị:", np.median(pi[:, :2].max(axis=1)).round(2))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Entropy giảm là hỏng."** Học được gì thì cũng phải chắc chắn hơn về điều đó. Đáng lo là khi entropy giảm mà tỉ lệ đúng không tăng nữa.
    - **"Cùng bộ tham số thì cùng kết quả."** Phép cộng số thực trên máy phụ thuộc thứ tự cộng, và thứ tự đó đổi theo cách xếp batch.
    - **"Chặn trọng số thì an toàn, cứ chặn."** Chặn làm chệch, và không báo cho ta biết. Phải ghi lại bao nhiêu token bị chặn.

## 9. Bài tập

1. **(Cơ bản)** Tính entropy của $(0.5,\ 0.5,\ 0)$ và $(0.9,\ 0.05,\ 0.05)$ (coi $0\ln0=0$). Mô hình nào sẽ cho nhiều nhóm có cả đúng lẫn sai hơn, nếu câu đầu tiên là câu đúng duy nhất và $G=4$?

    ??? success "Lời giải"
        $\ln2=0.693$, và $-0.9\ln0.9-0.1\ln0.05=0.095+0.300=0.394$.

        Xác suất nhóm có cả hai loại: $1-0.5^4-0.5^4=0.875$, và $1-0.9^4-0.1^4=0.344$. Mô hình thứ nhất, có entropy cao hơn, cho nhiều nhóm dạy được hơn.

2. **(Cơ bản)** Câu dài 4000 token, log xác suất mỗi token lệch cỡ $0.01$, độc lập. Xác suất cả câu lệch cỡ bao nhiêu? Nếu mỗi token đều lệch $+0.01$, cùng một phía, thì sao?

    ??? success "Lời giải"
        Độc lập: $0.01\times\sqrt{4000}=0.63$, tức cỡ $e^{0.63}=1.9$ lần.

        Cùng phía: $0.01\times4000=40$, tức $e^{40}$ lần. Sai lệch có hệ thống nguy hiểm hơn sai lệch ngẫu nhiên rất nhiều.

3. **(Trung bình)** Mỗi câu một logit, mẫu bốc từ $\mu$ nhưng vẫn dùng $\nabla\log\pi$ và điểm $r$ như thường. Chứng minh thay đổi trung bình của logit $a$ là $\mu_ar_a-\pi_a\,\mathbb E_\mu[r]$. Khi mọi câu cùng được $c$ điểm thì mô hình đi đâu?

    ??? success "Lời giải"
        $\mathbb E_{y\sim\mu}\big[r(y)(\mathbf 1[y=a]-\pi_a)\big]=\mu_ar_a-\pi_a\,\mathbb E_\mu[r]$.

        Với $r=c$: $c(\mu_a-\pi_a)$. Đáng lẽ phải đứng yên, vì câu nào cũng như câu nào. Nhưng mô hình lại bị kéo về phía $\mu$ khi $c>0$, và bị đẩy **ra xa** khi $c<0$. Trừ baseline của nhóm làm hiện tượng này nhỏ đi, vì khi đó $c$ gần 0.

4. **(Khó)** Cộng entropy vào mục tiêu: $J(\pi)+\alpha H(\pi)$. Dùng Định lý A5.1, tìm mô hình tốt nhất. So với khoản phạt KL: khác nhau ở đâu, với câu lạ mà bản gốc hiếm khi viết?

    ??? success "Lời giải"
        Với $K$ câu trả lời, $H(\pi)=\ln K-\mathrm{KL}(\pi\,\|\,\text{chia đều})$. Vậy cộng $\alpha H$ là phạt KL so với phân phối **chia đều**, với mức phạt $\alpha$. Mô hình tốt nhất là $\pi\propto e^{r/\alpha}$.

        Bản gốc biến mất khỏi công thức. Câu lạ có xác suất nền ngang mọi câu khác, giống hệt chuyện bỏ bản gốc ở Mệnh đề E1.3. Vì vậy entropy bonus phải rất nhỏ khi dùng cho LLM, và thường phải đi kèm khoản phạt KL hoặc dừng sớm.
