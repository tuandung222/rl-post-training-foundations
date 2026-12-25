# B4. Học từ mẫu: Monte Carlo và TD

!!! abstract "Học xong bài này"
    - Học được giá trị của trạng thái chỉ từ những lần chơi thử, không cần biết luật chơi.
    - Phân biệt hai cách học: đợi kết quả cuối cùng (Monte Carlo), hay dựa vào dự đoán ở bước kế tiếp (TD).
    - Hiểu **TD error**, con số sẽ có mặt trong GAE và PPO.

    **Cần biết trước:** [bài B2](02-bellman.md) (phương trình Bellman) và [bài A3](../a-on-toan/03-giam-phuong-sai.md) (tách phương sai thành hai phần).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Một ván chơi có ba bước, chỉ có điểm ở cuối. Có cần đợi hết ván mới biết bước đầu nên được đánh giá lại thế nào không?
    2. Một việc dài 100 bước, mỗi bước có chút may rủi. Đợi tới cuối rồi mới đánh giá, hay đánh giá sau mỗi bước: cách nào cho kết quả dao động ít hơn?

## 1. Khi không có bảng xác suất

Bài B2 và B3 tính được giá trị vì ta biết hết luật chơi: ở đâu thì đi tới đâu, với xác suất bao nhiêu. Thực tế hiếm khi có điều đó. Ngay cả khi biết luật, như với LLM, thì số trạng thái cũng quá lớn để đi qua hết.

Thứ ta có là **những lần chơi thử**. Ta gọi mỗi lần chơi từ đầu tới cuối là một *episode*. Bài này học giá trị từ các episode.

Lấy một episode ba bước, $\gamma=1$. Trước khi chơi, ta đang có sẵn các con số đoán cho giá trị của ba trạng thái. Có thể chúng chưa đúng:

| | Bước 1 | Bước 2 | Bước 3 | Kết thúc |
|---|---:|---:|---:|---:|
| Đang đoán $V$ | 0.5 | 0.6 | 0.8 | |
| Điểm nhận được | 0 | 0 | 1 | |

Kết quả là 1 điểm. Nên sửa ba con số $0.5$, $0.6$, $0.8$ thế nào?

## 2. Monte Carlo: đợi kết quả thật

Giá trị là trung bình của tổng điểm về sau. Vậy hãy lấy trung bình của tổng điểm **thật sự nhận được**. Ở episode này, từ cả ba trạng thái, tổng điểm về sau đều là $G=1$.

Tính trung bình không cần lưu mọi con số cũ. Giả sử đã có trung bình của các lần trước, giờ thêm lần thứ $n$:

$$
\text{trung bình mới}=\text{trung bình cũ}+\frac1n\,\big(\text{số mới}-\text{trung bình cũ}\big) .
$$

Ví dụ trung bình của $0$ và $1$ là $0.5$. Thêm một số $1$ nữa: $0.5+\frac13(1-0.5)=0.667$, đúng bằng $\frac{0+1+1}3$.

Trong thực tế người ta thay $\frac1n$ bằng một số cố định $\alpha$, gọi là learning rate, để số liệu mới luôn có trọng lượng. Cách cập nhật thành:

$$
V(s)\leftarrow V(s)+\alpha\,\underbrace{\big(G-V(s)\big)}_{\text{thực tế hơn dự đoán bao nhiêu}} .
$$

Cách này tên là **Monte Carlo** (MC). Con số mà ta kéo dự đoán về phía nó gọi là **đích** (*target*). Ở đây đích là $G$. Với $\alpha=0.1$:

| Bước | Đang đoán | Đích: $G$ | Chênh lệch | Đoán mới |
|---:|---:|---:|---:|---:|
| 1 | 0.5 | 1 | $+0.5$ | 0.55 |
| 2 | 0.6 | 1 | $+0.4$ | 0.64 |
| 3 | 0.8 | 1 | $+0.2$ | 0.82 |

## 3. TD: dựa vào dự đoán ở bước kế tiếp

MC phải đợi tới cuối. Có cần không? Nhìn lại lúc đi từ bước 1 sang bước 2. Ta đang đoán bước 1 đáng giá $0.5$. Tới bước 2, ta thấy mình ở một nơi được đoán là $0.6$. Chưa có điểm nào, nhưng đã có tin tốt: **tình hình tốt hơn dự đoán $0.1$**.

Phương trình Bellman nói rằng, **tính trung bình**, giá trị ở đây bằng điểm ngay cộng $\gamma$ lần giá trị nơi sắp tới. Độ lệch giữa hai vế ở một lần đi tên là **TD error** (*temporal difference*):

$$
\delta=\underbrace{r+\gamma\,V(s')}_{\text{biết thêm sau một bước}}-\underbrace{V(s)}_{\text{đã đoán trước đó}},\qquad V(s)\leftarrow V(s)+\alpha\,\delta .
$$

Một lần lệch có thể chỉ do may rủi, nên ta chỉ sửa một phần nhỏ $\alpha$. Đi nhiều lần mà vẫn lệch về một phía thì con số đang đoán mới thật sự sai, và các lần sửa nhỏ sẽ cộng dồn lại.

Áp dụng cho cùng episode. Sau bước 3 là hết, nên giá trị của "nơi sắp tới" bằng 0:

| Bước | Đang đoán | Đích: $r+V(s')$ | TD error $\delta$ | Đoán mới |
|---:|---:|---:|---:|---:|
| 1 | 0.5 | $0+0.6$ | $+0.1$ | 0.51 |
| 2 | 0.6 | $0+0.8$ | $+0.2$ | 0.62 |
| 3 | 0.8 | $1+0$ | $+0.2$ | 0.82 |

Đáp án câu dự đoán đầu: **không cần đợi**. Bước 1 được sửa ngay khi tới bước 2.

Hai bảng khác nhau ở cột đích. Nhưng hãy cộng ba TD error lại: $0.1+0.2+0.2=0.5$. Đúng bằng chênh lệch mà MC tính cho bước 1. Không phải trùng hợp:

!!! theorem "Mệnh đề B4.1 (chênh lệch của MC là tổng các TD error)"
    Xét một episode có $T$ bước, đánh số $t=0,1,\dots,T-1$. Gọi $G_t$ là return tính từ bước $t$, và $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$, với quy ước giá trị sau khi kết thúc bằng 0. Bảng $V$ không cần đúng, chỉ cần giữ nguyên trong suốt episode. Khi đó:

    $$
    \underbrace{G_t-V(s_t)}_{\text{MC: đợi tới cuối}}=\underbrace{\delta_t+\gamma\,\delta_{t+1}+\gamma^2\delta_{t+2}+\dots+\gamma^{T-1-t}\,\delta_{T-1}}_{\text{cộng dồn các TD error}} .
    $$

??? proof "Chứng minh"
    Viết tổng bên phải ra, tách phần điểm và phần giá trị:

    $$
    \sum_{k}\gamma^k\delta_{t+k}=\underbrace{\sum_k\gamma^kr_{t+k}}_{G_t}+\sum_k\big(\gamma^{k+1}V(s_{t+k+1})-\gamma^kV(s_{t+k})\big) .
    $$

    Trong tổng thứ hai, mỗi số hạng dương của $k$ bị số hạng âm của $k+1$ triệt tiêu. Chỉ còn số hạng âm đầu tiên $-V(s_t)$ và số hạng dương cuối cùng, là giá trị sau khi kết thúc, bằng 0. $\blacksquare$

Đọc bằng lời: *cả ván tốt hơn dự đoán bao nhiêu thì bằng từng bước tốt hơn dự đoán bao nhiêu, cộng lại*. MC giao trọn $+0.5$ cho bước 1. TD chỉ giao cho bước 1 phần xảy ra ngay sau nó, là $+0.1$. GAE ở bài C3 là cách đứng giữa hai cách này.

## 4. Lệch và dao động

Vậy cách nào tốt hơn? Mỗi cách có một điểm yếu.

**MC dao động nhiều.** Tổng $G$ gom may rủi của **mọi** bước về sau. Giả sử mỗi bước nhận 0 hoặc 1 điểm như tung đồng xu, độc lập với nhau. Mỗi bước có phương sai $0.25$, và theo bài A1, phương sai của tổng thì cộng lại. Còn đích của TD chỉ chứa may rủi của **một** bước, phần còn lại là con số $V(s')$ đã có sẵn:

| Số bước còn lại | 1 | 10 | 100 |
|---|---:|---:|---:|
| Phương sai đích của MC | 0.25 | 2.5 | 25 |
| Phương sai đích của TD | 0.25 | 0.25 | 0.25 |

Đáp án câu dự đoán thứ hai: **đánh giá sau mỗi bước** dao động ít hơn. Với việc dài 100 bước, phương sai của **đích** nhỏ hơn 100 lần. Con số học được cũng dao động ít hơn, nhưng không tới mức đó, vì $V(s')$ cũng đang được học nên cũng dao động. Chạy mô phỏng với $\alpha=0.1$ thì phương sai của nó nhỏ hơn khoảng 9 lần.

Bảng trên giả sử bước nào cũng có điểm may rủi. Nếu chỉ có một điểm 0 hoặc 1 ở cuối, như với LLM, thì phương sai của $G$ không quá $0.25$ dù việc dài bao nhiêu. Khi đó khó khăn của MC nằm ở chỗ khác: chỉ có một con số để chấm điểm cho rất nhiều bước (mục 5).

**TD có thể chệch.** Đích của nó dùng $V(s')$, là một con số đang đoán. Nếu $V(s')$ đoán cao hơn thật $0.2$ thì đích cũng cao hơn $0.2$ (với $\gamma=1$), dù lấy bao nhiêu mẫu. MC không mắc lỗi này, vì nó chỉ dùng điểm thật.

![Giá trị ước lượng qua các episode, theo hai cách](../assets/b4-mc-td.svg)

*Giá trị của bước đầu trong một việc dài 10 bước, mỗi bước được 0 hoặc 1 điểm như tung đồng xu, $\alpha=0.1$. Giá trị thật là 5 (vạch xám). MC tới gần nhanh nhưng về sau vẫn dao động mạnh. TD đi chậm, vì đích của nó dựa vào dự đoán ở bước sau, mà lúc đầu dự đoán đó còn bằng 0. Đổi lại, về sau nó ổn định hơn.*

!!! theorem "Mệnh đề B4.2 (chệch và dao động của hai cách)"
    Gọi $V$ là giá trị thật, $\hat V$ là bảng đang đoán, $s'$ và $G'$ là trạng thái và return ở bước sau.

    1. $\mathbb E[G\mid s]=V(s)$: đích của MC không chệch.
    2. $\mathbb E[r+\gamma\hat V(s')\mid s]-V(s)=\gamma\,\mathbb E\big[\hat V(s')-V(s')\mid s\big]$: đích của TD chệch đúng bằng phần đoán sai ở bước sau, nhân $\gamma$.
    3. Khi đoán đã đúng, tức $\hat V=V$:

        $$
        \underbrace{\operatorname{Var}(G\mid s)}_{\text{MC}}=\underbrace{\operatorname{Var}\big(r+\gamma V(s')\mid s\big)}_{\text{TD}}+\gamma^2\,\underbrace{\mathbb E\big[\operatorname{Var}(G'\mid s')\mid s\big]}_{\text{may rủi của các bước sau}} .
        $$

??? proof "Chứng minh"
    **Ý 1** là định nghĩa của $V$.

    **Ý 2.** Phương trình Bellman cho $V(s)=\mathbb E[r+\gamma V(s')\mid s]$. Trừ hai vế.

    **Ý 3.** Dùng Định lý A3.2, coi cặp $(r,s')$ là "điều đã biết". Khi đã biết $r$ và $s'$, return là $G=r+\gamma G'$. Nhờ tính Markov, $G'$ chỉ phụ thuộc $s'$, nên trung bình của $G$ là $r+\gamma V(s')$, còn phương sai là $\gamma^2\operatorname{Var}(G'\mid s')$. Phương sai toàn phần bằng phương sai của trung bình cộng trung bình của phương sai, đúng công thức cần chứng minh. $\blacksquare$

Phần chệch của TD không cố định. Khi các con số đoán dần đúng thì nó dần mất. Người ta chứng minh được rằng TD tiến về giá trị thật của policy đang chơi, với ba điều kiện: mỗi trạng thái có một con số riêng, trạng thái nào cũng được ghé lại mãi, và learning rate giảm dần thích hợp. Bài này không chứng minh. Khi dùng mạng neural thay cho bảng, không còn bảo đảm chung như vậy.

## 5. Dùng ngay: chấm điểm từng token

Một câu trả lời dài 500 token, được 1 điểm ở cuối. Token nào có công?

- **Theo kiểu MC, với một baseline chung cho cả câu:** mọi token đều nhận cùng một con số, là điểm cuối cùng trừ baseline đó. Token viết sai rồi được sửa lại cũng được khen như token viết đúng. RLOO và GRPO làm theo cách này (bài F1, F2). Đơn giản, không cần mô hình phụ, đổi lại là dao động.
- **Theo kiểu TD:** cần một mạng đoán giá trị của câu viết dở, tức critic. Mỗi token được khen hay chê theo mức nó làm dự đoán tăng hay giảm. PPO dùng critic cùng với GAE để đứng giữa hai cách (bài C3, D4). Chi tiết hơn, đổi lại phải nuôi thêm một mạng, và mạng đó có thể đoán sai.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. MC lấy đích là tổng điểm thật. TD lấy đích là điểm ngay cộng giá trị đang đoán ở bước sau.
    2. MC không chệch nhưng dao động nhiều. TD dao động ít nhưng chệch khi dự đoán còn sai.
    3. TD error cho biết một bước vừa rồi tốt hay xấu hơn dự đoán. Cộng các TD error lại thì được chênh lệch của MC.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là B5: dùng giá trị để biết một hành động tốt hơn mức bình thường bao nhiêu.

---

## 6. Q-learning, và vì sao LLM ít đi theo hướng này

*Đọc để hiểu một nhánh lớn khác của RL. Các phần sau không dùng lại.*

TD ở trên học giá trị của một policy cho sẵn. Đổi "lấy trung bình" thành "lấy max", như bài B2 sang bài B3, thì học được thẳng policy tốt nhất:

$$
Q(s,a)\leftarrow Q(s,a)+\alpha\,\Big(\underbrace{r+\gamma\max_{a'}Q(s',a')}_{\text{đích}}-Q(s,a)\Big) .
$$

Đây là **Q-learning**. Thử với bốn ô ở bài B3, mọi $Q$ bắt đầu bằng 0, $\alpha=0.5$, $\gamma=0.9$:

- Lần đầu đi từ ô 3 sang phải, được 1 điểm: $Q(3,\text{phải})=0+0.5\,(1-0)=0.5$.
- Sau đó đi từ ô 2 sang phải, tới ô 3: $Q(2,\text{phải})=0+0.5\,(0+0.9\times0.5-0)=0.225$.

Tin tức truyền ngược dần, giống value iteration, nhưng không cần biết luật chơi. Một ưu điểm lớn: đích dùng max, nên học được từ dữ liệu do policy khác tạo ra, kể cả dữ liệu cũ, miễn là dữ liệu đó có thử đủ các hành động ở các trạng thái.

Vậy sao post-training LLM hầu như không dùng? Ba lý do thường gặp:

1. **Điểm khởi đầu không hợp.** Một LLM đã pretrain cho sẵn một *policy* rất tốt: xác suất của token kế tiếp. Policy gradient sửa thẳng trên đó. Q-learning cần một bảng *giá trị*, và mô hình pretrain không cho sẵn thứ này.
2. **Điểm chỉ có ở cuối.** Tín hiệu phải truyền ngược qua hàng trăm token, mỗi lần dựa vào một con số đang đoán. Sai số có nhiều cơ hội tích lũy.
3. **Phép max làm giá trị bị thổi phồng.** Giả sử có ba hành động, giá trị thật đều bằng 0, và mỗi con số đoán lệch $+1$ hoặc $-1$ như tung đồng xu. Max của ba số chỉ bằng $-1$ khi cả ba cùng lệch xuống, xác suất $\frac18$. Trung bình của max là $\frac78-\frac18=0.75$, dù giá trị thật là 0. Với hàng chục nghìn token để chọn thì vấn đề càng nặng.

Vẫn có nghiên cứu đem Q-learning vào mô hình ngôn ngữ, và có những kỹ thuật giảm bớt từng khó khăn trên. Nhưng PPO, DPO, GRPO và các giải thuật trong repo này không đi theo hướng đó.

## 7. Tự chạy thử

Đoạn code học giá trị của Suôn và Kẹt ở bài B2 bằng TD. Nó chỉ quan sát từng bước đi, không dùng bảng xác suất để tính giá trị. Đáp án đúng là $1.6$ và $0.8$. Thử tăng `alpha` lên `0.2` và xem kết quả dao động ra sao.

```python
import numpy as np

rng = np.random.default_rng(0)
V = [0.0, 0.0]  # Suôn, Kẹt
alpha, gamma = 0.01, 0.5
s = 0
for buoc in range(1, 20_001):
    if s == 0:
        diem, s_sau = 1.0, int(rng.random() < 0.5)  # nửa số lần bị kẹt
    else:
        diem, s_sau = 0.0, 0
    delta = diem + gamma * V[s_sau] - V[s]
    V[s] += alpha * delta
    s = s_sau
    if buoc in (100, 1000, 5000, 20_000):
        print(buoc, "Suôn", round(V[0], 2), "Kẹt", round(V[1], 2))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"TD chệch nên kém hơn MC."** Phần chệch giảm dần khi dự đoán tốt lên, còn phần dao động của MC thì không tự giảm. Khi bước nào cũng có may rủi, việc càng dài thì MC càng dao động.
    - **"Ván thua thì mọi bước đều bị trừ điểm."** Với MC thì gần như vậy. Với TD, bước nào đưa ta tới chỗ tốt hơn dự đoán vẫn được cộng (bài tập 1).
    - **"TD error là lỗi của giải thuật."** Chữ *error* ở đây là độ lệch giữa hai lần dự đoán. Nó là thông tin để học, không phải lỗi.

## 9. Bài tập

1. **(Cơ bản)** Cùng ba dự đoán $0.5$, $0.6$, $0.8$ và $\alpha=0.1$, nhưng episode kết thúc với 0 điểm. Tính dự đoán mới theo cả hai cách.

    ??? success "Lời giải"
        MC, đích đều bằng 0: $0.45$, $0.54$, $0.72$.

        TD: $\delta=(0.1,\ 0.2,\ -0.8)$, dự đoán mới $0.51$, $0.62$, $0.72$.

        Với TD, hai bước đầu vẫn được **cộng**, dù cả ván thua. Chúng đưa ta tới nơi tốt hơn dự đoán. Chỉ bước cuối chịu trách nhiệm. Kiểm tra: $0.1+0.2-0.8=-0.5=0-0.5$.

2. **(Cơ bản)** Lấy lại episode được 1 điểm, nhưng $\gamma=0.9$. Tính $G$ ở bước 1, ba TD error, rồi kiểm tra Mệnh đề B4.1.

    ??? success "Lời giải"
        $G=0.9^2\times1=0.81$, nên chênh lệch của MC là $0.81-0.5=0.31$.

        TD error: $0.9\times0.6-0.5=0.04$; $0.9\times0.8-0.6=0.12$; $1-0.8=0.2$.

        Cộng có trọng số: $0.04+0.9\times0.12+0.81\times0.2=0.04+0.108+0.162=0.31$.

3. **(Trung bình)** Bạn có 8 episode, đều với $\gamma=1$. Một episode bắt đầu ở A, sang B, rồi được 0 điểm. Bảy episode còn lại bắt đầu ngay ở B: sáu lần được 1 điểm, một lần được 0. Dùng lại dữ liệu này nhiều lần cho tới khi các con số không đổi, thì MC và TD cho $V(A)$ bằng bao nhiêu? Bạn tin số nào hơn?

    ??? success "Lời giải"
        Cả hai đều cho $V(B)=\frac68=0.75$.

        MC chỉ thấy một lần đi qua A, được 0 điểm, nên $V(A)=0$. TD thấy từ A luôn sang B, và B đáng giá $0.75$, nên $V(A)=0.75$.

        Nếu từ B trở đi, mọi chuyện không phụ thuộc vào việc ta đến từ A hay bắt đầu ngay ở B (tính Markov), thì $0.75$ hợp lý hơn: lần thua duy nhất từ A có thể chỉ là xui. TD tận dụng được bảy episode kia để hiểu về A, còn MC thì không. Ví dụ này phỏng theo một ví dụ nổi tiếng trong sách của Sutton và Barto.

4. **(Khó)** Trong ví dụ Suôn, Kẹt của bài B2 với $\gamma=0.5$, dùng ý 3 của Mệnh đề B4.2 để tính phương sai của return $G$ từ mỗi trạng thái, rồi so với phương sai đích của TD.

    ??? success "Lời giải"
        Gọi $x$, $y$ là phương sai của $G$ từ Suôn và từ Kẹt.

        Từ Suôn, đích của TD là $1+0.5\times1.6=1.8$ hoặc $1+0.5\times0.8=1.4$, mỗi giá trị một nửa số lần. Trung bình $1.6$, phương sai $0.2^2=0.04$. Từ Kẹt, đích luôn là $0.8$, phương sai 0.

        $$
        x=0.04+0.25\,(0.5x+0.5y),\qquad y=0+0.25\,x .
        $$

        Thế vào: $x=0.04+0.125x+0.03125x$, suy ra $x=\frac{0.04}{0.84375}=0.0474$, $y=0.0119$.

        MC dao động hơn TD, nhưng không nhiều, vì $\gamma=0.5$ đã làm các bước xa nhẹ đi. Đây lại là một phương trình Bellman, nhưng dành cho phương sai.
