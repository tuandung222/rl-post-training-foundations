# F4. Tỉ số theo token hay theo cả câu: GSPO

!!! abstract "Học xong bài này"
    - Biết tỉ số xác suất trong GRPO sửa được sai lệch nào, và bỏ sót sai lệch nào.
    - Hiểu vì sao tỉ số của cả câu thì đúng nhưng không dùng nổi, và GSPO xử lý ra sao.
    - Biết khi nào chuyện này quan trọng: dùng lại batch nhiều lần, và mô hình MoE.

    **Cần biết trước:** [bài A6](../a-on-toan/06-importance-sampling.md), [bài C5](../c-policy-gradient/05-ppo.md), [bài D1](../d-rl-cho-llm/01-llm-la-policy.md) (cây token) và [bài F2](02-grpo.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Một câu dài 100 token. Mô hình mới tăng xác suất của **mỗi** token thêm 1%. Xác suất cả câu tăng mấy lần? Phép clip với $\varepsilon=0.2$ có để ý không?
    2. Cũng câu đó, nhưng một nửa số token tăng 1.3 lần, nửa kia giảm 1.3 lần. Xác suất cả câu đổi thế nào? Phép clip theo token làm gì?

## 1. Tỉ số để làm gì

Nhắc lại bài A6 và C5. Batch được sinh bởi mô hình cũ. Sau vài bước, mô hình đã khác. Muốn dùng tiếp batch đó, phải nhân mỗi mẫu với tỉ số xác suất mới trên cũ.

Phần thưởng thì chấm cho **cả câu**, và câu được sinh ra nguyên một mạch. Vậy tỉ số đúng theo bài A6 là của cả câu:

$$
W(y)=\frac{\pi_\theta(y)}{\pi_{\text{cũ}}(y)}=\underbrace{w_1\,w_2\cdots w_T}_{\text{tích tỉ số của từng token}} .
$$

PPO và GRPO không dùng $W$. Ở token $t$, chúng chỉ nhân với $w_t$. Bỏ đi như vậy mất gì?

## 2. Tỉ số từng token bỏ sót gì

Lấy lại cây token của phép tính $17+25$. Chỉ câu "42" được 1 điểm. Sau vài bước, mô hình đã đổi:

| | Chọn "4" ở token đầu | Chọn "2" sau "4" |
|---|---:|---:|
| Mô hình cũ, đã sinh batch | 0.75 | 0.8 |
| Mô hình đang học | 0.9 | 0.6 |

Xác suất viết ra "42" là $0.9\times0.6=0.54$ theo mô hình đang học. Còn trong batch, nó xuất hiện với tỉ lệ $0.75\times0.8=0.6$.

Theo GRPO thì câu "42" xuất hiện với tỉ lệ bao nhiêu? Tùy đang nhìn token nào:

- **Tại token đầu**, nhân với $w_1=\frac{0.9}{0.75}=1.2$. Được $0.6\times1.2=0.72=0.9\times\mathbf{0.8}$. Token đầu đã theo mô hình mới, nhưng token sau vẫn tính theo mô hình **cũ**.
- **Tại token thứ hai**, nhân với $w_2=\frac{0.6}{0.8}=0.75$. Được $0.6\times0.75=0.45=\mathbf{0.75}\times0.6$. Token thứ hai đã mới, nhưng token đầu vẫn **cũ**.

Con số đúng là $0.54$ ở cả hai chỗ. Nói cách khác, tại mỗi token, GRPO giả định **chỉ mình token đó** thay đổi, còn trước và sau nó thì mô hình vẫn như cũ.

!!! theorem "Mệnh đề F4.1 (tỉ số từng token sửa được một token)"
    Câu trả lời dài $T$ token, mọi xác suất đều dương, và $f(y)$ là một hàm bất kỳ của câu trả lời. Với mỗi vị trí $t$:

    $$
    \mathbb E_{y\sim\pi_{\text{cũ}}}\big[w_t\,f(y)\big]=\sum_y\underbrace{\pi_{\text{cũ}}(y_{<t})}_{\text{phần trước: cũ}}\;\underbrace{\pi_\theta(y_t\mid y_{<t})}_{\text{token }t\text{: mới}}\;\underbrace{\pi_{\text{cũ}}(y_{>t}\mid y_{\le t})}_{\text{phần sau: cũ}}\;f(y) .
    $$

??? proof "Chứng minh"
    Tách $\pi_{\text{cũ}}(y)=\pi_{\text{cũ}}(y_{<t})\,\pi_{\text{cũ}}(y_t\mid y_{<t})\,\pi_{\text{cũ}}(y_{>t}\mid y_{\le t})$. Nhân với $w_t=\frac{\pi_\theta(y_t\mid y_{<t})}{\pi_{\text{cũ}}(y_t\mid y_{<t})}$ thì thừa số ở giữa đổi từ cũ sang mới. $\blacksquare$

Khi $\pi_\theta$ còn sát $\pi_{\text{cũ}}$, sai lệch này nhỏ. TRPO và PPO cũng dựa vào điều đó, và đây là một lý do nữa để giữ mỗi bước đi ngắn (bài C4, C5). Câu càng dài thì càng có nhiều token khác bị bỏ sót.

## 3. Tỉ số cả câu thì dao động quá mạnh

Vậy dùng luôn $W$? Mỗi token mà tỉ số có phương sai $0.04$, tức thường lệch khoảng 20%, thì theo Mệnh đề A6.2, nếu coi các token độc lập với nhau, phương sai của tích là $1.04^T-1$:

| Số token $T$ | 1 | 10 | 100 | 1000 |
|---|---:|---:|---:|---:|
| Phương sai của $W$ | 0.04 | 0.48 | 49.5 | $10^{17}$ |

Với câu 100 token thì đã không dùng nổi. Tỉ số đúng, mà vô dụng.

Đáp án câu dự đoán đầu cũng là chuyện tích dồn: $1.01^{100}=2.7$. Xác suất cả câu tăng **2.7 lần**, trong khi mỗi token chỉ lệch 1%, và phép clip ở mức 20% **không hề để ý**.

## 4. GSPO: lấy trung bình nhân

GSPO (Zheng và cộng sự, 2025), viết tắt của *Group Sequence Policy Optimization*, dùng một tỉ số chung cho cả câu, nhưng lấy căn bậc $T$:

$$
s(y)=\Big(\frac{\pi_\theta(y)}{\pi_{\text{cũ}}(y)}\Big)^{\frac1T}=\big(w_1w_2\cdots w_T\big)^{\frac1T} .
$$

Đây là **trung bình nhân** của các tỉ số từng token. Ba câu, mỗi câu 100 token:

| Các tỉ số $w_t$ | $W$ | $s$ | Số token ra ngoài khoảng $[0.8,\ 1.2]$ |
|---|---:|---:|---:|
| mọi token 1.01 | 2.70 | 1.010 | 0 |
| một token 3, còn lại 1 | 3 | 1.011 | 1 |
| nửa 1.3, nửa $\frac1{1.3}$ | 1 | 1.000 | 100 |

Đọc dòng cuối: xác suất cả câu **không đổi**, nhưng mọi token đều ra ngoài khoảng. GRPO ngừng đẩy một nửa số token, nửa đã đi xa theo hướng đang được đẩy, còn nửa kia vẫn bị đẩy tiếp. Đó là đáp án câu dự đoán thứ hai. Dòng đầu thì ngược lại: cả câu đã lệch nhiều mà GRPO không thấy gì. Số $1.010$ trông cũng nhỏ, nhưng $\varepsilon$ của GSPO còn nhỏ hơn nhiều (mục 5), nên GSPO phát hiện được câu này.

Hàm cần làm lớn của GSPO giống GRPO, chỉ thay $w_{i,t}$ bằng $s_i$ và clip cho cả câu. Mọi token chung một số nên không cần lấy trung bình qua token nữa. Bài báo cũng lược bỏ khoản phạt KL cho gọn:

$$
\frac1G\sum_{i=1}^G\min\big(s_i\hat A_i,\ \text{clip}(s_i,1-\varepsilon,1+\varepsilon)\,\hat A_i\big) .
$$

Lập luận của họ: điểm chấm cho cả câu, thì đơn vị để tối ưu cũng nên là cả câu.

!!! theorem "Mệnh đề F4.2 (ba tính chất của tỉ số trong GSPO)"
    Câu trả lời dài $T$ token, mọi xác suất đều dương.

    1. $\min_tw_t\le s\le\max_tw_t$.
    2. $\nabla_\theta s=s\cdot\frac1T\sum_{t=1}^T\nabla_\theta\log\pi_\theta(y_t\mid y_{<t})$: mọi token trong câu nhận **cùng một** trọng số.
    3. Nếu mọi câu trả lời đều dài $T\ge2$, thì $\mathbb E_{\pi_{\text{cũ}}}[s]\le1$, và dấu bằng chỉ xảy ra khi hai mô hình giống hệt nhau. Vậy $s$ **không phải** trọng số importance sampling.

??? proof "Chứng minh"
    $\ln s=\frac1T\sum_t\ln w_t$ là trung bình cộng của các $\ln w_t$, nên nằm giữa số nhỏ nhất và số lớn nhất. Đó là ý 1.

    Lấy đạo hàm của $\ln s$: các xác suất cũ là hằng số, nên $\nabla_\theta\ln s=\frac1T\sum_t\nabla_\theta\log\pi_\theta(y_t\mid y_{<t})$. Mà $\nabla_\theta s=s\,\nabla_\theta\ln s$. Đó là ý 2.

    Hàm $x^{1/T}$ có đồ thị nằm dưới tiếp tuyến tại $x=1$: $x^{1/T}\le1+\frac{x-1}T$, bằng nhau chỉ khi $x=1$. Thay $x=W(y)$ rồi lấy trung bình, và nhớ rằng $\mathbb E_{\pi_{\text{cũ}}}[W]=1$: $\mathbb E[s]\le1$. Dấu bằng cần $W=1$ ở mọi câu. Đó là ý 3. $\blacksquare$

Ý 3 đáng nhớ: GSPO **không** sửa được chỗ bỏ sót ở mục 2. Đổi lại, nó có một tỉ số ít dao động, và một phép clip nhìn cả câu. Bài báo vẫn gọi $s$ là importance ratio, và trình bày nó như một cách làm importance sampling cho đúng. Ý 3 cho thấy cách gọi đó không chính xác về mặt toán.

## 5. Dùng ngay: khi nào chuyện này quan trọng

**Mỗi batch chỉ đi một bước thì không quan trọng.** Khi đó mọi tỉ số đều bằng 1, và GSPO với GRPO cho cùng một bước đi. Dùng lại batch càng nhiều lần thì khác biệt càng lớn.

**Đừng mang $\varepsilon$ từ GRPO sang.** $s$ là trung bình nên ít dao động hơn hẳn. Nếu $\ln w_t$ của mỗi token lệch cỡ $0.2$, độc lập với nhau, thì $\ln s$ chỉ lệch cỡ $\frac{0.2}{\sqrt T}$:

| $T$ | 1 | 10 | 100 | 1000 |
|---|---:|---:|---:|---:|
| $\ln s$ lệch cỡ | 0.20 | 0.064 | 0.020 | 0.0064 |

Với $\varepsilon=0.2$ thì phép clip của GSPO gần như không bao giờ bật. Trong bài báo, họ dùng $0.0003$ và $0.0004$ cho hai phía, so với $0.2$ và $0.27$ của GRPO: nhỏ hơn cỡ 700 lần.

Con số đó còn nhỏ hơn nhiều so với bảng trên. Vì bảng dùng độ lệch $0.2$ mỗi token cho dễ tính, lớn hơn thực tế nhiều. Với $\varepsilon$ của bài báo, trung bình 15% token bị ngừng đẩy, còn ở GRPO là 0.13%. GSPO cắt nhiều hơn hẳn, và khi cắt thì cắt cả câu.

**GSPO có lợi rõ nhất ở mô hình MoE.** Ở mô hình MoE (mixture of experts), mỗi token được chuyển tới vài khối con, gọi là expert. Sau một bước cập nhật, một số token được chuyển sang expert khác, và xác suất của **riêng những token đó** nhảy mạnh. Tỉ số từng token vì vậy rất nhiễu. Theo bài báo, GRPO trên MoE cần thêm một mẹo là ghi lại đường đi của từng token để dùng lại lúc huấn luyện, còn GSPO thì không cần. Chưa nên coi đây là chuyện đã ngã ngũ: một bài sau có cùng tác giả đứng đầu (Zheng và cộng sự, tháng 12 năm 2025) quay lại dùng tỉ số từng token cho MoE, kèm phép clip và việc ghi lại đường đi, và cũng huấn luyện ổn định.

| | GRPO | GSPO |
|---|---|---|
| Tỉ số | mỗi token một số | cả câu một số |
| Khi clip | ngừng đẩy từng token | ngừng đẩy cả câu |
| $\varepsilon$ thường dùng | cỡ 0.2 | cỡ 0.0003 |
| Một token nhảy mạnh | riêng token đó bị ngừng đẩy, hoặc được nhân lớn | trọng số gần như không đổi, nhưng có thể đủ để **cả câu** bị ngừng đẩy |

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Tỉ số từng token chỉ sửa cho đúng token đó, phần trước và phần sau vẫn tính theo mô hình cũ.
    2. Tỉ số của cả câu thì đúng, nhưng dao động tăng theo cấp số nhân với độ dài.
    3. GSPO lấy trung bình nhân: ít dao động, nhìn cả câu, nhưng không còn là importance sampling đúng nghĩa.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [F5](05-huan-luyen-dai.md): các con số thay đổi thế nào khi huấn luyện lâu.

---

## 6. Sai lệch của ba loại tỉ số

*Đọc thêm.*

Trên cây token ở mục 2, tính đạo hàm chính xác của $J$ tại mô hình đang học, rồi so với hướng trung bình của ba cách. Đạo hàm lấy theo logit của "4" ở token đầu, và logit của "2" ở token thứ hai. Dòng "tỉ số từng token" chưa chia cho độ dài, và cả bảng chưa kể clip:

| | Logit của "4" | Logit của "2" | Tỉ lệ giữa hai số |
|---|---:|---:|---:|
| Chính xác | 0.054 | 0.216 | 4.0 |
| Tỉ số cả câu $W$ | 0.054 | 0.216 | 4.0 |
| Tỉ số từng token | 0.072 | 0.180 | 2.5 |
| GSPO | 0.0285 | 0.114 | 4.0 |

Tỉ số từng token cho sai cả độ lớn lẫn **hướng**. GSPO cho sai độ lớn, một phần vì có phép chia cho $T=2$. Hướng thì đúng, nhưng chỉ vì trong ví dụ này có **một** câu duy nhất được điểm: mọi token của câu đó dùng chung một trọng số. Có nhiều câu được điểm thì GSPO cũng lệch hướng, vì mỗi câu bị nhân với một $s$ khác nhau. Bài tập 4 cho một ví dụ.

## 7. Tự chạy thử

Đoạn code tính lại bảng ở mục 4, rồi đo xem $\ln s$ dao động thế nào khi câu dài ra. Thử thêm một dòng của riêng bạn vào `cau`.

```python
import numpy as np

cau = {
    "mọi token 1.01": np.full(100, 1.01),
    "một token 3": np.array([3.0] + [1.0] * 99),
    "nửa 1.3, nửa 1/1.3": np.array([1.3] * 50 + [1 / 1.3] * 50),
}
for ten, w in cau.items():
    W, s = np.prod(w), np.exp(np.log(w).mean())
    ra_ngoai = int(((w > 1.2) | (w < 0.8)).sum())
    print(f"{ten:20s} W = {W:.2f}  s = {s:.3f}  số token ra ngoài khoảng: {ra_ngoai}")

rng = np.random.default_rng(0)
for T in (1, 10, 100, 1000):
    w = rng.choice([0.8, 1.2], size=(20_000, T))  # trung bình 1, phương sai 0.04
    log_s = np.log(w).mean(axis=1)
    print(T, "ln s lệch cỡ", log_s.std().round(4), " ln W lệch cỡ", (T * log_s).std().round(2))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"GSPO đúng hơn GRPO vì dùng tỉ số cả câu."** Nó lấy căn bậc $T$ của tỉ số cả câu, và Mệnh đề F4.2 nói đó không còn là trọng số đúng. Lợi ích là sự ổn định.
    - **"Phép clip giữ mô hình gần mô hình cũ."** Clip theo token cho phép cả câu đi rất xa, miễn là mỗi token đi ít. Bài C5 cũng đã nói clip không phải là một bức tường.
    - **"Tỉ số từng token là sai."** Nó đúng tại điểm xuất phát, và sai dần khi mô hình rời xa. PPO dựa vào việc bước đi còn ngắn.

## 9. Bài tập

1. **(Cơ bản)** Câu trả lời có 4 token, tỉ số $1.1,\ 0.9,\ 1.2,\ 1.0$. Tính $W$ và $s$.

    ??? success "Lời giải"
        $W=1.1\times0.9\times1.2\times1.0=1.188$. $s=1.188^{1/4}=1.044$.

        $s$ nằm giữa $0.9$ và $1.2$, đúng ý 1 của Mệnh đề F4.2.

2. **(Cơ bản)** Một câu 100 token, có đúng một token lỗi tính toán làm tỉ số thành 10, các token khác bằng 1. GRPO và GSPO phản ứng ra sao, với $\varepsilon=0.2$ và $\varepsilon=0.0004$ như trong bài?

    ??? success "Lời giải"
        GRPO: token đó vượt ngưỡng. Nếu advantage dương thì nó thôi được đẩy. Nếu advantage **âm** thì phép min giữ nguyên $w\hat A$, tức bị đẩy xuống với trọng số gấp 10. 99 token còn lại bình thường.

        GSPO: $s=10^{0.01}=1.023$, vượt ngưỡng $1.0004$. Với advantage dương thì **cả câu** thôi được đẩy. Với advantage âm thì cả câu bị đẩy xuống với trọng số $1.023$, tức gần như bình thường.

3. **(Trung bình)** Chứng minh rằng khi $\pi_\theta=\pi_{\text{cũ}}$, đạo hàm của GSPO và của GRPO (không có phạt KL) giống hệt nhau.

    ??? success "Lời giải"
        Khi đó mọi $w_{i,t}=1$ và $s_i=1$, không cái nào bị clip.

        GRPO: $\frac1G\sum_i\frac1{|y_i|}\sum_t\hat A_i\nabla w_{i,t}$, với $\nabla w_{i,t}=w_{i,t}\nabla\log\pi_\theta(y_{i,t}\mid\dots)=\nabla\log\pi_\theta(y_{i,t}\mid\dots)$.

        GSPO: $\frac1G\sum_i\hat A_i\nabla s_i$, với $\nabla s_i=\frac1{|y_i|}\sum_t\nabla\log\pi_\theta(y_{i,t}\mid\dots)$ theo ý 2. Hai biểu thức là một.

        Hệ quả: GSPO thừa hưởng luôn chỗ lệch vì chia cho độ dài ở bài F3.

4. **(Khó)** Mọi câu dài $T=2$. Có hai câu trả lời đúng, A và B, đều được 1 điểm, mô hình cũ viết mỗi câu với xác suất $0.2$. Mô hình đang học viết A với xác suất $0.4$, B với xác suất $0.1$. Theo đạo hàm chính xác, A nặng gấp mấy lần B? Theo GSPO thì sao (chưa kể clip)?

    ??? success "Lời giải"
        Chính xác: trọng số của $\nabla\log\pi_\theta(y)$ trong $\nabla J$ là $\pi_\theta(y)\,r(y)$, tức $0.4$ và $0.1$. A nặng gấp **4** lần.

        GSPO: $\pi_{\text{cũ}}(y)\,s(y)$, với $s_A=\sqrt2=1.414$ và $s_B=\sqrt{0.5}=0.707$. Trọng số là $0.283$ và $0.141$, chưa kể hệ số $\frac1T$ chung. A chỉ nặng gấp **2** lần.

        Với $T$ lớn, $s$ gần 1 ở mọi câu, nên GSPO coi hai câu gần như ngang nhau, như thể mô hình chưa hề thay đổi.
