# C5. PPO

!!! abstract "Học xong bài này"
    - Viết được loss của PPO, và giải thích từng ký hiệu trong đó sửa vấn đề gì.
    - Biết khi nào phép clip làm đạo hàm bằng 0, và khi nào nó cố ý không làm vậy.
    - Biết điều PPO **không** bảo đảm: tỉ số xác suất vẫn có thể vượt xa giới hạn clip.

    **Cần biết trước:** [bài A6](../a-on-toan/06-importance-sampling.md) (mẫu cũ và tỉ số xác suất) và [bài C2](02-baseline-critic.md). Bài C3 và C4 giúp hiểu sâu hơn, nhưng không bắt buộc.

    **Cách đọc:** mục 1 đến 6 là phần chính. Mục 7 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. PPO clip tỉ số xác suất ở mức $1.2$. Vậy sau khi học xong một batch, có chắc không tỉ số nào vượt $1.2$ không?
    2. Một câu trả lời tốt, nhưng mô hình lỡ làm xác suất của nó giảm còn một nửa. Tỉ số là $0.5$, nằm ngoài khoảng $0.8$ tới $1.2$. Phép clip có cản việc kéo nó lên lại không?

## 1. Dùng lại một batch nhiều lần

Sinh câu trả lời là phần tốn kém. REINFORCE sinh một batch, đi một bước, rồi vứt batch đó đi. Ta muốn đi nhiều bước trên cùng một batch.

Bài A6 cho phép làm vậy, miễn là nhân với tỉ số xác suất. Gọi $\pi_{\text{cũ}}$ là mô hình đã sinh ra batch, $A$ là advantage của từng câu trả lời. Hàm cần làm lớn là

$$
\mathbb E_{a\sim\pi_{\text{cũ}}}\big[\,w_a\,A_a\,\big],\qquad w_a=\frac{\pi_\theta(a)}{\pi_{\text{cũ}}(a)} .
$$

Lấy đạo hàm: vì $\nabla w=w\,\nabla\log\pi$, mỗi câu trả lời góp $w\,A\,\nabla\log\pi$. Ở bước đầu, $w=1$, và đây đúng là policy gradient ở bài C2. Các bước sau, $w$ thay đổi và làm nhiệm vụ hiệu chỉnh.

Vấn đề: cứ đi mãi trên một batch thì sao? Batch chỉ có vài câu trả lời, và điểm có thể bị chấm nhầm. Giả sử batch chỉ có một câu là Sydney, và người chấm nhầm nên nó có $A=+0.6$. Đi nhiều bước với learning rate $0.5$, tức mỗi bước cộng $0.5\times w\times0.6\times(e_{\text{Sydney}}-\pi)$ vào ba logit:

| Số bước trên batch này | 0 | 1 | 2 | 5 | 20 |
|---|---:|---:|---:|---:|---:|
| Xác suất Sydney | 0.5 | 0.557 | 0.611 | 0.743 | 0.931 |
| Xác suất Canberra | 0.3 | 0.263 | 0.228 | 0.147 | 0.037 |
| Tỉ số $w$ của Sydney | 1 | 1.11 | 1.22 | 1.49 | 1.86 |

Một lần chấm nhầm, dùng lại 20 lần, và mô hình gần như chỉ còn nói Sydney. Muốn dùng lại batch thì phải có một điểm dừng.

## 2. Ngừng thưởng khi đã đi đủ xa

Ý tưởng của PPO: khi tỉ số đã tăng đủ, **ngừng thưởng thêm** cho việc tăng tiếp.

Chọn một mức $\varepsilon$, thường là $0.2$. Hàm $\text{clip}(w,\ 0.8,\ 1.2)$ giữ nguyên $w$ khi nó nằm giữa $0.8$ và $1.2$. Thấp hơn thì lấy $0.8$, cao hơn thì lấy $1.2$. Thay $w\,A$ bằng $\text{clip}(w)\,A$ thì với Sydney ở trên:

- $w=1.11$: được $1.11\times0.6$. Tăng $w$ thì được thêm, nên vẫn đẩy.
- $w=1.22$: được $1.2\times0.6=0.72$. Tăng $w$ nữa thì vẫn $0.72$. Đạo hàm bằng 0, nên ngừng đẩy.

Chạy lại với phép clip: Sydney dừng ở $0.611$ từ bước thứ hai, dù có lặp thêm bao nhiêu lần. Canberra còn $0.228$. Lần chấm nhầm vẫn gây hại, nhưng có giới hạn, và batch sau còn cơ hội sửa.

## 3. Bốn trường hợp

Chỉ dùng $\text{clip}(w)\,A$ thì có một chỗ hỏng. Hãy xét câu dự đoán thứ hai: câu tốt, $A=+0.7$, nhưng $w=0.5$. Chuyện này có thể xảy ra, vì mọi câu dùng chung tham số, sửa câu này làm lệch câu kia. Khi đó $\text{clip}(w)=0.8$, là một hằng số. Đạo hàm bằng 0, và câu tốt này **bị kẹt lại ở mức thấp**. Đó là điều không ai muốn.

PPO chữa bằng cách lấy số nhỏ hơn trong hai số:

$$
L(w)=\min\big(\underbrace{w\,A}_{\text{không cắt}},\ \underbrace{\text{clip}(w,\ 1-\varepsilon,\ 1+\varepsilon)\,A}_{\text{đã cắt}}\big) .
$$

Tính bốn trường hợp nằm ngoài khoảng:

| Câu trả lời | $w$ | $w\,A$ | Đã cắt | $L$ là số nhỏ hơn | Còn đẩy không? |
|---|---:|---:|---:|---:|---|
| Tốt, $A=0.7$ | 1.5 | 1.05 | 0.84 | 0.84 | **Không.** Đã tăng đủ |
| Tốt, $A=0.7$ | 0.5 | 0.35 | 0.56 | 0.35 | **Có.** Đang thấp, kéo lên lại |
| Kém, $A=-0.3$ | 0.5 | $-0.15$ | $-0.24$ | $-0.24$ | **Không.** Đã giảm đủ |
| Kém, $A=-0.3$ | 1.5 | $-0.45$ | $-0.36$ | $-0.45$ | **Có.** Đang cao, đẩy xuống lại |

Đáp án câu dự đoán thứ hai: **không cản**. Nhờ phép min, clip chỉ ngừng đẩy khi mô hình đã đi đủ xa **theo hướng đúng**. Đi lạc hướng thì vẫn được kéo về.

![Hàm L của PPO theo tỉ số, cho câu tốt và câu kém](../assets/c5-clip.svg)

*Đường liền là $L$, đường đứt là $w\,A$ khi không cắt. Đoạn nằm ngang là chỗ đạo hàm bằng 0.*

!!! theorem "Mệnh đề C5.1 (hàm mục tiêu của PPO)"
    Với $0<\varepsilon<1$ và $L(w)=\min\big(wA,\ \text{clip}(w,1-\varepsilon,1+\varepsilon)A\big)$:

    1. $L(w)\le wA$ với mọi $w\ge0$: PPO không bao giờ lạc quan hơn ước tính không cắt.
    2. $L(w)=wA$ khi $1-\varepsilon\le w\le1+\varepsilon$. Nói riêng, ở bước đầu trên mỗi batch ($w=1$), đạo hàm của PPO trùng với policy gradient có baseline.
    3. Không kể hai điểm gãy, đạo hàm của $L$ theo $w$ bằng 0 trong đúng hai trường hợp khi $A\ne0$: câu tốt đã tăng đủ ($A>0$, $w>1+\varepsilon$), và câu kém đã giảm đủ ($A<0$, $w<1-\varepsilon$). Ở mọi chỗ khác nó bằng $A$.

??? proof "Chứng minh"
    **Ý 1.** Số nhỏ hơn trong hai số thì không vượt quá số thứ nhất.

    **Ý 2.** Trong khoảng đó $\text{clip}(w)=w$, nên hai số bằng nhau. Tại $w=1$, đạo hàm của $L$ theo $\theta$ là $A\,\nabla w=A\,w\,\nabla\log\pi_\theta=A\,\nabla\log\pi_\theta$.

    **Ý 3.** Lấy $A>0$. Nếu $w>1+\varepsilon$ thì $wA>(1+\varepsilon)A$, nên $L=(1+\varepsilon)A$ là hằng số. Nếu $w<1-\varepsilon$ thì $wA<(1-\varepsilon)A$, nên $L=wA$, đạo hàm bằng $A$. Với $A<0$, nhân với số âm làm đảo chiều bất đẳng thức, nên hai trường hợp đổi vai. $\blacksquare$

## 4. Clip không chặn được tỉ số

Tới đây dễ nghĩ rằng tỉ số sẽ luôn nằm trong khoảng $0.8$ tới $1.2$. Thử với ba đáp án: advantage chính xác là $(-0.3,\ 0.7,\ -0.3)$, tính trung bình đủ cả ba, learning rate $0.1$, lặp nhiều bước trên cùng một batch:

| Số bước | 0 | 5 | 10 | 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|
| $w$ của Sydney | 1 | 0.93 | 0.88 | 0.84 | 0.80 | 0.80 |
| $w$ của Canberra | 1 | 1.12 | 1.22 | 1.31 | 1.46 | **1.48** |
| $w$ của Melbourne | 1 | 0.98 | 0.96 | 0.93 | 0.82 | 0.80 |

Canberra vượt $1.2$ ở bước 8. Từ đó, bản thân nó không còn được đẩy. Vậy mà tỉ số vẫn tăng tới $1.48$.

Lý do: Sydney và Melbourne chưa giảm tới $0.8$, nên vẫn bị đẩy xuống. Xác suất phải cộng lại bằng 1, nên phần chúng mất đi chảy sang Canberra. Chỉ khi cả ba cùng ra ngoài khoảng, mọi thứ mới dừng.

![Tỉ số của Canberra khi lặp trên một batch, có clip và không clip](../assets/c5-ti-so.svg)

*Không clip thì tỉ số tiến tới $3.33$, tức Canberra gần 100%. Có clip thì dừng ở $1.48$, không phải $1.2$.*

Đáp án câu dự đoán đầu: **không chắc**. Clip không phải một bức tường. Nó chỉ **ngừng đẩy**, còn mô hình vẫn có thể trôi đi vì ba lý do: các câu khác kéo theo, đà của optimizer, và bước quá dài nhảy qua luôn mốc $1.2$. Một nghiên cứu năm 2020 (Engstrom và cộng sự) đo trên các bài điều khiển robot và thấy tỉ số lớn nhất thường xuyên vượt giới hạn clip.

Vì vậy dùng PPO vẫn phải chọn learning rate vừa phải, và không lặp quá nhiều lần trên một batch.

## 5. Dùng ngay: một vòng PPO đầy đủ

Ghép mọi thứ của phần C lại:

1. **Sinh mẫu.** Mô hình hiện tại sinh một batch câu trả lời. Lưu lại log xác suất của từng token. Từ giờ gọi nó là $\pi_{\text{cũ}}$.
2. **Chấm điểm**, rồi tính advantage cho từng token bằng critic, như mục 5 bài C2. Thực tế người ta dùng **GAE** (bài C3), một cách trộn dự đoán của critic với điểm thật.
3. **Cập nhật vài lượt** trên batch này. Mỗi lần, tính lại log xác suất, lấy $w=e^{\log\pi_\theta-\log\pi_{\text{cũ}}}$ cho từng token, rồi đi một bước theo loss.
4. **Bỏ batch**, quay lại bước 1.

Loss đầy đủ có ba phần:

$$
\text{loss}=-\underbrace{\mathbb E[L(w)]}_{\text{policy tốt lên}}+\underbrace{c_1\,\mathbb E\big[(V-\text{đích})^2\big]}_{\text{critic đoán đúng hơn}}-\underbrace{c_2\,\mathbb E[\text{entropy}]}_{\text{giữ sự đa dạng}} .
$$

*Đích* của critic là điểm thật nhận được, hoặc một ước lượng tốt hơn của nó. Entropy đo mức đa dạng của các lựa chọn. Phần này không bắt buộc, một số bản cài đặt cho LLM bỏ hẳn nó.

Vài nút vặn hay gặp:

| Nút | Giá trị hay gặp | Vặn quá lớn thì |
|---|---|---|
| Giới hạn clip $\varepsilon$ | 0.2 | mô hình đi quá xa sau mỗi batch |
| Số lượt trên một batch | vài lượt | học thuộc cả nhiễu của batch |
| $\lambda$ của GAE: tin điểm thật tới đâu | 0.95 | advantage dao động mạnh |

**GRPO thì sao?** Phần policy vẫn dùng đúng phép clip này. Khác biệt lớn nhất là advantage: GRPO bỏ critic, và lấy điểm so với trung bình nhóm. Các khác biệt còn lại nằm ở bài F2.

Khi huấn luyện, hai con số nên nhìn: **tỉ lệ token bị clip** và **KL giữa policy trước và sau** batch (KL đo hai policy khác nhau bao nhiêu, xem bài A4). Gần bằng 0 thì bước quá ngắn, phí công sinh mẫu. Tăng vọt thì bước quá dài.

## 6. Phần C ghép lại

| Bài | Vấn đề | Cách sửa |
|---|---|---|
| C1 | Không lấy đạo hàm qua bước bốc ngẫu nhiên được | $\nabla J=\mathbb E[r\,\nabla\log\pi]$ |
| C2 | Dao động quá mạnh, học ra đáp án sai | Trừ baseline, dùng critic |
| C3 | Critic có thể đoán sai | GAE: trộn critic với kết quả thật |
| C4 | Một bước quá dài làm hỏng mô hình | TRPO: giới hạn KL của mỗi bước |
| C5 | TRPO phức tạp, và mỗi batch chỉ dùng được một lần thì phí | Clip tỉ số, dùng lại batch vài lượt |

!!! abstract "Nếu chỉ nhớ ba điều"
    1. PPO nhân advantage với tỉ số xác suất để dùng lại batch, và cắt tỉ số để biết lúc nào nên thôi.
    2. Nhờ phép min, đạo hàm chỉ tắt khi đã đi đủ xa theo hướng đúng. Đi lạc hướng thì vẫn được kéo về.
    3. Clip ngừng đẩy, nhưng không chặn. Tỉ số vẫn có thể vượt giới hạn, nên learning rate và số lượt vẫn quan trọng.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [D1](../d-rl-cho-llm/01-llm-la-policy.md): một câu trả lời của LLM là một hành động hay nhiều hành động.

---

## 7. Đạo hàm của PPO, và bản dùng phạt KL

*Dùng lại ở bài F2 và G1.*

Đề cương nói hầu hết giải thuật cập nhật theo cùng một dạng, $\mathbb E[\,\text{trọng số}\times\nabla\log\pi\,]$, chỉ khác trọng số. Với PPO, trọng số đó là gì?

!!! theorem "Mệnh đề C5.2 (trọng số của PPO)"
    Không kể các điểm gãy, đạo hàm của hàm mục tiêu PPO là

    $$
    \nabla_\theta\,\mathbb E_{a\sim\pi_{\text{cũ}}}[L(w_a)]=\mathbb E_{a\sim\pi_{\text{cũ}}}\big[\underbrace{m_a\,w_a\,A_a}_{\text{trọng số}}\,\nabla_\theta\log\pi_\theta(a)\big],
    $$

    với $m_a=0$ ở hai trường hợp đã đi đủ xa trong Mệnh đề C5.1, và $m_a=1$ ở mọi trường hợp khác.

??? proof "Chứng minh"
    Mẫu lấy từ $\pi_{\text{cũ}}$, không phụ thuộc $\theta$, nên đưa đạo hàm vào trong kỳ vọng được. Theo Mệnh đề C5.1, $\frac{dL}{dw}=m_a\,A_a$. Và $\nabla_\theta w_a=\frac{\nabla_\theta\pi_\theta(a)}{\pi_{\text{cũ}}(a)}=w_a\nabla_\theta\log\pi_\theta(a)$. Nhân lại. $\blacksquare$

Đặt cạnh nhau, tính cho một câu trả lời:

| Giải thuật | Trọng số của $\nabla\log\pi$ |
|---|---|
| SFT | $1$ |
| REINFORCE | $r$ |
| Có baseline | $A$ |
| PPO | $w\,A$, hoặc $0$ khi đã đi đủ xa |

**Bản dùng phạt KL.** Bài báo PPO còn đề xuất một cách khác, gần với TRPO hơn: thay vì clip, trừ thẳng một khoản phạt $\beta\,\mathrm{KL}(\pi_{\text{cũ}}\,\|\,\pi_\theta)$. Khoản phạt này so với policy ngay trước đó, không phải so với bản gốc như ở bài A5. Khó ở chỗ chọn $\beta$. Họ cho nó tự chỉnh: đặt trước một mức KL mong muốn, sau mỗi batch đo KL thật.

- KL lớn hơn $1.5$ lần mức mong muốn: đi quá xa, nhân đôi $\beta$.
- KL nhỏ hơn mức mong muốn chia $1.5$: đi quá ngắn, chia đôi $\beta$.

Trong thí nghiệm của bài báo, bản clip với $\varepsilon=0.2$ cho điểm cao nhất, và là bản được dùng rộng rãi về sau. Khi người ta nói "PPO" mà không nói gì thêm, thường là bản clip.

## 8. Tự chạy thử

Đoạn code chạy lại bảng ở mục 4. Thử ba việc: đổi `co_clip` thành `False`, đổi `eta` thành `1.0`, rồi thu hẹp `eps` xuống `0.05`.

```python
import numpy as np

cu = np.array([0.5, 0.3, 0.2])
A = np.array([-0.3, 0.7, -0.3])
eps, eta, co_clip = 0.2, 0.1, True

z = np.log(cu)
for buoc in range(101):
    pi = np.exp(z) / np.exp(z).sum()
    w = pi / cu
    if buoc in (0, 5, 10, 20, 50, 100):
        print(buoc, "w =", w.round(2), "Canberra:", pi[1].round(3))
    du_xa = ((A > 0) & (w > 1 + eps)) | ((A < 0) & (w < 1 - eps))
    trong_so = np.where(co_clip & du_xa, 0.0, w * A)
    # trung bình của trọng số x (e_a - pi) khi mẫu lấy từ mô hình cũ
    z = z + eta * (cu * trong_so - pi * (cu @ trong_so))
```

## 9. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"PPO giữ tỉ số trong khoảng 0.8 tới 1.2."** Nó chỉ ngừng thưởng khi ra ngoài khoảng đó. Tỉ số vẫn ra ngoài được, như bảng ở mục 4.
    - **"Clip làm đạo hàm nhỏ lại."** Với từng mẫu, đạo hàm hoặc giữ nguyên, hoặc bằng 0. Đừng nhầm với *gradient clipping*, là việc rút ngắn cả vector đạo hàm khi nó quá dài.
    - **"PPO bảo đảm mô hình không tệ đi."** Không có bảo đảm nào như vậy. Advantage ước lượng sai thì nó vẫn đi sai, chỉ là đi chậm hơn.
    - **"Loss của PPO giảm nghĩa là đang học tốt."** Giống REINFORCE, giá trị của phần policy không có nghĩa đó.

## 10. Bài tập

1. **(Cơ bản)** Với $\varepsilon=0.2$, tính $L$ cho bốn mẫu $(A,\ w)$: $(0.5,\ 1.3)$, $(0.5,\ 0.9)$, $(-1,\ 0.7)$, $(-1,\ 1.1)$. Mẫu nào có đạo hàm bằng 0?

    ??? success "Lời giải"
        - $(0.5,\ 1.3)$: $\min(0.65,\ 0.6)=0.6$. Đạo hàm bằng 0.
        - $(0.5,\ 0.9)$: $0.45$.
        - $(-1,\ 0.7)$: $\min(-0.7,\ -0.8)=-0.8$. Đạo hàm bằng 0.
        - $(-1,\ 1.1)$: $-1.1$.

2. **(Cơ bản)** Một token có log xác suất $-1.2$ ở mô hình cũ và $-1.0$ ở mô hình đang học. Tỉ số là bao nhiêu? Token này còn được đẩy không, khi $A>0$ và khi $A<0$?

    ??? success "Lời giải"
        $w=e^{-1.0+1.2}=e^{0.2}=1.221$.

        Khi $A>0$: đã vượt $1.2$, không còn được đẩy lên. Khi $A<0$: token kém mà xác suất lại tăng, nên vẫn bị đẩy xuống.

3. **(Trung bình)** Ở mục 4, giả sử Sydney và Melbourne dừng đúng ở tỉ số $0.8$. Khi đó tỉ số của Canberra là bao nhiêu? Tính lại khi Canberra ban đầu chỉ có xác suất $p_0=0.01$.

    ??? success "Lời giải"
        Hai đáp án kém còn $0.8\times0.7=0.56$, nên Canberra có $0.44$, tỉ số $0.44/0.3=1.47$. Bảng cho $1.48$, vì bước cuối đi lố một chút.

        Tổng quát: $\frac{1-0.8(1-p_0)}{p_0}=0.8+\frac{0.2}{p_0}$. Với $p_0=0.01$, tỉ số là $20.8$. Đáp án càng hiếm thì tỉ số của nó càng có thể vượt xa giới hạn.

4. **(Khó)** Mô hình có hai lựa chọn, câu tốt có xác suất $p_0$. Mỗi batch, giả sử ta tính được advantage chính xác và lặp cho tới khi đạo hàm tắt hẳn, dừng đúng ở ranh giới. Sau mỗi batch, xác suất của câu **kém** thay đổi thế nào? Từ $p_0=0.01$ cần mấy batch để câu tốt vượt $0.5$? Vì sao với mẫu thật thì không nhanh được như vậy?

    ??? success "Lời giải"
        Đạo hàm chỉ tắt khi cả hai đã đi đủ xa. Câu kém phải xuống tới $0.8$ lần. Khi đó câu tốt có $1-0.8(1-p_0)=0.2+0.8p_0$, gấp $0.8+\frac{0.2}{p_0}$ lần ban đầu. Với $p_0<0.5$, con số này lớn hơn $1.2$, nên câu tốt cũng đã đi đủ xa.

        Vậy mỗi batch nhân xác suất câu kém với $0.8$. Cần $0.99\times0.8^n<0.5$: $n=3$ cho $0.507$, $n=4$ cho $0.406$. Cần 4 batch.

        Với mẫu thật, ở $p_0=0.01$ thì phần lớn batch nhỏ không có câu tốt nào, nên không biết nó tốt. Ngoài ra, lặp tới khi đạo hàm tắt hẳn có thể cần rất nhiều bước, trong khi thực tế chỉ lặp vài lượt.
