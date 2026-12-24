# B1. Bandit: RL chỉ có một bước

!!! abstract "Học xong bài này"
    - Thấy vì sao "cứ dùng cái đang tốt nhất" có thể khiến ta kẹt mãi ở một lựa chọn kém.
    - Đo được cái giá của việc chọn sai bằng một con số, gọi là **regret**.
    - Tính được nên thử bao nhiêu lần trước khi chốt, và biết điều này liên quan gì tới việc huấn luyện LLM.

    **Cần biết trước:** [bài 0](../index.md) và [bài A1](../a-on-toan/01-ky-vong.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Có ba prompt mẫu, chưa biết cái nào tốt. Bạn thử mỗi cái một lần, rồi từ đó luôn dùng cái đang có điểm trung bình cao nhất. Dùng đủ lâu thì có chắc tìm ra prompt tốt nhất không?
    2. Bạn có 1000 lượt. Nên thử mỗi prompt bao nhiêu lần trước khi chốt một cái: 1, 30 hay 300?

## 1. Ba prompt, chưa biết cái nào tốt

Bạn có ba prompt mẫu cho cùng một loại câu hỏi. Mỗi lần dùng, mô hình trả lời đúng (1 điểm) hoặc sai (0 điểm). Xác suất đúng thật sự là:

| Prompt | A | B | C |
|---|---:|---:|---:|
| Xác suất đúng (bạn **không** biết) | 0.6 | 0.4 | 0.2 |

Mỗi lượt, bạn chọn một prompt, nhận điểm, rồi sang lượt sau. Lượt này không ảnh hưởng gì tới lượt sau. Bài toán này tên là **bandit**, theo tên lóng của máy đánh bạc. Mỗi lựa chọn, ở đây là mỗi prompt, thường được gọi là một *arm*.

Bandit là dạng đơn giản nhất của RL: chọn một lần, có điểm, xong. Các bài sau mới thêm chuyện "lựa chọn bây giờ ảnh hưởng tới về sau". Nhưng chỉ chừng này đã đủ gặp một khó khăn lớn: **muốn biết prompt nào tốt thì phải thử, mà thử một prompt kém thì mất điểm**.

## 2. Sáu lượt chơi

Thử cách tự nhiên nhất: dùng mỗi prompt một lần, rồi luôn chọn cái đang có trung bình cao nhất. Cách này gọi là **greedy**. Đây là một diễn biến có thể xảy ra:

| Lượt | Dùng | Điểm | Trung bình A | Trung bình B | Trung bình C |
|---:|---|---:|---:|---:|---:|
| 1 | A | 0 | 0 | | |
| 2 | B | 1 | 0 | 1 | |
| 3 | C | 0 | 0 | 1 | 0 |
| 4 | B | 1 | 0 | 1 | 0 |
| 5 | B | 0 | 0 | 0.67 | 0 |
| 6 | B | 0 | 0 | 0.5 | 0 |

Lượt 1, prompt A xui, dù nó là prompt tốt nhất. Từ đó trở đi, A mang trung bình bằng 0. Còn B đã đúng ít nhất một lần, nên trung bình của B **luôn lớn hơn 0**, dù sau này có sai bao nhiêu lần.

Vậy A không bao giờ được dùng lại. Không dùng thì không có số liệu mới, không có số liệu mới thì trung bình mãi là 0. Ta kẹt ở B, và **không có cách nào nhận ra điều đó**.

Đáp án câu dự đoán đầu: **không chắc**. Kiểu kẹt này xảy ra thường tới mức nào? Chỉ cần hai điều cùng lúc:

- A sai ở lần thử đầu: xác suất $0.4$.
- B hoặc C đúng ở lần thử đầu: xác suất $1-0.6\times0.8=0.52$.

Nhân lại: $0.4\times0.52=0.208$. Chỉ riêng kiểu kẹt này đã chiếm khoảng một phần năm số lần. Còn những kiểu khác, chẳng hạn A đúng lần đầu rồi xui vài lần liên tiếp. Chạy mô phỏng thì tính chung, khoảng **một phần ba** số lần ta kẹt ở một prompt kém.

## 3. Đo cái giá bằng regret

Lấy một người đã biết trước đáp án làm mốc. Người đó luôn dùng A, trung bình mỗi lượt được $0.6$ điểm. **Regret** là số điểm ta mất so với người đó, tính theo xác suất thật.

Mỗi lần dùng B mất $0.6-0.4=0.2$ điểm. Mỗi lần dùng C mất $0.4$. Trong sáu lượt ở trên, ta dùng B bốn lần và C một lần:

$$
\text{regret}=4\times0.2+1\times0.4=1.2 .
$$

Tổng quát, gọi $\Delta_a$ là mức kém của lựa chọn $a$ so với lựa chọn tốt nhất, $N_a$ là số lần đã dùng $a$:

$$
\text{regret}=\sum_a\underbrace{\Delta_a}_{\text{mỗi lần dùng mất bao nhiêu}}\times\underbrace{N_a}_{\text{dùng mấy lần}} .
$$

Regret không thể giảm, chỉ có tăng chậm hay tăng nhanh. Một cách chơi tốt là cách làm regret **tăng ngày càng chậm**. Greedy thì không được vậy: khi đã kẹt, mỗi lượt mất ít nhất $0.2$ điểm, mãi mãi.

!!! theorem "Định lý B1.1 (regret của greedy tăng đều theo số lượt)"
    Có $K$ lựa chọn, mỗi lần dùng được 0 hoặc 1 điểm, xác suất đúng là $p_1,\dots,p_K$. Giả sử có đúng một lựa chọn tốt nhất, gọi là $a^*$, với xác suất đúng $p^*$, và hơn lựa chọn đứng thứ hai một khoảng $\Delta>0$. Thử mỗi cái một lần rồi chơi greedy. Khi đó, sau $T\ge K$ lượt:

    $$
    \mathbb E[\text{regret}]\ge\underbrace{(1-p^*)\Big(1-\prod_{a\ne a^*}(1-p_a)\Big)}_{\text{xác suất bị kẹt}}\;\times\;\underbrace{\Delta\,(T-K)}_{\text{mất mỗi lượt, từ đó về sau}} .
    $$

??? proof "Chứng minh"
    Xét tình huống: ở lần thử đầu, lựa chọn tốt nhất được 0 điểm, và có ít nhất một lựa chọn khác được 1 điểm. Các lần thử độc lập, nên xác suất của tình huống này là $(1-p^*)\big(1-\prod_{a\ne a^*}(1-p_a)\big)$.

    Trong tình huống đó, lựa chọn đã được 1 điểm có trung bình luôn dương. Lựa chọn tốt nhất có trung bình bằng 0, và chừng nào chưa được dùng lại thì vẫn bằng 0. Greedy chọn trung bình cao nhất, nên không bao giờ quay lại nó. Vậy mỗi lượt sau $K$ lượt đầu mất ít nhất $\Delta$.

    Trong các tình huống khác, regret không âm. Lấy trung bình qua mọi tình huống thì được bất đẳng thức. $\blacksquare$

Với ba prompt của ta: ít nhất $0.208\times0.2\approx0.042$ điểm mỗi lượt. Sau 1000 lượt mất ít nhất khoảng $41$ điểm. Con số thật còn cao hơn, khoảng $84$ khi chạy mô phỏng, vì còn những kiểu kẹt khác.

## 4. Thử bao nhiêu lần thì đủ

Cách sửa đơn giản nhất: thử mỗi prompt $m$ lần, rồi mới chốt cái có trung bình cao nhất và dùng nó cho mọi lượt còn lại. Khi bằng điểm nhau thì chốt ngẫu nhiên. Với tổng cộng 1000 lượt:

| Thử mỗi prompt $m$ lần | 1 | 10 | 30 | 100 | 300 |
|---|---:|---:|---:|---:|---:|
| Xác suất chốt đúng A | 0.50 | 0.80 | 0.94 | 0.998 | 1 |
| Xác suất chốt nhầm B | 0.32 | 0.18 | 0.06 | 0.002 | 0 |
| Xác suất chốt nhầm C | 0.18 | 0.016 | 0.0002 | 0 | 0 |
| Điểm mất trong lúc thử | 0.6 | 6 | 18 | 60 | 180 |
| Regret trung bình | 136 | 47 | **29** | 60 | 180 |

Dòng cuối là điểm mất trong lúc thử, cộng với điểm mất ở các lượt còn lại nếu chốt nhầm. Ví dụ với $m=30$, sau khi thử còn $910$ lượt: $18+910\times0.06\times0.2\approx29$.

![Regret theo số lần thử mỗi prompt](../assets/b1-so-lan-thu.svg)

*Thử quá ít thì hay chốt nhầm. Thử quá nhiều thì mất điểm ngay trong lúc thử.*

Đáp án câu dự đoán thứ hai: **khoảng 30 lần**. Hai cái giá kéo về hai phía:

- **Khám phá** (*exploration*) là thử để biết thêm. Tốn $m\times(0.2+0.4)$ điểm.
- **Khai thác** (*exploitation*) là dùng điều đã biết. Nếu biết chưa chắc thì dễ chốt nhầm, rồi mất điểm suốt phần còn lại.

Vì sao 10 lần còn hay nhầm? Bài A1 trả lời được. Điểm của A có phương sai $0.6\times0.4=0.24$, của B cũng vậy. Độ lệch chuẩn của hiệu hai trung bình là $\sqrt{0.48/m}$: với $m=10$ là $0.22$, còn lớn hơn cả khoảng cách thật $0.2$ giữa A và B. Với $m=100$ thì chỉ còn $0.07$.

Con số 30 chỉ đúng cho ví dụ này. Muốn tính nó thì phải biết trước A hơn B bao nhiêu, mà đó lại là điều ta chưa biết. Vì vậy thực tế hay dùng những cách không cần biết trước:

- **ε-greedy:** phần lớn thời gian chơi greedy, nhưng mỗi lượt có xác suất ε (chẳng hạn 10%) chọn ngẫu nhiên. Nhờ vậy không bao giờ kẹt vĩnh viễn. Đổi lại, nó cứ phí 10% số lượt, kể cả khi đã biết rõ cái nào tốt.
- **UCB:** ưu tiên những lựa chọn còn ít số liệu. Xem mục 6.

## 5. Dùng ngay: LLM cũng là một bandit

Quay lại câu hỏi về nước Úc. Mô hình chọn một câu trả lời, được chấm điểm, xong. Đó chính là một bandit, mỗi câu trả lời là một lựa chọn. Khi có nhiều câu hỏi khác nhau, mỗi câu hỏi là một bandit riêng, và tên gọi là *contextual bandit*. Khác ví dụ trên ở hai điểm:

- **Số lựa chọn quá lớn.** Không thể thử mỗi câu trả lời một lần. Mô hình phải suy từ câu này sang câu khác, nhờ các tham số dùng chung.
- **Mô hình khám phá bằng xác suất.** Nó không giữ bảng trung bình, mà bốc câu trả lời theo policy. Câu có xác suất cao thì được thử nhiều, câu có xác suất thấp thì hiếm khi được thử.

Điểm thứ hai khiến chuyện kẹt ở mục 2 quay lại dưới dạng khác. Huấn luyện làm câu trả lời đang được điểm cao có xác suất ngày càng lớn. Các câu khác vì thế ngày càng ít được thử. Nếu mô hình dồn vào một câu "tạm được" quá sớm, nó gần như không còn cơ hội gặp câu tốt hơn.

Đây là một trong các lý do người ta trừ điểm khi mô hình rời quá xa bản gốc (bài D3), và theo dõi xem các câu trả lời có còn đa dạng không trong lúc huấn luyện (bài F5).

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Chỉ khai thác thì có thể kẹt mãi ở một lựa chọn kém, mà không hề hay biết.
    2. Regret là số điểm mất so với người luôn chọn đúng. Greedy làm regret tăng đều, không bao giờ chậm lại.
    3. Khám phá có giá của nó. Thử quá ít thì chốt nhầm, thử quá nhiều thì phí.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là B2: khi lựa chọn bây giờ còn ảnh hưởng tới về sau. Nếu bạn đi một trong hai đường ngắn trong [đề cương](../de-cuong.md) thì có thể bỏ qua B2 đến B5.

---

## 6. UCB: ưu tiên cái còn ít số liệu

Greedy sai ở chỗ coi trung bình của **một** lần thử đáng tin như trung bình của 100 lần thử. Bài A1 đã cho biết độ dao động của trung bình giảm như $1/\sqrt n$. Vậy hãy cộng thêm cho mỗi lựa chọn một khoản, lớn khi còn ít số liệu:

$$
\text{chỉ số}_a=\underbrace{\text{trung bình}_a}_{\text{đang tốt tới đâu}}+\underbrace{\sqrt{\frac{2\ln t}{n_a}}}_{\text{còn chưa chắc tới đâu}},
$$

với $t$ là số lượt đã chơi và $n_a$ là số lần đã dùng $a$. Mỗi lượt chọn cái có chỉ số lớn nhất. Cách này tên là **UCB** (*upper confidence bound*).

Áp dụng vào bảng ở mục 2, sau 6 lượt:

| Prompt | Trung bình | Số lần dùng | Khoản cộng thêm | Chỉ số |
|---|---:|---:|---:|---:|
| A | 0 | 1 | 1.89 | **1.89** |
| B | 0.5 | 4 | 0.95 | 1.45 |
| C | 0 | 1 | 1.89 | **1.89** |

UCB sẽ quay lại thử A hoặc C, không kẹt ở B. Khoản cộng thêm có $\ln t$ ở tử, nên một lựa chọn bị bỏ quên lâu thì chỉ số cứ nhích lên, và sớm muộn cũng được thử lại.

So ba cách chơi, trung bình qua 1500 lần mô phỏng:

| Regret sau | 100 lượt | 1000 lượt | 10 000 lượt |
|---|---:|---:|---:|
| Greedy | 9 | 84 | 827 |
| ε-greedy, ε = 10% | 8 | 31 | 211 |
| UCB | 11 | 46 | 100 |

![Regret của ba cách chơi theo số lượt](../assets/b1-regret.svg)

*Greedy và ε-greedy đều tăng thành đường thẳng, chỉ khác độ dốc. UCB thì tăng ngày càng chậm.*

Lúc đầu UCB thua, vì nó chịu khó thử nhiều. Về lâu dài nó thắng. Người ta chứng minh được regret của UCB chỉ tăng cỡ $\ln T$ (Auer, Cesa-Bianchi và Fischer, 2002). Bài này không chứng minh, vì post-training LLM không dùng UCB trực tiếp. Điều cần giữ lại là ý tưởng: **độ chưa chắc chắn cũng là một lý do để thử**.

## 7. Tự chạy thử

Đoạn code chạy 2000 người chơi cùng lúc, mỗi người 1000 lượt. Đặt `eps = 0.0` thì được greedy. Thử `0.02` và `0.3` xem cái nào mất ít điểm hơn.

```python
import numpy as np

rng = np.random.default_rng(0)
p = np.array([0.6, 0.4, 0.2])
nguoi, eps = 2000, 0.1
hang = np.arange(nguoi)
dung = np.ones((nguoi, 3))  # mỗi prompt đã được thử một lần
tong_diem = (rng.random((nguoi, 3)) < p).astype(float)
regret = np.full(nguoi, 0.2 + 0.4)
for _ in range(997):
    trung_binh = tong_diem / dung + 1e-9 * rng.random((nguoi, 3))  # hòa thì chọn ngẫu nhiên
    chon = np.where(rng.random(nguoi) < eps, rng.integers(0, 3, nguoi), trung_binh.argmax(axis=1))
    tong_diem[hang, chon] += rng.random(nguoi) < p[chon]
    dung[hang, chon] += 1
    regret += 0.6 - p[chon]
print("regret trung bình:", regret.mean().round(1))
print("tỉ lệ người dùng A nhiều nhất:", (dung.argmax(axis=1) == 0).mean())
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Chơi đủ lâu thì greedy cũng tự tìm ra cái tốt nhất."** Khi đã kẹt thì nó không thu thêm số liệu về các lựa chọn khác, nên chơi lâu bao nhiêu cũng vậy.
    - **"Khám phá là chọn bừa."** ε-greedy thì đúng là chọn bừa. UCB khám phá có chủ đích: ưu tiên những cái còn ít số liệu.
    - **"Policy của LLM là ngẫu nhiên, nên lúc nào cũng khám phá đủ."** Nó chỉ thử những câu đang có xác suất đáng kể. Câu có xác suất một phần triệu thì gần như không bao giờ xuất hiện.

## 9. Bài tập

1. **(Cơ bản)** Trong 10 lượt, bạn dùng A 5 lần, B 3 lần, C 2 lần. Tính regret.

    ??? success "Lời giải"
        $5\times0+3\times0.2+2\times0.4=1.4$ điểm.

2. **(Cơ bản)** Chỉ có hai prompt, xác suất đúng $0.9$ và $0.5$. Greedy bị kẹt ở prompt kém với xác suất ít nhất bao nhiêu? Sau 1000 lượt mất ít nhất bao nhiêu điểm?

    ??? success "Lời giải"
        Prompt tốt sai lần đầu, prompt kém đúng lần đầu: $0.1\times0.5=0.05$. Mỗi lượt kẹt mất $0.4$, nên trung bình mất ít nhất $0.05\times0.4\times998\approx20$ điểm.

        Prompt tốt càng tốt thì càng khó bị bỏ lỡ, nhưng không bao giờ loại trừ được hẳn.

3. **(Trung bình)** Giả sử ε-greedy đã biết chắc A là tốt nhất, và ε = 10%. Mỗi lượt nó còn mất bao nhiêu điểm? Nếu ở lượt $t$ ta dùng $\varepsilon=1/t$ thì sau 10 000 lượt mất tổng cộng bao nhiêu?

    ??? success "Lời giải"
        Khi chọn ngẫu nhiên, trung bình mất $\frac{0+0.2+0.4}3=0.2$. Nhân với 10%: $0.02$ điểm mỗi lượt, tức 200 điểm sau 10 000 lượt.

        Với $\varepsilon=1/t$: tổng là $0.2\,(1+\frac12+\frac13+\dots+\frac1{10\,000})\approx0.2\times9.79=1.96$ điểm. Giảm dần khám phá thì đỡ phí hơn nhiều. Nhưng phép tính này đã giả sử biết chắc A tốt nhất. Giảm quá sớm khi chưa biết chắc thì lại dễ kẹt.

4. **(Khó, cần mục 6 bài A1)** Thử A và B mỗi cái $m$ lần. Dùng bất đẳng thức Chebyshev để chặn xác suất trung bình của B lớn hơn hoặc bằng trung bình của A. Với $m=100$, cận này bằng bao nhiêu?

    ??? success "Lời giải"
        Gọi $D$ là trung bình của A trừ trung bình của B. $\mathbb E[D]=0.2$ và $\operatorname{Var}(D)=\frac{0.24+0.24}m=\frac{0.48}m$.

        Muốn $D\le0$ thì $D$ phải lệch khỏi $0.2$ ít nhất $0.2$. Theo Chebyshev:

        $$
        P(D\le0)\le P\big(|D-0.2|\ge0.2\big)\le\frac{0.48/m}{0.2^2}=\frac{12}m .
        $$

        Với $m=100$, cận là $0.12$. Con số thật chỉ khoảng $0.003$. Chebyshev rộng rãi như thường lệ, nhưng cho thấy đúng điều cần thấy: khoảng cách nhỏ đi một nửa thì phải thử gấp bốn lần.
