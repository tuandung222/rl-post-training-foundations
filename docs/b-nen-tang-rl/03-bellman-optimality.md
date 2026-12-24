# B3. Policy tốt nhất và Bellman optimality

!!! abstract "Học xong bài này"
    - Tìm được policy tốt nhất của một bài toán nhỏ, chỉ bằng cách lặp lại một phép tính đơn giản.
    - Hiểu vì sao cách lặp này chắc chắn tới đích, và mất bao nhiêu vòng.
    - Biết vì sao khi huấn luyện LLM người ta thường đặt $\gamma=1$.

    **Cần biết trước:** [bài B2](02-bellman.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    Có bốn ô xếp thành hàng. Đứng ở ô 1, bạn có thể lấy ngay $0.5$ điểm rồi nghỉ, hoặc đi tới ô 4 để lấy 1 điểm. Điểm nhận trễ một bước thì chỉ còn đáng giá $0.9$ lần.

    1. Ở ô 1, nên lấy ngay hay nên đi?
    2. Ban đầu chưa ô nào biết gì về phần thưởng. Mỗi vòng, mỗi ô chỉ được hỏi ô ngay cạnh nó. Sau mấy vòng thì ô 1 biết nên làm gì?

## 1. Lấy ngay hay đi tiếp

![Bốn ô, phần thưởng nhỏ ở đầu và phần thưởng lớn ở cuối](../assets/b3-bon-o.svg)

Luật chơi:

- **Ô 1:** chọn *lấy ngay*, được $0.5$ điểm và kết thúc. Hoặc đi *phải*, sang ô 2.
- **Ô 2 và ô 3:** đi *trái* hoặc *phải*.
- **Bước vào ô 4:** được 1 điểm và kết thúc.
- Discount $\gamma=0.9$.

Ở bài B2, policy đã cho sẵn và ta chỉ việc tính giá trị. Giờ ta phải **tìm** policy. Bài này nhỏ, chỉ có $2\times2\times2=8$ policy không ngẫu nhiên, nên thử hết cũng được. Nhưng chỉ cần 21 ô là đã có hơn một triệu. Cần cách khác.

## 2. Phương trình cho policy tốt nhất

Gọi $V^*(s)$ là giá trị **cao nhất** có thể đạt được từ ô $s$. Xét ô 3, có hai lựa chọn:

- Đi phải: được ngay 1 điểm, rồi kết thúc.
- Đi trái: được 0 điểm, rồi đứng ở ô 2, nơi đáng giá $V^*(2)$. Tính cả discount: $0.9\,V^*(2)$.

Chọn cái lớn hơn: $V^*(3)=\max\big(1,\ 0.9\,V^*(2)\big)$. Tương tự cho hai ô kia:

$$
\begin{aligned}
V^*(1)&=\max\big(\underbrace{0.5}_{\text{lấy ngay}},\ \underbrace{0.9\,V^*(2)}_{\text{đi phải}}\big),\\
V^*(2)&=\max\big(\underbrace{0.9\,V^*(1)}_{\text{đi trái}},\ \underbrace{0.9\,V^*(3)}_{\text{đi phải}}\big).
\end{aligned}
$$

So với bài B2 chỉ khác một chỗ: **lấy trung bình theo policy** được thay bằng **lấy max**. Đây là phương trình *Bellman optimality*.

Giá trị của từng lựa chọn cũng có tên. $Q^*(s,a)$ là giá trị khi ở $s$, chọn $a$, rồi từ đó chơi theo policy tốt nhất:

$$
Q^*(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\,V^*(s'),\qquad V^*(s)=\max_aQ^*(s,a) .
$$

Biết $Q^*$ là biết chơi: ở đâu cũng chọn hành động có $Q^*$ lớn nhất.

Vướng một điều: có phép max nên đây không còn là hệ tuyến tính. Không nghịch đảo ma trận được.

## 3. Lặp ba vòng

Nhưng vẫn lặp được. Bắt đầu với mọi giá trị bằng 0. Mỗi vòng, thay giá trị cũ vào vế phải để ra giá trị mới. Cách này tên là **value iteration**.

**Vòng 1**, dùng các số 0:

- Ô 1: $\max(0.5,\ 0.9\times0)=0.5$. Đang muốn lấy ngay.
- Ô 2: $\max(0,\ 0)=0$. Chưa biết gì.
- Ô 3: $\max(1,\ 0)=1$. Thấy phần thưởng ở ngay bên cạnh.

**Vòng 2**, dùng kết quả vòng 1:

- Ô 1: $\max(0.5,\ 0.9\times0)=0.5$. Vẫn muốn lấy ngay.
- Ô 2: $\max(0.9\times0.5,\ 0.9\times1)=0.9$. Đã nghe tin từ ô 3.
- Ô 3: vẫn 1.

**Vòng 3:**

- Ô 1: $\max(0.5,\ 0.9\times0.9)=0.81$. **Đổi ý: nên đi phải.**

| Vòng | $V(1)$ | $V(2)$ | $V(3)$ | Lựa chọn ở ô 1 |
|---:|---:|---:|---:|---|
| 0 | 0 | 0 | 0 | |
| 1 | 0.5 | 0 | 1 | lấy ngay |
| 2 | 0.5 | 0.9 | 1 | lấy ngay |
| 3 | 0.81 | 0.9 | 1 | **đi phải** |
| 4 | 0.81 | 0.9 | 1 | đi phải |

Vòng 4 không đổi gì nữa, nên đã xong. Đáp án hai câu dự đoán: **nên đi** (được $0.81$, hơn $0.5$), và **sau 3 vòng** ô 1 mới biết điều đó. Tin tức về phần thưởng ở ô 4 mỗi vòng chỉ truyền được một ô.

## 4. Vì sao chắc chắn tới đích

Bốn ô thì dừng hẳn sau 3 vòng. Nói chung, value iteration chỉ tiến gần dần tới đáp án. Có chắc bài nào nó cũng tiến tới không? Nhìn vào **sai số lớn nhất** so với đáp án $(0.81,\ 0.9,\ 1)$ sau mỗi vòng:

| Vòng | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| Sai số lớn nhất | 1 | 0.9 | 0.31 | 0 |
| $0.9^k$ | 1 | 0.9 | 0.81 | 0.73 |

Sai số không vượt dòng dưới. Sau mỗi vòng, nó **không quá $\gamma$ lần** sai số của vòng trước. Có hai lý do:

1. Giá trị cũ khi đi vào vế phải luôn bị nhân với $\gamma$. Sai số cũ cũng bị nhân theo.
2. Lấy trung bình hay lấy max đều không làm sai số to ra. Ví dụ hai bảng giá trị $(3,\ 5)$ và $(4,\ 2)$ lệch nhau nhiều nhất $3$. Max của chúng là $5$ và $4$, chỉ lệch $1$.

!!! theorem "Định lý B3.1 (mỗi vòng thu nhỏ sai số)"
    Gọi $\mathcal T$ là phép cập nhật một vòng, $(\mathcal TV)(s)=\max_a\big[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')\big]$, và $\|V\|=\max_s|V(s)|$. Với hai bảng giá trị bất kỳ $V$, $W$:

    $$
    \underbrace{\|\mathcal TV-\mathcal TW\|}_{\text{lệch nhau sau một vòng}}\le\gamma\,\underbrace{\|V-W\|}_{\text{lệch nhau trước đó}} .
    $$

??? proof "Chứng minh"
    **Bước 1.** Với hai dãy số hữu hạn bất kỳ, $\big|\max_ax_a-\max_ay_a\big|\le\max_a|x_a-y_a|$. Thật vậy, gọi $a_0$ là chỗ $x$ lớn nhất, thì $\max_ax_a-\max_ay_a\le x_{a_0}-y_{a_0}\le\max_a|x_a-y_a|$. Đổi vai $x$ và $y$ được chiều còn lại.

    **Bước 2.** Áp dụng với $x_a=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')$, và $y_a$ là biểu thức tương tự với $W$. Phần $r(s,a)$ triệt tiêu:

    $$
    |x_a-y_a|=\gamma\Big|\sum_{s'}P(s'\mid s,a)\big(V(s')-W(s')\big)\Big|\le\gamma\,\|V-W\|,
    $$

    vì trung bình có trọng số không vượt quá giá trị lớn nhất. Điều này đúng ở mọi $s$. $\blacksquare$

Một phép biến đổi có tính chất này tên là **ánh xạ co** (*contraction*). Lấy $W=V^*$, vốn không đổi khi cập nhật, ta được: sau $k$ vòng, sai số không quá $\gamma^k$ lần sai số ban đầu.

Từ đó tính được số vòng đủ để bảo đảm sai số còn không quá 1% so với ban đầu, tức $\gamma^k\le0.01$. Đây là tính cho trường hợp xấu nhất, bài cụ thể có thể nhanh hơn nhiều:

| $\gamma$ | 0.5 | 0.9 | 0.99 |
|---|---:|---:|---:|
| Số vòng | 7 | 44 | 459 |

Nhìn càng xa thì tính càng lâu.

## 5. Dùng ngay: chọn discount sai thì mục tiêu cũng sai

Giữ nguyên bốn ô, chỉ đổi $\gamma$. Đi từ ô 1 tới phần thưởng lớn đáng giá $\gamma^2$, vì nhận được điểm ở bước thứ ba:

| $\gamma$ | Lấy ngay | Đi phải: $\gamma^2$ | Policy tốt nhất ở ô 1 |
|---:|---:|---:|---|
| 0.6 | 0.5 | 0.36 | lấy ngay |
| 0.7 | 0.5 | 0.49 | lấy ngay |
| 0.8 | 0.5 | 0.64 | đi phải |
| 0.9 | 0.5 | 0.81 | đi phải |

Với $\gamma=0.6$, "lấy ngay" là policy tốt nhất, và value iteration vẫn tìm ra đúng nó. Lỗi không nằm ở giải thuật mà ở **câu hỏi ta đặt ra**.

Đem điều này sang LLM. Điểm chỉ có ở cuối câu. Một lời giải dài 1000 token với $\gamma=0.99$ thì nhìn từ token đầu, một điểm ở cuối chỉ còn $0.99^{1000}\approx0.00004$. Token đầu gần như không nhận được tín hiệu gì, và khi cùng được 1 điểm thì câu ngắn được lợi hơn câu dài. Vì vậy, khi huấn luyện LLM người ta thường đặt $\gamma=1$, và nếu muốn câu ngắn thì trừ thẳng điểm theo độ dài.

**Vậy có dùng value iteration để huấn luyện LLM được không?** Không. Nó đòi đi qua **mọi** trạng thái ở mỗi vòng, mà chỉ với câu 100 token, số câu có thể có đã cỡ $10^{470}$ (bài 0). Từ bài B4, ta chỉ học từ những trạng thái thật sự đi qua.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Policy tốt nhất chọn hành động có $Q^*$ lớn nhất, với $V^*(s)=\max_aQ^*(s,a)$.
    2. Value iteration thay giá trị cũ vào vế phải, lặp lại. Sau mỗi vòng, sai số không quá $\gamma$ lần sai số của vòng trước.
    3. $\gamma$ là một phần của đề bài. Đặt $\gamma$ nhỏ là bảo mô hình ưu tiên cái lợi trước mắt.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là B4: học giá trị từ những lần chơi thử, khi không thể đi qua mọi trạng thái.

---

## 6. Đích đến có thật, và chỉ có một

Mục 4 đã dùng ngầm hai điều: có một bảng $V^*$ không đổi khi cập nhật, và nó đúng là giá trị cao nhất. Giờ chứng minh cả hai.

!!! theorem "Định lý B3.2 (nghiệm của Bellman optimality)"
    Cho MDP có hữu hạn trạng thái và hành động, $0\le\gamma<1$. Khi đó:

    1. Có đúng một bảng $V^*$ thỏa $\mathcal TV^*=V^*$, và lặp $\mathcal T$ từ bất kỳ đâu cũng tiến về nó.
    2. Mọi policy $\pi$ đều có $V^\pi(s)\le V^*(s)$ ở mọi trạng thái.
    3. Policy luôn chọn hành động có $Q^*$ lớn nhất đạt đúng $V^*$.

??? proof "Chứng minh"
    **Phần 1.** Bắt đầu từ $V_0$ bất kỳ, đặt $V_{k+1}=\mathcal TV_k$. Theo Định lý B3.1, $\|V_{k+1}-V_k\|\le\gamma^k\|V_1-V_0\|$. Tổng các bước nhảy này không quá $\frac{\|V_1-V_0\|}{1-\gamma}$, là một số hữu hạn. Vậy ở mỗi trạng thái, dãy $V_k(s)$ hội tụ về một giới hạn, gọi là $V^*(s)$.

    Cho $k\to\infty$ trong $V_{k+1}=\mathcal TV_k$ được $V^*=\mathcal TV^*$. Nếu có thêm một nghiệm $W$, thì $\|V^*-W\|=\|\mathcal TV^*-\mathcal TW\|\le\gamma\|V^*-W\|$, chỉ đúng khi $W=V^*$.

    **Phần 2.** Gọi $\mathcal T_\pi$ là phép cập nhật của bài B2, lấy trung bình theo $\pi$ thay vì lấy max. Trung bình không vượt quá max, nên $\mathcal T_\pi V^*\le\mathcal TV^*=V^*$. Phép $\mathcal T_\pi$ giữ nguyên thứ tự: bảng nào lớn hơn thì cập nhật xong vẫn lớn hơn. Áp dụng nó thêm nhiều lần: $\mathcal T_\pi^kV^*\le V^*$. Phép $\mathcal T_\pi$ cũng là ánh xạ co (chứng minh như Định lý B3.1, chỉ là không cần Bước 1), và $V^\pi$ không đổi khi cập nhật bằng nó. Vì vậy vế trái tiến về $V^\pi$ khi $k\to\infty$, nên $V^\pi\le V^*$.

    **Phần 3.** Với policy $\pi^*$ chọn $Q^*$ lớn nhất, trung bình chính là max, nên $\mathcal T_{\pi^*}V^*=V^*$. Theo Định lý B2.2, phương trình này chỉ có một nghiệm là $V^{\pi^*}$. Vậy $V^{\pi^*}=V^*$. $\blacksquare$

Phần 2 và 3 nói một điều không hiển nhiên: có **một** policy tốt nhất ở **mọi** trạng thái cùng lúc, và nó không cần ngẫu nhiên. Không có chuyện phải hy sinh trạng thái này để được trạng thái kia. Với LLM thì khác, vì mọi trạng thái dùng chung tham số, nên cải thiện chỗ này có thể làm hỏng chỗ khác.

## 7. Tự chạy thử

Đoạn code chạy value iteration cho bốn ô. Thử đổi `gamma` thành `0.6`, rồi thành `0.7072`, và xem ô 1 chọn gì.

```python
import numpy as np

gamma = 0.9
V = np.zeros(3)  # giá trị của ô 1, 2, 3
for vong in range(1, 6):
    Q = np.array(
        [
            [0.5, gamma * V[1]],  # ô 1: lấy ngay, đi phải
            [gamma * V[0], gamma * V[2]],  # ô 2: trái, phải
            [gamma * V[1], 1.0],  # ô 3: trái, phải
        ]
    )
    V = Q.max(axis=1)
    print(vong, V.round(3), "ô 1 chọn", ("lấy ngay", "đi phải")[Q[0].argmax()])
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Tối ưu nghĩa là lấy điểm cao nhất ở mỗi bước."** Ở ô 1, lấy ngay cho điểm cao nhất ở bước đó, nhưng không phải policy tốt nhất.
    - **"Value iteration cần chơi thử nhiều lần."** Nó không chơi thử lần nào. Nó tính trực tiếp từ luật chơi, nên phải biết rõ luật.
    - **"$\gamma$ gần 1 luôn tốt hơn."** Nhìn xa hơn thì tính lâu hơn, và khi học từ mẫu thì kết quả dao động hơn (bài B4).

## 9. Bài tập

1. **(Cơ bản)** Chạy lại value iteration với $\gamma=0.6$ cho tới khi không đổi nữa. Policy tốt nhất là gì?

    ??? success "Lời giải"
        - Vòng 1: $(0.5,\ 0,\ 1)$.
        - Vòng 2: ô 2 là $\max(0.6\times0.5,\ 0.6\times1)=0.6$. Được $(0.5,\ 0.6,\ 1)$.
        - Vòng 3: ô 1 là $\max(0.5,\ 0.6\times0.6)=0.5$. Không đổi gì, dừng.

        Policy: ô 1 lấy ngay, ô 2 và ô 3 đi phải.

2. **(Cơ bản)** Bỏ discount ($\gamma=1$), nhưng mỗi bước đi tốn $0.1$ điểm, kể cả bước vào ô 4. Lấy ngay thì không tốn gì. Tính $V^*$ của ba ô.

    ??? success "Lời giải"
        Đi phải mãi: ô 3 được $1-0.1=0.9$, ô 2 được $0.9-0.1=0.8$, ô 1 được $0.8-0.1=0.7$. Ở ô 1, $0.7>0.5$ nên vẫn nên đi.

        $V^*=(0.7,\ 0.8,\ 0.9)$. Phạt từng bước cũng làm phần thưởng xa kém hấp dẫn đi, giống discount, nhưng giảm đều theo số bước chứ không giảm theo hàm mũ.

3. **(Trung bình)** Với $\gamma=0.9$, lập bảng $Q^*(s,a)$ cho cả ba ô. Ở mỗi ô, chọn sai hành động thì mất bao nhiêu?

    ??? success "Lời giải"
        | Ô | Hành động kém | Hành động tốt | Mất |
        |---|---:|---:|---:|
        | 1 | lấy ngay: 0.5 | phải: 0.81 | 0.31 |
        | 2 | trái: $0.9\times0.81=0.729$ | phải: 0.9 | 0.171 |
        | 3 | trái: $0.9\times0.9=0.81$ | phải: 1 | 0.19 |

        Chọn sai ở ô 2 và ô 3 còn đi lại được, chỉ mất thời gian. Chọn sai ở ô 1 là kết thúc luôn, nên mất nhiều hơn.

4. **(Khó, cần bài A5)** Thay phép max ở ô 1 bằng bài toán có phạt KL của bài A5, với $\pi_{\text{ref}}$ chọn mỗi hành động một nửa. Giá trị tốt nhất khi đó là $\beta\log\big(0.5\,e^{0.5/\beta}+0.5\,e^{0.81/\beta}\big)$. Tính với $\beta=0.1$. Khi $\beta$ rất nhỏ và khi $\beta$ rất lớn thì kết quả tiến về đâu?

    ??? success "Lời giải"
        Với $\beta=0.1$: $0.1\ln(0.5e^{5}+0.5e^{8.1})=0.1\ln(1721)=0.745$.

        Khi $\beta\to0$, số hạng lớn hơn lấn át, kết quả tiến về $0.81$, tức là max. Khi $\beta\to\infty$, mô hình bị giữ chặt ở $\pi_{\text{ref}}$, kết quả tiến về trung bình $0.655$.

        Vậy phạt KL cho ta một phiên bản mềm, nằm giữa "lấy trung bình" của bài B2 và "lấy max" của bài này. Bài D3 dùng đúng phiên bản đó cho LLM.
