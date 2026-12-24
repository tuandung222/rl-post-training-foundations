# B5. Advantage

!!! abstract "Học xong bài này"
    - Đo được một hành động tốt hơn **mức bình thường** bao nhiêu, thay vì chỉ biết nó được bao nhiêu điểm.
    - Tính được chính xác điểm trung bình sẽ tăng bao nhiêu khi đổi policy, qua một công thức duy nhất.
    - Thấy vì sao PPO và TRPO chỉ dám đi từng bước ngắn.

    **Cần biết trước:** [bài B2](02-bellman.md) và mục 3 của [bài B4](04-mc-td.md) (TD error).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Một hành động dẫn tới trung bình $0.75$ điểm. Nên khuyến khích hay hạn chế nó?
    2. Bạn sửa cách làm ở **một** tình huống, và ở tình huống đó điểm trung bình tăng $0.15$. Nhưng chỉ một nửa số lần bạn gặp tình huống đó. Điểm trung bình chung tăng bao nhiêu?

## 1. Hai quyết định khi giải một bài toán

Một mô hình giải toán phải quyết định hai lần:

- **Đọc đề xong:** nhẩm luôn ra đáp án (đúng 40%), hoặc viết lời giải từng bước.
- **Viết xong lời giải:** nộp luôn (đúng 60%), hoặc kiểm tra lại rồi mới nộp (đúng 90%).

![Cây quyết định khi giải một bài toán](../assets/b5-cay-quyet-dinh.svg)

*Số trong mỗi ô: điểm trung bình từ đó trở đi.*

Đúng được 1 điểm, sai được 0, và $\gamma=1$. Hiện tại mô hình chưa biết cách nào hơn, nên ở mỗi chỗ nó chọn mỗi hướng một nửa số lần. Tính giá trị từ cuối ngược lên:

$$
\begin{aligned}
V(\text{có lời giải})&=0.5\times0.6+0.5\times0.9=0.75,\\
V(\text{đề bài})&=0.5\times0.4+0.5\times0.75=0.575 .
\end{aligned}
$$

Mô hình đang đúng $57.5\%$ số bài. Muốn tăng con số này thì nên khuyến khích hành động nào?

## 2. So với mức bình thường

$V^\pi(s)$ là điểm trung bình khi ở $s$ và **cứ làm như thường lệ**, tức theo policy $\pi$. $Q^\pi(s,a)$ là điểm trung bình khi ở $s$, chọn $a$ **ngay lần này**, rồi các bước sau lại làm như thường lệ:

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\,V^\pi(s') .
$$

Ví dụ, *viết từng bước* dẫn tới chỗ có lời giải, nơi đáng giá $0.75$, nên $Q=0.75$. Lấy hiệu của hai đại lượng:

$$
A^\pi(s,a)=\underbrace{Q^\pi(s,a)}_{\text{nếu chọn }a}-\underbrace{V^\pi(s)}_{\text{mức bình thường ở }s} .
$$

Đó là **advantage**. Khi chỉ có một policy đang xét, ta bỏ chữ $\pi$ cho gọn:

| Đang ở | Hành động | Xác suất | $Q$ | $V$ | Advantage |
|---|---|---:|---:|---:|---:|
| Đề bài | nhẩm luôn | 0.5 | 0.4 | 0.575 | $-0.175$ |
| Đề bài | viết từng bước | 0.5 | 0.75 | 0.575 | $+0.175$ |
| Có lời giải | nộp luôn | 0.5 | 0.6 | 0.75 | $-0.15$ |
| Có lời giải | kiểm tra lại | 0.5 | 0.9 | 0.75 | $+0.15$ |

So dòng 3 với dòng 1. *Nộp luôn* được $0.6$, cao hơn $0.4$ của *nhẩm luôn*. Nhưng nó vẫn nên bị hạn chế, vì ở chỗ đó mức bình thường đã là $0.75$.

Đáp án câu dự đoán đầu: **chưa đủ dữ kiện**. Được $0.75$ ở nơi bình thường được $0.575$ là tốt. Được $0.75$ ở nơi bình thường được $0.9$ là kém.

Ý này không mới. Ở bài 0, mức đẩy cho mỗi đáp án là $\pi_a(r_a-J)$. Ở đó chỉ có một bước, nên $Q$ là điểm $r_a$, $V$ là $J$, và $r_a-J$ chính là advantage.

Cũng như bài 0, có người hơn trung bình thì phải có người kém:

!!! theorem "Mệnh đề B5.1 (advantage có trung bình bằng 0)"
    Ở mọi trạng thái $s$, nếu chọn hành động theo chính policy $\pi$ đang xét:

    $$
    \sum_a\pi(a\mid s)\,A^\pi(s,a)=0 .
    $$

??? proof "Chứng minh"
    $\sum_a\pi(a\mid s)\,Q^\pi(s,a)=V^\pi(s)$ theo định nghĩa của hai đại lượng. Trừ đi $\sum_a\pi(a\mid s)\,V^\pi(s)=V^\pi(s)$ thì được 0. $\blacksquare$

## 3. Đổi policy thì điểm tăng bao nhiêu

**Đổi một chỗ.** Từ giờ, có lời giải rồi thì luôn kiểm tra lại. Cách chọn ở đề bài giữ nguyên. Điểm trung bình mới:

$$
0.5\times0.4+0.5\times0.9=0.65 .
$$

Tăng $0.075$. So với bảng advantage: *kiểm tra lại* có advantage $0.15$, và mô hình tới chỗ đó một nửa số lần. $0.5\times0.15=0.075$. Hai con số bằng nhau.

Đáp án câu dự đoán thứ hai: **$0.075$**.

**Đổi cả hai chỗ.** Thêm nữa: ở đề bài, viết từng bước 80% số lần thay vì 50%. Tính thẳng:

$$
0.2\times0.4+0.8\times0.9=0.80 .
$$

Tăng $0.225$ so với $0.575$. Giờ thử tính bằng advantage **của policy cũ**, cộng theo những chỗ mà policy **mới** đi qua:

- Ở đề bài, luôn đi qua: $0.2\times(-0.175)+0.8\times0.175=0.105$.
- Ở chỗ có lời giải, policy mới tới đó 80% số lần, và luôn kiểm tra lại: $0.8\times0.15=0.12$.

Tổng: $0.105+0.12=0.225$. Lại vừa đúng.

!!! theorem "Định lý B5.2 (performance difference lemma)"
    Cho hai policy $\pi$ (cũ) và $\pi'$ (mới), cùng cách chọn trạng thái đầu. Giả sử mọi episode kết thúc sau một số bước có giới hạn, hoặc $\gamma<1$ và điểm bị chặn. Gọi $J(\pi)=\mathbb E_\pi\big[\sum_t\gamma^tr_t\big]$ là trung bình của return khi chơi từ đầu theo $\pi$. Khi đó

    $$
    J(\pi')-J(\pi)=\mathbb E_{\underbrace{\pi'}_{\text{đi theo policy mới}}}\Big[\sum_t\gamma^t\underbrace{A^\pi(s_t,a_t)}_{\text{chấm bằng policy cũ}}\Big] .
    $$

??? proof "Chứng minh"
    Lấy một episode do $\pi'$ tạo ra. Theo công thức của $Q^\pi$ ở mục 2, $A^\pi(s_t,a_t)$ là trung bình của $r_t+\gamma V^\pi(s_{t+1})-V^\pi(s_t)$ khi đã biết $s_t$ và $a_t$. Trung bình của trung bình là trung bình chung (Định lý A3.2), nên vế phải bằng

    $$
    \mathbb E_{\pi'}\Big[\sum_t\gamma^t\big(r_t+\gamma V^\pi(s_{t+1})-V^\pi(s_t)\big)\Big] .
    $$

    Giống chứng minh Mệnh đề B4.1, các số hạng $V^\pi$ triệt tiêu lẫn nhau, chỉ còn $-V^\pi(s_0)$ ở đầu. (Số hạng cuối bằng 0 khi episode kết thúc, hoặc tiến về 0 khi $\gamma<1$.) Còn lại:

    $$
    \mathbb E_{\pi'}\Big[\sum_t\gamma^tr_t\Big]-\mathbb E\big[V^\pi(s_0)\big]=J(\pi')-J(\pi) .
    $$

    Trạng thái đầu được chọn như nhau ở cả hai policy, nên $\mathbb E[V^\pi(s_0)]=J(\pi)$. $\blacksquare$

Công thức này cho ngay một kết quả quan trọng. Nếu ở **mọi** trạng thái, policy mới có trung bình advantage (của policy cũ) không âm, thì $J(\pi')\ge J(\pi)$: **chắc chắn không tệ đi**. Cải thiện từng chỗ thì cả ván được cải thiện.

## 4. Dùng ngay: vì sao phải đi bước ngắn

Trong Định lý B5.2 có một chỗ khó chịu. Phải biết policy **mới** đi qua những chỗ nào, mà policy mới thì chưa có mẫu nào cả. Ta chỉ có mẫu của policy cũ.

Cách làm thực tế: dùng tạm số lần ghé thăm của policy cũ. Ở ví dụ trên, policy cũ tới chỗ có lời giải một nửa số lần, nên ta ước tính mức tăng là $0.105+0.5\times0.15=0.18$, trong khi mức tăng thật là $0.225$.

Thử với các policy mới xa gần khác nhau:

| Viết từng bước | Kiểm tra lại | Mức tăng thật | Dùng lượt ghé của policy cũ | Sai |
|---:|---:|---:|---:|---:|
| 0.55 | 0.55 | 0.02575 | 0.025 | 0.00075 |
| 0.6 | 0.6 | 0.053 | 0.05 | 0.003 |
| 0.8 | 1 | 0.225 | 0.18 | 0.045 |

Thay đổi ít thì ước tính gần như đúng. Thay đổi nhiều thì sai lớn. Từ dòng 1 sang dòng 2, bước dài gấp đôi, mà phần sai gấp **bốn**.

Đây là nền của TRPO và PPO. TRPO tìm policy làm ước tính này lớn nhất, PPO dùng một bản đã sửa lại của nó. Cả hai đều có cách không cho policy mới đi quá xa, vì đi xa thì ước tính không còn đáng tin (bài C4 và C5). Bài A6 cho một lý do khác dẫn tới cùng kết luận: đi xa thì trọng số importance sampling cũng bùng lên.

## 5. Phần B ghép lại

| Bài | Câu hỏi | Dùng tiếp ở |
|---|---|---|
| B1 | Khi nào nên thử cái mới? | F5: giữ sự đa dạng khi huấn luyện |
| B2 | Một trạng thái đáng giá bao nhiêu? | C2, D4: critic |
| B3 | Chọn hành động thế nào là tốt nhất? | D3: phiên bản mềm, có phạt KL |
| B4 | Học giá trị từ mẫu thế nào? | C3: GAE |
| B5 | Hành động này hơn bình thường bao nhiêu? | C2 đến C5: từ baseline tới PPO |

Phần B học **giá trị**. Phần C học **policy** trực tiếp, và dùng giá trị làm công cụ hỗ trợ. PPO là chỗ hai hướng gặp nhau.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Advantage bằng $Q-V$: hành động này hơn mức bình thường ở **chỗ đó** bao nhiêu.
    2. Điểm trung bình tăng bao nhiêu khi đổi policy: cộng advantage của policy cũ, dọc theo đường đi của policy mới.
    3. Ta chỉ có đường đi của policy cũ. Nó dùng tạm được, miễn là hai policy còn gần nhau.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [C1](../c-policy-gradient/01-reinforce.md): lấy đạo hàm qua một bước chọn ngẫu nhiên.

---

## 6. TD error là một ước lượng của advantage

*Dùng lại ở bài C2 và C3.*

Muốn có advantage thì cần cả $Q$ lẫn $V$. Có phải học hai bảng không? Không cần. Xem mô hình đang có lời giải và chọn *kiểm tra lại*. Kết quả đúng với xác suất $0.9$. TD error ở bước này là $r-V(\text{có lời giải})$, vì sau đó là hết:

- Đúng: $1-0.75=+0.25$, xác suất $0.9$.
- Sai: $0-0.75=-0.75$, xác suất $0.1$.

Trung bình: $0.9\times0.25-0.1\times0.75=0.15$. Đúng bằng advantage trong bảng.

!!! theorem "Mệnh đề B5.3 (trung bình của TD error là advantage)"
    Nếu $V^\pi$ là giá trị thật của $\pi$, thì

    $$
    \mathbb E\big[\underbrace{r+\gamma V^\pi(s')-V^\pi(s)}_{\text{TD error }\delta}\;\big|\;s,a\big]=A^\pi(s,a) .
    $$

??? proof "Chứng minh"
    Khi đã biết $s$ và $a$, $\mathbb E[r+\gamma V^\pi(s')\mid s,a]$ là điểm ngay cộng $\gamma$ lần giá trị trung bình của nơi sắp tới, tức $Q^\pi(s,a)$. Còn $V^\pi(s)$ là một con số đã biết. Trừ đi thì được $Q^\pi(s,a)-V^\pi(s)$. $\blacksquare$

Vậy chỉ cần học **một** bảng $V$, rồi mỗi bước đi cho ngay một ước lượng của advantage. Đó là lý do PPO chỉ cần một critic đoán $V$.

Điều kiện "$V^\pi$ là giá trị thật" rất quan trọng. Critic đoán sai thì ước lượng này chệch, như bài B4 đã chỉ ra. GAE giảm bớt phần chệch đó bằng cách trộn nhiều TD error liên tiếp, đổi lại dao động nhiều hơn.

## 7. Tự chạy thử

Đoạn code tính mức tăng điểm theo hai cách, cho policy mới bất kỳ. Thử đổi `viet` và `kiem_tra`, kể cả sang những giá trị nhỏ hơn $0.5$.

```python
def diem_trung_binh(viet, kiem_tra):
    co_loi_giai = (1 - kiem_tra) * 0.6 + kiem_tra * 0.9
    return (1 - viet) * 0.4 + viet * co_loi_giai


def tang_theo_advantage(viet, kiem_tra, ti_le_ghe):
    o_de_bai = (1 - viet) * -0.175 + viet * 0.175
    o_loi_giai = (1 - kiem_tra) * -0.15 + kiem_tra * 0.15
    return o_de_bai + ti_le_ghe * o_loi_giai


viet, kiem_tra = 0.8, 1.0
print("tăng thật:              ", round(diem_trung_binh(viet, kiem_tra) - 0.575, 5))
print("ghé thăm theo policy mới:", round(tang_theo_advantage(viet, kiem_tra, viet), 5))
print("ghé thăm theo policy cũ: ", round(tang_theo_advantage(viet, kiem_tra, 0.5), 5))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Hành động được điểm cao thì có advantage dương."** *Nộp luôn* được $0.6$ mà advantage là $-0.15$. Phải so với mức bình thường ở đúng chỗ đó.
    - **"Advantage là tính chất của hành động."** Nó phụ thuộc vào policy. Khi mô hình đã luôn kiểm tra lại, mức bình thường là $0.9$, và advantage của *kiểm tra lại* thành 0.
    - **"Cộng advantage của các hành động đã chọn thì ra ngay mức tăng điểm."** Chỉ đúng khi đi theo policy mới. Đi theo policy cũ thì trung bình của tổng đó bằng 0, theo Mệnh đề B5.1.

## 9. Bài tập

1. **(Cơ bản)** Policy khác: ở đề bài, nhẩm luôn 70% số lần. Ở chỗ có lời giải vẫn mỗi hướng một nửa. Tính $V(\text{đề bài})$ và hai advantage ở đó, rồi kiểm tra Mệnh đề B5.1.

    ??? success "Lời giải"
        $V(\text{đề bài})=0.7\times0.4+0.3\times0.75=0.505$.

        Nhẩm luôn: $0.4-0.505=-0.105$. Viết từng bước: $0.75-0.505=+0.245$.

        Trung bình: $0.7\times(-0.105)+0.3\times0.245=-0.0735+0.0735=0$.

2. **(Cơ bản)** Dùng Định lý B5.2 cho câu hỏi về nước Úc: policy cũ $(0.5,\ 0.3,\ 0.2)$, policy mới $(0.2,\ 0.6,\ 0.2)$, chỉ Canberra được 1 điểm.

    ??? success "Lời giải"
        Advantage theo policy cũ: $-0.3$, $+0.7$, $-0.3$. Lấy trung bình theo policy mới: $0.2\times(-0.3)+0.6\times0.7+0.2\times(-0.3)=0.3$.

        Đúng bằng $0.6-0.3$. Khi chỉ có một bước, không có chuyện "ghé thăm chỗ khác", nên không có phần sai như ở mục 4.

3. **(Trung bình)** Policy mới viết từng bước 90% số lần, nhưng chỉ kiểm tra lại 20% số lần. Dùng Định lý B5.2 để tính mức tăng. Vì sao phần sau tệ đi mà điểm chung vẫn tăng?

    ??? success "Lời giải"
        Ở đề bài: $0.1\times(-0.175)+0.9\times0.175=0.14$. Ở chỗ có lời giải: $0.8\times(-0.15)+0.2\times0.15=-0.09$, và policy mới tới đó 90% số lần.

        Tổng: $0.14-0.081=0.059$. Kiểm tra: $0.1\times0.4+0.9\times(0.8\times0.6+0.2\times0.9)=0.04+0.594=0.634=0.575+0.059$.

        Có lời giải mà ít kiểm tra lại vẫn hơn nhẩm luôn, nên phần được ở quyết định đầu lớn hơn phần mất ở quyết định sau.

4. **(Khó)** Đặt xác suất viết từng bước là $0.5+x$, xác suất kiểm tra lại là $0.5+y$. Tính mức tăng thật và mức ước tính theo lượt ghé của policy cũ, theo $x$ và $y$. Phần sai bằng bao nhiêu, và vì sao bước dài gấp đôi thì sai gấp bốn?

    ??? success "Lời giải"
        Ở đề bài: $0.175(0.5+x)-0.175(0.5-x)=0.35x$. Ở chỗ có lời giải: tương tự được $0.3y$.

        Mức tăng thật: $0.35x+(0.5+x)\times0.3y$. Mức ước tính: $0.35x+0.5\times0.3y$. Phần sai: $0.3xy$.

        Phần sai là **tích** của hai thay đổi. Nhân đôi cả $x$ và $y$ thì tích gấp bốn. Còn mức tăng thì gần như chỉ gấp đôi. Vì vậy, khi bước đủ ngắn, phần sai nhỏ không đáng kể so với phần được. Kiểm tra với $x=0.3$, $y=0.5$: $0.3\times0.15=0.045$, đúng như bảng.
