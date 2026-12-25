# C2. Baseline và actor-critic

!!! abstract "Học xong bài này"
    - Thấy vì sao một đạo hàm đúng về trung bình vẫn có thể dạy mô hình trả lời sai.
    - Biết ba cách lấy mức so sánh cho mỗi câu hỏi, trong đó critic là một mạng học để đoán điểm trung bình.
    - Chấm được công của **từng token**, thay vì cho cả câu cùng một điểm.

    **Cần biết trước:** [bài A3](../a-on-toan/03-giam-phuong-sai.md) (mục 1 và 2) và [bài C1](01-reinforce.md). Mục 6 cần thêm [bài B5](../b-nen-tang-rl/05-advantage.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Thang 0 và 1, thang 10 và 11: đạo hàm trung bình giống hệt nhau. Vậy huấn luyện theo hai thang có ra kết quả như nhau không?
    2. Hỏi $17+25$, mô hình viết "41". Sai, đáp án là 42. Có nên phạt token "4" không?

## 1. Cùng một hướng trung bình, kết quả khác hẳn

Bài C1 kết thúc bằng một chuyện lạ. Chấm Canberra 11 điểm, hai thành phố kia 10 điểm, thì đạo hàm trung bình y như thang 0 và 1. Vậy mà huấn luyện hay ra kết quả sai.

Lấy lại đúng bốn câu trả lời ở bài C1: Sydney, Canberra, Sydney, Melbourne. Tính hướng đẩy theo từng cách chấm:

| Cách chấm | Đẩy Sydney | Đẩy Canberra | Đẩy Melbourne |
|---|---:|---:|---:|
| Thang 0 và 1 | $-0.125$ | $+0.175$ | $-0.05$ |
| Thang 10 và 11 | $-0.125$ | $-0.325$ | $+0.45$ |
| Thang 10 và 11, rồi trừ $10.3$ | $-0.125$ | $+0.19$ | $-0.065$ |

Dòng giữa đẩy Canberra, đáp án **đúng**, đi xuống. So với dòng đầu, 10 điểm cộng thêm đã góp vào ba logit $(0,\ -0.5,\ +0.5)$. Mỗi con số này bằng 10 nhân với *tỉ lệ gặp trong batch trừ đi xác suất*:

- Sydney gặp 2 trên 4 câu, đúng bằng xác suất $0.5$: góp 0.
- Canberra gặp 1 trên 4 câu, ít hơn xác suất $0.3$: góp $10\times(0.25-0.3)=-0.5$.
- Melbourne gặp 1 trên 4 câu, nhiều hơn xác suất $0.2$: góp $10\times(0.25-0.2)=+0.5$.

Vậy khi câu nào cũng được khoảng 10 điểm, đáp án nào **tình cờ** gặp nhiều hơn mức thường thì được đẩy lên, bất kể đúng sai. Đúng sai chỉ chênh nhau 1 điểm nên bị may rủi lấn át.

Trung bình qua thật nhiều lần thì phần may rủi này triệt tiêu. Nhưng ta không đi theo trung bình, ta đi theo từng batch. Chạy 4000 lần, mỗi lần 200 bước, mỗi bước 4 câu trả lời, learning rate bằng 1:

| Cách chấm | Học đúng (Canberra trên 90%) | Bị kẹt (Canberra dưới 5%) |
|---|---:|---:|
| Thang 0 và 1 | 100% | 0% |
| Thang 10 và 11 | 40% | 60% |
| Thang 10 và 11, trừ điểm trung bình các bước trước | 100% | 0% |

![Huấn luyện có và không có baseline](../assets/c2-baseline.svg)

*Cùng thang 10 và 11, mỗi đường là một lần chạy, màu cam là những lần học sai. Bên trái, nhiều lần đi xuống gần 0 rồi nằm lại đó.*

Vì sao đã xuống gần 0 thì rất khó lên lại? Khi Sydney chiếm gần hết xác suất, mô hình gần như chỉ sinh ra Sydney. Không gặp Canberra thì không biết nó được 11 điểm. Giống kiểu kẹt ở bài B1. Chạy tiếp tới 2000 bước, hơn 90% số lần bị kẹt vẫn chưa thoát ra.

Đáp án câu dự đoán đầu: **không**. Trung bình giống nhau, nhưng đi theo một hướng dao động quá mạnh thì có thể tới một nơi rất khó quay lại.

## 2. Dao động mạnh tới đâu

Bài A3 đã đo phương sai cho một logit. Cộng phương sai của cả ba logit lại, cho một câu trả lời:

| Cách chấm | Tổng phương sai |
|---|---:|
| Thang 0 và 1 | 0.16 |
| Thang 10 và 11 | 66.8 |
| Trừ điểm trung bình $J$ | 0.08 |

Từ $66.8$ xuống $0.08$, giảm hơn 800 lần, chỉ nhờ một phép trừ. Bài A3 cũng đã chứng minh phép trừ đó không làm lệch đạo hàm, vì trung bình của $\nabla\log\pi$ bằng 0.

Sau khi trừ, điểm có ý nghĩa mới: *hơn hay kém mức thường*. Hiệu này gọi là **advantage**. Câu kém mức thường giờ có trọng số **âm**, nên thật sự bị đẩy xuống, chứ không chỉ bị bỏ qua như ở bài C1.

## 3. Mỗi câu hỏi một mức so sánh

Khi có nhiều câu hỏi, trừ cùng một số cho tất cả thì chưa đủ. Ví dụ có hai câu hỏi, mô hình có hai cách trả lời cho mỗi câu, mỗi cách một nửa số lần:

| Câu hỏi | Cách kém | Cách tốt | Trung bình riêng |
|---|---:|---:|---:|
| Viết một câu chào | 8 | 9 | 8.5 |
| Chứng minh một định lý | 1 | 2 | 1.5 |

Trung bình chung là $5$. Trừ $5$ cho tất cả:

- Câu chào kém được $8-5=+3$: vẫn được **khuyến khích mạnh**.
- Lời chứng minh tốt được $2-5=-3$: bị **đẩy xuống mạnh**.

Câu chào kém được khen chỉ vì câu hỏi dễ. Lời chứng minh tốt bị chê chỉ vì câu hỏi khó. Tính trung bình thì các lực đẩy này vẫn triệt tiêu, nhưng từng mẫu bị đẩy mạnh một cách vô ích, đúng căn bệnh ở mục 1. Trừ trung bình **riêng** của từng câu hỏi thì hết: cách kém được $-0.5$, cách tốt được $+0.5$, ở cả hai câu hỏi.

Trừ như vậy có làm lệch đạo hàm không? Không, miễn là mức trừ được chốt **trước khi** nhìn thấy câu trả lời:

!!! theorem "Định lý C2.1 (baseline theo câu hỏi)"
    Gọi $s$ là những gì đã biết trước khi mô hình chọn $a$ (câu hỏi, và phần đã viết). Với mọi mức so sánh $b(s)$ không phụ thuộc $a$, và được coi là một con số khi lấy đạo hàm:

    $$
    \mathbb E_{a\sim\pi_\theta(\cdot\mid s)}\big[\big(r(s,a)-\underbrace{b(s)}_{\text{mức so sánh}}\big)\nabla_\theta\log\pi_\theta(a\mid s)\big]=\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}\big[r(s,a)\nabla_\theta\log\pi_\theta(a\mid s)\big] .
    $$

??? proof "Chứng minh"
    Khi $s$ đã cố định thì $b(s)$ là một con số, đưa ra ngoài kỳ vọng được. Phần bị trừ là $b(s)\,\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}[\nabla_\theta\log\pi_\theta(a\mid s)]$, bằng 0 theo Định lý A2.2. $\blacksquare$

Điều kiện "không phụ thuộc $a$" là thật sự cần. Thử lấy mức so sánh bằng chính điểm của câu trả lời: hiệu luôn bằng 0, và mô hình không học được gì. Còn $b$ phụ thuộc mô hình thì được: $J$ là một ví dụ.

## 4. Critic: học ra mức so sánh

Lấy trung bình riêng của từng câu hỏi ở đâu ra? Có ba cách hay gặp:

| Cách | Được gì | Mất gì |
|---|---|---|
| Trung bình các bước trước | Rất dễ | Một con số cho mọi câu hỏi |
| Hỏi cùng một câu nhiều lần, lấy trung bình nhóm (bài F1, F2) | Riêng cho từng câu hỏi, không cần mạng phụ | Phải sinh nhiều câu trả lời cho mỗi câu hỏi |
| Một mạng đoán điểm trung bình, gọi là **critic** | Dùng được cả ở giữa câu | Nuôi thêm một mạng, và nó có thể đoán sai |

Trung bình nhóm có một chỗ cần cẩn thận: nó chứa cả điểm của câu đang xét, nên không hẳn là chốt trước. Bài [F1](../f-grpo/01-rloo.md) và [F2](../f-grpo/02-grpo.md) xử lý chuyện này.

Phần còn lại của bài nói về critic. Đó là một mạng nhận câu hỏi và trả về một con số $V(s)$. Dạy nó thế nào để con số đó thành điểm **trung bình**? Chỉ cần bắt nó đoán điểm của từng câu trả lời, và phạt theo **bình phương** sai số.

Thử với một câu hỏi có ba câu trả lời được 8, 9, 9 điểm. Critic phải đoán một số $c$ duy nhất cho cả ba. Tổng phạt là $(8-c)^2+(9-c)^2+(9-c)^2$. Đạo hàm theo $c$ bằng 0 khi

$$
-2(8-c)-2(9-c)-2(9-c)=0\;\Longrightarrow\;c=\frac{8+9+9}3=8.667 .
$$

Số tốt nhất chính là trung bình.

!!! theorem "Mệnh đề C2.2 (bình phương sai số dạy ra trung bình)"
    Gọi $G$ là điểm nhận được khi trả lời câu hỏi $s$, và giả sử nó có phương sai hữu hạn. Trong mọi cách đoán $c$ chỉ dựa vào $s$, sai số $\mathbb E\big[(G-c)^2\mid s\big]$ nhỏ nhất khi $c=\mathbb E[G\mid s]$.

??? proof "Chứng minh"
    Đặt $m=\mathbb E[G\mid s]$. Viết $G-c=(G-m)+(m-c)$ rồi bình phương và lấy trung bình:

    $$
    \mathbb E[(G-c)^2\mid s]=\underbrace{\mathbb E[(G-m)^2\mid s]}_{\text{không phụ thuộc }c}+2(m-c)\underbrace{\mathbb E[G-m\mid s]}_{0}+(m-c)^2 .
    $$

    Vế phải nhỏ nhất khi $c=m$. $\blacksquare$

Khi policy và critic cùng được huấn luyện, ta có **actor-critic**. *Actor* là policy, nó viết câu trả lời. *Critic* là mạng đoán điểm, nó cho biết mức so sánh.

## 5. Dùng ngay: chấm công từng token

Trung bình nhóm chỉ cho một mức so sánh cho cả câu. Critic thì nhìn được cả câu **đang viết dở**, và điều đó mở ra một khả năng mới.

Quay lại câu hỏi $17+25$. Token đầu là "4" với xác suất $0.75$, là "3" với xác suất $0.25$. Sau "4", mô hình viết "2" với xác suất $0.8$. Sau "3" thì chắc chắn sai. Một critic đoán đúng sẽ cho:

| Đã viết | Khả năng câu này kết thúc đúng |
|---|---:|
| (chưa gì) | $0.75\times0.8=0.6$ |
| "4" | $0.8$ |
| "3" | $0$ |

Giờ chấm từng token bằng **mức thay đổi** của con số đó. Viết xong token cuối thì đã biết kết quả, nên lấy luôn điểm thật, 1 hoặc 0:

| Câu trả lời | Chấm cả câu, trừ $0.6$ | Token đầu | Token sau |
|---|---:|---:|---:|
| "42", đúng | $+0.4$ cho cả hai token | $0.8-0.6=+0.2$ | $1-0.8=+0.2$ |
| "41", sai | $-0.6$ cho cả hai token | $0.8-0.6=+0.2$ | $0-0.8=-0.8$ |
| "32", sai | $-0.6$ cho cả hai token | $0-0.6=-0.6$ | $0-0=0$ |

Nhìn dòng giữa. Chấm cả câu thì "4" bị phạt, dù nó đúng. Chấm bằng critic thì "4" vẫn được khen, chỉ "1" bị phạt. Đáp án câu dự đoán thứ hai: **không nên**, và critic giúp ta nhận ra điều đó.

Cộng hai token ở mỗi dòng thì được đúng con số chấm cả câu: $0.2-0.8=-0.6$. Critic không thêm bớt công trạng, nó **chia lại** cho đúng chỗ.

Nếu bạn đã học bài B4 và B5: mức thay đổi này chính là TD error, và trung bình của nó là advantage.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Đúng về trung bình là chưa đủ. Hướng đi dao động quá mạnh có thể đưa mô hình tới chỗ rất khó quay lại.
    2. Trừ một mức so sánh chốt trước khi thấy câu trả lời thì không làm lệch đạo hàm. Mức tốt là điểm trung bình của chính câu hỏi đó.
    3. Critic là mạng đoán mức so sánh. Vì nhìn được câu đang viết dở, nó chấm được cho từng token.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là C3: critic có thể đoán sai, vậy nên tin nó tới đâu. Nếu bạn đi đường GRPO trong [đề cương](../de-cuong.md) thì sang thẳng [C5](05-ppo.md).

---

## 6. Critic đoán sai thì hỏng ở đâu

*Dùng lại ở bài C3.*

Ở mục 5, critic có mặt ở hai chỗ trong con số $V(s')-V(s)$: số bị trừ là mức so sánh ở chỗ đang đứng, số đầu là giá trị của nơi vừa tới. Đoán sai ở hai chỗ này gây hậu quả rất khác nhau.

Lấy đạo hàm theo logit của "4" ở token đầu. Theo bài A2, $\nabla\log\pi$ theo logit này là $0.25$ khi chọn "4" và $-0.75$ khi chọn "3". Giá trị đúng của đạo hàm:

$$
0.75\times0.25\times0.2+0.25\times(-0.75)\times(-0.6)=0.0375+0.1125=0.15 .
$$

**Sai ở mức so sánh.** Critic đoán lúc chưa viết gì là $0.9$ thay vì $0.6$. Hai token được chấm $-0.1$ và $-0.9$:

$$
0.75\times0.25\times(-0.1)+0.25\times(-0.75)\times(-0.9)=-0.01875+0.16875=0.15 .
$$

Vẫn đúng. Cả hai cùng bị trừ thêm $0.3$, nên không ảnh hưởng.

**Sai ở nơi vừa tới.** Critic chưa nhận ra "3" là hỏng, vẫn đoán $0.6$ thay vì $0$. Hai token được chấm $+0.2$ và $0$:

$$
0.75\times0.25\times0.2+0=0.0375 .
$$

Chỉ còn một phần tư. Lấy bao nhiêu mẫu cũng ra con số sai này.

!!! theorem "Định lý C2.3 (critic sai làm lệch đạo hàm bao nhiêu)"
    Gọi $V^\pi$ là giá trị thật, $\hat V=V^\pi+e$ là critic, với $e(s)$ là phần đoán sai. Khi dùng $\hat\delta=r+\gamma\hat V(s')-\hat V(s)$ làm trọng số, thì ở mỗi trạng thái $s$:

    $$
    \mathbb E\big[\hat\delta\,\nabla_\theta\log\pi_\theta(a\mid s)\mid s\big]=\underbrace{\mathbb E\big[A^\pi(s,a)\,\nabla_\theta\log\pi_\theta(a\mid s)\mid s\big]}_{\text{đạo hàm đúng}}+\gamma\,\underbrace{\mathbb E\big[e(s')\,\nabla_\theta\log\pi_\theta(a\mid s)\mid s\big]}_{\text{chỉ do đoán sai ở nơi vừa tới}} .
    $$

??? proof "Chứng minh"
    Tách $\hat\delta=\delta+\gamma e(s')-e(s)$, với $\delta=r+\gamma V^\pi(s')-V^\pi(s)$.

    - Phần $\delta$: khi biết $s$ và $a$, trung bình của nó là $A^\pi(s,a)$ theo Mệnh đề B5.3.
    - Phần $-e(s)$: không phụ thuộc $a$, nên theo Định lý C2.1 nó góp đúng 0.
    - Phần $\gamma e(s')$: phụ thuộc $a$ vì $a$ quyết định sẽ tới đâu, nên giữ nguyên. $\blacksquare$

Vậy critic dùng làm **mức so sánh** thì an toàn: đoán sai chỉ làm dao động hơn. Critic dùng để **thay cho kết quả thật** thì phải đoán đúng, nếu không đạo hàm bị chệch. Bài C3 cân bằng hai việc này.

## 7. Tự chạy thử

Đoạn code chạy lại bảng ở mục 1 với 300 lần chạy. Thử đổi `tru_trung_binh` thành `False`. Sau đó giữ `False` và giảm `eta` xuống `0.1`: bước ngắn hơn có cứu được không, và mất gì?

```python
import numpy as np

rng = np.random.default_rng(0)
tru_trung_binh, eta = True, 1.0
diem = np.array([10.0, 11.0, 10.0])
hoc_dung = 0
for lan in range(300):
    z, moc = np.log([5.0, 3.0, 2.0]), None
    for buoc in range(200):
        pi = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        a = rng.choice(3, size=4, p=pi)
        if moc is None:
            moc = diem[a].mean()  # bước đầu chỉ để lấy mốc
            continue
        trong_so = diem[a] - (moc if tru_trung_binh else 0)
        z = z + eta * (trong_so[:, None] * (np.eye(3)[a] - pi)).mean(axis=0)
        moc = 0.9 * moc + 0.1 * diem[a].mean()  # chỉ dùng cho các bước sau
    hoc_dung += pi[1] > 0.9
print("tỉ lệ lần chạy học đúng Canberra:", hoc_dung / 300)
```

Với bước $0.1$ và không trừ gì, chỉ khoảng 60% số lần học đúng sau 200 bước, và khoảng một phần tư vẫn bị kẹt. Bước ngắn hơn làm nhẹ bệnh nhưng không chữa được, lại học chậm hơn.

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Baseline chỉ giúp học nhanh hơn một chút."** Trong ví dụ này, nó quyết định học được hay không.
    - **"Critic đoán sai thì đạo hàm sai."** Chỉ khi dùng critic thay cho kết quả thật. Dùng làm mức so sánh thì sai bao nhiêu cũng không chệch.
    - **"Critic chấm điểm câu trả lời."** Chấm điểm là việc của reward. Critic đoán xem **trung bình** sẽ được bao nhiêu điểm từ chỗ đang đứng.

## 9. Bài tập

1. **(Cơ bản)** Thang 0 và 1, trừ $J=0.3$. Hai câu trả lời là Canberra và Sydney. Tính ước lượng của đạo hàm.

    ??? success "Lời giải"
        Trọng số là $0.7$ và $-0.3$.

        $\frac12\big[0.7\times(-0.5,\ 0.7,\ -0.2)-0.3\times(0.5,\ -0.3,\ -0.2)\big]=\frac12(-0.5,\ 0.58,\ -0.08)=(-0.25,\ 0.29,\ -0.04)$.

        Lần này câu sai cũng góp phần: nó đẩy Sydney xuống.

2. **(Cơ bản)** Mô hình tiến bộ: sau "4", nó viết "2" với xác suất $0.95$. Mọi thứ khác giữ nguyên. Tính lại ba giá trị của critic, và công của từng token trong "42" và "41".

    ??? success "Lời giải"
        Sau "4": $0.95$. Sau "3": $0$. Chưa viết gì: $0.75\times0.95=0.7125$.

        - "42": token đầu $0.95-0.7125=+0.2375$, token sau $1-0.95=+0.05$.
        - "41": token đầu $+0.2375$, token sau $0-0.95=-0.95$.

        Viết "2" sau "4" giờ gần như là chuyện đương nhiên, nên hầu như không còn được khen. Viết sai thì bị phạt nặng hơn.

3. **(Trung bình)** Critic đang đoán $V=1$ cho một câu hỏi. Vừa có bốn câu trả lời được $2,\ 2,\ 5,\ 3$ điểm. Cập nhật critic theo $V\leftarrow V+\alpha\,(\text{trung bình của }G-V)$ với $\alpha=0.1$. Sau một bước được bao nhiêu, và lặp mãi trên bốn điểm này thì tới đâu? Vì sao đây là một bước gradient descent của loss $\frac12\,\text{trung bình của }(G-V)^2$?

    ??? success "Lời giải"
        Trung bình là $3$. Một bước: $1+0.1\times2=1.2$. Lặp mãi thì tới $3$.

        Đạo hàm của loss theo $V$ là $-(\text{trung bình của }G-V)$. Đi ngược đạo hàm một đoạn $\alpha$ thì được đúng công thức trên.

4. **(Khó)** Gọi $\|\nabla\log\pi_a\|^2$ là tổng bình phương ba thành phần. Chứng minh rằng mức trừ $c$ làm **tổng** phương sai nhỏ nhất là $c^*=\frac{\mathbb E[r_a\|\nabla\log\pi_a\|^2]}{\mathbb E[\|\nabla\log\pi_a\|^2]}$. Tính cho thang 10 và 11, rồi so tổng phương sai với khi trừ $J=10.3$.

    ??? success "Lời giải"
        Trung bình không phụ thuộc $c$, nên chỉ cần làm nhỏ $\mathbb E[(r_a-c)^2\|\nabla\log\pi_a\|^2]$. Đạo hàm theo $c$ bằng 0 cho đúng công thức trên.

        Ba bình phương là $0.38$, $0.78$, $0.98$. Mẫu số: $0.5\times0.38+0.3\times0.78+0.2\times0.98=0.62$. Tử số: $10\times0.62+0.3\times0.78=6.434$. Vậy $c^*=10.377$.

        Tổng phương sai ở đó là $0.0755$, so với $0.0792$ khi trừ $J$. Hầu như không khác. Điểm trung bình vừa dễ có, vừa gần tốt nhất trong ví dụ này.
