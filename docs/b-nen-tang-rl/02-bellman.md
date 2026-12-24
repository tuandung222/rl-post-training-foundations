# B2. MDP và phương trình Bellman

!!! abstract "Học xong bài này"
    - Hiểu **giá trị** của một trạng thái: không phải điểm nhận được ngay, mà là tổng điểm chờ ở phía sau.
    - Tính được giá trị đó bằng một hệ hai phương trình, thay vì cộng một chuỗi vô hạn.
    - Biết critic trong PPO đang cố đoán con số nào.

    **Cần biết trước:** [bài A1](../a-on-toan/01-ky-vong.md) (kỳ vọng), giải hệ hai phương trình, ma trận nghịch đảo $2\times2$.

    **Cách đọc:** mục 1 đến 6 là phần chính. Mục 7 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Một trợ lý viết code có lúc chạy suôn, có lúc kẹt lỗi. Lúc kẹt thì không được điểm nào. Vậy **giá trị** của trạng thái kẹt có bằng 0 không?
    2. Khi quan tâm tới tương lai nhiều hơn, giá trị của cả hai trạng thái đều tăng. Khoảng cách giữa chúng thì tăng hay giảm?

## 1. Phần thưởng còn ở phía sau

Ở bài B1, chọn xong là có điểm và hết chuyện. Giờ xét một việc kéo dài nhiều bước: một trợ lý viết code tự động. Ở mỗi bước, nó ở một trong hai trạng thái:

- **Suôn:** code đang chạy được. Bước này được 1 điểm. Bước sau, một nửa số lần vẫn suôn, một nửa số lần gặp lỗi.
- **Kẹt:** đang có lỗi. Bước này được 0 điểm, vì phải sửa lỗi. Bước sau chắc chắn suôn trở lại.

![Hai trạng thái và xác suất chuyển giữa chúng](../assets/b2-hai-trang-thai.svg)

Trạng thái kẹt không cho điểm nào ngay lúc đó. Nhưng ở bước sau ta lại về suôn, và có điểm. Vậy đứng ở trạng thái kẹt vẫn hơn là bị tắt máy. Hơn bao nhiêu?

## 2. Cộng điểm của tương lai

Gọi $r_0,r_1,r_2,\dots$ là điểm ở bước này, bước sau, bước sau nữa. Ta cộng chúng lại, nhưng điểm càng xa thì tính càng nhẹ:

$$
G=r_0+\gamma\,r_1+\gamma^2r_2+\gamma^3r_3+\dots
$$

$G$ tên là **return**. Số $\gamma$ nằm giữa 0 và 1, tên là **discount**. Lấy $\gamma=0.5$: một điểm ở bước sau đáng giá $0.5$, ở bước sau nữa đáng giá $0.25$.

Ví dụ, nếu trợ lý đi qua Suôn, Suôn, Kẹt, Suôn thì bốn số hạng đầu là $1+0.5+0+0.125=1.625$.

Vì sao cần $\gamma$? Việc này kéo dài mãi, nên cộng không giảm trọng thì tổng là vô hạn, và không so sánh được gì. Với một câu trả lời của LLM thì khác: câu nào cũng có lúc kết thúc, nên người ta thường đặt $\gamma=1$. Bài B3 cho thấy vì sao nên như vậy.

$G$ thay đổi theo may rủi. **Giá trị** của trạng thái $s$ là trung bình của nó khi xuất phát từ $s$:

$$
V(s)=\mathbb E\big[G\mid\text{bắt đầu từ }s\big] .
$$

## 3. Cách dài: cộng từng bước

Tính $V(\text{Suôn})$. Ở mỗi bước, điểm trung bình đúng bằng xác suất đang suôn. Xuất phát từ Suôn thì:

- Bước 0: chắc chắn suôn, $1$.
- Bước 1: $0.5$.
- Bước 2: nếu đang suôn ($0.5$) thì còn suôn với xác suất $0.5$; nếu đang kẹt ($0.5$) thì chắc chắn suôn. Tổng: $0.25+0.5=0.75$.

Cứ thế tính tiếp:

| Bước $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Xác suất đang suôn | 1 | 0.5 | 0.75 | 0.625 | 0.688 | 0.656 |
| Nhân với $0.5^t$ | 1 | 0.25 | 0.188 | 0.078 | 0.043 | 0.021 |
| Cộng dồn | 1 | 1.25 | 1.438 | 1.516 | 1.559 | 1.579 |

(Các số đã được làm tròn.) Tổng tiến dần về một số gần $1.6$. Làm được, nhưng dài, và phải làm lại từ đầu cho trạng thái Kẹt.

## 4. Cách ngắn: chỉ tách bước đầu tiên

Nhìn lại công thức của $G$ và đặt $\gamma$ ra ngoài từ số hạng thứ hai:

$$
G=r_0+\gamma\,\underbrace{\big(r_1+\gamma r_2+\gamma^2r_3+\dots\big)}_{\text{lại là một return, tính từ bước sau}} .
$$

Phần trong ngoặc có đúng dạng của $G$, chỉ là bắt đầu trễ hơn một bước. Trung bình của nó chính là **giá trị của trạng thái ở bước sau**. Vậy:

*Giá trị ở đây = điểm ở bước này + γ × giá trị trung bình của nơi sắp tới.*

Viết cho hai trạng thái:

$$
\begin{aligned}
V(\text{Suôn})&=1+0.5\times\big(0.5\,V(\text{Suôn})+0.5\,V(\text{Kẹt})\big),\\
V(\text{Kẹt})&=0+0.5\times V(\text{Suôn}) .
\end{aligned}
$$

Hai ẩn, hai phương trình. Thay dòng dưới vào dòng trên:

$$
V(\text{Suôn})=1+0.25\,V(\text{Suôn})+0.125\,V(\text{Suôn})\;\Longrightarrow\;0.625\,V(\text{Suôn})=1\;\Longrightarrow\;V(\text{Suôn})=1.6 .
$$

Suy ra $V(\text{Kẹt})=0.8$. Đúng con số $1.6$ mà cách dài đang tiến tới, và có luôn cả trạng thái kia.

Đáp án câu dự đoán đầu: **không**. Kẹt không cho điểm ngay, nhưng có giá trị $0.8$, vì nó dẫn về Suôn. Đây là điểm khác nhau cốt lõi giữa **điểm** (nhận ngay lúc này) và **giá trị** (gồm cả phía sau).

### Gọi tên cho đúng

Bài toán vừa rồi là một **MDP** (*Markov decision process*). Một MDP gồm:

| Thành phần | Ký hiệu | Trong ví dụ |
|---|---|---|
| Trạng thái | $s$ | Suôn, Kẹt |
| Hành động | $a$ | Viết tiếp, sửa lỗi |
| Xác suất chuyển | $P(s'\mid s,a)$ | Từ Suôn: $0.5$ và $0.5$ |
| Điểm | $r(s,a)$ | $1$ và $0$ |
| Discount | $\gamma$ | $0.5$ |

Chữ *Markov* nghĩa là bước sau chỉ phụ thuộc vào trạng thái hiện tại, không phụ thuộc vào đường đi trước đó. **Policy** $\pi(a\mid s)$ cho biết ở trạng thái $s$ thì chọn hành động $a$ với xác suất nào.

Trong ví dụ, ở mỗi trạng thái trợ lý chỉ có một việc để làm, nên không phải chọn. Khi có nhiều hành động, ta lấy trung bình theo policy. Vì vậy $V$ luôn là giá trị **dưới một policy cụ thể**, viết là $V^\pi$.

!!! theorem "Định lý B2.1 (phương trình Bellman)"
    Với policy $\pi$ cố định, và $0\le\gamma<1$ hoặc quá trình luôn kết thúc sau một số bước có giới hạn:

    $$
    V^\pi(s)=\sum_a\underbrace{\pi(a\mid s)}_{\text{chọn hành động}}\Big[\underbrace{r(s,a)}_{\text{điểm ngay}}+\gamma\sum_{s'}\underbrace{P(s'\mid s,a)}_{\text{tới đâu}}\,\underbrace{V^\pi(s')}_{\text{giá trị nơi đó}}\Big] .
    $$

??? proof "Chứng minh"
    Tách bước đầu: $G=r_0+\gamma G'$, với $G'$ là return tính từ bước sau. Lấy trung bình khi biết $s$, trước hết giữ cố định hành động $a$ và trạng thái tới $s'$.

    Nhờ tính Markov, khi đã biết $s'$ thì $G'$ không còn phụ thuộc vào $s$ và $a$, nên trung bình của nó là $V^\pi(s')$. Vậy $\mathbb E[G\mid s,a,s']=r(s,a)+\gamma V^\pi(s')$.

    Lấy trung bình tiếp theo $s'$ rồi theo $a$ thì được công thức. (Đây là "trung bình của trung bình", được chứng minh ở Định lý A3.2.) $\blacksquare$

## 5. Viết bằng ma trận

Với hai trạng thái thì thế tay cũng được. Với nhiều trạng thái thì viết gọn bằng ma trận. Gom mọi thứ theo thứ tự Suôn, Kẹt:

$$
V=\begin{pmatrix}V(\text{Suôn})\\V(\text{Kẹt})\end{pmatrix},\qquad
r=\begin{pmatrix}1\\0\end{pmatrix},\qquad
P=\begin{pmatrix}0.5&0.5\\1&0\end{pmatrix} .
$$

Mỗi hàng của $P$ là xác suất đi từ một trạng thái tới các trạng thái khác, nên cộng lại bằng 1. Hệ phương trình ở mục 4 thành $V=r+\gamma PV$, chuyển vế được $(I-\gamma P)V=r$. Thay số:

$$
I-0.5P=\begin{pmatrix}0.75&-0.25\\-0.5&1\end{pmatrix},\qquad
(I-0.5P)^{-1}=\frac1{0.625}\begin{pmatrix}1&0.25\\0.5&0.75\end{pmatrix}=\begin{pmatrix}1.6&0.4\\0.8&1.2\end{pmatrix} .
$$

Nhân với $r=(1,0)$ được cột đầu tiên: $(1.6,\ 0.8)$.

Khi mỗi trạng thái có nhiều hành động, $P$ và $r$ là trung bình theo policy:

$$
P(s'\mid s)=\sum_a\pi(a\mid s)\,P(s'\mid s,a),\qquad r(s)=\sum_a\pi(a\mid s)\,r(s,a) .
$$

Thay vào Định lý B2.1 thì vẫn được đúng dạng $V=r+\gamma PV$.

!!! theorem "Định lý B2.2 (nghiệm của phương trình Bellman)"
    Với policy cố định, $0\le\gamma<1$ và số trạng thái hữu hạn, phương trình Bellman có đúng một nghiệm:

    $$
    V=(I-\gamma P)^{-1}r .
    $$

??? proof "Chứng minh"
    Chỉ cần chứng minh $I-\gamma P$ khả nghịch, tức là phương trình $(I-\gamma P)x=0$ chỉ có nghiệm $x=0$.

    Giả sử $x=\gamma Px$. Gọi $M$ là trị tuyệt đối lớn nhất trong các thành phần của $x$. Mỗi thành phần của $Px$ là một trung bình có trọng số của các thành phần của $x$, vì mỗi hàng của $P$ không âm và cộng lại bằng 1. Trung bình thì không vượt quá giá trị lớn nhất, nên mọi thành phần của $Px$ có trị tuyệt đối không quá $M$.

    Vậy $M\le\gamma M$. Vì $\gamma<1$, điều này chỉ đúng khi $M=0$, tức $x=0$. $\blacksquare$

Giờ tính nhanh được cho nhiều giá trị $\gamma$:

| $\gamma$ | $V(\text{Suôn})$ | $V(\text{Kẹt})$ | Khoảng cách |
|---:|---:|---:|---:|
| 0 | 1 | 0 | 1 |
| 0.5 | 1.60 | 0.80 | 0.80 |
| 0.9 | 6.90 | 6.21 | 0.69 |
| 0.99 | 66.89 | 66.22 | 0.67 |

Đáp án câu dự đoán thứ hai: **giảm**. Khi nhìn xa hơn, cả hai trạng thái đều có tương lai dài gần giống nhau. Xuất phát ở đâu chỉ còn ảnh hưởng tới vài bước đầu. Con số tuyệt đối thì lớn, còn **chênh lệch** giữa chúng, thứ cho biết nên ở trạng thái nào, lại nhỏ. Bài B5 dùng một chênh lệch cùng kiểu: giữa một hành động và mức bình thường.

## 6. Dùng ngay: giá trị của một câu đang viết dở

Với LLM, trạng thái là **mọi thứ đã viết tới lúc này**: câu hỏi cộng với các token đã sinh. Hành động là token tiếp theo. Điểm chỉ có ở cuối câu.

Hỏi mô hình $17+25$. Đáp án đúng là "42", gồm hai token "4" và "2":

| Đã viết | Token tiếp theo | Kết quả |
|---|---|---|
| (chưa gì) | "4" với xác suất 0.75, "3" với xác suất 0.25 | |
| "4" | "2" với xác suất 0.8, token khác 0.2 | "42" được 1 điểm |
| "3" | token nào cũng vậy | sai, 0 điểm |

Tính ngược từ cuối lên, với $\gamma=1$:

- $V(\text{"4"})=0.8\times1+0.2\times0=0.8$.
- $V(\text{"3"})=0$.
- $V(\text{chưa gì})=0.75\times0.8+0.25\times0=0.6$.

Vậy giá trị của một câu viết dở là **khả năng câu đó kết thúc đúng**. Mô hình mới viết "4" thì giá trị đã nhảy từ $0.6$ lên $0.8$. Viết "3" thì rơi xuống 0, dù chưa ai chấm điểm gì.

Đây là điều critic trong PPO cố đoán: nhìn một câu viết dở, đoán xem cuối cùng nó được bao nhiêu điểm (bài C2 và D4).

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Điểm là thứ nhận ngay. Giá trị là tổng điểm trung bình từ đây về sau.
    2. Giá trị ở đây bằng điểm ngay cộng $\gamma$ lần giá trị trung bình của nơi sắp tới. Đó là phương trình Bellman.
    3. Với LLM, giá trị của một câu viết dở là điểm trung bình mà nó sẽ nhận khi viết xong.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là B3: khi được quyền chọn hành động thì chọn thế nào là tốt nhất.

---

## 7. Hai cách đọc ma trận nghịch đảo

**Cách thứ nhất: lặp.** Không cần nghịch đảo ma trận. Bắt đầu từ $V=(0,0)$, rồi lặp phép gán $V\leftarrow r+\gamma PV$:

| Vòng | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| $V(\text{Suôn})$ | 1 | 1.25 | 1.438 | 1.516 | 1.559 |
| $V(\text{Kẹt})$ | 0 | 0.5 | 0.625 | 0.719 | 0.758 |

Dòng đầu giống hệt dòng "cộng dồn" ở mục 3. Mỗi vòng lặp nhìn xa thêm một bước. Viết gọn, đó là chuỗi

$$
(I-\gamma P)^{-1}=I+\gamma P+\gamma^2P^2+\gamma^3P^3+\dots,
$$

giống công thức $\frac1{1-x}=1+x+x^2+\dots$ của số thực. Bài B3 dùng đúng cách lặp này khi phương trình không còn tuyến tính.

**Cách thứ hai: đếm số lần ghé thăm.** Hàng đầu của ma trận nghịch đảo là $(1.6,\ 0.4)$. Nó cho biết: xuất phát từ Suôn, ta ghé Suôn tổng cộng $1.6$ lần và ghé Kẹt $0.4$ lần, trong đó lần ghé ở bước $t$ chỉ tính là $\gamma^t$. Hai số cộng lại bằng $2=\frac1{1-\gamma}$.

Vậy có thể viết $V(\text{Suôn})=1.6\times1+0.4\times0$: *số lần ghé mỗi trạng thái, nhân với điểm ở đó*. Cách nhìn "đếm số lần ghé thăm" trở lại ở bài B5.

## 8. Tự chạy thử

Đoạn code tính $V$ bằng ba cách: giải hệ, lặp, và chạy thử rồi lấy trung bình. Thử đổi `gamma` thành `0.9`.

```python
import numpy as np

rng = np.random.default_rng(0)
P = np.array([[0.5, 0.5], [1.0, 0.0]])  # hàng: Suôn, Kẹt
r = np.array([1.0, 0.0])
gamma = 0.5
print("giải hệ:", np.linalg.solve(np.eye(2) - gamma * P, r))

V = np.zeros(2)
for _ in range(100):
    V = r + gamma * P @ V
print("lặp:    ", V)

luot = 20_000
for bat_dau in (0, 1):
    s, G = np.full(luot, bat_dau), np.zeros(luot)
    for t in range(100):
        G += gamma**t * r[s]
        s = np.where(rng.random(luot) < P[s, 0], 0, 1)
    print("chạy thử từ trạng thái", bat_dau, ":", G.mean().round(3))
```

## 9. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Trạng thái không có điểm thì không có giá trị."** Kẹt được 0 điểm mà có giá trị $0.8$.
    - **"Giá trị là tính chất của riêng trạng thái."** Nó còn phụ thuộc vào policy. Cùng một câu viết dở, mô hình giỏi thì khả năng viết xong đúng cao hơn, nên giá trị cao hơn.
    - **"$\gamma$ là một sự thật về thế giới."** Phần lớn trường hợp nó là lựa chọn của người thiết kế: quan tâm tới tương lai xa tới đâu.

## 10. Bài tập

1. **(Cơ bản)** Trạng thái 1 cho 1 điểm rồi luôn sang trạng thái 2. Trạng thái 2 cho 0 điểm rồi luôn về trạng thái 1. Với $\gamma=0.5$, tính hai giá trị.

    ??? success "Lời giải"
        $V_1=1+0.5V_2$ và $V_2=0.5V_1$. Thế vào: $V_1=1+0.25V_1$, suy ra $V_1=\frac43$, $V_2=\frac23$.

2. **(Cơ bản)** Trong ví dụ của bài, mỗi bước kẹt bị trừ 1 điểm thay vì 0 điểm. Tính lại hai giá trị với $\gamma=0.5$.

    ??? success "Lời giải"
        $V(\text{Kẹt})=-1+0.5V(\text{Suôn})$. Thay vào dòng của Suôn:

        $$
        V(\text{Suôn})=1+0.25V(\text{Suôn})+0.25\big(-1+0.5V(\text{Suôn})\big)=0.75+0.375\,V(\text{Suôn}) .
        $$

        Vậy $V(\text{Suôn})=0.75/0.625=1.2$ và $V(\text{Kẹt})=-0.4$.

        Bị trừ 1 điểm ngay, nhưng giá trị chỉ là $-0.4$, vì phía sau vẫn có điểm bù lại. Giá trị của Suôn cũng giảm, vì từ đó có thể rơi vào Kẹt.

3. **(Trung bình)** Mô hình giải một bài toán. Bước đầu đúng hướng với xác suất $0.5$. Nếu đúng hướng, cuối cùng nó trả lời đúng với xác suất $0.9$. Nếu sai hướng, nó vẫn có thể tự sửa và trả lời đúng với xác suất $0.3$. Tính giá trị lúc chưa viết gì, và mức thay đổi giá trị sau bước đầu trong từng trường hợp.

    ??? success "Lời giải"
        $V(\text{chưa gì})=0.5\times0.9+0.5\times0.3=0.6$.

        Đúng hướng: giá trị từ $0.6$ lên $0.9$, tức $+0.3$. Sai hướng: từ $0.6$ xuống $0.3$, tức $-0.3$.

        Hai mức thay đổi có trung bình bằng 0. Chúng cho biết bước đầu tốt hay xấu mà không cần đợi tới cuối câu. Bài B5 gọi con số này là advantage.

4. **(Khó)** Điểm mỗi bước luôn nằm giữa $-R$ và $R$. Chứng minh $|V(s)|\le\frac R{1-\gamma}$. Sau đó chỉ ra vì sao Định lý B2.2 hỏng khi $\gamma=1$.

    ??? success "Lời giải"
        $|G|\le R+\gamma R+\gamma^2R+\dots=\frac R{1-\gamma}$. Trung bình của $G$ cũng không vượt quá cận đó.

        Khi $\gamma=1$, ma trận là $I-P$. Nhân nó với vector toàn số 1: $P$ nhân vector đó cho lại chính nó, vì mỗi hàng của $P$ cộng lại bằng 1. Vậy $(I-P)\mathbf 1=0$ dù $\mathbf 1\ne0$, nên $I-P$ không khả nghịch.

        Với LLM thì vẫn dùng được $\gamma=1$, vì câu trả lời nào cũng kết thúc. Khi đó ta tính ngược từ cuối lên như ở mục 6, không cần nghịch đảo ma trận.
