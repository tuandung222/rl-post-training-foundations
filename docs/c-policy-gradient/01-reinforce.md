# C1. Policy gradient và REINFORCE

!!! abstract "Học xong bài này"
    - Hiểu vì sao không lấy đạo hàm của điểm một cách trực tiếp được, và cách đi vòng.
    - Làm trọn một bước REINFORCE bằng tay, chỉ từ bốn câu trả lời.
    - Biết loss của REINFORCE giống và khác loss của SFT ở đâu, và vì sao không nên nhìn vào giá trị của nó.

    **Cần biết trước:** [bài A1](../a-on-toan/01-ky-vong.md) và [bài A2](../a-on-toan/02-softmax-log.md). Mục 6 cần thêm [bài B2](../b-nen-tang-rl/02-bellman.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Hỏi mô hình bốn lần, cả bốn câu đều sai, đều được 0 điểm. Từ bốn câu đó, REINFORCE, giải thuật RL đơn giản nhất, sẽ sửa mô hình thế nào?
    2. Điểm do một chương trình chấm: chạy thử code, đúng thì 1, sai thì 0. Không ai lấy đạo hàm qua chương trình đó được. Vậy có huấn luyện được không?

## 1. Chỗ mà đạo hàm không đi qua được

Trong SFT, ta đưa cho mô hình một câu mẫu và tính loss từ xác suất của câu đó. Vặn một logit thì loss đổi theo một cách trơn tru, nên lấy đạo hàm được.

RL thì khác. Đường đi từ logit tới điểm có một chỗ gãy:

$$
\text{logit}\;\to\;\text{xác suất}\;\to\;\underbrace{\text{bốc một câu}}_{\text{chỗ gãy}}\;\to\;\text{chấm}\;\to\;\text{điểm} .
$$

Giả sử mô hình vừa bốc trúng "Sydney" và được 0 điểm. Tăng logit của Canberra thêm $0.1$. Câu đã bốc vẫn là "Sydney", điểm vẫn là 0. Vặn thêm chút nữa thì điểm vẫn thế, trừ khi có lúc nhảy hẳn sang câu khác. Một con số lúc đứng yên, lúc nhảy bậc thì đạo hàm không cho biết gì.

Nhưng bài 0 đã cho thấy, cũng với cú vặn đó, **điểm trung bình** tăng từ $0.3$ lên $0.321$. Thứ thay đổi không phải điểm của từng câu, mà là **khả năng gặp từng câu**.

Vậy phải lấy đạo hàm của điểm trung bình, và để đạo hàm đi vào xác suất chứ không đi vào điểm.

## 2. Đưa đạo hàm vào xác suất

Viết điểm trung bình ra:

$$
J=\sum_a\pi_a\,r_a .
$$

Điểm $r_a$ của từng câu không phụ thuộc vào mô hình: Canberra lúc nào cũng được 1. Nên khi lấy đạo hàm, chỉ $\pi_a$ thay đổi:

$$
\nabla J=\sum_ar_a\,\nabla\pi_a .
$$

Với ba đáp án thì cộng luôn được. Với LLM thì không, vì có tới $10^{470}$ câu. Ta muốn lấy vài mẫu rồi tính trung bình như bài A1. Nhưng muốn vậy thì mỗi số hạng phải có dạng *xác suất nhân với một thứ gì đó*, mà ở đây không có $\pi_a$ đứng trước.

Cách chữa: nhân và chia cho $\pi_a$. Theo bài A2, $\frac{\nabla\pi_a}{\pi_a}=\nabla\log\pi_a$, nên

$$
\nabla\pi_a=\pi_a\cdot\frac{\nabla\pi_a}{\pi_a}=\pi_a\,\nabla\log\pi_a .
$$

Giờ thì có $\pi_a$ đứng trước. Tính cho ba đáp án, mỗi vector ghi theo thứ tự Sydney, Canberra, Melbourne:

| Đáp án | $\pi_a$ | $r_a$ | $\nabla\log\pi_a$ | $r_a\nabla\log\pi_a$ |
|---|---:|---:|---|---|
| Sydney | 0.5 | 0 | $(0.5,\ -0.3,\ -0.2)$ | $(0,\ 0,\ 0)$ |
| Canberra | 0.3 | 1 | $(-0.5,\ 0.7,\ -0.2)$ | $(-0.5,\ 0.7,\ -0.2)$ |
| Melbourne | 0.2 | 0 | $(-0.5,\ -0.3,\ 0.8)$ | $(0,\ 0,\ 0)$ |

Trung bình của cột cuối: $0.3\times(-0.5,\ 0.7,\ -0.2)=(-0.15,\ 0.21,\ -0.06)$. Đúng bằng đạo hàm ở bài 0.

!!! theorem "Định lý C1.1 (policy gradient, trường hợp một bước)"
    Cho policy $\pi_\theta$ có tham số $\theta$, và điểm $r(a)$ không phụ thuộc $\theta$. Khi đó

    $$
    \nabla_\theta\,\underbrace{\mathbb E_{a\sim\pi_\theta}[r(a)]}_{\text{điểm trung bình }J}=\mathbb E_{a\sim\pi_\theta}\big[\underbrace{r(a)}_{\text{chỉ cần giá trị}}\;\underbrace{\nabla_\theta\log\pi_\theta(a)}_{\text{mô hình tự tính được}}\big] .
    $$

??? proof "Chứng minh"
    Ta xét số câu trả lời hữu hạn, mỗi câu có xác suất dương.

    $$
    \nabla_\theta\sum_a\pi_\theta(a)\,r(a)=\sum_ar(a)\,\nabla_\theta\pi_\theta(a)=\sum_a\pi_\theta(a)\,r(a)\,\nabla_\theta\log\pi_\theta(a) .
    $$

    Vế cuối là trung bình của $r(a)\nabla_\theta\log\pi_\theta(a)$ khi $a\sim\pi_\theta$. $\blacksquare$

Nhìn vào vế phải: điểm $r(a)$ chỉ có mặt dưới dạng **một con số**, không có đạo hàm nào của nó. Đáp án câu dự đoán thứ hai: **huấn luyện được**. Người chấm có thể là một chương trình, một con người, hay một mô hình khác. Chỉ cần nó trả về một con số.

## 3. Một bước REINFORCE bằng tay

Vế phải là một trung bình, nên ước lượng được từ vài mẫu. Giải thuật này tên là **REINFORCE**:

1. Cho mô hình sinh vài câu trả lời.
2. Chấm điểm từng câu.
3. Với mỗi câu, nhân điểm với $\nabla\log\pi$ của câu đó.
4. Lấy trung bình, rồi cập nhật mô hình một bước theo hướng ấy.

Hỏi bốn lần, được Sydney, Canberra, Sydney, Melbourne. Chỉ Canberra có điểm:

$$
\frac14\Big[0+(-0.5,\ 0.7,\ -0.2)+0+0\Big]=(-0.125,\ 0.175,\ -0.05) .
$$

Giá trị thật là $(-0.15,\ 0.21,\ -0.06)$. Khá gần, chỉ từ bốn câu trả lời.

Lần này may mắn. Kết quả phụ thuộc vào việc gặp Canberra mấy lần trong bốn câu:

| Số lần gặp Canberra | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Xác suất | 0.240 | 0.412 | 0.265 | 0.076 | 0.008 |
| Mức đẩy logit Canberra | 0 | 0.175 | 0.35 | 0.525 | 0.7 |

Trung bình của dòng cuối vẫn là $0.21$. Nhưng để ý cột đầu: 24% số lần, cả bốn câu đều sai và mức đẩy bằng 0. Đáp án câu dự đoán đầu: **không sửa gì cả**. Mô hình biết bốn câu đó được 0 điểm, nhưng công thức nhân với 0 nên nó đứng yên.

Với một mô hình chỉ đúng 1% số lần thì 96% số lần hỏi bốn câu là như vậy. Bài 0 đã nói khởi đầu càng kém thì học càng chậm. Nhìn từ phía mẫu thì thấy rõ vì sao: phần lớn các batch không cho gì để học, lâu lâu mới có một cú đẩy.

## 4. Câu trả lời có nhiều token

Tới giờ mỗi câu trả lời là một lựa chọn duy nhất. LLM thì chọn từng token. Hỏi $17+25$, đáp án đúng là "42", gồm hai token:

- Token đầu là "4" với xác suất $0.75$.
- Khi đã viết "4", token sau là "2" với xác suất $0.8$.

Xác suất của cả câu là tích: $0.75\times0.8=0.6$. Lấy log thì tích thành tổng:

$$
\underbrace{\log0.6}_{-0.511}=\underbrace{\log0.75}_{-0.288}+\underbrace{\log0.8}_{-0.223} .
$$

Đạo hàm của tổng là tổng các đạo hàm. Vậy $\nabla\log\pi$ của cả câu chỉ là cộng $\nabla\log\pi$ của từng token, và REINFORCE cho câu nhiều token là

$$
\underbrace{r}_{\text{điểm cả câu}}\times\big(\nabla\log\pi(\text{token 1})+\nabla\log\pi(\text{token 2})+\dots\big) .
$$

Mọi token trong câu nhận **cùng một điểm**. Câu đúng thì token nào cũng được khuyến khích như nhau, kể cả token thừa. Bài C2 sẽ thấy có thể chấm kỹ hơn.

## 5. Dùng ngay: viết thành code

Thư viện như PyTorch nhận một loss và tự lấy đạo hàm để làm loss **giảm**. Vậy ta viết ra một biểu thức mà đạo hàm của nó, sau khi đổi dấu, đúng bằng ước lượng ở mục 3. Đặt cạnh SFT:

| | Câu trả lời lấy từ đâu | Loss |
|---|---|---|
| SFT | dữ liệu có sẵn | trung bình của $-\log\pi(\text{câu mẫu})$ |
| REINFORCE | mô hình tự sinh | trung bình của $-r\cdot\log\pi(\text{câu tự sinh})$ |

Trong code hai cách chỉ khác một phép nhân. Phép nhân đó làm nên khác biệt: SFT bắt chước **mọi** câu trong dữ liệu, REINFORCE bắt chước **chính nó**, nhưng câu nào điểm cao thì bắt chước mạnh hơn.

Một điều dễ nhầm: **giá trị của loss này không cho biết mô hình tốt hay xấu**. Trong ví dụ bốn câu ở mục 3, loss là $-\frac14\log0.3=0.30$. Nếu cả bốn câu đều sai thì loss bằng 0, trông "tốt" hơn. Chỉ đạo hàm của nó có nghĩa. Muốn biết mô hình tiến bộ hay không thì theo dõi điểm trung bình.

Chạy REINFORCE với bốn câu mỗi bước, learning rate bằng 1:

![REINFORCE từ bốn mẫu mỗi bước, so với đạo hàm chính xác](../assets/c1-mau.svg)

*Đường cam là đạo hàm chính xác ở bài 0. Mỗi đường xanh là một lần chạy từ mẫu: nhanh chậm khác nhau, nhưng đều đi lên.*

Mọi thứ có vẻ ổn. Giờ cộng thêm 10 điểm cho mọi câu trả lời, tức chấm Canberra 11 và hai thành phố kia 10. Bài 0 nói đạo hàm không đổi. Nhưng khi chạy từ mẫu, **khoảng 60% số lần mô hình học ra đáp án sai**, rồi rất khó quay lại. Bài C2 bắt đầu từ đó.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Không lấy đạo hàm qua bước bốc ngẫu nhiên được, nên ta lấy đạo hàm của xác suất: $\nabla J=\mathbb E[\,r\,\nabla\log\pi\,]$.
    2. Người chấm chỉ cần trả về một con số. Không cần biết nó chấm bằng cách nào.
    3. REINFORCE là SFT trên câu trả lời của chính mô hình, mỗi câu có trọng số bằng điểm của nó.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là C2: vì sao cộng 10 điểm cho mọi câu lại làm hỏng việc học, và cách chữa.

---

## 6. Điểm đã nhận rồi thì không tính lại

*Dùng lại ở bài C3, khi điểm đến ở nhiều bước.*

Giờ xét việc có nhiều bước, và có điểm ở dọc đường. Ví dụ đơn giản nhất: hỏi mô hình câu về nước Úc **hai lần** liên tiếp, chấm từng lần, tổng điểm là $r_1+r_2$.

REINFORCE nhân tổng điểm với $\nabla\log\pi$ của từng bước. Nhìn vào bước 2: nó được nhân với $r_1+r_2$. Nhưng $r_1$ đã có từ **trước** khi chọn câu thứ hai. Câu thứ hai đúng hay sai cũng không đổi được $r_1$. Vậy $r_1$ chỉ góp thêm dao động.

Tính thử với logit của Canberra ở câu thứ hai:

| Nhân với | Trung bình | Phương sai |
|---|---:|---:|
| $r_1+r_2$ | 0.21 | 0.254 |
| $r_2$ | 0.21 | 0.103 |

Bỏ $r_1$ đi thì trung bình không đổi, phương sai giảm khoảng $2.5$ lần. Lý do trung bình không đổi vẫn là kết quả ở bài A2: trung bình của $\nabla\log\pi$ bằng 0, nên nhân nó với một con số đã biết trước thì vẫn bằng 0.

!!! theorem "Định lý C1.2 (policy gradient cho nhiều bước)"
    Xét một MDP như ở bài B2, mọi episode kết thúc sau không quá $T$ bước. Xác suất chuyển, điểm và cách chọn trạng thái đầu không phụ thuộc $\theta$. Gọi $J=\mathbb E\big[\sum_t\gamma^tr_t\big]$ và $G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\dots$ Khi đó

    $$
    \nabla_\theta J=\mathbb E\Big[\sum_t\gamma^t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\;\underbrace{G_t}_{\text{chỉ gồm điểm từ bước }t\text{ về sau}}\Big] .
    $$

??? proof "Chứng minh"
    **Bước 1: áp dụng Định lý C1.1 cho cả episode.** Coi cả episode là một "câu trả lời". Xác suất của nó là

    $$
    P(s_0)\prod_t\underbrace{\pi_\theta(a_t\mid s_t)}_{\text{mô hình}}\;\underbrace{P(s_{t+1}\mid s_t,a_t)}_{\text{luật chơi}} .
    $$

    Lấy log rồi lấy đạo hàm theo $\theta$, mọi phần của luật chơi biến mất vì không phụ thuộc $\theta$. Chỉ còn $\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)$. Vậy

    $$
    \nabla_\theta J=\mathbb E\Big[\Big(\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big)\Big(\sum_k\gamma^kr_k\Big)\Big] .
    $$

    **Bước 2: bỏ điểm đã nhận.** Xét một cặp $k<t$. Cố định mọi thứ đã xảy ra cho tới lúc đến $s_t$. Khi đó $r_k$ là con số đã biết. Còn $a_t$ chỉ được chọn theo $\pi_\theta(\cdot\mid s_t)$, nên trung bình của $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ bằng 0, theo Định lý A2.2. Vậy $\mathbb E[r_k\nabla_\theta\log\pi_\theta(a_t\mid s_t)]=0$.

    Chỉ còn các cặp $k\ge t$, và $\sum_{k\ge t}\gamma^kr_k=\gamma^tG_t$. $\blacksquare$

Bước 1 của chứng minh có một điều đáng nhớ: **luật chơi biến mất khỏi đạo hàm**. Không cần biết môi trường phản ứng ra sao, chỉ cần chơi thử. Đây là khác biệt lớn so với bài B3, nơi ta phải biết hết luật.

Trong code, nhiều bản cài đặt bỏ thừa số $\gamma^t$. Với LLM thì $\gamma=1$ nên không có gì khác.

## 7. Tự chạy thử

Đoạn code chạy REINFORCE từ mẫu 200 lần. Thử đổi `cong_them` thành `10`, rồi thử `100`, và xem tỉ lệ mô hình học đúng.

```python
import numpy as np

rng = np.random.default_rng(0)
cong_them, so_mau, eta = 0, 4, 1.0
diem = np.array([0.0, 1.0, 0.0]) + cong_them
hoc_dung = 0
for lan in range(200):
    z = np.log([5.0, 3.0, 2.0])
    for buoc in range(100):
        pi = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        a = rng.choice(3, size=so_mau, p=pi)  # sinh bốn câu trả lời
        huong = (diem[a][:, None] * (np.eye(3)[a] - pi)).mean(axis=0)
        z = z + eta * huong
    hoc_dung += pi[1] > 0.9
print("tỉ lệ lần chạy học đúng Canberra:", hoc_dung / 200)
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Muốn huấn luyện thì hàm chấm điểm phải lấy đạo hàm được."** Chỉ cần nó trả về một con số.
    - **"Loss đang giảm nên mô hình đang tốt lên."** Với SFT thì tạm dùng được, nhất là khi đo trên dữ liệu không dùng để huấn luyện. Với REINFORCE, giá trị loss không có nghĩa đó. Nhìn điểm trung bình.
    - **"Câu sai thì bị phạt."** Trong REINFORCE với thang 0/1, câu sai được nhân với 0, tức là **bị bỏ qua**. Muốn câu sai bị đẩy xuống thì điểm của nó phải âm, và baseline ở bài C2 làm đúng việc đó.

## 9. Bài tập

1. **(Cơ bản)** Bốn câu trả lời là Canberra, Canberra, Sydney, Canberra. Tính ước lượng của đạo hàm.

    ??? success "Lời giải"
        $\frac34\times(-0.5,\ 0.7,\ -0.2)=(-0.375,\ 0.525,\ -0.15)$. Gấp $2.5$ lần giá trị thật, vì lần này gặp Canberra nhiều hơn mức trung bình.

2. **(Cơ bản)** Cho Sydney $0.2$ điểm như bài tập 1 của bài 0. Tính $\mathbb E[r\,\nabla\log\pi]$ bằng bảng ở mục 2.

    ??? success "Lời giải"
        Sydney góp $0.5\times0.2\times(0.5,\ -0.3,\ -0.2)=(0.05,\ -0.03,\ -0.02)$. Canberra góp $(-0.15,\ 0.21,\ -0.06)$.

        Tổng: $(-0.10,\ 0.18,\ -0.08)$, đúng như bài 0 tính bằng $\pi_a(r_a-J)$ với $J=0.4$.

3. **(Trung bình)** Phải lấy mấy câu trả lời để khả năng không gặp câu đúng nào còn dưới 5%? Tính cho mô hình đúng 30% và mô hình đúng 1%.

    ??? success "Lời giải"
        Cần $(1-p)^n<0.05$, tức $n>\frac{\ln0.05}{\ln(1-p)}$.

        - $p=0.3$: $n>8.4$, cần 9 câu.
        - $p=0.01$: $n>298.1$, cần 299 câu.

        Câu hỏi quá khó so với mô hình thì tốn rất nhiều mẫu mà không học được gì. Vì vậy người ta thường chọn những câu hỏi mà mô hình thỉnh thoảng làm được.

4. **(Khó)** Điểm có thể phụ thuộc vào chính mô hình. Chẳng hạn trừ điểm khi mô hình rời xa bản gốc: $r_\theta(a)=r(a)-\beta\log\frac{\pi_\theta(a)}{\pi_{\text{ref}}(a)}$. Khi đó Định lý C1.1 có thêm số hạng nào? Chứng minh rằng trong trường hợp này số hạng đó bằng 0.

    ??? success "Lời giải"
        Đạo hàm của tích $\pi_\theta(a)\,r_\theta(a)$ có thêm phần $\pi_\theta(a)\nabla_\theta r_\theta(a)$, nên

        $$
        \nabla_\theta J=\mathbb E\big[r_\theta(a)\nabla_\theta\log\pi_\theta(a)\big]+\mathbb E\big[\nabla_\theta r_\theta(a)\big] .
        $$

        Ở đây $\nabla_\theta r_\theta(a)=-\beta\nabla_\theta\log\pi_\theta(a)$, và trung bình của nó bằng 0 theo Định lý A2.2. Vậy cứ coi $r_\theta(a)$ là một con số cố định khi tính đạo hàm, kết quả trung bình vẫn đúng. Bài D4 dùng điều này.
