# Bài 0. Một câu hỏi, ba đáp án

!!! abstract "Học xong bài này"
    - Làm trọn một lần "huấn luyện bằng RL" với giấy bút và máy tính bỏ túi.
    - Tự suy ra công thức cho biết phải đẩy xác suất nào lên, xác suất nào xuống, và đẩy mạnh bao nhiêu.
    - Biết ví dụ này đã đơn giản hóa những gì, và mỗi phần sau của repo xử lý chuyện gì.

    **Cần biết trước:** đạo hàm của $e^x$ và đạo hàm của một phân số. Không cần biết gì về RL.

    **Cách đọc:** đọc một mạch, khoảng 30 phút. Có máy tính bỏ túi bên cạnh thì tốt hơn.

!!! predict "Dự đoán trước khi đọc"
    1. Mô hình trả lời đúng với xác suất 0.3. Hai đáp án sai đang có xác suất 0.5 và 0.2. Ta đẩy mô hình một bước về phía đáp án đúng. Hai đáp án sai có mất cùng một lượng xác suất không?
    2. Mô hình A trả lời đúng 30% số lần, mô hình B chỉ 1%. Huấn luyện theo cùng một cách, mô hình nào tiến bộ nhanh hơn trong những bước đầu?

## 1. Mô hình trả lời sai thì sửa thế nào

Hỏi một mô hình ngôn ngữ: *thủ đô của Úc là gì?* Để tính được bằng tay, ta giả sử nó chỉ có ba câu trả lời. Mỗi lần hỏi, nó chọn ngẫu nhiên một câu theo các xác suất sau:

| Đáp án | Xác suất | Điểm |
|---|---:|---:|
| Sydney | 0.5 | 0 |
| Canberra | 0.3 | 1 |
| Melbourne | 0.2 | 0 |

Đáp án đúng là Canberra, nên chỉ nó được 1 điểm.

Hỏi thật nhiều lần thì trung bình mỗi lần được bao nhiêu điểm? Một nửa số lần được 0, 30% số lần được 1, 20% số lần được 0:

$$
J=0.5\times0+0.3\times1+0.2\times0=0.3 .
$$

Gọi con số này là $J$. Việc của cả repo là **làm cho $J$ tăng lên**.

Nghe thì dễ: đặt xác suất của Canberra thành 1 là xong. Vướng ở chỗ ta không được đặt trực tiếp như vậy. Một mô hình không lưu sẵn bảng xác suất. Nó tính ra xác suất từ những con số khác, và ta chỉ sửa được những con số đó.

## 2. Những con số mà ta được sửa

Với mỗi đáp án, mô hình xuất ra một số bất kỳ, gọi là **logit**, ký hiệu $z$. Logit có thể âm, có thể lớn hơn 1, nên chưa phải là xác suất. Muốn thành xác suất thì làm hai việc:

1. Lấy $e^z$ để mọi số đều dương. Gọi kết quả là **trọng số**.
2. Chia cho tổng để cộng lại bằng 1.

Phép biến đổi này tên là **softmax**. Trong bài này, ta giả sử sửa thẳng được các logit. Ở một LLM thật, logit lại được tính ra từ hàng tỉ **tham số**, và thứ được sửa là các tham số đó.

Ví dụ của ta ứng với các logit sau:

| Đáp án | Logit $z$ | Trọng số $e^z$ | Xác suất $\pi=e^z/\text{tổng}$ |
|---|---:|---:|---:|
| Sydney | 1.609 | 5 | 0.5 |
| Canberra | 1.099 | 3 | 0.3 |
| Melbourne | 0.693 | 2 | 0.2 |
| **Tổng** | | **10** | **1** |

Trong RL, bảng xác suất này gọi là **policy** và thường được viết bằng chữ $\pi$. Nó không liên quan tới số $3.14$.

**Thử vặn một nút.** Tăng logit của Canberra thêm $0.1$, giữ nguyên hai logit kia. Trọng số của nó thành $3\times e^{0.1}\approx3.316$, tổng thành $10.316$:

| Đáp án | Xác suất cũ | Xác suất mới |
|---|---:|---:|
| Sydney | 0.5 | $5/10.316=0.485$ |
| Canberra | 0.3 | $3.316/10.316=0.321$ |
| Melbourne | 0.2 | $2/10.316=0.194$ |

Điểm trung bình tăng từ $0.3$ lên $0.321$. Để ý hai đáp án sai cũng giảm, dù ta không đụng tới logit của chúng. Lý do là tổng tăng, nên phần của chúng nhỏ đi.

Bây giờ thử lần lượt từng nút, mỗi lần tăng $0.1$ từ trạng thái ban đầu:

| Tăng logit của | Điểm trung bình mới | Thay đổi | Chia cho $0.1$ |
|---|---:|---:|---:|
| Sydney | 0.285 | $-0.015$ | $-0.15$ |
| Canberra | 0.321 | $+0.021$ | $+0.21$ |
| Melbourne | 0.294 | $-0.006$ | $-0.06$ |

Cột cuối cho biết **tốc độ** thay đổi của điểm khi vặn từng nút. Đây chính là đạo hàm riêng của $J$ theo từng logit, ước lượng bằng cách thử. Muốn điểm tăng thì vặn Canberra lên, vặn Sydney và Melbourne xuống, và nên vặn Sydney mạnh hơn Melbourne.

## 3. Tính ba con số đó bằng đạo hàm

Với ba nút thì thử từng cái cũng được. Một LLM thật có hàng tỉ nút, nên ta cần công thức.

Vì chỉ Canberra được điểm nên $J$ đúng bằng xác suất của Canberra. Viết $T$ cho tổng các trọng số:

$$
J=\pi_{\text{Can}}=\frac{e^{z_{\text{Can}}}}{T},\qquad T=e^{z_{\text{Syd}}}+e^{z_{\text{Can}}}+e^{z_{\text{Mel}}} .
$$

**Theo logit của Canberra.** Biến này có mặt ở cả tử và mẫu. Dùng quy tắc đạo hàm của phân số:

$$
\frac{\partial J}{\partial z_{\text{Can}}}
=\frac{e^{z_{\text{Can}}}\,T-e^{z_{\text{Can}}}\,e^{z_{\text{Can}}}}{T^2}
=\pi_{\text{Can}}-\pi_{\text{Can}}^2
=0.3-0.09=0.21 .
$$

**Theo logit của Sydney.** Biến này chỉ có mặt ở mẫu:

$$
\frac{\partial J}{\partial z_{\text{Syd}}}
=-\frac{e^{z_{\text{Can}}}\,e^{z_{\text{Syd}}}}{T^2}
=-\pi_{\text{Can}}\,\pi_{\text{Syd}}
=-0.3\times0.5=-0.15 .
$$

Melbourne tương tự: $-0.3\times0.2=-0.06$. Cả ba đều trùng với kết quả thử ở mục 2.

**Gộp thành một công thức.** Ba kết quả trông khác nhau, nhưng thật ra cùng một dạng. Điểm mấu chốt: $\pi_{\text{Can}}$ chính là $J$. Thay vào:

- Canberra: $\pi_{\text{Can}}-\pi_{\text{Can}}^2=\pi_{\text{Can}}\,(1-J)$, và $1$ là điểm của Canberra.
- Sydney: $-\pi_{\text{Can}}\,\pi_{\text{Syd}}=\pi_{\text{Syd}}\,(0-J)$, và $0$ là điểm của Sydney.

Cả hai đều là *xác suất* nhân với *điểm trừ trung bình*. Tính lại theo cách này:

| Đáp án $a$ | Xác suất $\pi_a$ | Điểm trừ trung bình $r_a-J$ | Nhân lại |
|---|---:|---:|---:|
| Sydney | 0.5 | $0-0.3=-0.3$ | $-0.15$ |
| Canberra | 0.3 | $1-0.3=+0.7$ | $+0.21$ |
| Melbourne | 0.2 | $0-0.3=-0.3$ | $-0.06$ |

Quy luật này đúng với mọi số đáp án và mọi cách cho điểm, không chỉ điểm 0 và 1:

!!! theorem "Mệnh đề 0.1 (đạo hàm của điểm trung bình)"
    Cho các đáp án $a$ có điểm $r_a$, xác suất $\pi_a$ tính bằng softmax từ các logit $z_a$, và $J=\sum_a\pi_ar_a$. Khi đó

    $$
    \frac{\partial J}{\partial z_a}=\underbrace{\pi_a}_{\text{hay được chọn tới đâu}}\;\underbrace{(r_a-J)}_{\text{hơn hay kém trung bình}} .
    $$

??? proof "Chứng minh"
    Làm lại phép tính ở trên cho hai đáp án $a$, $b$ bất kỳ:

    $$
    \frac{\partial\pi_b}{\partial z_a}=\begin{cases}\pi_a-\pi_a^2&\text{nếu }b=a,\\-\pi_b\,\pi_a&\text{nếu }b\neq a.\end{cases}
    $$

    Cả hai trường hợp đều có phần $-\pi_b\pi_a$. Riêng $b=a$ có thêm $\pi_a$. Nhân với điểm $r_b$ rồi cộng qua mọi $b$:

    $$
    \frac{\partial J}{\partial z_a}=\sum_br_b\frac{\partial\pi_b}{\partial z_a}=r_a\pi_a-\pi_a\underbrace{\sum_br_b\pi_b}_{J}=\pi_a(r_a-J). \qquad\blacksquare
    $$

Đọc bằng lời:

- Đáp án **hơn** điểm trung bình thì logit được đẩy lên, **kém** thì bị đẩy xuống. Không cần biết điểm tuyệt đối cao hay thấp, chỉ cần so với trung bình.
- Khi hơn kém trung bình như nhau, đáp án **hay được chọn** bị đẩy mạnh hơn. Sydney và Melbourne sai như nhau, nhưng Sydney hay xuất hiện hơn nên bị đẩy xuống mạnh hơn.

Ý "so với trung bình" sẽ gặp lại nhiều lần, dưới các tên *baseline*, *advantage*, và là chữ R (*relative*) trong GRPO.

## 4. Đi nhiều bước

Mỗi bước huấn luyện là vặn mọi logit một đoạn theo đạo hàm của nó:

$$
z_a\leftarrow z_a+\eta\,\frac{\partial J}{\partial z_a} .
$$

$\eta$ là **learning rate**, tức vặn mạnh hay nhẹ. Lấy $\eta=1$ và tính bước đầu tiên:

| Đáp án | Logit cũ | Cộng thêm | Logit mới | Trọng số mới | Xác suất mới |
|---|---:|---:|---:|---:|---:|
| Sydney | 1.609 | $-0.15$ | 1.459 | 4.302 | 0.435 |
| Canberra | 1.099 | $+0.21$ | 1.309 | 3.702 | 0.374 |
| Melbourne | 0.693 | $-0.06$ | 0.633 | 1.883 | 0.190 |

Điểm trung bình tăng từ $0.3$ lên $0.374$. Bạn vừa chạy xong một bước RL.

Đáp án câu dự đoán đầu: **không** bằng nhau. Sydney mất $0.065$, Melbourne chỉ mất $0.010$.

Lặp lại, mỗi bước tính lại đạo hàm với các xác suất mới:

| Bước | 0 | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| $J$ | 0.30 | 0.37 | 0.46 | 0.56 | 0.73 | 0.89 | 0.96 |

![Xác suất của ba đáp án qua các bước huấn luyện](assets/0-ba-dap-an.svg)

*Canberra tăng nhanh trong khoảng 10 bước đầu, rồi chậm dần.*

Vì sao chậm dần? Khi chỉ một đáp án được điểm, đạo hàm theo logit của nó là $p(1-p)$, với $p$ là xác suất trả lời đúng. Khi $p$ gần 1 thì $1-p$ gần 0, không còn gì để sửa.

## 5. Khởi đầu quá kém thì học rất chậm

Công thức $p(1-p)$ còn nói một điều nữa: nó cũng gần 0 khi $p$ gần **0**. Chạy lại đúng phép tính trên với các điểm xuất phát khác nhau, giữ Melbourne ở $0.2$, phần còn lại là Sydney:

| Xác suất đúng ban đầu | Đạo hàm ở bước đầu | Số bước để vượt $0.5$ |
|---:|---:|---:|
| 0.3 | 0.21 | 3 |
| 0.1 | 0.09 | 9 |
| 0.01 | 0.0099 | 69 |
| 0.001 | 0.001 | 627 |

Đáp án câu dự đoán thứ hai: mô hình A, khởi đầu ở 30%, tiến nhanh hơn nhiều. RL **khuếch đại** những gì mô hình thỉnh thoảng làm được. Nếu mô hình gần như không bao giờ trả lời đúng thì chẳng có gì để khuếch đại.

Đây là một lý do người ta thường cho mô hình học theo lời giải mẫu trước (supervised fine-tuning, SFT), rồi mới dùng RL.

## 6. Ví dụ này đã đơn giản hóa những gì

Ta vừa làm RL chỉ với đạo hàm. Vậy sao còn cần 34 bài nữa? Vì với một LLM thật, năm điều sau không còn đúng.

**Điều quan trọng nhất: ta đã cộng qua mọi đáp án.** Có ba đáp án thì cộng được. Một câu trả lời thật dài 100 token, mỗi token chọn trong khoảng $50\,000$ từ, nên số câu trả lời có thể có là

$$
50\,000^{100}\approx10^{470} .
$$

Không máy nào cộng nổi. Ta chỉ có thể cho mô hình sinh ra **vài** câu, chấm điểm, rồi đoán $J$ và đạo hàm của nó từ vài câu đó. Đoán như vậy đáng tin tới đâu? Đó là câu hỏi mở đầu bài [A1](a-on-toan/01-ky-vong.md).

| Trong ví dụ | Với LLM thật | Học ở |
|---|---|---|
| Cộng qua mọi đáp án | Chỉ chấm được vài mẫu, nên kết quả dao động | A1, A3, C1 đến C3 |
| Bước dài cỡ nào cũng được | Bước quá dài có thể làm hỏng cả mô hình | C4, C5 |
| Mỗi câu hỏi có ba logit riêng | Mọi câu hỏi dùng chung bộ tham số. Sửa câu này có thể làm hỏng câu kia, nên phải giữ mô hình ở gần bản gốc | D3 |
| Điểm luôn đúng | Điểm thường do một mô hình khác chấm, và nó có thể chấm sai | D2, D5 |
| Biết điểm của từng đáp án | Đôi khi chỉ biết "câu này hơn câu kia" | D2, E1 |

!!! abstract "Nếu chỉ nhớ ba điều"
    1. RL trong post-training là làm tăng điểm trung bình $J$, bằng cách vặn những con số tạo ra xác suất.
    2. Đạo hàm theo mỗi logit là *xác suất nhân với điểm trừ trung bình*. Hơn trung bình thì đẩy logit lên, kém thì đẩy xuống.
    3. RL khuếch đại điều mô hình đã làm được đôi lần. Càng hiếm khi đúng thì học càng chậm.

## 7. Tự chạy thử

Đoạn code in lại bảng ở mục 4. Thử hai việc: đổi `eta` thành `5`, rồi đổi điểm của Sydney thành `0.9`. Ở lần thử thứ hai, vì sao xác suất của Sydney lúc đầu tăng, rồi sau đó lại giảm?

```python
import numpy as np

z = np.log([5.0, 3.0, 2.0])  # logit của Sydney, Canberra, Melbourne
r = np.array([0.0, 1.0, 0.0])  # điểm
eta = 1.0
for step in range(21):
    pi = np.exp(z) / np.exp(z).sum()
    J = (pi * r).sum()
    if step in (0, 1, 2, 3, 5, 10, 20):
        print(step, pi.round(3), "J =", J.round(3))
    z = z + eta * pi * (r - J)
```

??? success "Trả lời câu hỏi trên"
    Lúc đầu $J=0.5\times0.9+0.3\times1=0.75$. Sydney được $0.9$, hơn trung bình, nên logit của nó được đẩy lên, và xác suất cũng tăng.

    Từ khoảng bước 7, xác suất của Sydney giảm dù logit của nó vẫn đang tăng. Lý do: logit của Canberra tăng nhanh hơn, mà xác suất phụ thuộc vào **mọi** logit qua phép chia cho tổng. Tới khi $J$ vượt $0.9$ thì chính logit của Sydney cũng bị đẩy xuống.

    Vậy công thức ở mục 3 cho biết hướng đẩy của **logit**. Xác suất đi theo hướng nào còn tùy các logit khác.

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Đáp án được điểm dương thì được đẩy lên."** Phải **hơn trung bình** thì logit mới được đẩy lên. Trong bài tập 1, Sydney được $0.2$ điểm mà vẫn bị đẩy xuống.
    - **"RL dạy mô hình kiến thức mới."** Trong ví dụ này nó chỉ dồn xác suất về đáp án mà mô hình vốn đã có thể sinh ra.

## 9. Bài tập

1. **(Cơ bản)** Người chấm cho Sydney $0.2$ điểm vì ít ra cũng là một thành phố của Úc. Canberra vẫn $1$, Melbourne vẫn $0$. Tính $J$ và ba đạo hàm.

    ??? success "Lời giải"
        $J=0.5\times0.2+0.3\times1=0.4$.

        - Sydney: $0.5\times(0.2-0.4)=-0.10$
        - Canberra: $0.3\times(1-0.4)=+0.18$
        - Melbourne: $0.2\times(0-0.4)=-0.08$

        Sydney được điểm dương nhưng kém trung bình, nên vẫn bị đẩy xuống.

2. **(Cơ bản)** Cộng ba đạo hàm ở mục 3 lại. Được bao nhiêu? Chứng minh điều đó luôn đúng.

    ??? success "Lời giải"
        $-0.15+0.21-0.06=0$. Tổng quát: $\sum_a\pi_a(r_a-J)=\sum_a\pi_ar_a-J\sum_a\pi_a=J-J=0$.

        Có thể thấy trước điều này: cộng cùng một số vào mọi logit thì softmax không đổi, nên $J$ không đổi theo hướng đó.

3. **(Trung bình)** Cộng thêm 10 điểm cho **mọi** đáp án. Đạo hàm thay đổi thế nào?

    ??? success "Lời giải"
        $J$ cũng tăng đúng 10, nên $r_a-J$ giữ nguyên, và đạo hàm không đổi. Chỉ chênh lệch điểm giữa các đáp án là quan trọng.

        Điều này đúng khi cộng qua mọi đáp án. Khi chỉ lấy vài mẫu, cộng 10 điểm sẽ làm kết quả dao động rất mạnh. Bài C2 giải thích vì sao và cách chữa.

4. **(Khó)** Chỉ một đáp án được 1 điểm, các đáp án khác được 0. Xác suất trả lời đúng $p$ bằng bao nhiêu thì đạo hàm theo logit của đáp án đúng lớn nhất? Đối chiếu với đường cong ở mục 4.

    ??? success "Lời giải"
        Tìm cực đại của $p(1-p)=p-p^2$. Đạo hàm theo $p$ là $1-2p$, bằng 0 tại $p=\frac12$, và giá trị ở đó là $0.25$.

        Trên hình, đường của Canberra dốc nhất quanh mức $0.5$, ở khoảng bước 2 và 3.
