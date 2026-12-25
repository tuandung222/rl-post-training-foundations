# D1. LLM là một policy

!!! abstract "Học xong bài này"
    - Biết "hành động" của LLM là gì: một token, hay cả câu trả lời.
    - Thấy hai cách hiểu cho cùng một đạo hàm, và biết khi nào chúng vẫn dẫn tới hai cách làm khác nhau.
    - Hiểu SFT đang tối ưu điều gì, và vì sao nó chép luôn cả lỗi của người viết mẫu.

    **Cần biết trước:** [bài A2](../a-on-toan/02-softmax-log.md) và [bài B1](../b-nen-tang-rl/01-bandit.md). Chứng minh ở mục 5 dùng thêm [bài A4](../a-on-toan/04-kl.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Hỏi $17+25$, mô hình viết token "4" rồi token "2". Đó là một hành động hay hai hành động? Hai cách hiểu có dẫn tới hai đạo hàm khác nhau không?
    2. Dữ liệu SFT có 10 lời giải cho cùng một câu hỏi, 9 đúng và 1 sai. Huấn luyện thật lâu thì mô hình trả lời đúng bao nhiêu phần trăm?

## 1. Hai cách hiểu một câu trả lời

Từ bài 0 tới giờ, mô hình chọn một trong ba đáp án. LLM thật không chọn cả câu một lúc. Nó viết từng token: nhìn câu hỏi và phần đã viết, tính xác suất cho mọi token có thể đứng tiếp theo, bốc một token, viết xuống, rồi lặp lại.

Nói bằng từ của RL thì **policy** là thứ nhận vào một tình huống và trả về xác suất của từng hành động. LLM làm đúng việc đó. Nhưng hành động là gì thì có hai cách hiểu:

| | Cả câu là một hành động | Mỗi token là một hành động |
|---|---|---|
| Tình huống | câu hỏi | câu hỏi và phần đã viết |
| Số hành động để chọn | mọi câu có thể viết ra | mọi token trong từ vựng |
| Số lần chọn | 1 | bằng số token |
| Giống bài toán nào | bandit ở bài B1 | nhiều bước, như ở phần B |

Cách bên trái đơn giản, vì mọi thứ ở bài 0 dùng lại được nguyên vẹn. Cách bên phải sát với những gì máy thật sự tính. Dùng cách nào?

## 2. Cùng một xác suất

Hỏi $17+25$. Để tính tay được, giả sử mô hình chỉ phân vân ở mỗi token giữa hai lựa chọn:

- Token đầu: "4" với xác suất $0.75$, "3" với xác suất $0.25$.
- Sau "4": "2" với xác suất $0.8$, "1" với xác suất $0.2$.
- Sau "3": "2" và "1", mỗi token $0.5$.

![Cây các câu trả lời hai token](../assets/d1-cay-token.svg)

*Mỗi đường đi từ trái sang phải là một câu trả lời. Xác suất của câu là tích các số trên đường đi.*

| Câu trả lời | Tính theo từng token | Xác suất cả câu | Điểm |
|---|---|---:|---:|
| "42" | $0.75\times0.8$ | 0.6 | 1 |
| "41" | $0.75\times0.2$ | 0.15 | 0 |
| "32" | $0.25\times0.5$ | 0.125 | 0 |
| "31" | $0.25\times0.5$ | 0.125 | 0 |

Cột thứ ba cộng lại bằng 1. Vậy bốn câu này đúng là bốn "đáp án" như ở bài 0. Bảng xác suất của chúng không được lưu sẵn ở đâu cả, mà là kết quả của phép nhân dọc theo cây.

## 3. Cùng một đạo hàm

Điểm trung bình là $J=0.6$. Tăng logit của token "4" ở bước đầu thì $J$ thay đổi thế nào?

**Hiểu theo cả câu.** Tăng logit đó thêm $0.1$. Xác suất của "4" lên $0.7683$, nên xác suất của "42" lên $0.7683\times0.8=0.6146$. Điểm trung bình tăng $0.0146$, tức khoảng $0.15$ cho mỗi đơn vị logit.

**Hiểu theo từng token.** Lấy log thì tích thành tổng:

$$
\log\pi(\text{"42"})=\log\pi(\text{"4"})+\log\pi(\text{"2"}\mid\text{"4"}) .
$$

Logit của "4" ở bước đầu chỉ có mặt trong số hạng thứ nhất. Theo bài A2, đạo hàm của số hạng đó là $1-0.75=0.25$. Bài A2 cũng cho công thức $\nabla J=\mathbb E[r\,\nabla\log\pi]$. Chỉ câu "42" có điểm, và nó được viết ra với xác suất $0.6$:

$$
0.6\times1\times0.25=0.15 .
$$

Hai cách ra cùng một số. Đáp án câu dự đoán đầu: **hiểu thế nào cũng được, đạo hàm như nhau**.

!!! theorem "Định lý D1.1 (cả câu hay từng token)"
    Gọi $x$ là câu hỏi, $y=(y_1,\dots,y_T)$ là câu trả lời, và $y_{<t}$ là phần đã viết trước token $t$. Giả sử số câu trả lời là hữu hạn, mỗi câu có xác suất dương, và điểm $r(y)$ không phụ thuộc $\theta$. Khi đó

    $$
    \nabla_\theta\log\underbrace{\pi_\theta(y\mid x)}_{\text{cả câu}}=\sum_{t=1}^T\nabla_\theta\log\underbrace{\pi_\theta(y_t\mid x,y_{<t})}_{\text{từng token}},
    $$

    và

    $$
    \nabla_\theta\,\mathbb E_{y\sim\pi_\theta}[r(y)]=\mathbb E_{y\sim\pi_\theta}\Big[r(y)\sum_{t=1}^T\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\Big] .
    $$

??? proof "Chứng minh"
    Mô hình viết từng token, nên $\pi_\theta(y\mid x)=\prod_t\pi_\theta(y_t\mid x,y_{<t})$. Lấy log thì tích thành tổng, rồi lấy đạo hàm từng số hạng, được công thức thứ nhất.

    Coi cả câu là một hành động thì $\nabla_\theta\mathbb E[r(y)]=\mathbb E[r(y)\nabla_\theta\log\pi_\theta(y\mid x)]$, như ở mục 5 bài A2. Thay công thức thứ nhất vào, được công thức thứ hai. $\blacksquare$

Vì vậy trong paper, bạn sẽ thấy tác giả viết $\pi(y\mid x)$ cho cả câu, rồi trong code lại cộng log xác suất của từng token. Hai chỗ đó nói cùng một chuyện.

## 4. Vậy khi nào hai cách khác nhau

Đạo hàm chính xác thì như nhau. Khác biệt xuất hiện khi ta **sửa** công thức để học được tốt hơn:

| Việc | Hiểu theo cả câu | Hiểu theo từng token |
|---|---|---|
| Chấm điểm | mọi token nhận chung một điểm: RLOO, GRPO | mỗi token có thể nhận một điểm riêng: PPO có critic (bài C2) |
| Dùng lại mẫu của mô hình cũ | một tỉ số xác suất cho cả câu: GSPO | mỗi token một tỉ số riêng: PPO, GRPO (bài C5) |

Dòng thứ hai cần giải thích thêm. Sau vài lần cập nhật, mô hình đã đổi, mà ta vẫn muốn học tiếp từ những câu do mô hình **cũ** viết. Muốn vậy, mỗi câu phải được nhân thêm tỉ số $\frac{\text{xác suất theo mô hình mới}}{\text{xác suất theo mô hình cũ}}$. Tính tỉ số cho cả câu hay cho từng token thì khác nhau nhiều: mỗi token chỉ lệch 1%, tỉ số $1.01$, thì một câu 100 token có tỉ số $1.01^{100}\approx2.7$. [Bài F4](../f-grpo/04-gspo.md) bàn riêng về chỗ này.

So với một trò chơi thông thường, LLM còn có ba điểm khác:

- **Không có may rủi từ bên ngoài.** Chọn token "4" thì tình huống kế tiếp chắc chắn là phần cũ thêm "4". Mọi ngẫu nhiên đều do chính mô hình bốc ra. (Nếu mô hình được gọi công cụ hoặc trò chuyện nhiều lượt thì không còn đúng.)
- **Điểm thường chỉ có ở cuối**, khi câu đã viết xong. Vì vậy khó biết token nào có công, token nào có lỗi.
- **Dừng lại cũng là một hành động.** Có một token đặc biệt nghĩa là "hết câu". Viết dài hay ngắn là do policy quyết định, nên RL sửa được cả độ dài. Nếu câu dài hay được điểm cao thì mô hình sẽ học viết dài.

## 5. Dùng ngay: SFT chép lại tần suất

Với cách hiểu này, SFT cũng rõ ra. Loss của SFT là trung bình của $-\log\pi$ trên dữ liệu mẫu. Nó dẫn mô hình tới đâu?

Xét token đầu. Trong 10 lời giải mẫu có 9 bài viết "4" và 1 bài viết "3". Gọi $p$ là xác suất mô hình viết "4". Xác suất để mô hình viết ra đúng cả 10 bài mẫu là $p^9(1-p)$. Loss là trung bình của $-\log$:

$$
\text{loss}(p)=-0.9\log p-0.1\log(1-p) .
$$

| $p$ | 0.5 | 0.75 | 0.8 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|
| loss | 0.693 | 0.398 | 0.362 | **0.325** | 0.346 |

Thấp nhất ở $0.9$, đúng bằng tần suất trong dữ liệu. Kiểm tra bằng đạo hàm: $-\frac{0.9}p+\frac{0.1}{1-p}=0$ khi $p=0.9$.

Cách chọn mô hình làm cho dữ liệu dễ xảy ra nhất gọi là **maximum likelihood**. SFT chính là nó.

!!! theorem "Mệnh đề D1.2 (SFT học ra tần suất)"
    Xét một chỗ viết dở cố định, và gọi $q_a$ là tần suất của token $a$ ngay sau chỗ đó trong dữ liệu. Trong mọi phân phối $p$ trên các token, trung bình của $-\log p_a$ trên dữ liệu nhỏ nhất khi và chỉ khi $p=q$.

??? proof "Chứng minh"
    Trung bình đó là $-\sum_aq_a\log p_a$, tức cross-entropy. Tách ra:

    $$
    -\sum_aq_a\log p_a=\underbrace{-\sum_aq_a\log q_a}_{\text{không phụ thuộc }p}+\underbrace{\sum_aq_a\log\frac{q_a}{p_a}}_{\mathrm{KL}(q\,\|\,p)} .
    $$

    Nếu có token $a$ với $q_a>0$ mà $p_a=0$ thì vế trái là vô hạn, chắc chắn không nhỏ nhất. Ngược lại, tổng thứ hai không âm và chỉ bằng 0 khi $p=q$, theo lập luận ở Định lý A4.1. $\blacksquare$

Đáp án câu dự đoán thứ hai: **khoảng 90%**, không phải 100%. (Cả 9 bài đúng đều viết "2" sau "4", nên sau "4" mô hình học viết "2" với xác suất 1, và cả câu là $0.9\times1$.) SFT không biết bài nào đúng bài nào sai. Nó chép lại cả tỉ lệ sai của người viết mẫu. Với mô hình thật thì con số này chỉ gần đúng, vì mọi câu hỏi dùng chung tham số và huấn luyện thường dừng sớm. Ngoài ra ta đang bốc mẫu đúng theo xác suất đã học. Hạ nhiệt độ khi sinh (bài tập 4) thì tỉ lệ đúng có thể cao hơn.

RL thì có điểm. Câu sai được 0 điểm, nên nếu không bị phạt gì thêm, đích đến của nó là 100% câu "42", dù dữ liệu ban đầu có lẫn bài sai. Đó là lý do người ta làm RL **sau** SFT: SFT đưa mô hình tới mức của người viết mẫu, RL đẩy tiếp từ đó.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Xác suất của câu là tích xác suất các token, nên $\nabla\log\pi$ của câu là tổng $\nabla\log\pi$ của các token. Hiểu theo cách nào thì đạo hàm cũng như nhau.
    2. Hai cách chỉ khác nhau khi ta chấm điểm riêng cho từng token hoặc dùng lại mẫu cũ: một con số cho cả câu, hay mỗi token một con số.
    3. SFT là maximum likelihood: nó học ra tần suất trong dữ liệu, kể cả phần sai.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [D2](02-reward-model.md): con người chỉ nói "câu này hơn câu kia" thì lấy điểm ở đâu ra. Nếu bạn đi đường GRPO trong [đề cương](../de-cuong.md) thì bài tiếp theo là [F1](../f-grpo/01-rloo.md).

---

## 6. Câu càng dài, đạo hàm càng dao động

*Dùng lại ở bài F3.*

Lấy một trường hợp cực đoan: mỗi token là một lần chọn giữa hai lựa chọn 50/50, và mọi token dùng chung một logit $\theta$. Theo bài A2, mỗi token góp vào $\nabla\log\pi$ một số $+0.5$ hoặc $-0.5$.

Câu có $T$ token thì tổng của $T$ số như vậy. Trung bình vẫn là 0, nhưng bình phương trung bình là $0.25\,T$:

| Số token | 1 | 4 | 100 | 400 |
|---|---:|---:|---:|---:|
| Trung bình của bình phương | 0.25 | 1 | 25 | 100 |
| Độ lớn thường gặp (căn bậc hai) | 0.5 | 1 | 5 | 10 |

Câu dài gấp 4 thì lực đẩy từ một câu trả lời mạnh gấp đôi, dù điểm không đổi.

!!! theorem "Mệnh đề D1.3 (dao động cộng dồn theo token)"
    Với các giả thiết của Định lý D1.1, và nối thêm token "hết câu" với xác suất 1 vào các câu ngắn cho đủ $T$ token:

    $$
    \mathbb E_y\big\|\nabla_\theta\log\pi_\theta(y\mid x)\big\|^2=\sum_{t=1}^T\mathbb E_y\big\|\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\big\|^2 .
    $$

??? proof "Chứng minh"
    Đặt $g_t=\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})$. Khai triển $\big\|\sum_tg_t\big\|^2$ thì có các bình phương $\|g_t\|^2$, và các tích chéo $g_s^\top g_t$ với $s<t$.

    Cố định phần đã viết trước token $t$. Khi đó $g_s$ là một vector đã biết, còn trung bình của $g_t$ bằng 0 theo Định lý A2.2. Vậy trung bình của mọi tích chéo bằng 0, chỉ còn các bình phương. $\blacksquare$

Đây là một lý do nữa để trừ baseline khi câu trả lời dài. Nếu mọi câu đều được khoảng 1 điểm mà không trừ gì, thì câu 400 token xô mô hình đi rất mạnh theo một hướng ngẫu nhiên. Trừ điểm trung bình thì trọng số gần 0, và cú xô đó gần như biến mất.

## 7. Tự chạy thử

Đoạn code tính đạo hàm theo cả ba logit bằng hai cách: vặn thử từng logit rồi xem $J$ của cả câu đổi bao nhiêu, và cộng theo từng token như Định lý D1.1.

```python
import numpy as np

# logit của "4" so với "3"; của "2" so với "1" sau "4"; của "2" so với "1" sau "3"
z = np.log([0.75 / 0.25, 0.8 / 0.2, 0.5 / 0.5])
sig = lambda x: 1 / (1 + np.exp(-x))


def cac_cau(z):
    p4, p2_sau4, p2_sau3 = sig(z)
    return np.array(
        [p4 * p2_sau4, p4 * (1 - p2_sau4), (1 - p4) * p2_sau3, (1 - p4) * (1 - p2_sau3)]
    )


diem = np.array([1.0, 0.0, 0.0, 0.0])  # 42, 41, 32, 31
h = 1e-5
ca_cau = [(cac_cau(z + h * e) @ diem - cac_cau(z - h * e) @ diem) / (2 * h) for e in np.eye(3)]

# mỗi câu: đạo hàm của log xác suất từng token theo ba logit
p = sig(z)
nabla = np.array(
    [[1 - p[0], 1 - p[1], 0], [1 - p[0], -p[1], 0], [-p[0], 0, 1 - p[2]], [-p[0], 0, -p[2]]]
)
tung_token = (cac_cau(z) * diem) @ nabla
print("theo cả câu:   ", np.round(ca_cau, 4))
print("theo từng token:", tung_token.round(4))
```

Logit thứ ba có đạo hàm bằng 0: viết "3" rồi thì viết gì tiếp cũng sai, nên không có gì để học ở đó.

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"RL cho LLM là bài toán một bước, nên phần B không cần thiết."** Hiểu theo cả câu thì đúng là một bước. Nhưng critic, GAE và việc chấm điểm cho từng token đều cần cách hiểu nhiều bước.
    - **"SFT dạy mô hình trả lời đúng."** SFT dạy mô hình trả lời **giống dữ liệu**. Dữ liệu đúng tới đâu thì đích đến của nó đúng tới đó.
    - **"Xác suất của câu trả lời cho biết nó tốt hay xấu."** Câu dài thì xác suất nhỏ, vì là tích của nhiều số nhỏ hơn 1. Nó không nói gì về chất lượng.

## 9. Bài tập

1. **(Cơ bản)** Trong ví dụ ở mục 2, tính đạo hàm của $J$ theo logit của token "2" đứng sau "4".

    ??? success "Lời giải"
        Đạo hàm của $\log\pi(\text{"2"}\mid\text{"4"})$ theo logit này là $1-0.8=0.2$. Chỉ câu "42" có điểm:

        $0.6\times1\times0.2=0.12$.

2. **(Cơ bản)** Một câu trả lời có 1000 token, mỗi token được viết với xác suất $0.99$. Xác suất của cả câu là bao nhiêu? Vì sao code luôn lưu log xác suất?

    ??? success "Lời giải"
        $0.99^{1000}\approx4.3\times10^{-5}$, log của nó là $1000\ln0.99=-10.05$.

        Token thật thường có xác suất thấp hơn nhiều, nên tích nhanh chóng nhỏ tới mức máy tính làm tròn thành 0. Cộng các log thì không gặp chuyện đó.

3. **(Trung bình)** Dữ liệu có 7 bài "42", 2 bài "41" và 1 bài "32". Huấn luyện SFT thật lâu thì mô hình viết từng câu với xác suất bao nhiêu? Tính theo từng token, rồi kiểm tra lại với cả câu.

    ??? success "Lời giải"
        Token đầu: "4" có $9/10$. Sau "4": "2" có $7/9=0.778$. Sau "3": "2" có $1/1=1$.

        Cả câu: "42" $0.9\times\frac79=0.7$, "41" $0.9\times\frac29=0.2$, "32" $0.1$, "31" $0$. Đúng bằng tần suất của từng câu trong dữ liệu. Học đúng tần suất ở mọi token thì cũng đúng tần suất ở cả câu.

4. **(Khó)** Khi sinh mẫu, người ta hay chỉnh **nhiệt độ**. Với nhiệt độ $0.5$, xác suất của mỗi token tỉ lệ với **bình phương** xác suất gốc. Giả sử ta bốc token đầu của ví dụ ở nhiệt độ $0.5$, nhưng lại tính $\nabla\log\pi$ bằng xác suất gốc $(0.75,\ 0.25)$. Mọi câu trả lời đều được 1 điểm. Trung bình lực đẩy lên logit "4" là bao nhiêu? Đáng ra phải là bao nhiêu?

    ??? success "Lời giải"
        Bình phương: $0.5625$ và $0.0625$, chia cho tổng được $0.9$ và $0.1$.

        Lực đẩy trung bình: $0.9\times0.25+0.1\times(-0.75)=0.15$.

        Mọi câu có cùng điểm thì đáng ra phải bằng **0**. Ở đây mô hình bị đẩy về phía "4" dù không ai khen nó: mẫu không được bốc từ đúng $\pi$ mà ta lấy đạo hàm. Cách chữa: tính log xác suất ở cùng nhiệt độ với lúc sinh, hoặc nhân thêm tỉ số xác suất như ở bài A6.
