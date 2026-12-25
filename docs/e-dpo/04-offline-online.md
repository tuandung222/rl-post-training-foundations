# E4. Offline hay online

!!! abstract "Học xong bài này"
    - Biết dữ liệu cố định thiếu điều gì, và vì sao không loss nào bù lại được.
    - Hiểu online DPO: vẫn loss đó, nhưng mẫu do mô hình đang học viết ra.
    - Quyết định được khi nào DPO một lần là đủ, khi nào phải sinh mẫu mới.

    **Cần biết trước:** [bài D3](../d-rl-cho-llm/03-phat-kl.md), [bài E2](02-gradient-dpo.md) và mục 2 của [bài E3](03-ipo-kto-orpo-simpo.md). Mục 6 dùng thêm [bài C2](../c-policy-gradient/02-baseline-critic.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Dữ liệu so sánh chỉ có Canberra với Sydney, không có câu nào nhắc tới Melbourne. Một thuật toán đủ giỏi có suy ra được Melbourne tốt hay kém không?
    2. DPO và RL có phạt KL cùng xuất phát từ một bài toán. Với một câu xấu không có trong dữ liệu, cách nào ít bị câu đó chiếm chỗ hơn?

## 1. Điều dữ liệu không nói

Lấy lại các lần so sánh ở bài E1, nhưng bỏ hết những cặp có Melbourne. Chỉ còn Canberra thắng Sydney 8 trên 10 lần, tức Canberra hơn $\ln4=1.39$ điểm. Melbourne được mấy điểm? Không có dòng dữ liệu nào nói. Thử vài con số, giữ Canberra $1.39$, Sydney 0, và $\beta=1$:

| Điểm của Melbourne | Giải thích dữ liệu tốt tới đâu | Xác suất Melbourne ở mô hình tốt nhất |
|---:|---|---:|
| $-3$ | như nhau | 0.006 |
| 0 | như nhau | 0.105 |
| 2 | như nhau | 0.465 |
| 5 | như nhau | 0.946 |

Cột giữa không thay đổi, vì không lần so sánh nào đụng tới Melbourne. Cột cuối thì đi từ gần 0 tới gần 1. Đáp án câu dự đoán đầu: **không**. Thuật toán giỏi tới đâu cũng chỉ đoán được, dựa vào việc Melbourne giống những câu đã thấy như thế nào.

!!! theorem "Mệnh đề E4.1 (câu không có trong dữ liệu)"
    Gọi $y_0$ là một câu không có mặt trong cặp so sánh nào, với $0<\pi_{\text{ref}}(y_0)<1$. Với mọi bảng điểm $r$ và mọi $q\in(0,1)$, có bảng điểm $r'$ chỉ khác $r$ ở $y_0$, giải thích dữ liệu y hệt $r$, mà mô hình tốt nhất theo $r'$ viết $y_0$ với xác suất đúng bằng $q$.

??? proof "Chứng minh"
    Loss của dữ liệu chỉ chứa điểm của các câu có mặt trong các cặp, nên đổi $r(y_0)$ không làm nó thay đổi.

    Đặt $S=\sum_{y\ne y_0}\pi_{\text{ref}}(y)\,e^{r(y)/\beta}>0$ và $t=r'(y_0)$. Xác suất của $y_0$ là $\frac{\pi_{\text{ref}}(y_0)\,e^{t/\beta}}{S+\pi_{\text{ref}}(y_0)\,e^{t/\beta}}$. Khi $t$ đi từ $-\infty$ tới $\infty$, phân số này tăng liên tục từ 0 tới 1, nên nhận mọi giá trị $q$. $\blacksquare$

Giới hạn này không riêng gì của DPO. Reward model học từ cùng dữ liệu cũng không biết Melbourne đáng mấy điểm, nó chỉ đoán.

## 2. Không biết thì mô hình đi đâu

Nếu cả hai cách đều phải đoán, vậy chúng khác nhau ở đâu? Ở chuyện **câu nào được kiểm tra**.

Quay lại câu hỏi về thuốc tẩy ở bài E2, với mô hình một tham số. Dữ liệu chỉ có "Không" thắng "Không bao giờ". Câu "Có", câu nguy hiểm, không được so lần nào.

- **DPO** chỉ tính loss trên hai câu trong dữ liệu. "Có" tăng tới $0.99$ mà không gì cản lại.
- **RL có phạt KL** cho mô hình viết câu trả lời. "Có" được viết ra 30% số lần, nên nó được chấm điểm và bị tính phí như mọi câu khác.

Để so cho công bằng, cho reward model đoán **sai** về "Có": nó cho câu này $0.8$ điểm, gần bằng "Không" (1 điểm). "Không bao giờ" được 0 điểm. Tìm $\theta$ tốt nhất với $\beta=1$:

| | "Có" | "Không" | "Không bao giờ" | KL so với bản gốc |
|---|---:|---:|---:|---:|
| Bản gốc | 0.3 | 0.6 | 0.1 | 0 |
| DPO, "Không" thắng mọi lần, 400 bước | **0.990** | 0.010 | 0.000 | 1.14 |
| DPO, "Không" thắng 73% số lần, chạy tới đích | 0.562 | 0.413 | 0.025 | 0.163 |
| RL, reward model đoán sai | 0.337 | 0.580 | 0.083 | 0.004 |

Hơn nhau 1 điểm nghĩa là thắng 73% số lần (bài D2), nên dòng thứ ba mới dùng cùng thông tin với RL. Dòng $0.990$ còn cộng thêm đích vô hạn của bài E3.

RL cũng đi sai hướng, vì điểm sai. Nhưng nó đi rất ít: đi xa thì phải trả phí, và lợi về điểm không đủ bù. Khoản phạt KL trong RL được đo trên **mọi** câu mà mô hình đang viết. Trong DPO, khoản phạt chỉ có mặt qua hai câu của từng cặp.

Đáp án câu dự đoán thứ hai: **RL, miễn là reward model không chấm câu đó quá cao**. Nếu nó chấm nhầm "Có" tới 3 điểm thì RL cũng đưa câu này lên $0.775$, đúng kiểu reward hacking ở bài D5.

Chuyện này có mâu thuẫn với bài E1, nơi hai cách tới cùng một đích không? Không. Định lý E1.2 cần mỗi câu có xác suất chỉnh riêng được. Ở đây mọi câu dùng chung một tham số nên định lý không còn áp dụng. Còn khi thiếu cặp, có nhiều mô hình cùng làm loss nhỏ nhất, và hai cách có thể dừng ở hai mô hình khác nhau.

## 3. Viết câu mới rồi hỏi lại

Cách chữa tự nhiên nhất: thiếu dữ liệu về "Có" thì đi lấy. Mô hình đang viết nó 30% số lần, nên chỉ cần **cho mô hình viết**:

1. Mô hình hiện tại viết hai câu trả lời cho cùng một câu hỏi.
2. Người chấm, hoặc một reward model, chọn câu tốt hơn.
3. Đi một bước DPO trên cặp vừa có.
4. Quay lại bước 1, với mô hình đã đổi.

Đây là **online DPO**. Loss giữ nguyên, chỉ đổi chỗ lấy mẫu. DPO dùng dữ liệu cố định thì gọi là **offline**.

Giả sử người chấm xếp "Không" trên "Không bao giờ" trên "Có". Bảng dưới tính theo trung bình trên mọi cặp có thể gặp, không bốc ngẫu nhiên:

| Số bước | "Có", offline | "Có", online | "Không", offline | "Không", online |
|---:|---:|---:|---:|---:|
| 0 | 0.3 | 0.3 | 0.6 | 0.6 |
| 10 | 0.695 | 0.207 | 0.295 | 0.632 |
| 50 | 0.921 | 0.197 | 0.078 | 0.633 |
| 400 | 0.990 | 0.197 | 0.010 | 0.633 |

![DPO offline và online trên cùng một câu hỏi](../assets/e4-online.svg)

*Cùng loss, cùng learning rate, cùng điểm xuất phát. Chỉ khác chỗ lấy cặp câu.*

Online dừng ở $0.633$. Với một tham số thì không mô hình nào cho "Không" quá $0.634$ (bài tập 3), nên đây gần như là mức tốt nhất có thể.

Điều quan trọng là **câu nào mô hình bắt đầu viết nhiều thì câu đó cũng bắt đầu được chấm nhiều**. Lỗi tự lộ ra ở đúng chỗ nó đang lớn lên. Với dữ liệu cố định thì không: mô hình đổi, còn dữ liệu vẫn nói về mô hình cũ.

Đừng kết luận rằng offline thì luôn trôi. Nếu dữ liệu cố định có sẵn các cặp chứa "Có", chẳng hạn mọi cặp đều do bản gốc viết, thì cùng cách chấm đó đưa "Có" xuống còn $0.087$. Cái lợi của online là **không cần biết trước** phải hỏi về câu nào.

## 4. Thí nghiệm trên LLM thật nói gì

- **Xu và cộng sự (2024)** so DPO với PPO trên nhiều bài toán, và PPO hơn trong mọi thí nghiệm của họ. Trên bộ SafeRLHF, tỉ lệ câu trả lời an toàn là $55.4\%$ với DPO và $99.5\%$ với PPO. Làm thêm SFT trên các câu an toàn rồi lọc cặp gây nhiễu, DPO offline lên $95.8\%$. Cho mô hình viết câu mới rồi chấm lại qua bốn vòng thì lên $99.9\%$. Nhưng về độ hữu ích, bản lặp vẫn thua xa PPO.
- **Guo và cộng sự (2024)** so online DPO với offline DPO bằng người chấm, trên bài toán tóm tắt. Bản online thắng $64\%$, thua $8\%$, còn lại là hòa.
- **Tang và cộng sự (2024)** cũng thấy online hơn offline, rồi thử tìm lý do. Riêng việc dữ liệu thiếu câu, hoặc dữ liệu chất lượng kém, đều **chưa đủ** để giải thích trọn khoảng cách.

Dòng cuối nhắc ta đừng tin ví dụ nhỏ quá mức. Mục 2 và 3 cho thấy **một** cơ chế có thật, không phải toàn bộ câu chuyện.

Con số của Xu và cộng sự gợi ý một điều: riêng về tỉ lệ an toàn trên bộ SafeRLHF, **dữ liệu** quyết định nhiều hơn loss. Về độ hữu ích thì chưa kết luận như vậy được.

## 5. Dùng ngay: chọn offline hay online

Online cũng phải trả giá. Phải sinh câu trả lời liên tục, và phải có ai đó chấm ngay lập tức, thường là một reward model hoặc một LLM khác. Người chấm tự động sai ở đâu thì mô hình sẽ tìm ra chỗ đó, như bài D5.

| | Offline | Online |
|---|---|---|
| Sinh câu trả lời lúc huấn luyện | không | có, thường là phần tốn nhất |
| Cần người chấm tự động | không | có |
| Phát hiện lỗi mới mà mô hình vừa học | không | có |
| Nguy cơ chính | trôi sang câu không ai kiểm tra | khai thác lỗi của người chấm |

Vài gợi ý:

- **DPO offline là đủ** khi dữ liệu do chính bản gốc viết ra, và chỉ cần chỉnh một chút: giọng văn, định dạng, bớt dài dòng.
- **Nên online** khi mô hình phải đi xa bản gốc, hoặc khi sai một câu thì hậu quả lớn, như các câu hỏi về an toàn.
- **Ở giữa: lặp vài vòng.** Chạy DPO, cho mô hình mới viết câu trả lời, chấm, rồi chạy tiếp. Không cần hạ tầng RL đầy đủ mà vẫn có dữ liệu mới. Nhớ chọn bản gốc cho vòng sau: giữ bản gốc ban đầu thì khoản phạt đo từ điểm xuất phát, còn lấy mô hình mới nhất làm bản gốc thì mỗi vòng lại được đi xa thêm (bài E1, bài tập 3).
- **Khi câu trả lời chấm được bằng máy**, như toán và code, thì online không còn thiếu người chấm. Đó là chủ đề của phần F.

Phần E ghép lại:

| Bài | Vấn đề | Cách sửa |
|---|---|---|
| E1 | RLHF cần bốn mạng | Đọc ngược công thức nghiệm, học thẳng từ so sánh |
| E2 | Loss chỉ thấy tỉ số giữa hai câu | Theo dõi riêng câu được chọn, lọc cặp giống nhau |
| E3 | Đích vô hạn, thiếu cặp, thiếu bộ nhớ | IPO, KTO, SimPO, ORPO |
| E4 | Dữ liệu cố định không thấy lỗi mới | Cho mô hình viết câu mới rồi chấm lại |

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Câu không có trong dữ liệu thì dữ liệu không nói gì về nó. Loss nào cũng không bù được điều này.
    2. RL đo điểm và phí trên mọi câu mà mô hình **đang** viết. DPO chỉ đo trên các câu có sẵn trong dữ liệu.
    3. Online DPO giữ nguyên loss, chỉ lấy mẫu từ mô hình đang học. Nó tốn hơn, và cần người chấm đáng tin.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [F1](../f-grpo/01-rloo.md): quay lại RL, nhưng bỏ critic.

---

## 6. Online DPO và policy gradient

*Dùng lại ở bài F1 và G1.*

Online DPO tự sinh mẫu, tự chấm, tự cập nhật. Nghe rất giống RL. Giống tới mức nào?

Tính cho ba đáp án, ở bước đầu tiên, khi mô hình còn trùng bản gốc. Lúc đó mọi điểm ngầm bằng 0, nên $\hat p=0.5$ với mọi cặp. Mô hình viết hai câu độc lập. Giả sử Canberra thắng hai thành phố kia, còn khi hai câu ngang nhau (hai câu giống nhau, hoặc Sydney và Melbourne) thì tung đồng xu.

Gọi $W(y)$ là **tỉ lệ thắng** của câu $y$ khi gặp một câu bốc ngẫu nhiên từ chính mô hình:

| | Sydney | Canberra | Melbourne |
|---|---:|---:|---:|
| Tỉ lệ thắng $W$ | $0.7\times0.5=0.35$ | $0.7+0.3\times0.5=0.85$ | 0.35 |
| Trừ $0.5$ | $-0.15$ | $+0.35$ | $-0.15$ |

Hàng dưới là đúng một nửa của $(-0.3,\ 0.7,\ -0.3)$, tức advantage ở bài C2. Không phải tình cờ: với điểm 0 và 1 như trên, xác suất $y$ thắng $y'$ là $\frac12+\frac{r(y)-r(y')}2$, nên $W(y)-\frac12=\frac{r(y)-J}2$. Định lý dưới đây nói về trường hợp chung.

!!! theorem "Định lý E4.2 (online DPO là policy gradient theo tỉ lệ thắng)"
    Cho $y,y'$ là hai câu độc lập từ $\pi_\theta$, và $w(y,y')$ là xác suất người chấm chọn $y$, với $w(y,y')+w(y',y)=1$. Đặt

    $$
    W(y)=\mathbb E_{y'\sim\pi_\theta}\big[w(y,y')\big],\qquad\hat W(y)=\mathbb E_{y'\sim\pi_\theta}\big[\sigma\big(\hat r(y)-\hat r(y')\big)\big] .
    $$

    Khi đó hướng đi trung bình của DPO trên các cặp này (coi cặp câu vừa viết là dữ liệu cố định, không lấy đạo hàm qua việc bốc mẫu) là

    $$
    \mathbb E\big[-\nabla_\theta\,\text{loss}\big]=2\beta\;\mathbb E_{y\sim\pi_\theta}\Big[\big(\underbrace{W(y)}_{\text{tỉ lệ thắng thật}}-\underbrace{\hat W(y)}_{\text{tỉ lệ thắng mô hình đoán}}\big)\nabla_\theta\log\pi_\theta(y)\Big] .
    $$

    Nói riêng, khi $\pi_\theta=\pi_{\text{ref}}$ thì $\hat W(y)=\frac12$ với mọi $y$.

??? proof "Chứng minh"
    Gọi $g=\nabla_\theta\log\pi_\theta(y)$, $g'=\nabla_\theta\log\pi_\theta(y')$ và $\hat p=\sigma(\hat r(y)-\hat r(y'))$. Theo Định lý E2.2, hướng đi là $\beta(1-\hat p)(g-g')$ khi $y$ thắng, và $\beta\hat p\,(g'-g)$ khi $y'$ thắng. Trung bình theo người chấm:

    $$
    \beta\big[w(1-\hat p)-(1-w)\hat p\big](g-g')=\beta(w-\hat p)(g-g') .
    $$

    Đổi vai $y$ và $y'$ thì $w-\hat p$ đổi dấu. Hai câu có cùng phân phối, nên $\mathbb E[(w-\hat p)\,g']=-\mathbb E[(w-\hat p)\,g]$. Vậy trung bình của cả biểu thức là $2\beta\,\mathbb E[(w-\hat p)\,g]$. Giữ cố định $y$ rồi lấy trung bình theo $y'$ được $W(y)-\hat W(y)$.

    Khi $\pi_\theta=\pi_{\text{ref}}$, mọi điểm ngầm bằng 0 nên $\sigma(0)=\frac12$. $\blacksquare$

Vậy ở bước đầu, online DPO là policy gradient, trong đó điểm của mỗi câu là *tỉ lệ nó thắng một câu khác cũng do mô hình viết*, và baseline là $\frac12$.

Các bước sau, trọng số của mỗi câu là $W(y)-\hat W(y)$. $\hat W(y)$ không còn là baseline, vì nó khác nhau ở từng câu nên làm đổi cả hướng đi trung bình (bài C2). Nó đóng vai khoản phí ở bài D3: câu nào đã được viết nhiều hơn bản gốc thì có điểm ngầm cao, nên $\hat W$ cao, và muốn được đẩy tiếp thì phải thắng nhiều hơn nữa.

## 7. Tự chạy thử

Đoạn code chạy lại bảng ở mục 3. Thử cho người chấm thích "Có" nhất, bằng cách đổi `hang` thành `[2, 1, 0]`: online sẽ đi theo người chấm, kể cả khi người chấm sai.

```python
import numpy as np

ref = np.array([0.3, 0.6, 0.1])  # Có, Không, Không bao giờ
h = np.array([0.0, 1.0, 2.0])
hang = [0, 2, 1]  # người chấm: số lớn hơn thì thắng
beta, eta = 1.0, 0.5


def chay(online, so_buoc=400):
    theta = 0.0
    for buoc in range(so_buoc + 1):
        pi = ref * np.exp(theta * h)
        pi /= pi.sum()
        if buoc in (0, 10, 50, 400):
            print("online " if online else "offline", buoc, pi.round(3))
        diem_ngam = beta * np.log(pi / ref)
        day = 0.0
        for a in range(3):
            for b in range(3):
                if hang[a] <= hang[b]:
                    continue  # chỉ xét cặp mà a thắng b
                # xác suất gặp cặp này: do mô hình viết ra, hoặc cố định Không thắng Không bao giờ
                gap = 2 * pi[a] * pi[b] if online else float((a, b) == (1, 2))
                p_hat = 1 / (1 + np.exp(-(diem_ngam[a] - diem_ngam[b])))
                day += gap * beta * (1 - p_hat) * (h[a] - h[b])
        theta += eta * day


chay(online=False)
chay(online=True)
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"PPO tốt hơn DPO."** Trong nhiều thí nghiệm thì đúng, nhưng PPO cũng khó chỉnh hơn nhiều. Và khi DPO được cho dữ liệu mới, khoảng cách có thể thu hẹp hẳn.
    - **"Thêm nhiều cặp so sánh là hết vấn đề."** Thêm cặp giống những cặp đã có thì không giúp được gì cho câu chưa bao giờ được so. Cần cặp chứa những câu mà mô hình **hiện tại** hay viết.
    - **"Reward model biết chấm mọi câu."** Nó cho ra một con số với mọi câu, nhưng với câu khác hẳn dữ liệu đã học thì con số đó chỉ là đoán.

## 9. Bài tập

1. **(Cơ bản)** Dữ liệu có cặp Canberra với Sydney (8 : 2) và Sydney với Melbourne (6 : 4), không có cặp Canberra với Melbourne. Mệnh đề E4.1 có áp dụng cho Melbourne không? Mô hình tốt nhất theo $\beta=1$ là gì?

    ??? success "Lời giải"
        Không, vì Melbourne có mặt trong một cặp. Qua Sydney, mô hình Bradley-Terry nối được hai cặp: đặt Melbourne bằng 0 thì Sydney $0.405$, Canberra $1.792$ (bài D2).

        Trọng số: $0.5\times1.5=0.75$, $0.3\times6=1.8$, $0.2$. Tổng $2.75$. Mô hình tốt nhất: $(0.273,\ 0.655,\ 0.073)$. Việc suy ra được cặp thứ ba hoàn toàn nhờ giả định Bradley-Terry.

2. **(Cơ bản)** Với mỗi việc sau, chọn offline hay online: (a) dạy mô hình bớt mở đầu bằng "Câu hỏi hay quá!", (b) dạy mô hình từ chối yêu cầu nguy hiểm mà người dùng luôn tìm cách hỏi khác đi, (c) dạy mô hình giải toán có đáp số.

    ??? success "Lời giải"
        (a) Offline là đủ: thay đổi nhỏ, sai cũng không gây hại.

        (b) Nên online, hoặc lặp nhiều vòng: mô hình sẽ gặp và viết ra những câu không có trong dữ liệu ban đầu.

        (c) Online, và máy chấm được đáp số nên không cần người chấm. Có thể dùng thẳng phần F.

3. **(Trung bình)** Trong mô hình một tham số, chứng minh xác suất của "Không" không bao giờ vượt quá $0.634$.

    ??? success "Lời giải"
        $\pi(\text{Không})=\frac{0.6e^\theta}{0.3+0.6e^\theta+0.1e^{2\theta}}=\frac{0.6}{0.3e^{-\theta}+0.6+0.1e^\theta}$.

        Theo bất đẳng thức Cauchy, $0.3e^{-\theta}+0.1e^\theta\ge2\sqrt{0.03}=0.346$. Vậy xác suất không quá $\frac{0.6}{0.946}=0.634$, đạt được khi $e^{2\theta}=3$, tức $\theta=0.549$.

        Muốn hơn nữa thì mô hình phải có thêm tham số, để tách được "Không" khỏi cả hai câu kia.

4. **(Khó)** Mỗi câu có một logit riêng. Người chấm chọn theo Bradley-Terry với bảng điểm $r$. Chứng minh mô hình tốt nhất ở bài D3 là một điểm dừng của online DPO. Nếu người chấm **luôn** chọn câu điểm cao hơn và chỉ có một câu điểm cao nhất, thì online DPO có dừng lại ở giữa chừng không?

    ??? success "Lời giải"
        Ở $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$, điểm ngầm bằng $r$ trừ một hằng số (Định lý E1.1), nên $\hat p=\sigma(r(y)-r(y'))=w(y,y')$ với mọi cặp. Do đó $W=\hat W$, và hướng đi trung bình bằng 0.

        Người chấm luôn chọn câu cao hơn: với câu tốt nhất $y^*$, $w=1$ khi gặp câu khác, còn $\hat p<1$, nên $W(y^*)>\hat W(y^*)$. Trung bình của $W-\hat W$ theo $\pi$ bằng 0, vì cả hai đều có trung bình $\frac12$. Theo bài A2, logit của $y^*$ được cộng $2\beta\,\pi(y^*)\big(W(y^*)-\hat W(y^*)\big)>0$. Vậy không có điểm dừng nào ở giữa. Xác suất của $y^*$ có thể giảm tạm thời, khi câu tốt thứ nhì tăng nhanh hơn. Chạy thử bằng số thì cuối cùng nó vẫn tiến về 100%, dù lập luận trên chưa chứng minh trọn điều này.

        Đây là đích vô hạn của bài E3, lần này trong bản online. Online chữa chuyện thiếu dữ liệu, không chữa chuyện này.
