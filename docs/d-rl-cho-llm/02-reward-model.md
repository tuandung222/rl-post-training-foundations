# D2. Reward model

!!! abstract "Học xong bài này"
    - Biến các câu "bài này hay hơn bài kia" thành điểm số, tính được bằng tay.
    - Thấy loss của reward model thật ra là logistic regression.
    - Biết điểm của reward model so được với nhau trong trường hợp nào, và không so được trong trường hợp nào.

    **Cần biết trước:** [bài A2](../a-on-toan/02-softmax-log.md) và [bài D1](01-llm-la-policy.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Người chấm chọn Canberra thay vì Sydney 8 trên 10 lần, và chọn Sydney thay vì Melbourne 6 trên 10 lần. Đoán xem họ chọn Canberra thay vì Melbourne mấy lần trên 10?
    2. Reward model cho câu trả lời của câu hỏi A $2.3$ điểm, cho câu trả lời của câu hỏi B $-1.1$ điểm. Câu trả lời nào tốt hơn?

## 1. Chấm điểm thì khó, so sánh thì dễ

Ở bài 0, điểm có sẵn: đúng thì 1, sai thì 0. Nhưng nếu câu hỏi là *"giải thích thuyết tương đối cho một em bé"* thì sao? Người này cho 7 điểm, người kia cho 9 điểm, và cùng một người hôm nay với tuần sau cũng có thể cho khác nhau.

Đưa **hai** câu trả lời và hỏi câu nào hay hơn thì dễ hơn nhiều. Vì vậy phần lớn dữ liệu về sở thích của con người có dạng: *với câu hỏi này, câu trả lời này được chọn, câu kia bị loại*.

RL thì lại cần một con số cho mỗi câu trả lời. Việc của bài này: từ các lần so sánh, tìm ra con số.

## 2. Từ điểm ra xác suất thắng

Đi chiều dễ trước. Giả sử mỗi câu trả lời đã có một điểm. Hai câu được đem ra so thì câu nào hay được chọn hơn?

Câu điểm cao nên thắng thường xuyên hơn, nhưng không phải lúc nào cũng thắng, vì người chấm có lúc phân vân. Ta đã có sẵn một công cụ biến điểm thành xác suất như vậy: **softmax**, lần này chỉ trên hai câu.

$$
P(\text{câu 1 thắng câu 2})=\frac{e^{r_1}}{e^{r_1}+e^{r_2}}=\frac1{1+e^{-(r_1-r_2)}} .
$$

Vế cuối có được khi chia cả tử lẫn mẫu cho $e^{r_1}$. Hàm $\sigma(x)=\frac1{1+e^{-x}}$ gọi là **sigmoid**. Xác suất thắng chỉ phụ thuộc vào **hiệu** hai điểm:

| Hiệu điểm $r_1-r_2$ | $-2$ | $-1$ | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|---:|---:|
| Xác suất câu 1 thắng | 0.12 | 0.27 | 0.5 | 0.73 | 0.88 | 0.95 |

Đây là **mô hình Bradley-Terry**, có từ năm 1952, và rất gần với cách tính điểm Elo trong cờ vua.

## 3. Đi ngược: từ số lần thắng ra điểm

Lấy ba đáp án quen thuộc và nhờ người chấm so từng cặp, mỗi cặp 10 lần:

| Cặp | Kết quả |
|---|---|
| Canberra và Sydney | 8 : 2 |
| Sydney và Melbourne | 6 : 4 |
| Canberra và Melbourne | 9 : 1 |

Tạm nhìn hai cặp đầu. Trong công thức ở mục 2, tỉ số giữa thắng và thua rất gọn:

$$
\frac{P(\text{thắng})}{P(\text{thua})}=\frac{e^{r_1}}{e^{r_2}}=e^{r_1-r_2} .
$$

Vậy hiệu điểm là log của tỉ số thắng thua:

- Canberra hơn Sydney: $\ln\frac82=\ln4=1.386$.
- Sydney hơn Melbourne: $\ln\frac64=\ln1.5=0.405$.

Cộng lại, Canberra hơn Melbourne $1.792$ điểm, tức tỉ số thắng thua là $4\times1.5=6$, và xác suất thắng là $\frac67=0.857$. Đáp án câu dự đoán đầu: **khoảng 8.6 trên 10 lần**. Chưa cần đem Canberra so với Melbourne lần nào, mô hình đã đoán được kết quả.

Vậy điểm của từng câu là bao nhiêu? Ta chỉ biết các **hiệu**. Đặt Melbourne bằng 0 thì được $(1.792,\ 0.405,\ 0)$. Đặt Melbourne bằng 100 thì được $(101.792,\ 100.405,\ 100)$. Hai bảng điểm này đoán y hệt nhau cho mọi cặp, nên dữ liệu so sánh không phân biệt được chúng.

!!! theorem "Mệnh đề D2.1 (điểm chỉ xác định tới một hằng số cộng)"
    Với mô hình $P(i\text{ thắng }j)=\sigma(r_i-r_j)$, hai bảng điểm $r$ và $r'$ cho cùng xác suất thắng ở **mọi** cặp khi và chỉ khi có một số $c$ sao cho $r'_i=r_i+c$ với mọi $i$.

??? proof "Chứng minh"
    Cộng cùng một số vào mọi điểm thì mọi hiệu giữ nguyên, nên xác suất giữ nguyên.

    Ngược lại, $\sigma$ tăng nghiêm ngặt, nên hai xác suất bằng nhau thì hai hiệu bằng nhau: $r'_i-r'_j=r_i-r_j$ với mọi cặp. Suy ra $r'_i-r_i=r'_j-r_j$, tức $r'_i-r_i$ là cùng một số $c$ ở mọi câu. $\blacksquare$

## 4. Khi các lần so sánh không thống nhất

Hai cặp đầu đoán Canberra thắng Melbourne $8.57$ trên 10 lần. Thực tế là 9. Lệch một chút, và dữ liệu thật thì hầu như luôn lệch như vậy. Không có bảng điểm nào giải thích trọn vẹn cả ba dòng, nên ta tìm bảng điểm **ít sai nhất**.

Dùng lại ý của bài D1: chọn bảng điểm làm cho dữ liệu dễ xảy ra nhất. Mỗi lần so sánh góp một phần vào loss:

$$
\text{loss}=-\sum_{\text{mỗi lần so sánh}}\log\sigma(r_{\text{thắng}}-r_{\text{thua}}) .
$$

Muốn biết nên sửa điểm của Canberra lên hay xuống, hãy đếm số trận thắng. Bắt đầu từ bảng điểm $(1.792,\ 0.405,\ 0)$:

| | Số trận thắng theo mô hình | Thắng thật | Nên sửa |
|---|---:|---:|---|
| Canberra | $8+8.57=16.57$ | 17 | tăng |
| Sydney | $2+6=8$ | 8 | giữ |
| Melbourne | $4+1.43=5.43$ | 5 | giảm |

Thắng thật nhiều hơn mô hình đoán thì tăng điểm, ít hơn thì giảm. Đạo hàm của loss nói đúng như vậy. Lặp cho tới khi hai cột bằng nhau, được $(2.00,\ 0.49,\ 0)$:

| Cặp | Mô hình đoán | Thật |
|---|---:|---:|
| Canberra thắng Sydney | 0.82 | 0.8 |
| Sydney thắng Melbourne | 0.62 | 0.6 |
| Canberra thắng Melbourne | 0.88 | 0.9 |

![Xác suất thắng theo hiệu điểm, và ba tỉ lệ thắng thật](../assets/d2-sigmoid.svg)

*Đường cong là mô hình, ba chấm là dữ liệu. Không chấm nào nằm đúng trên đường, nhưng cũng không chấm nào lệch xa.*

!!! theorem "Định lý D2.2 (học điểm từ so sánh)"
    Gọi $n_{ij}$ là số lần $i$ thắng $j$, và $L(r)=-\sum_{i\ne j}n_{ij}\log\sigma(r_i-r_j)$. Khi đó

    $$
    -\frac{\partial L}{\partial r_i}=\underbrace{\sum_{j\ne i}n_{ij}}_{\text{số trận }i\text{ thắng thật}}-\underbrace{\sum_{j\ne i}(n_{ij}+n_{ji})\,\sigma(r_i-r_j)}_{\text{số trận }i\text{ thắng theo mô hình}} .
    $$

    Hàm $L$ lồi, nên bảng điểm nào làm mọi đạo hàm bằng 0 thì cũng làm $L$ nhỏ nhất.

??? proof "Chứng minh"
    Đạo hàm của $\log\sigma(x)$ là $1-\sigma(x)$, và $1-\sigma(x)=\sigma(-x)$.

    Điểm $r_i$ có mặt ở hai loại số hạng: khi $i$ thắng $j$, đạo hàm của $\log\sigma(r_i-r_j)$ là $1-\sigma(r_i-r_j)$. Khi $i$ thua $j$, đạo hàm của $\log\sigma(r_j-r_i)$ theo $r_i$ là $-\big(1-\sigma(r_j-r_i)\big)=-\sigma(r_i-r_j)$. Vậy

    $$
    -\frac{\partial L}{\partial r_i}=\sum_{j\ne i}\Big[n_{ij}\big(1-\sigma(r_i-r_j)\big)-n_{ji}\,\sigma(r_i-r_j)\Big],
    $$

    gom lại thì được công thức trên.

    **Tính lồi.** Đạo hàm bậc hai của $-\log\sigma(x)$ là $\sigma(x)(1-\sigma(x))>0$, nên hàm này lồi theo $x$. Thay $x=r_i-r_j$, một hàm bậc nhất của $r$, thì vẫn lồi. Tổng các hàm lồi là lồi, và với hàm lồi thì chỗ mọi đạo hàm bằng 0 là chỗ thấp nhất. $\blacksquare$

Nếu bạn từng học **logistic regression** thì loss này chính là nó. Mỗi lần so sánh là một dòng dữ liệu, mỗi câu trả lời là một cột. Câu thứ nhất trong cặp ghi $+1$, câu thứ hai ghi $-1$, và nhãn là 1 nếu câu thứ nhất thắng:

| Lần so sánh | Canberra | Sydney | Melbourne | Nhãn |
|---|---:|---:|---:|---:|
| Canberra và Sydney, Canberra thắng | $+1$ | $-1$ | 0 | 1 |
| Sydney và Melbourne, Melbourne thắng | 0 | $+1$ | $-1$ | 0 |

Nhân mỗi cột với hệ số của nó rồi cộng lại thì được đúng hiệu điểm của hai câu. Vậy các **hệ số** của logistic regression chính là các **điểm** cần tìm. Bảng 30 dòng này đưa vào thư viện có sẵn cũng được, miễn là tắt intercept và regularization.

## 5. Dùng ngay: reward model cho LLM

Với LLM, không thể lập bảng điểm cho từng câu trả lời, vì câu nào cũng mới. Ta thay bảng điểm bằng một **mạng**: đưa vào câu hỏi $x$ và câu trả lời $y$, nhận ra một con số $r(x,y)$. Thường người ta lấy luôn một LLM, bỏ lớp đoán token cuối cùng, thay bằng một lớp cho ra một số.

Loss thì giữ nguyên. Với mỗi cặp có câu được chọn $y^+$ và câu bị loại $y^-$:

$$
\text{loss}=-\log\sigma\big(\underbrace{r(x,y^+)}_{\text{được chọn}}-\underbrace{r(x,y^-)}_{\text{bị loại}}\big) .
$$

Dùng reward model học từ con người để làm RL thì gọi là **RLHF** (reinforcement learning from human feedback). InstructGPT, một trong các hệ thống RLHF đầu tiên cho LLM, dùng đúng loss này. Người chấm xếp hạng 4 tới 9 câu trả lời cho mỗi câu hỏi, rồi mọi cặp trong bảng xếp hạng được đem ra học.

Khi dùng reward model, có ba điều cần nhớ:

- **Chỉ so được trong cùng một câu hỏi.** Lúc học, hai câu trả lời trong một cặp luôn thuộc về cùng một câu hỏi. Cộng 5 điểm cho mọi câu trả lời của câu hỏi A thì loss không đổi. Vì vậy, đáp án câu dự đoán thứ hai là **không biết được**: $2.3$ và $-1.1$ nằm trên hai thước đo có gốc khác nhau. Cộng một hằng số cho từng câu hỏi cũng không đổi đạo hàm chính xác của RL (bài A2). Nhưng khi ước lượng từ vài mẫu, hằng số lớn làm kết quả dao động mạnh, nên người ta thường trừ mức trung bình của từng câu hỏi (bài C2).
- **Một điểm có nghĩa cụ thể.** Hơn 1 điểm là thắng 73%, hơn 2 điểm là thắng 88%. Đó là đơn vị đo của điểm này, và mức phạt $\beta$ ở bài D3 phải chọn theo nó.
- **Nó học sở thích của người chấm, không học sự thật.** Người chấm thích câu dài, câu tự tin, thì reward model cũng thích. Bài D5 cho thấy chuyện gì xảy ra khi RL khai thác điều đó.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Xác suất thắng là sigmoid của hiệu hai điểm. Ngược lại, hiệu điểm là log của tỉ số thắng thua.
    2. Reward model học bằng loss $-\log\sigma(r^+-r^-)$, tức logistic regression trên các cặp so sánh.
    3. Điểm chỉ có nghĩa khi so hai câu trả lời của **cùng** một câu hỏi. Cộng một hằng số thì không có gì thay đổi.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [D3](03-phat-kl.md): đã có điểm rồi, nhưng điểm có thể sai, vậy nên tin nó tới đâu.

---

## 6. Vì sao lại là sigmoid

*Đọc thêm để hiểu giả định nằm sau công thức.*

Sigmoid ở mục 2 có vẻ được chọn cho tiện. Thật ra nó có một cách giải thích. Hãy hình dung mỗi lần chấm, người chấm cảm nhận chất lượng của câu $i$ là $r_i+\varepsilon_i$: điểm thật cộng một chút ngẫu nhiên của lúc đó. Câu nào được cảm nhận cao hơn thì được chọn.

Nếu $\varepsilon_i$ có **phân phối Gumbel**, tức $P(\varepsilon\le x)=e^{-e^{-x}}$, thì xác suất thắng đúng bằng sigmoid. Phân phối này hay gặp khi ta lấy số lớn nhất trong nhiều số ngẫu nhiên.

!!! theorem "Mệnh đề D2.3 (từ cảm nhận ngẫu nhiên tới Bradley-Terry)"
    Nếu $\varepsilon_1,\varepsilon_2$ độc lập và cùng có phân phối Gumbel thì

    $$
    P(r_1+\varepsilon_1>r_2+\varepsilon_2)=\frac{e^{r_1}}{e^{r_1}+e^{r_2}} .
    $$

??? proof "Chứng minh"
    Mật độ của $r_1+\varepsilon_1$ tại $x$ là đạo hàm của $e^{-e^{-(x-r_1)}}$, tức $e^{-(x-r_1)}\,e^{-e^{-(x-r_1)}}$. Khi $r_1+\varepsilon_1=x$, câu 1 thắng nếu $r_2+\varepsilon_2<x$, xác suất là $e^{-e^{-(x-r_2)}}$. Vậy

    $$
    P=\int_{-\infty}^\infty e^{r_1}e^{-x}\exp\!\big(-e^{-x}(e^{r_1}+e^{r_2})\big)\,dx .
    $$

    Đổi biến $u=e^{-x}$, $du=-e^{-x}dx$, $u$ chạy từ $\infty$ về 0:

    $$
    P=e^{r_1}\int_0^\infty e^{-u(e^{r_1}+e^{r_2})}\,du=\frac{e^{r_1}}{e^{r_1}+e^{r_2}} .
    $$

    $\blacksquare$

Cách giải thích này cho thấy ta đã ngầm giả định gì: mọi người chấm có **cùng** một bảng điểm $r$, chỉ khác nhau ở phần ngẫu nhiên. Khi hai nhóm người thật sự có sở thích trái ngược, một bảng điểm duy nhất chỉ mô tả được mức trung hòa giữa họ. Bài tập 4 cho một ví dụ mà Bradley-Terry mất hết thông tin.

## 7. Tự chạy thử

Đoạn code học bảng điểm từ 30 lần so sánh ở mục 3. Thử đổi kết quả của cặp cuối từ 9 : 1 thành 5 : 5 rồi xem điểm của Sydney thay đổi thế nào, dù Sydney không có mặt trong cặp đó.

```python
import numpy as np

# thang[i, j]: số lần i thắng j, thứ tự Canberra, Sydney, Melbourne
thang = np.array([[0, 8, 9], [2, 0, 6], [1, 4, 0]], dtype=float)
tran = thang + thang.T  # số lần so từng cặp

r = np.zeros(3)
for buoc in range(2000):
    doan = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))
    r += 0.02 * (thang - tran * doan).sum(axis=1)  # thắng thật trừ thắng theo mô hình
print("điểm, đặt Melbourne bằng 0:", (r - r[2]).round(2))
print("số trận thắng theo mô hình:", (tran * doan).sum(axis=1).round(2))
print("số trận thắng thật:        ", thang.sum(axis=1))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Reward model đoán đúng 70% số cặp là quá tệ."** Bản thân người chấm cũng không thống nhất với nhau. Khi hai người chỉ đồng ý với nhau khoảng 70% đến 75% số lần thì khó đòi mô hình cao hơn nhiều.
    - **"Điểm âm nghĩa là câu trả lời dở."** Dấu của điểm không có nghĩa, vì gốc của thước đo là tùy ý. InstructGPT dời điểm sao cho các câu mẫu của người viết có trung bình bằng 0, nhưng đó là một quy ước.
    - **"Càng nhiều cặp so sánh thì điểm càng gần sự thật."** Điểm sẽ càng gần **sở thích trung bình của người chấm**. Nếu họ cùng thiên vị một kiểu thì thêm dữ liệu không sửa được.

## 9. Bài tập

1. **(Cơ bản)** Với bảng điểm Canberra $2$, Sydney $0.5$, Melbourne $0$, tính xác suất Canberra thắng Sydney và xác suất Sydney thắng Melbourne.

    ??? success "Lời giải"
        $\sigma(1.5)=\frac1{1+e^{-1.5}}=0.818$. $\sigma(0.5)=0.622$.

2. **(Cơ bản)** Với cặp thứ nhất, reward model đang cho câu được chọn $0.3$ và câu bị loại $0.8$. Với cặp thứ hai, nó cho $3$ và $0$. Tính loss của từng cặp, và lực đẩy lên hiệu điểm. Cặp nào dạy được nhiều hơn?

    ??? success "Lời giải"
        Cặp thứ nhất: $-\log\sigma(-0.5)=0.974$, lực đẩy $1-\sigma(-0.5)=0.622$.

        Cặp thứ hai: $-\log\sigma(3)=0.049$, lực đẩy $1-\sigma(3)=0.047$.

        Cặp thứ nhất, vì mô hình đang chấm ngược. Cặp đã chấm đúng và chắc chắn thì gần như không còn gì để học.

3. **(Trung bình)** Canberra thắng Sydney 10 trên 10 lần, và ta chỉ có một cặp này. Bảng điểm nào làm loss nhỏ nhất? Một cách chữa là giả định 10% số lần người chấm bấm bừa, mỗi bên một nửa. Khi đó xác suất thắng cao nhất mà mô hình có thể đoán là bao nhiêu?

    ??? success "Lời giải"
        Loss là $-10\log\sigma(\Delta)$, càng tăng hiệu $\Delta$ thì càng giảm, nên không có chỗ nhỏ nhất: điểm cứ chạy ra vô cùng.

        Với giả định bấm bừa, $P=0.9\,\sigma(\Delta)+0.05$, cao nhất là $0.95$. Mô hình không bao giờ chắc chắn tuyệt đối, nên một lần chấm nhầm không làm loss vọt lên vô hạn. Riêng ví dụ này thì $\Delta$ vẫn chạy ra xa. Trong thực tế người ta còn phạt điểm quá lớn, hoặc dừng huấn luyện sớm.

4. **(Khó)** Người chấm thích A hơn B 7 trên 10 lần, thích B hơn C 7 trên 10 lần, và thích C hơn A cũng 7 trên 10 lần. Dùng Định lý D2.2 để tìm bảng điểm làm loss nhỏ nhất. Mô hình đoán gì cho mỗi cặp, và ta mất thông tin gì?

    ??? success "Lời giải"
        Mỗi câu thắng $7+3=10$ trận trong 20 trận. Với bảng điểm $(0,0,0)$, mô hình đoán mỗi câu thắng $5+5=10$ trận. Đạo hàm bằng 0 ở cả ba câu, và $L$ lồi, nên đây là bảng điểm tốt nhất.

        Mô hình đoán 50/50 cho mọi cặp, trong khi thật ra cặp nào cũng lệch hẳn 70/30. Sở thích đi vòng tròn thì không bảng điểm nào diễn tả được, vì điểm luôn xếp được thành một hàng từ cao xuống thấp.
