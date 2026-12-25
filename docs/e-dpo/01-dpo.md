# E1. DPO

!!! abstract "Học xong bài này"
    - Suy ra loss của DPO trên một tờ giấy, chỉ từ bài D2 và D3.
    - Hiểu câu "mô hình nào cũng ngầm là một reward model", và tính được điểm ngầm đó.
    - Biết DPO bỏ được những gì so với PPO, và phải giữ lại những gì.

    **Cần biết trước:** [bài D2](../d-rl-cho-llm/02-reward-model.md) và [bài D3](../d-rl-cho-llm/03-phat-kl.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Bản gốc trả lời $(0.5,\ 0.3,\ 0.2)$. Mô hình tốt nhất ở bài D3 trả lời $(0.330,\ 0.538,\ 0.132)$. Giả sử bạn chỉ thấy sáu con số này và biết $\beta=1$. Có tính ngược lại được Canberra hơn Sydney mấy điểm không?
    2. DPO không có reward model và không sinh câu trả lời nào lúc huấn luyện. Trên ba đáp án, nó tới **đúng** đích của cách làm hai bước (học reward model rồi chạy RL), hay chỉ tới gần?

## 1. Đường vòng

Ta có các lần so sánh, và muốn một mô hình tốt hơn. Tới giờ phải đi hai chặng:

1. Từ so sánh, học ra **điểm** (bài D2).
2. Từ điểm, chạy RL có phạt KL để ra **mô hình** (bài D3, D4).

Với ba đáp án thì đi hết đường này bằng tay được. Lấy lại 30 lần so sánh ở bài D2:

| Cặp | Kết quả |
|---|---|
| Canberra và Sydney | 8 : 2 |
| Sydney và Melbourne | 6 : 4 |
| Canberra và Melbourne | 9 : 1 |

Chặng một cho điểm: Sydney $0.49$, Canberra $2.00$, Melbourne $0$. Chặng hai, với $\beta=1$, nhân bản gốc với $e^{r}$ rồi chia lại cho tổng (tính từ điểm chưa làm tròn):

| Đáp án | Bản gốc | Điểm $r$ | Bản gốc $\times\,e^r$ | Mô hình tốt nhất |
|---|---:|---:|---:|---:|
| Sydney | 0.5 | 0.49 | 0.81 | 0.252 |
| Canberra | 0.3 | 2.00 | 2.21 | 0.686 |
| Melbourne | 0.2 | 0 | 0.20 | 0.062 |

Với LLM thì không cộng qua mọi câu trả lời được, nên chặng hai phải nhờ tới PPO: sinh mẫu liên tục, và giữ tới bốn mạng cùng lúc (mô hình đang học, bản gốc, reward model, và critic, một mạng đoán trước điểm). Bài D4 nói kỹ về chúng, chưa đọc cũng không sao.

![Hai con đường từ so sánh tới mô hình](../assets/e1-hai-duong.svg)

*Đường trên là RLHF ở phần D. Đường dưới là câu hỏi của bài này: có đi thẳng được không?*

## 2. Đọc ngược điểm từ mô hình

Công thức ở bài D3 đi từ điểm ra mô hình. Thử đi ngược lại. Lấy ví dụ của bài D3, trong đó Canberra được 1 điểm, hai thành phố kia 0 điểm, $\beta=1$:

| Đáp án | Bản gốc | Mô hình tốt nhất | Tỉ số | $\ln$ tỉ số |
|---|---:|---:|---:|---:|
| Sydney | 0.5 | 0.330 | 0.66 | $-0.416$ |
| Canberra | 0.3 | 0.538 | 1.79 | $+0.584$ |
| Melbourne | 0.2 | 0.132 | 0.66 | $-0.416$ |

Cột cuối: Canberra hơn Sydney $0.584+0.416=1$. Đúng bằng số điểm chênh nhau. Đáp án câu dự đoán đầu: **tính được**, chỉ cần so mô hình với bản gốc.

Từng con số riêng lẻ thì không phải là điểm: Canberra ra $0.584$ chứ không phải 1. Cả ba cùng thiếu $0.416$, mà đó chính là $V$, giá trị tốt nhất ở bài D3. Bài D3 cũng đã nói lý do: ở mô hình tốt nhất, điểm sau khi trừ phí bằng $V$ ở **mọi** câu,

$$
r(y)-\beta\log\frac{\pi^*(y)}{\pi_{\text{ref}}(y)}=V\qquad\Longrightarrow\qquad r(y)=\beta\log\frac{\pi^*(y)}{\pi_{\text{ref}}(y)}+V .
$$

Điều này đúng cho $\pi^*$. Còn một mô hình bất kỳ thì sao? Ta cứ tính cùng một biểu thức cho nó:

$$
\hat r_\pi(y)=\beta\log\frac{\pi(y)}{\pi_{\text{ref}}(y)} .
$$

Gọi đây là **điểm ngầm** của mô hình $\pi$. Câu nào mô hình viết nhiều hơn bản gốc thì có điểm ngầm dương, viết ít hơn thì âm. Mô hình cư xử *như thể* nó đã được tối ưu theo bảng điểm này.

!!! theorem "Định lý E1.1 (mô hình nào cũng tốt nhất, theo một bảng điểm nào đó)"
    Cho hữu hạn câu trả lời, $\pi_{\text{ref}}(y)>0$ với mọi $y$, và $\beta>0$. Với mọi mô hình $\pi$ có $\pi(y)>0$ ở mọi $y$: $\pi$ là mô hình tốt nhất của bài toán có phạt KL với điểm $r$ khi và chỉ khi có một số $c$ sao cho

    $$
    r(y)=\underbrace{\beta\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}}_{\text{điểm ngầm }\hat r_\pi(y)}+\,c\qquad\text{với mọi }y .
    $$

??? proof "Chứng minh"
    Theo Định lý D3.1, $\pi$ là mô hình tốt nhất khi và chỉ khi $\tilde r(y)=r(y)-\beta\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}$ bằng nhau ở mọi $y$. Gọi giá trị chung đó là $c$ rồi chuyển vế. $\blacksquare$

Vậy mỗi mô hình ứng với đúng một bảng điểm, không kể hằng số cộng. Học điểm hay học mô hình là học cùng một thứ, chỉ viết theo hai cách.

## 3. Hằng số biến mất

Còn vướng $V$. Muốn tính đúng nó phải cộng qua mọi câu trả lời. Với LLM thì chỉ ước lượng được, và bài D3 đã nói ước lượng này kém tin cậy khi $\beta$ nhỏ.

Nhưng nhìn lại bài D2. Dữ liệu so sánh không bao giờ hỏi *câu này được mấy điểm*. Nó chỉ hỏi *câu nào hơn*, và xác suất thắng chỉ phụ thuộc vào **hiệu** hai điểm:

$$
P(y^+\text{ thắng }y^-)=\sigma\big(r(y^+)-r(y^-)\big) .
$$

Thay điểm bằng điểm ngầm cộng $V$. Hai số $V$ trừ nhau là hết:

$$
r(y^+)-r(y^-)=\hat r_{\pi^*}(y^+)+V-\hat r_{\pi^*}(y^-)-V=\hat r_{\pi^*}(y^+)-\hat r_{\pi^*}(y^-) .
$$

Đại lượng khó tính duy nhất vừa biến mất. Đây là bước quan trọng nhất của cả bài. Với LLM, mỗi câu hỏi có một $V$ riêng. Nó vẫn triệt tiêu, vì hai câu trong một cặp luôn trả lời cùng một câu hỏi.

## 4. Loss của DPO

Bài D2 dạy một mạng $r$ chấm điểm sao cho nó giải thích được các lần so sánh. Giờ ta dùng đúng loss đó, nhưng thay $r$ bằng **điểm ngầm của chính mô hình ngôn ngữ**:

$$
\text{loss}_{\text{DPO}}=-\log\sigma\Big(\underbrace{\beta\log\frac{\pi_\theta(y^+)}{\pi_{\text{ref}}(y^+)}}_{\text{điểm ngầm, câu được chọn}}-\underbrace{\beta\log\frac{\pi_\theta(y^-)}{\pi_{\text{ref}}(y^-)}}_{\text{điểm ngầm, câu bị loại}}\Big) .
$$

Tên đầy đủ là *Direct Preference Optimization*: tối ưu thẳng theo sở thích, không qua điểm.

Thử trên 30 lần so sánh ở mục 1, $\beta=1$, learning rate $0.2$, bắt đầu từ bản gốc:

| Số bước | Sydney | Canberra | Melbourne | Loss trung bình |
|---:|---:|---:|---:|---:|
| 0 | 0.5 | 0.3 | 0.2 | 0.693 |
| 10 | 0.432 | 0.420 | 0.147 | 0.581 |
| 50 | 0.304 | 0.615 | 0.081 | 0.506 |
| 200 | 0.253 | 0.685 | 0.062 | 0.501 |
| 500 | 0.252 | 0.686 | 0.062 | 0.501 |

Dòng cuối trùng với bảng ở mục 1 tới từng chữ số. Đáp án câu dự đoán thứ hai: **đúng đích đó**. Không có reward model nào được học, và không có câu trả lời nào được sinh ra.

Loss dừng ở $0.501$ chứ không về 0. Người chấm có lúc chọn Canberra, có lúc chọn Sydney, nên không mô hình nào đoán đúng hết được.

!!! theorem "Định lý E1.2 (DPO và cách làm hai bước có cùng đích)"
    Với các giả thiết của Định lý E1.1, cho một bộ dữ liệu so sánh bất kỳ. Gọi $L(r)$ là loss của reward model ở Định lý D2.2 trên dữ liệu đó, và $L_{\text{DPO}}(\pi)$ là tổng loss của DPO. Khi đó

    $$
    L_{\text{DPO}}(\pi)=L(\hat r_\pi) .
    $$

    Vì vậy, trong mọi mô hình có xác suất dương ở mọi câu: $\pi$ làm $L_{\text{DPO}}$ nhỏ nhất khi và chỉ khi $\pi\propto\pi_{\text{ref}}\,e^{r/\beta}$ với một bảng điểm $r$ làm $L$ nhỏ nhất.

??? proof "Chứng minh"
    Đẳng thức có được khi thay $\hat r_\pi$ vào công thức của $L$.

    Theo Định lý E1.1, mỗi bảng điểm $r$ là điểm ngầm của mô hình $\pi_r\propto\pi_{\text{ref}}\,e^{r/\beta}$, cộng thêm một hằng số. $L$ không đổi khi cộng hằng số (Mệnh đề D2.1), nên $L(r)=L(\hat r_{\pi_r})=L_{\text{DPO}}(\pi_r)$. Khi $r$ chạy qua mọi bảng điểm thì $\pi_r$ chạy qua mọi mô hình có xác suất dương. Hai hàm nhận cùng các giá trị ở các cặp $(r,\ \pi_r)$ tương ứng, nên chỗ nhỏ nhất của hàm này ứng với chỗ nhỏ nhất của hàm kia. $\blacksquare$

Có hai trường hợp cần để ý. Nếu một câu thắng **mọi** lần so, không bảng điểm nào làm $L$ nhỏ nhất (bài tập 3 của D2), nên cả hai cách đều không có đích: loss cứ giảm mãi. Nếu có câu chưa từng được so, thì có vô số bảng điểm tốt như nhau, nên cũng có vô số đích. 30 lần so sánh ở trên không rơi vào trường hợp nào.

Định lý nói về trường hợp lý tưởng: mỗi câu trả lời có xác suất riêng, chỉnh thế nào cũng được. LLM dùng chung tham số cho mọi câu, nên ngoài đời hai cách có thể ra kết quả khác nhau. Bài E2 và E4 bàn về phần khác nhau đó.

## 5. Dùng ngay: một cặp câu trong LLM

Với LLM, log xác suất của cả câu là tổng log xác suất các token (bài D1). Mỗi cặp chỉ cần **bốn** con số:

| | Được chọn $y^+$ | Bị loại $y^-$ |
|---|---:|---:|
| $\log\pi_\theta(y)$ | $-12$ | $-20$ |
| $\log\pi_{\text{ref}}(y)$ | $-13$ | $-18$ |
| Hiệu, tức $\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ | $+1$ | $-2$ |
| Điểm ngầm với $\beta=0.1$ | $+0.1$ | $-0.2$ |

Hiệu điểm ngầm là $0.3$, nên loss là $-\log\sigma(0.3)=0.554$. Bằng code thì chỉ có vài dòng:

```text
diem_chon = beta * (logp_chon - logp_chon_ban_goc)
diem_loai = beta * (logp_loai - logp_loai_ban_goc)
loss = -log_sigmoid(diem_chon - diem_loai).mean()
```

Hai con số của bản gốc không đổi suốt quá trình huấn luyện, nên tính một lần rồi lưu lại là đủ.

So với PPO ở bài D4:

| | PPO cho LLM | DPO |
|---|---|---|
| Policy | có, được huấn luyện | có, được huấn luyện |
| Bản gốc | có | có |
| Reward model | có | không |
| Critic | có | không |
| Sinh câu trả lời lúc huấn luyện | liên tục | không |
| Dữ liệu cần có | câu hỏi, và một reward model (thường cũng học từ các cặp so sánh) | các cặp câu đã so sánh |

Khi dùng thật, để ý ba chỗ:

- **$\beta$ vẫn là mức phạt của bài D3**, nên nhỏ là cho đi xa. Với 30 lần so sánh ở trên, $\beta=1$ cho Canberra $69\%$, $\beta=0.5$ cho $91\%$, còn $\beta=0.1$ thì gần như $100\%$. Bài báo DPO mặc định dùng $\beta=0.1$. Mức này rất nhẹ, đích nằm rất xa bản gốc, nên cần theo dõi để dừng kịp.
- **Bản gốc nên là mô hình đã viết ra các câu trong dữ liệu.** Nếu không có mô hình đó, bài báo đề nghị làm SFT trên các câu được chọn trước, rồi lấy kết quả làm bản gốc.
- **Ở bước đầu tiên, loss luôn là $\ln2=0.693$**, vì mô hình còn trùng với bản gốc và mọi điểm ngầm bằng 0. Thấy số khác thì nên tìm lỗi trong code.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Ở mô hình tốt nhất, $\beta\log\frac{\pi^*}{\pi_{\text{ref}}}$ chính là điểm, chỉ lệch một hằng số.
    2. So sánh chỉ dùng hiệu hai điểm, nên hằng số khó tính kia tự triệt tiêu.
    3. DPO là loss của reward model, trong đó điểm được thay bằng điểm ngầm của mô hình ngôn ngữ. Học xong điểm thì cũng xong luôn mô hình.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [E2](02-gradient-dpo.md): loss của DPO giảm đều, vậy mà câu được chọn lại hiếm đi.

---

## 6. Bỏ bản gốc ra khỏi loss thì sao

*Dùng lại ở bài E3, khi gặp các biến thể không cần bản gốc.*

Dùng bản gốc thì phải chạy thêm một mô hình trên toàn bộ dữ liệu. Thử bỏ nó đi, chỉ dùng $\beta\log\pi_\theta(y^+)-\beta\log\pi_\theta(y^-)$ trong sigmoid. Loss vẫn tính được. Nhưng đích thì đổi:

| | Sydney | Canberra | Melbourne |
|---|---:|---:|---:|
| Đích khi có bản gốc | 0.252 | 0.686 | 0.062 |
| Đích khi bỏ bản gốc | 0.163 | 0.737 | 0.100 |

Dòng dưới là $e^r$ chia cho tổng: $(1.63,\ 7.38,\ 1)$ chia cho $10.01$. Thông tin "bản gốc hay nói Sydney" đã mất.

Ở đây thì chưa có gì nghiêm trọng. Giờ thêm câu lạ của bài D3, câu mà bản gốc chỉ viết $0.1\%$ số lần. Giả sử người chấm thấy cả bốn câu ngang nhau, nên mọi điểm bằng 0:

- Có bản gốc: đích là chính bản gốc, câu lạ vẫn $0.1\%$.
- Bỏ bản gốc: đích là chia đều, câu lạ lên **25%**.

!!! theorem "Mệnh đề E1.3 (bỏ bản gốc là coi câu nào cũng tự nhiên như câu nào)"
    Thay $\log\frac{\pi_\theta(y)}{\pi_{\text{ref}}(y)}$ bằng $\log\pi_\theta(y)$ trong loss của DPO thì được đúng loss của DPO với bản gốc chia đều cho mọi câu trả lời. Đích của nó là $\pi\propto e^{r/\beta}$, với $r$ là bảng điểm làm loss của reward model nhỏ nhất.

??? proof "Chứng minh"
    Với bản gốc chia đều trên $K$ câu, $\log\frac{\pi_\theta(y)}{1/K}=\log\pi_\theta(y)+\log K$. Số $\log K$ có mặt ở cả hai câu trong cặp nên triệt tiêu. Phần còn lại là Định lý E1.2 với $\pi_{\text{ref}}(y)=1/K$. $\blacksquare$

Trong số mọi chuỗi token có thể viết ra, phần lớn là vô nghĩa. Coi câu nào cũng tự nhiên như câu nào là một giả định rất lạ. Trong thực tế, cách này vẫn chạy được, vì huấn luyện xuất phát **từ** bản gốc, bước ngắn, và dừng sớm. Lúc đó thứ giữ mô hình ở gần bản gốc là quá trình huấn luyện, không phải loss.

## 7. Tự chạy thử

Đoạn code đi cả hai đường trên 30 lần so sánh: học điểm rồi áp dụng công thức nghiệm, và chạy thẳng DPO. Thử đổi `beta` thành `0.5`, rồi đổi `ref` trong `diem_ngam` thành `1/3` để thấy Mệnh đề E1.3.

```python
import numpy as np

# thang[i, j]: số lần i thắng j, thứ tự Sydney, Canberra, Melbourne
thang = np.array([[0, 2, 6], [8, 0, 9], [4, 1, 0]], dtype=float)
ref, beta = np.array([0.5, 0.3, 0.2]), 1.0


def day(diem):
    """Thắng thật trừ thắng theo mô hình, như Định lý D2.2."""
    doan = 1 / (1 + np.exp(-(diem[:, None] - diem[None, :])))
    return (thang - (thang + thang.T) * doan).sum(axis=1) / thang.sum()


r = np.zeros(3)
for buoc in range(3000):
    r += 0.5 * day(r)
hai_chang = ref * np.exp(r / beta)

z = np.log(ref)
for buoc in range(3000):
    pi = np.exp(z) / np.exp(z).sum()
    diem_ngam = beta * np.log(pi / ref)
    z += 0.2 * beta * day(diem_ngam)
print("học điểm rồi áp dụng công thức:", (hai_chang / hai_chang.sum()).round(3))
print("DPO đi thẳng:                  ", pi.round(3))
print("điểm:      ", (r - r[2]).round(2))
print("điểm ngầm: ", (diem_ngam - diem_ngam[2]).round(2))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"DPO không có phạt KL."** Đúng một nửa. **Đích** của DPO là đích của bài toán có phạt KL, và $\beta$, $\pi_{\text{ref}}$ trong loss đến từ khoản phạt đó. Nhưng loss không đo KL. Nó chỉ nhìn hai câu trong cặp, nên không giữ được những câu không có trong dữ liệu (bài E2).
    - **"DPO không dùng reward model nên không dùng giả định nào về sở thích."** Nó dùng đúng giả định của bài D2: xác suất thắng là sigmoid của hiệu điểm.
    - **"DPO là một dạng RL."** Tùy cách gọi. Nó giải bài toán của RL, nhưng lúc huấn luyện thì giống học có giám sát: dữ liệu cố định, không sinh mẫu, không cần policy gradient.

## 9. Bài tập

1. **(Cơ bản)** Bản gốc $(0.5,\ 0.3,\ 0.2)$, một mô hình khác trả lời $(0.25,\ 0.6,\ 0.15)$, $\beta=0.5$. Tính điểm ngầm của ba đáp án. Theo mô hình này, xác suất người chấm chọn Canberra thay vì Sydney là bao nhiêu?

    ??? success "Lời giải"
        Sydney: $0.5\ln0.5=-0.347$. Canberra: $0.5\ln2=0.347$. Melbourne: $0.5\ln0.75=-0.144$.

        Hiệu Canberra và Sydney là $0.693=\ln2$, nên xác suất là $\sigma(\ln2)=\frac23$.

2. **(Cơ bản)** Với cặp câu ở mục 5, tính lại loss khi $\beta=0.5$. Nếu cộng $3$ vào cả hai log xác suất của $\pi_\theta$ thì loss đổi thế nào?

    ??? success "Lời giải"
        Hiệu điểm ngầm là $0.5\times\big(1-(-2)\big)=1.5$, loss là $-\log\sigma(1.5)=0.201$.

        Cộng 3 vào cả hai thì hiệu không đổi, nên loss không đổi. Hai câu cùng dễ xuất hiện hơn gấp $e^3\approx20$ lần, hay cùng hiếm đi 20 lần, DPO đều không phân biệt được. Bài E2 bắt đầu từ chỗ này.

3. **(Trung bình)** Chạy DPO xong được $\pi_1$. Giờ lấy $\pi_1$ làm bản gốc mới, dùng lại **đúng** dữ liệu so sánh cũ và $\beta$ cũ, chạy DPO lần hai. Đích là gì? Viết nó theo bản gốc ban đầu.

    ??? success "Lời giải"
        Lần một: $\pi_1\propto\pi_{\text{ref}}\,e^{r/\beta}$. Lần hai: $\pi_2\propto\pi_1\,e^{r/\beta}\propto\pi_{\text{ref}}\,e^{2r/\beta}$.

        Giống như chạy một lần với mức phạt $\beta/2$. Với $\beta=1$, sau lần hai Canberra được $0.915$, đúng con số của $\beta=0.5$ ở mục 5. Làm lại nhiều lần trên cùng dữ liệu là lặng lẽ giảm mức phạt, không phải học thêm điều gì mới.

4. **(Khó)** Người chấm bấm bừa: với xác suất $\varepsilon$, kết quả của một lần so sánh bị đảo ngược. Giả sử xác suất thắng thật là $\sigma(r_1-r_2)$. Dữ liệu cho thấy tỉ lệ thắng bao nhiêu? DPO học trên dữ liệu đó sẽ đi xa hơn hay gần hơn so với dữ liệu sạch? Tính cho hiệu điểm bằng 3 và $\varepsilon=0.1$.

    ??? success "Lời giải"
        Tỉ lệ thắng quan sát được là $(1-\varepsilon)\sigma(\Delta)+\varepsilon\big(1-\sigma(\Delta)\big)=\varepsilon+(1-2\varepsilon)\,\sigma(\Delta)$, với $\Delta=r_1-r_2$.

        Với $\Delta=3$: $\sigma(3)=0.953$, tỉ lệ quan sát được là $0.1+0.8\times0.953=0.862$. DPO sẽ tìm hiệu điểm ngầm $\ln\frac{0.862}{0.138}=1.83$ thay vì $3$.

        Với $\varepsilon<\frac12$, tỉ lệ luôn bị kéo về gần $\frac12$, nên hiệu điểm nhỏ lại và mô hình đi gần hơn. Với hai câu trả lời, nhiễu kiểu này chỉ làm DPO rụt rè hơn, không làm nó đi ngược hướng. Khi có nhiều câu, các cặp bị kéo về không đều nhau, nên bảng điểm còn bị méo, và hai câu gần ngang điểm có thể đổi thứ tự.
