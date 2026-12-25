# G2. Chọn giải thuật nào

!!! abstract "Học xong bài này"
    - Có một bài toán thật thì biết hỏi gì để chọn giữa SFT, DPO, PPO, GRPO và distillation.
    - Tính nhanh được một bài toán có đủ dễ để RL bắt đầu học hay không.
    - Nhìn triệu chứng lúc huấn luyện mà đoán được chỗ hỏng, và biết quay lại bài nào.

    **Cần biết trước:** [bài A1](../a-on-toan/01-ky-vong.md), [bài A3](../a-on-toan/03-giam-phuong-sai.md), và nội dung chính của các phần D, E, F.

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Mô hình giải đúng một loại toán 1% số lần. Phải cho nó viết khoảng bao nhiêu câu trả lời để gần như chắc chắn (95%) có ít nhất một câu đúng?
    2. Mô hình cũ đúng 60% trên bộ 500 câu hỏi, mô hình mới đúng 62%. Có kết luận được mô hình mới giỏi hơn không?

## 1. Câu hỏi đầu tiên là dữ liệu, không phải giải thuật

Người mới thường hỏi "PPO hay DPO hay GRPO?". Câu hỏi có ích hơn là: **có gì để biết một câu trả lời tốt hay kém?** Trả lời xong thì danh sách lựa chọn thường chỉ còn một hai cái.

| Đang có | Bắt đầu bằng | Vì sao |
|---|---|---|
| Các câu trả lời mẫu tốt | SFT | rẻ nhất, dễ gỡ lỗi nhất |
| Các cặp "câu này hơn câu kia" | DPO | học thẳng từ cặp, không cần sinh mẫu |
| Nút thích và không thích | KTO | không đòi hỏi phải có cặp |
| Máy chấm đúng sai được | GRPO, RLOO | điểm rẻ và đáng tin, cho phép sinh nhiều mẫu |
| Một mô hình giỏi hơn, xem được log xác suất | on-policy distillation | tín hiệu ở từng token |
| Chỉ có người so sánh, không có máy chấm, và mô hình phải đi xa bản gốc | reward model, rồi PPO hoặc GRPO | cần điểm cho những câu chưa ai so |

Bảng này là điểm **bắt đầu**. Trong thực tế người ta ghép nhiều bước: SFT để biết việc, rồi DPO hoặc RL để giỏi hơn.

## 2. Bài toán có đủ dễ để RL bắt đầu không

RL chỉ khuếch đại những gì mô hình **đã** làm được đôi khi. Mô hình không bao giờ trả lời đúng thì mọi advantage bằng 0 (bài F1), và không có gì để học.

Vậy phải sinh bao nhiêu câu mới thấy một câu đúng? Với tỉ lệ đúng $p$, xác suất cả $n$ câu đều sai là $(1-p)^n$.

!!! theorem "Mệnh đề G2.1 (cần bao nhiêu mẫu để thấy câu đúng)"
    Các câu trả lời được sinh độc lập, mỗi câu đúng với xác suất $p\in(0,1)$. Muốn thấy ít nhất một câu đúng với xác suất từ $1-\delta$ trở lên, cần và đủ

    $$
    n\ge\frac{\ln\delta}{\ln(1-p)},\qquad\text{và khi }p\text{ nhỏ, vế phải xấp xỉ }\frac{\ln(1/\delta)}p .
    $$

??? proof "Chứng minh"
    Cần $(1-p)^n\le\delta$. Lấy log hai vế, $n\ln(1-p)\le\ln\delta$. Chia cho $\ln(1-p)<0$ thì đổi chiều bất đẳng thức. Khi $p$ nhỏ, $\ln(1-p)\approx-p$. $\blacksquare$

Với $\delta=5\%$, $\ln20=3.0$, nên có một quy tắc dễ nhớ: **cần khoảng $\frac3p$ câu**.

| Tỉ lệ đúng $p$ | 30% | 10% | 1% | 0.1% |
|---|---:|---:|---:|---:|
| Số câu để chắc 95% | 9 | 29 | 299 | 2995 |

Đáp án câu dự đoán đầu: khoảng **300 câu**, cho mỗi câu hỏi.

Vậy trước khi viết dòng code RL nào, hãy cho mô hình trả lời khoảng 100 câu hỏi, mỗi câu 8 lần, và xem phân bố của tỉ lệ đúng:

- **Phần lớn câu hỏi đúng từ 10% tới 90%:** rất hợp cho GRPO.
- **Phần lớn gần 0%:** RL sẽ đứng yên. Làm SFT trước, chọn câu hỏi dễ hơn, hoặc cho điểm từng phần.
- **Phần lớn gần 100%:** không còn gì để học. Tìm câu hỏi khó hơn.

Đừng đọc quá kỹ từng câu hỏi một. Hỏi 8 lần thì một câu hỏi có tỉ lệ đúng 10% vẫn có 43% khả năng ra 0 trên 8. Hãy nhìn phân bố chung của cả 100 câu hỏi, và hỏi thêm ở những câu ra 0.

## 3. Tốn bao nhiêu

Phần tốn nhất của RL thường là **sinh** câu trả lời, vì phải viết lần lượt từng token. DPO chỉ **đọc** các câu có sẵn, cả câu cùng lúc.

Thử tính một lần chạy GRPO cỡ vừa: 32 câu hỏi mỗi bước, 16 câu trả lời mỗi câu hỏi, trung bình 2000 token.

$$
32\times16\times2000\approx1\text{ triệu token mỗi bước},
$$

1000 bước là khoảng **1 tỉ token phải sinh**. Còn DPO trên 100 nghìn cặp, mỗi câu 500 token, thì mỗi lượt đọc $100\,000\times2\times500=100$ triệu token, và không phải sinh gì cả.

| | Sinh mẫu | Mạng phải giữ | Khó chỉnh |
|---|---|---|---|
| SFT | không | 1 | dễ |
| DPO | không | 1, thêm log xác suất của bản gốc tính sẵn | vừa |
| GRPO | nhiều | 1 hoặc 2 | vừa |
| On-policy distillation | vừa | 2 | vừa |
| PPO với reward model | nhiều | 4 | khó |

Bắt đầu từ dòng trên cùng còn dùng được cho bài toán của mình, rồi đi xuống khi thấy rõ dòng đó không đủ.

## 4. Đo cho đúng trước khi so

Đổi giải thuật, đổi $\beta$, đổi learning rate, rồi so tỉ lệ đúng. Chênh 2 điểm phần trăm có nghĩa gì không?

Giả sử mỗi mô hình làm một bộ 500 câu hỏi **riêng**. Sai số chuẩn của **hiệu** hai tỉ lệ đúng là

$$
\sqrt{\frac{0.6\times0.4+0.62\times0.38}{500}}=0.031 .
$$

Chênh lệch $0.02$ còn nhỏ hơn một lần sai số chuẩn. Đáp án câu dự đoán thứ hai: **chưa kết luận được**. Muốn khá chắc thì chênh lệch phải gấp khoảng 2 lần sai số chuẩn, tức cần cỡ 4800 câu hỏi cho mỗi bên.

Có một cách rẻ hơn: cho hai mô hình làm **cùng** bộ câu hỏi, rồi chỉ nhìn những câu mà chúng trả lời khác nhau. Giả sử mô hình mới đúng mà cũ sai ở 6% số câu, cũ đúng mà mới sai ở 4%. Hiệu vẫn là 2%, nhưng sai số chuẩn giảm:

$$
\sqrt{\frac{0.06+0.04-0.02^2}{500}}=0.014 .
$$

Với 500 câu thì $0.02$ vẫn chưa đủ rõ, nhưng giờ chỉ cần khoảng 1000 câu hỏi là đạt mốc 2 lần. Phần may rủi do câu hỏi khó hay dễ đã triệt tiêu, vì hai mô hình cùng gặp nó. Đây đúng là phép tính ở mục 6 bài A3.

Con số 1000 là mức tối thiểu. Nếu chênh lệch thật đúng bằng 2% thì với chừng đó câu, vẫn có một nửa khả năng kết quả đo được nằm dưới mốc. Muốn thấy rõ trong 80% số lần thì cần khoảng gấp đôi.

!!! theorem "Mệnh đề G2.2 (so hai mô hình trên cùng bộ câu hỏi)"
    Bốc $n$ câu hỏi độc lập. Mô hình mới đúng mà cũ sai với xác suất $b$, cũ đúng mà mới sai với xác suất $c$. Gọi $\hat D$ là hiệu hai tỉ lệ đúng đo trên cùng $n$ câu đó. Khi đó

    $$
    \mathbb E[\hat D]=b-c,\qquad\operatorname{Var}(\hat D)=\frac{b+c-(b-c)^2}n .
    $$

    So với việc đo mỗi mô hình trên một bộ $n$ câu hỏi riêng, phương sai này nhỏ hơn một lượng $\frac2n\operatorname{Cov}(\text{mới đúng},\ \text{cũ đúng})$.

??? proof "Chứng minh"
    Với mỗi câu hỏi, đặt $D=1$ nếu mới đúng cũ sai, $-1$ nếu ngược lại, 0 nếu giống nhau. $\mathbb E[D]=b-c$ và $\mathbb E[D^2]=b+c$, nên $\operatorname{Var}(D)=b+c-(b-c)^2$. Trung bình của $n$ câu độc lập thì chia cho $n$ (Định lý A1.1).

    Gọi $X$, $Y$ là 0 hoặc 1 tùy mô hình mới, cũ có đúng không. $\operatorname{Var}(X-Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)-2\operatorname{Cov}(X,Y)$. Đo trên hai bộ riêng thì không có số hạng cuối. $\blacksquare$

Hai mô hình cùng đi ra từ một bản gốc thường đúng sai khá giống nhau, nên $\operatorname{Cov}$ dương và cách này có lợi rõ rệt.

## 5. Dùng ngay: từ triệu chứng tới bài học

| Triệu chứng | Nghĩ tới trước tiên | Kiểm tra | Bài |
|---|---|---|---|
| Điểm đứng yên từ đầu | không có nhóm nào có cả đúng lẫn sai | tỉ lệ nhóm dạy được | F1, G2 |
| Điểm tăng, người đọc chê | reward hacking | đọc 50 câu trả lời điểm cao nhất | D5 |
| Điểm tăng rồi rơi đột ngột | bước quá dài, hoặc máy sinh mẫu và máy huấn luyện lệch nhau | KL mỗi bước, KL giữa hai máy | C4, F5 |
| Câu trả lời ngày càng dài | thưởng thiên về câu dài, hoặc phép chia cho độ dài | độ dài của riêng câu đúng, câu sai | D5, F3 |
| Câu trả lời ngày càng giống nhau | entropy giảm quá nhanh | entropy theo từng bước | F5 |
| Loss DPO giảm, chất lượng giảm | câu được chọn cũng bị kéo xuống | log xác suất riêng của câu được chọn | E2 |
| DPO tốt lúc đầu, tệ dần | đích ở quá xa, hoặc dữ liệu đã cũ | dừng sớm, sinh dữ liệu mới | E3, E4 |
| Hai lần chạy cho kết quả rất khác | dao động lớn | chạy ít nhất 3 seed | A1, G2 |

Quy trình gợi ý cho một dự án mới:

1. **Viết bộ đánh giá trước.** Vài trăm câu hỏi không bao giờ dùng để huấn luyện, và cách chấm.
2. **Đo bản gốc**, kể cả tỉ lệ đúng của từng câu hỏi khi hỏi nhiều lần.
3. **Thử prompt tốt hơn và SFT.** Nhiều bài toán dừng được ở đây.
4. **Chọn giải thuật** theo bảng ở mục 1.
5. **Chạy nhỏ trước**, với các con số theo dõi đã bật, rồi mới chạy lớn.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Hỏi "có gì để chấm" trước khi hỏi "dùng giải thuật nào".
    2. RL chỉ khuếch đại điều mô hình đã làm được đôi khi. Tỉ lệ đúng $p$ thì cần cỡ $\frac3p$ câu trả lời mới chắc chắn thấy một câu đúng.
    3. So hai mô hình trên cùng bộ câu hỏi, và tính sai số chuẩn trước khi mừng.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [G3](03-bai-cuoi-khoa.md): tự viết PPO, DPO và GRPO.

---

## 6. Khi nào không nên dùng RL

*Đọc thêm.*

- **Mô hình thiếu kiến thức.** Thưởng không dạy được một sự kiện mô hình chưa từng thấy. Nó chỉ chọn trong những gì mô hình có thể viết ra. Thiếu kiến thức thì thêm tài liệu vào prompt, hoặc huấn luyện thêm trên tài liệu.
- **Cách chấm dễ lừa.** Nếu bạn nghĩ ra được một câu trả lời dở mà điểm cao, mô hình cũng sẽ tìm ra. Sửa cách chấm trước.
- **Chỉ cần tỉ lệ đúng cao hơn một chút, và số lần gọi ít.** Cho mô hình trả lời $n$ lần rồi chọn câu tốt nhất (best-of-$n$, bài D5) có thể đủ, không phải huấn luyện gì.
- **Không đo được.** Không có bộ đánh giá đáng tin thì không biết RL có giúp gì hay không.

## 7. Tự chạy thử

Đoạn code mô phỏng 20 nghìn lần đánh giá để kiểm lại mục 4: hiệu đo được dao động bao nhiêu khi dùng chung bộ câu hỏi và khi dùng hai bộ riêng. Thử đổi `n` thành 5000.

```python
import numpy as np

rng = np.random.default_rng(0)
n, lan = 500, 20_000
# xác suất của bốn trường hợp: cùng đúng, chỉ mới đúng, chỉ cũ đúng, cùng sai
p = np.array([0.56, 0.06, 0.04, 0.34])
dem = rng.multinomial(n, p, size=lan)
chung = (dem[:, 1] - dem[:, 2]) / n
rieng = rng.binomial(n, 0.62, lan) / n - rng.binomial(n, 0.60, lan) / n
for ten, d in (("chung bộ câu hỏi", chung), ("hai bộ riêng", rieng)):
    print(f"{ten:17s} trung bình {d.mean():.3f}  sai số chuẩn {d.std():.3f}", end="  ")
    print(f"tưởng nhầm mô hình mới kém hơn: {(d < 0).mean():.0%}")

for ti_le in (0.3, 0.1, 0.01, 0.001):
    print(ti_le, "cần", int(np.ceil(np.log(0.05) / np.log(1 - ti_le))), "câu trả lời")
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"GRPO mới hơn nên tốt hơn DPO."** Chúng dùng hai loại dữ liệu khác nhau. Chỉ có cặp so sánh thì phải học một reward model trước, GRPO mới có điểm để dùng.
    - **"Có reward model rồi thì không cần người đọc."** Reward model là thứ dễ sai nhất trong hệ thống. Đọc câu trả lời thật là cách phát hiện sớm nhất.
    - **"Tỉ lệ đúng trên bộ huấn luyện tăng là đã học được."** Phải đo trên câu hỏi không dùng để huấn luyện.

## 9. Bài tập

1. **(Cơ bản)** Chọn điểm bắt đầu cho từng bài toán: (a) chatbot nội bộ phải trả lời đúng giọng văn của công ty, có 2000 đoạn hội thoại mẫu. (b) Mô hình viết SQL, có sẵn cơ sở dữ liệu để chạy thử và so kết quả. (c) Ứng dụng có 50 nghìn lượt bấm thích và không thích.

    ??? success "Lời giải"
        (a) SFT trên các đoạn mẫu. Giọng văn là thứ bắt chước được.

        (b) SFT trước nếu mô hình còn hay viết sai cú pháp, rồi GRPO: chạy câu SQL là chấm được. Coi chừng câu SQL cho kết quả đúng do tình cờ trên dữ liệu thử.

        (c) KTO. Nhớ rằng người bấm nút không đại diện cho mọi người dùng, và hai nhãn thường lệch nhau nhiều về số lượng.

2. **(Cơ bản)** Mô hình đúng 3% ở một loại câu hỏi. Dùng GRPO với nhóm 16 câu, khoảng bao nhiêu phần trăm nhóm dạy được điều gì? Để một nửa số nhóm dạy được thì cần nhóm bao nhiêu câu?

    ??? success "Lời giải"
        $1-0.97^{16}-0.03^{16}=0.386$. Khoảng 39%.

        Cần $0.97^G\le0.5$, tức $G\ge\frac{\ln0.5}{\ln0.97}=22.8$, vậy 23 câu.

3. **(Trung bình)** Hai mô hình đúng $70\%$ và $73\%$ trên cùng 1000 câu hỏi. Chúng trả lời khác nhau (một đúng một sai) ở 9% số câu. Chênh lệch này có đáng tin không?

    ??? success "Lời giải"
        $b-c=0.03$, $b+c=0.09$. Sai số chuẩn: $\sqrt{\frac{0.09-0.0009}{1000}}=0.0094$. Chênh lệch gấp $3.2$ lần sai số chuẩn: khá chắc.

        Nếu đo trên hai bộ riêng: $\sqrt{\frac{0.21+0.1971}{1000}}=0.020$, chỉ gấp $1.5$ lần.

4. **(Khó)** Bạn thử 20 cấu hình khác nhau, mọi cấu hình thật ra đều ngang bản cũ. Mỗi lần so, xác suất tưởng nhầm "tốt hơn rõ rệt" là $2.5\%$. Xác suất có ít nhất một cấu hình trông tốt hơn rõ rệt là bao nhiêu (coi các lần so độc lập)? Nên làm gì?

    ??? success "Lời giải"
        $1-0.975^{20}=0.397$. Gần 40%.

        Chọn cấu hình tốt nhất trong nhiều cấu hình cũng là một kiểu best-of-$n$, và nó khai thác nhiễu của bộ đánh giá giống như mô hình khai thác lỗi của reward model (bài D5). Cách chữa: giữ riêng một bộ câu hỏi thứ hai, chỉ dùng một lần để kiểm tra cấu hình cuối cùng.
