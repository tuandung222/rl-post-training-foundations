# A6. Importance sampling

!!! abstract "Học xong bài này"
    - Dùng được câu trả lời của mô hình cũ để đánh giá mô hình mới, bằng một phép nhân.
    - Biết khi nào cách này đáng tin, khi nào nó cho kết quả vô dụng dù "đúng về trung bình".
    - Hiểu vì sao PPO và GRPO phải giữ mô hình mới ở gần mô hình vừa sinh ra dữ liệu.

    **Cần biết trước:** [bài A1](01-ky-vong.md), và công thức tính nhanh phương sai ở mục 1 của [bài A3](03-giam-phuong-sai.md). Bài tập 4 cần thêm [bài A2](02-softmax-log.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Mô hình cũ trả lời Canberra 30% số lần, mô hình mới 60%. Bạn chỉ có 100 câu trả lời của mô hình **cũ**. Có tính được điểm trung bình của mô hình mới không?
    2. Với mỗi token, xác suất ở mô hình mới gấp $1.01$ lần ở mô hình cũ. Một câu dài 100 token. Xác suất của cả câu thay đổi bao nhiêu lần?

## 1. Sinh câu trả lời rất tốn kém

Mỗi bước huấn luyện cần vài câu trả lời để ước lượng đạo hàm. Với một LLM, phần sinh câu trả lời thường chiếm phần lớn thời gian. Sinh xong, cập nhật một bước, rồi vứt đi thì phí.

Ta muốn dùng lại chúng. Vướng ở chỗ: sau khi cập nhật, mô hình đã khác. Các câu trả lời kia là của mô hình **cũ**.

Lấy ví dụ cụ thể:

| Đáp án | Mô hình cũ $\pi_{\text{cũ}}$ | Mô hình mới $\pi_{\text{mới}}$ | Điểm |
|---|---:|---:|---:|
| Sydney | 0.5 | 0.2 | 0 |
| Canberra | 0.3 | 0.6 | 1 |
| Melbourne | 0.2 | 0.2 | 0 |

Điểm trung bình thật của mô hình mới là $0.6$. Nếu lấy câu trả lời của mô hình cũ rồi tính trung bình như ở bài A1, ta được khoảng $0.3$. Sai hẳn, và lấy thêm mẫu cũng không cứu được.

## 2. Nhân với tỉ số xác suất

Giống như khảo sát một lớp học có số nam và nữ bằng nhau, mà lỡ phỏng vấn 8 nam và 2 nữ. Ta không cần phỏng vấn lại. Chỉ cần tính mỗi bạn nữ nặng hơn, mỗi bạn nam nhẹ đi, cho đúng tỉ lệ thật.

Ở đây cũng vậy. Canberra xuất hiện ở mô hình mới nhiều gấp đôi mô hình cũ, nên mỗi lần gặp Canberra thì tính bằng hai lần. Tỉ số này gọi là **importance weight**:

$$
w_a=\frac{\pi_{\text{mới}}(a)}{\pi_{\text{cũ}}(a)} .
$$

| Đáp án | Trọng số $w$ | Số lần gặp trong 10 câu | Số lần sau khi nhân |
|---|---:|---:|---:|
| Sydney | $0.2/0.5=0.4$ | 5 | 2 |
| Canberra | $0.6/0.3=2$ | 3 | 6 |
| Melbourne | $0.2/0.2=1$ | 2 | 2 |

Cột cuối là 2, 6, 2: đúng tỉ lệ của mô hình mới. Điểm trung bình tính theo đó là $6/10=0.6$.

Đáp án câu dự đoán đầu: **tính được**, miễn là biết hai xác suất của từng câu trả lời.

!!! theorem "Định lý A6.1 (importance sampling)"
    Giả sử mọi đáp án mà mô hình mới có thể chọn thì mô hình cũ cũng có thể chọn: $\pi_{\text{mới}}(a)>0$ kéo theo $\pi_{\text{cũ}}(a)>0$. Khi đó, với mọi hàm $f$:

    $$
    \underbrace{\mathbb E_{a\sim\pi_{\text{cũ}}}\Big[\frac{\pi_{\text{mới}}(a)}{\pi_{\text{cũ}}(a)}\,f(a)\Big]}_{\text{mẫu lấy từ mô hình cũ}}=\underbrace{\mathbb E_{a\sim\pi_{\text{mới}}}[f(a)]}_{\text{điều muốn biết về mô hình mới}} .
    $$

    Nói riêng, trung bình của trọng số luôn bằng 1.

??? proof "Chứng minh"
    Viết kỳ vọng thành tổng, chỉ gồm các đáp án có $\pi_{\text{cũ}}(a)>0$. Xác suất cũ triệt tiêu với mẫu số:

    $$
    \sum_a\pi_{\text{cũ}}(a)\,\frac{\pi_{\text{mới}}(a)}{\pi_{\text{cũ}}(a)}\,f(a)=\sum_a\pi_{\text{mới}}(a)\,f(a) .
    $$

    Các đáp án bị bỏ qua có $\pi_{\text{cũ}}(a)=0$, nên theo giả thiết $\pi_{\text{mới}}(a)=0$ và không đóng góp gì. Lấy $f=1$ thì vế phải là $\sum_a\pi_{\text{mới}}(a)=1$. $\blacksquare$

## 3. Đúng về trung bình, nhưng dao động bao nhiêu

Bài A1 đã dặn: không chệch chưa có nghĩa là chính xác. Tính phương sai cho một câu trả lời, bằng trung bình của bình phương trừ đi bình phương của trung bình.

- **Lấy thẳng từ mô hình mới.** Điểm là 0 hoặc 1 với xác suất đúng $0.6$. Phương sai: $0.6\times0.4=0.24$.
- **Dùng mẫu cũ.** Giá trị $w\times r$ là $2$ với xác suất $0.3$, và $0$ với xác suất $0.7$. Phương sai: $0.3\times2^2-0.6^2=0.84$.

Gấp $3.5$ lần. Tức là 100 câu trả lời cũ chỉ đáng giá như khoảng 29 câu trả lời mới. Vẫn dùng được.

Giờ đổi mô hình cũ thành một mô hình hiếm khi trả lời đúng, chỉ $1\%$: $\pi_{\text{cũ}}=(0.79,\ 0.01,\ 0.20)$. Trọng số của Canberra là $0.6/0.01=60$. Phương sai: $0.01\times60^2-0.36=35.64$.

Với 100 câu trả lời cũ, kết quả ước lượng phụ thuộc vào việc gặp Canberra mấy lần:

| Số lần gặp Canberra | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| Xác suất | 0.366 | 0.370 | 0.185 | 0.061 |
| Kết quả ước lượng | 0 | 0.6 | 1.2 | 1.8 |

![Phân phối của kết quả ước lượng từ 100 mẫu cũ](../assets/a6-uoc-luong.svg)

*Hai trường hợp đều có trung bình đúng $0.6$ (vạch cam). Bên phải, hơn một phần ba số lần ra kết quả 0, và nhiều lần ra điểm cao hơn 1.*

Tính đủ mọi trường hợp, kể cả từ 4 lần trở lên, thì trung bình đúng bằng $0.6$ như định lý hứa. Nhưng hãy nhìn từng lần:

- 37% số lần ra 0.
- 37% số lần ra đúng $0.6$.
- 26% số lần ra từ $1.2$ trở lên, vô lý với một thang điểm tối đa là 1.

Cầm **một** kết quả trong tay, ta không biết mình rơi vào trường hợp nào. **Không chệch, mà gần như vô dụng.**

Bài học: importance sampling chỉ tốt khi hai mô hình gần nhau, để không trọng số nào quá lớn.

## 4. Câu dài làm trọng số bùng lên

Với LLM còn một vấn đề nữa. Xác suất của một câu là **tích** xác suất của từng token, nên trọng số của cả câu cũng là tích các tỉ số:

$$
w=w_1\times w_2\times\dots\times w_T .
$$

Nếu mỗi token lệch lên 1%, thì sau 100 token: $1.01^{100}=2.7$. Đó là đáp án câu dự đoán thứ hai: không phải 1%, mà **2.7 lần**. Lệch 5% mỗi token thì được $1.05^{100}=131.5$ lần.

Đó là khi mọi token lệch về cùng một phía. Thường thì có token lệch lên, có token lệch xuống. Chúng có bù trừ cho nhau không? Thử với token chỉ có hai lựa chọn, mô hình cũ $(0.5,\ 0.5)$, mô hình mới $(0.6,\ 0.4)$. Trọng số mỗi token là $1.2$ hoặc $0.8$, mỗi trường hợp một nửa số lần. Trung bình là 1, phương sai là $0.2^2=0.04$, rất nhỏ. Nhưng nhân nhiều token lại:

| Số token $T$ | 1 | 10 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|
| Phương sai của trọng số cả câu | 0.04 | 0.48 | 6.1 | 49.5 | 2550 |

!!! theorem "Mệnh đề A6.2 (phương sai của tích)"
    Cho $w_1,\dots,w_T$ độc lập, mỗi cái có trung bình 1 và phương sai $v$. Tích $w=w_1w_2\cdots w_T$ có

    $$
    \mathbb E[w]=1,\qquad\operatorname{Var}(w)=\underbrace{(1+v)^T}_{\text{tăng theo hàm mũ}}-1 .
    $$

??? proof "Chứng minh"
    Vì độc lập, trung bình của tích bằng tích các trung bình, nên $\mathbb E[w]=1$.

    Với mỗi token, $\mathbb E[w_t^2]=\operatorname{Var}(w_t)+\mathbb E[w_t]^2=v+1$. Các $w_t^2$ cũng độc lập, nên $\mathbb E[w^2]=(1+v)^T$. Trừ $\mathbb E[w]^2=1$ là xong. $\blacksquare$

Trong một câu thật, các token không độc lập, nên đây chỉ là mô hình đơn giản để thấy xu hướng. Nhưng xu hướng đó có thật: **lệch rất nhỏ ở mỗi token, nhân qua một câu dài, thành lệch rất lớn**.

## 5. Dùng ngay: vì sao PPO và GRPO đi từng bước ngắn

Giờ ghép lại. Sau đúng một bước huấn luyện ở bài 0, mô hình đi từ $(0.5,\ 0.3,\ 0.2)$ tới $(0.435,\ 0.374,\ 0.190)$:

| Mô hình mới | Trọng số ba đáp án | Phương sai của trọng số |
|---|---|---:|
| Sau một bước của bài 0 | $0.87,\ 1.25,\ 0.95$ | 0.03 |
| $(0.2,\ 0.6,\ 0.2)$ | $0.4,\ 2,\ 1$ | 0.48 |
| $(0.011,\ 0.985,\ 0.004)$ | $0.02,\ 3.28,\ 0.02$ | 2.23 |

(Cột cuối là phương sai của riêng $w$, chưa nhân với điểm như ở mục 3.)

Mô hình mới càng gần mô hình cũ thì trọng số càng gần 1, và mẫu cũ càng dùng lại tốt. Đi xa thì mẫu cũ mất giá trị.

Đó là lý do cho ba quyết định thiết kế bạn sẽ gặp:

- **PPO và GRPO chỉ dùng lại mẫu trong vài bước**, rồi sinh mẫu mới từ mô hình hiện tại (bài C5, F2).
- **PPO clip tỉ số** quanh 1, thường là từ $0.8$ tới $1.2$, để không còn động lực đẩy tỉ số ra xa hơn (bài C5).
- **Tỉ số được tính theo từng token**, vì mỗi token được coi là một hành động. Nhờ vậy cũng tránh được phép nhân ở mục 4. Cách này lại sinh ra vấn đề khác, và GSPO quay về tỉ số cả câu theo một kiểu mới (bài F4).

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Nhân với $\frac{\pi_{\text{mới}}}{\pi_{\text{cũ}}}$ thì mẫu cũ dùng được cho mô hình mới, và đúng về trung bình.
    2. Cái giá là phương sai. Đáp án mà mô hình cũ hiếm khi nói, còn mô hình mới hay nói, làm trọng số rất lớn.
    3. Với câu dài, tỉ số của từng token nhân lại với nhau, nên phương sai tăng theo hàm mũ.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bạn đã có đủ công cụ của phần A. Phần B bắt đầu bằng [B1](../b-nen-tang-rl/01-bandit.md): RL khi chỉ có một bước quyết định.

---

## 6. Chia cho tổng trọng số

*Dùng lại ở bài F5, khi mẫu và mô hình huấn luyện lệch nhau.*

Kết quả $1.2$ ở mục 3 vô lý vì trọng số của các mẫu không cộng lại đúng bằng số mẫu. Giả sử trong 100 câu trả lời cũ có 78 Sydney, 2 Canberra, 20 Melbourne. Trọng số lần lượt là $0.253$, $60$ và $1$. Tổng trọng số:

$$
78\times0.253+2\times60+20\times1=159.7 .
$$

Đáng lẽ tổng phải gần 100. Lần này ta gặp Canberra nhiều hơn mức thường, nên mọi thứ bị thổi phồng. Cách sửa là chia cho tổng trọng số thay vì chia cho số mẫu:

$$
\frac{120}{100}=1.2\qquad\longrightarrow\qquad\frac{120}{159.7}=0.75 .
$$

Kết quả này là một trung bình có trọng số của các điểm, nên không bao giờ vượt quá khoảng $[0,1]$. Đổi lại, nó hơi **chệch**, dù phần chệch nhỏ dần khi số mẫu tăng. Đây là một ví dụ nữa của việc chấp nhận chệch một chút để bớt dao động. Tên thường gọi là *self-normalized importance sampling*.

**Mẫu còn đáng giá bao nhiêu?** Một con số hay dùng là **effective sample size** (ESS):

$$
\text{ESS}=\frac{\big(\sum_iw_i\big)^2}{\sum_iw_i^2} .
$$

Nếu mọi trọng số bằng nhau thì ESS bằng đúng số mẫu. Nếu một trọng số lấn át tất cả thì ESS gần 1. So hai trường hợp, đều có 100 mẫu:

| Mô hình cũ | $\sum w$ | $\sum w^2$ | ESS |
|---|---:|---:|---:|
| $(0.5,\ 0.3,\ 0.2)$, gặp 50, 30, 20 lần | 100 | 148 | 67.6 |
| $(0.79,\ 0.01,\ 0.20)$, gặp 78, 2, 20 lần | 159.7 | 7225 | 3.5 |

Trường hợp thứ hai có 100 câu trả lời, mà chỉ đáng giá như khoảng 3.5 câu. Ở trường hợp thứ nhất, con số $67.6$ khác với 29 câu ở mục 3, vì ESS chỉ nhìn trọng số chứ không nhìn điểm. ESS là con số gần đúng để cảnh báo, không phải một bảo đảm: nếu mẫu không có Canberra nào, mọi trọng số đều nhỏ, ESS trông vẫn đẹp, mà ta đã bỏ sót đúng thứ quan trọng nhất.

## 7. Tự chạy thử

Đoạn code lặp lại việc "ước lượng từ 100 mẫu cũ" 50 000 lần cho hai mô hình cũ khác nhau. Thử tăng `n` lên 10 000 và xem trường hợp thứ hai đã đáng tin chưa.

```python
import numpy as np

rng = np.random.default_rng(0)
moi = np.array([0.2, 0.6, 0.2])
r = np.array([0.0, 1.0, 0.0])
n = 100
for cu in ([0.5, 0.3, 0.2], [0.79, 0.01, 0.20]):
    cu = np.array(cu)
    w = moi / cu
    so_lan = rng.multinomial(n, cu, size=50_000)  # mỗi hàng: số lần gặp ba đáp án
    uoc_luong = so_lan @ (w * r) / n
    print(
        "trung bình",
        uoc_luong.mean().round(3),
        "độ lệch chuẩn",
        uoc_luong.std().round(3),
        "tỉ lệ ra 0:",
        (uoc_luong == 0).mean().round(3),
    )
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Không chệch nên cứ yên tâm dùng mẫu cũ."** Bảng ở mục 3 không chệch, mà hơn một phần ba số lần ra kết quả 0.
    - **"Mỗi token lệch 1% thì cả câu lệch cỡ 1%."** Các tỉ số nhân với nhau, không lấy trung bình.
    - **"Importance sampling giúp mô hình học được điều mô hình cũ chưa từng làm."** Ngược lại: đáp án nào mô hình cũ không bao giờ sinh ra thì không có mẫu nào để nhân.

## 9. Bài tập

1. **(Cơ bản)** Mô hình cũ $(0.5,\ 0.3,\ 0.2)$, mô hình mới $(0.1,\ 0.8,\ 0.1)$. Tính ba trọng số, kiểm tra trung bình của chúng bằng 1, rồi tính điểm trung bình của mô hình mới từ mô hình cũ.

    ??? success "Lời giải"
        Trọng số: $0.2$, $2.667$, $0.5$. Trung bình theo mô hình cũ: $0.5\times0.2+0.3\times2.667+0.2\times0.5=0.1+0.8+0.1=1$.

        Điểm: $0.3\times2.667\times1=0.8$, đúng bằng xác suất Canberra của mô hình mới.

2. **(Cơ bản)** Lấy 10 câu từ mô hình cũ $(0.5,\ 0.3,\ 0.2)$, được 6 Sydney, 2 Canberra, 2 Melbourne. Ước lượng điểm của mô hình mới $(0.2,\ 0.6,\ 0.2)$ bằng cách ở mục 2, tức chia cho số mẫu.

    ??? success "Lời giải"
        Chỉ Canberra có điểm: $\frac{2\times2}{10}=0.4$. Thấp hơn giá trị thật $0.6$ vì lần này gặp ít Canberra hơn mức trung bình.

        Nếu chia cho tổng trọng số như ở mục 6: $6\times0.4+2\times2+2\times1=8.4$, và $4/8.4=0.476$, gần hơn một chút.

3. **(Trung bình)** Với mô hình cũ $(0.79,\ 0.01,\ 0.20)$, ta **cắt** mọi trọng số lớn hơn 10 xuống còn 10. Tính trung bình và phương sai của ước lượng từ một mẫu. Được gì, mất gì?

    ??? success "Lời giải"
        Trọng số của Canberra còn 10. Trung bình: $0.01\times10=0.1$, trong khi giá trị thật là $0.6$. Phương sai: $0.01\times10^2-0.1^2=0.99$, so với $35.64$.

        Dao động giảm 36 lần, nhưng kết quả chệch nặng. Cắt trọng số chỉ hợp lý khi các đáp án vượt ngưỡng chiếm rất ít xác suất ở mô hình **mới**. Ở đây Canberra chiếm tới $0.6$. Bài F5 gặp lại cách này với tên truncated importance sampling.

4. **(Khó, cần bài A2)** Coi điểm của mô hình mới là hàm theo logit $z$ của nó: $J(z)=\mathbb E_{a\sim\pi_{\text{cũ}}}\big[\frac{\pi_z(a)}{\pi_{\text{cũ}}(a)}\,r_a\big]$. Chứng minh rằng tại đúng chỗ $\pi_z=\pi_{\text{cũ}}$, đạo hàm của nó là $\mathbb E_{a\sim\pi_{\text{cũ}}}[r_a\nabla_z\log\pi_z(a)]$. Tính cho ví dụ ba đáp án.

    ??? success "Lời giải"
        Đặt $w_a(z)=\frac{\pi_z(a)}{\pi_{\text{cũ}}(a)}$. Mẫu số không phụ thuộc $z$, nên $\nabla_zw_a=\frac{\nabla_z\pi_z(a)}{\pi_{\text{cũ}}(a)}=w_a\nabla_z\log\pi_z(a)$. Tại chỗ hai mô hình trùng nhau, $w_a=1$, nên đạo hàm của $J$ là $\mathbb E_{\text{cũ}}[r_a\nabla_z\log\pi_z(a)]$.

        Với ví dụ, chỉ Canberra có điểm: $0.3\times(-0.5,\ 0.7,\ -0.2)=(-0.15,\ 0.21,\ -0.06)$, đúng kết quả của bài 0.

        PPO xuất phát từ chính hàm mục tiêu này. Ở bước đầu tiên nó cho cùng hướng đi với REINFORCE (bài C1). Từ bước thứ hai trở đi, tỉ số khác 1 và bắt đầu có tác dụng.
