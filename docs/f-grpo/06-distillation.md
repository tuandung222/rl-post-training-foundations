# F6. On-policy distillation

!!! abstract "Học xong bài này"
    - Hiểu cách dùng một mô hình giỏi làm người chấm cho **từng token**, và vì sao đó vẫn là policy gradient.
    - Phân biệt được ba cách dạy trò: chép bài của thầy, tự làm rồi nhận một điểm cho cả câu, tự làm rồi được thầy chấm từng token.
    - Biết distillation được gì và không thể vượt qua giới hạn nào.

    **Cần biết trước:** [bài A4](../a-on-toan/04-kl.md), [bài D3](../d-rl-cho-llm/03-phat-kl.md) và [bài F2](02-grpo.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Thầy trả lời $(0.05,\ 0.9,\ 0.05)$, trò trả lời $(0.5,\ 0.3,\ 0.2)$ cho Sydney, Canberra, Melbourne. Trò vừa nói "Sydney". Nếu chấm bằng $\ln\frac{\text{thầy}}{\text{trò}}$ thì trò được mấy điểm? Còn nếu nói "Canberra"?
    2. Trò học theo thầy tới khi giống hệt thầy. Trò có thể giỏi **hơn** thầy bằng cách này không?

## 1. Điểm cho cả câu là quá ít

Câu trả lời dài 2000 token, và RL chỉ cho một con số: đúng hay sai. Cả 2000 token cùng nhận con số đó. Token thứ 37 viết hay, token thứ 900 tính nhầm, mô hình không được báo.

Giờ giả sử có sẵn một mô hình giỏi hơn, gọi là **thầy**. Ở mỗi vị trí, thầy có thể cho biết nếu là mình thì sẽ viết token nào, với xác suất bao nhiêu. Đó là thông tin ở **từng token**, và chỉ cần thầy đọc câu trả lời một lần.

Có ba cách học từ những gì đang có:

| | Ai viết câu trả lời | Tín hiệu |
|---|---|---|
| SFT trên bài của thầy | thầy | từng token |
| RL (GRPO) | trò | một điểm cho cả câu |
| **On-policy distillation** | trò | từng token, do thầy chấm |

Cách thứ ba lấy điểm mạnh của hai cách trên: trò tự viết, nên gặp đúng những chỗ **mình** hay sai, và mỗi token đều được chấm.

## 2. Thầy chấm điểm thế nào

Bắt đầu với câu trả lời chỉ có một token. Trò nói một đáp án, thầy chấm bằng log của tỉ số:

$$
r(y)=\ln\frac{\pi_T(y)}{\pi_S(y)},
$$

với $\pi_T$ là thầy (teacher), $\pi_S$ là trò (student).

| | Sydney | Canberra | Melbourne |
|---|---:|---:|---:|
| Thầy | 0.05 | 0.9 | 0.05 |
| Trò | 0.5 | 0.3 | 0.2 |
| Điểm $\ln\frac{\pi_T}{\pi_S}$ | $-2.30$ | $+1.10$ | $-1.39$ |
| Trừ trung bình | $-1.20$ | $+2.20$ | $-0.29$ |

Đáp án câu dự đoán đầu: Sydney được **$-2.30$**, Canberra được **$+1.10$**. Câu nào trò nói quá nhiều so với thầy thì bị trừ, nói ít hơn thầy thì được cộng.

Trung bình điểm theo chính trò là $0.5\times(-2.30)+0.3\times1.10+0.2\times(-1.39)=-1.10$. Con số này quen thuộc: nó là $-\mathrm{KL}(\pi_S\,\|\,\pi_T)$. Trò càng giống thầy thì điểm trung bình càng gần 0, và 0 là cao nhất.

Vậy **làm điểm trung bình tăng** chính là **làm KL giảm**. Dùng luôn policy gradient:

| Bước, learning rate 1 | Sydney | Canberra | Melbourne | KL |
|---:|---:|---:|---:|---:|
| 0 | 0.500 | 0.300 | 0.200 | 1.099 |
| 1 | 0.263 | 0.556 | 0.181 | 0.401 |
| 5 | 0.082 | 0.845 | 0.073 | 0.015 |
| 20 | 0.053 | 0.896 | 0.051 | 0.000 |

![Trò tiến về thầy](../assets/f6-thay-tro.svg)

*Bước đi giảm dần khi trò tới gần thầy, vì điểm của mọi đáp án cùng tiến về 0.*

!!! theorem "Định lý F6.1 (distillation là policy gradient)"
    Cho hữu hạn câu trả lời, $\pi_S=\pi_\theta$ và $\pi_T$ dương ở mọi câu. Khi đó

    $$
    -\nabla_\theta\,\mathrm{KL}(\pi_S\,\|\,\pi_T)=\mathbb E_{y\sim\pi_S}\Big[\underbrace{\ln\frac{\pi_T(y)}{\pi_S(y)}}_{\text{điểm thầy chấm}}\nabla_\theta\log\pi_S(y)\Big],
    $$

    trong đó điểm được coi là một con số khi lấy đạo hàm.

??? proof "Chứng minh"
    Đây là Định lý D3.1 với mọi $r=0$, $\beta=1$ và bản gốc là thầy: khi đó $F(\pi_S)=-\mathrm{KL}(\pi_S\,\|\,\pi_T)$ và điểm sau khi trừ phí là $-\ln\frac{\pi_S}{\pi_T}=\ln\frac{\pi_T}{\pi_S}$. $\blacksquare$

## 3. Từ một token tới cả câu

Với câu dài, $\ln\frac{\pi_T(y)}{\pi_S(y)}$ là **tổng** qua các token, vì xác suất cả câu là tích. Mỗi token có điểm riêng:

$$
r_t=\ln\frac{\pi_T(y_t\mid y_{<t})}{\pi_S(y_t\mid y_{<t})} .
$$

Cách làm:

1. Trò viết câu trả lời.
2. Thầy đọc câu đó, cho xác suất của từng token mà trò đã viết. Thầy không phải viết gì.
3. Mỗi token nhận điểm $r_t$, rồi đi một bước policy gradient.

Ví dụ trò viết "17 + 25 = 41". Các token đầu giống hệt cách thầy viết, nên điểm gần 0. Tới token "1", thầy cho xác suất $0.01$, trò cho $0.2$: điểm là $\ln\frac{0.01}{0.2}=-3.0$. Chỉ **đúng chỗ sai** bị phạt nặng. GRPO thì phạt đều mọi token của câu này.

Vậy token thứ $t$ nên nhận $r_t$, hay nhận tổng từ $t$ tới cuối câu như reward-to-go ở bài C1? Đúng theo toán thì là tổng: chọn token này ảnh hưởng tới mọi điểm về sau. Nhóm Thinking Machines (2025) chỉ dùng riêng $r_t$ cho đơn giản, và báo cáo rằng cộng thêm các điểm về sau không giúp gì trong thực tế. Cách này bỏ qua ảnh hưởng về sau, đổi lại hướng đi ít dao động hơn.

## 4. Vì sao không chép bài của thầy

SFT trên bài của thầy đơn giản hơn: cho thầy viết thật nhiều câu, rồi trò học thuộc. Vì sao còn cần cách ở mục 3?

Vì **bài của thầy không có lỗi của trò**. Lấy cây token ở bài D1. Trò viết "3" ở token đầu 25% số lần. Thầy thì gần như không bao giờ viết "3" ở đó, vì đó đã là sai. Bài của thầy gần như chỉ gồm các câu bắt đầu bằng "4", nên không dạy trò phải làm gì khi **đã lỡ** viết "3". Với phép tính một dòng thì đằng nào cũng hỏng. Nhưng với lời giải dài, thầy giỏi có thể chỉ cho trò cách nhận ra mình sai và quay lại, miễn là trò có dịp viết ra chỗ sai đó cho thầy xem.

Lỗi còn dồn lại theo độ dài. Trò lệch khỏi thầy một chút, câu viết dở trông không giống bài mẫu nào, trò càng dễ lệch tiếp.

Hai cách cũng khác nhau ở **chiều** của KL (bài A4):

- SFT trên bài của thầy làm nhỏ $\mathrm{KL}(\pi_T\,\|\,\pi_S)$: chỗ nào thầy viết, trò phải phủ tới. Trò nhỏ không đủ sức thì dàn mỏng ra, kể cả vào những chỗ thầy không viết.
- On-policy distillation làm nhỏ $\mathrm{KL}(\pi_S\,\|\,\pi_T)$: chỗ nào trò viết thì phải là chỗ thầy chấp nhận. Trò nhỏ có thể chọn bắt chước **một phần** của thầy cho thật giống.

## 5. Dùng ngay: khi nào dùng, và giới hạn ở đâu

**Hợp khi** đã có một mô hình giỏi, muốn một mô hình nhỏ và rẻ gần bằng nó. Trong thí nghiệm của Thinking Machines, một mô hình 8 tỉ tham số đã qua SFT đạt 60% trên AIME 2024, và on-policy distillation đưa nó lên 70% sau khoảng 150 bước. Thầy ở đây cũng là một mô hình 8 tỉ tham số, nên con số này cho thấy tốc độ học, chưa nói gì về việc thu nhỏ. Họ cũng dẫn lại một bảng trong báo cáo kỹ thuật của Qwen3: trên AIME 2024, on-policy distillation được 74.4% với 1800 giờ GPU, còn RL được 67.6% với 17920 giờ GPU.

**Giới hạn: không có động lực để vượt thầy.** Điểm **trung bình** cao nhất là 0, khi trò giống hệt thầy. Đáp án câu dự đoán thứ hai: **không, ít nhất là không có gì trong mục tiêu thúc đẩy điều đó**. Thầy sai ở đâu thì mục tiêu cũng kéo trò sai theo ở đó. Trò có thể tình cờ hơn thầy ở vài câu hỏi, nhưng đó không phải là điều đang được tối ưu.

Vậy có thể kết hợp:

| Giai đoạn | Cách | Để làm gì |
|---|---|---|
| Thầy chưa giỏi | RL với điểm chấm bằng máy | tìm ra cách làm mới, tốn kém |
| Có thầy giỏi rồi | on-policy distillation | truyền lại cho trò, rẻ hơn nhiều |

**Vài điều kiện khi làm thật:**

- Với cách làm trong bài này, thầy và trò phải dùng **chung bảng token**, vì phải so xác suất của từng token.
- Phải xem được log xác suất của thầy. Dịch vụ chỉ trả về văn bản thì không đủ.
- Trò ban đầu nên đã biết việc ở mức nào đó. Trò còn yếu quá thì điểm của thầy cũng dễ bị lừa: viết lặp đi lặp lại một cụm từ có khi còn được điểm cao, vì đã lặp vài lần thì lặp tiếp là dễ đoán. Nhóm làm MiniLLM gặp đúng chuyện này, và phải trộn thêm token do thầy chọn vào lúc sinh.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. On-policy distillation là policy gradient, với điểm của mỗi token là $\ln\frac{\pi_T}{\pi_S}$.
    2. Trò tự viết nên gặp đúng lỗi của mình. Thầy chấm từng token nên tín hiệu dày hơn RL rất nhiều.
    3. Mục tiêu là giống thầy, nên không có gì thúc đẩy trò vượt thầy.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [G1](../g-tong-hop/01-mot-khung-chung.md): đặt mọi giải thuật của repo vào một khung chung.

---

## 6. RL có phạt KL cũng là distillation

*Dùng lại ở bài G1.*

Ở bài D3, mục tiêu là $F(\pi)=\mathbb E_\pi[r]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$, và mô hình tốt nhất là $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$. Nếu có ai đưa sẵn $\pi^*$, ta chỉ cần bắt chước nó. Hóa ra RL đang làm **đúng việc đó**, chỉ là không ai đưa sẵn thầy.

Thử với $\beta=1$ trên ba đáp án. Giá trị tốt nhất $V=0.416$. Bản gốc có $F=0.3$, và $\mathrm{KL}(\pi_{\text{ref}}\,\|\,\pi^*)=0.116$. Cộng lại đúng bằng $0.416$.

!!! theorem "Mệnh đề F6.2 (RL có phạt KL là bắt chước mô hình tốt nhất)"
    Với các giả thiết của Định lý D3.1, với mọi $\pi$ dương ở mọi câu:

    $$
    F(\pi)=\underbrace{V}_{\text{không phụ thuộc }\pi}-\;\beta\,\underbrace{\mathrm{KL}(\pi\,\|\,\pi^*)}_{\text{còn cách đích bao xa}} .
    $$

    Vì vậy RL có phạt KL và on-policy distillation với thầy là $\pi^*$ đi theo cùng một hướng, chỉ khác hệ số $\beta$.

??? proof "Chứng minh"
    Từ $\pi^*(y)=\pi_{\text{ref}}(y)\,e^{(r(y)-V)/\beta}$ suy ra $r(y)=V+\beta\log\frac{\pi^*(y)}{\pi_{\text{ref}}(y)}$. Thay vào $F$:

    $$
    F(\pi)=V+\beta\,\mathbb E_\pi\Big[\log\frac{\pi^*}{\pi_{\text{ref}}}-\log\frac\pi{\pi_{\text{ref}}}\Big]=V-\beta\,\mathbb E_\pi\Big[\log\frac\pi{\pi^*}\Big] .
    $$

    Lấy đạo hàm hai vế: $\nabla F=-\beta\,\nabla\mathrm{KL}(\pi\,\|\,\pi^*)$. $\blacksquare$

Khác biệt nằm ở thông tin. Với $\pi^*$, ta chỉ biết nó **tới một hằng số**, và chỉ chấm được khi câu đã viết xong. Với một thầy thật, ta biết xác suất ở từng token, ngay lập tức.

**Còn có thể đỡ dao động hơn nữa.** Ở mỗi vị trí, thầy cho biết xác suất của **mọi** token trong bảng từ vựng, không chỉ token trò đã chọn. Vậy có thể tính thẳng KL ở vị trí đó thay vì chờ bốc trúng. Với một token như ở mục 2, cách này cho hướng đi chính xác, dao động bằng 0. Với câu dài, vẫn còn dao động vì phần đầu câu do trò bốc. GKD (Agarwal và cộng sự, 2024) làm đúng như vậy, và cũng bỏ qua ảnh hưởng về sau như ở mục 3. MiniLLM (Gu và cộng sự, 2024) dùng cùng ý này, nhưng giữ lại phần ảnh hưởng về sau.

## 7. Tự chạy thử

Đoạn code tính lại bảng ở mục 2, rồi so hai chiều KL khi trò **không đủ sức** giống thầy: trò chỉ có hai tham số, nên không thể giống hệt thầy. Thử đổi `thay` thành phân phối khác.

```python
import numpy as np

thay, z = np.array([0.05, 0.9, 0.05]), np.log([0.5, 0.3, 0.2])
for buoc in range(21):
    tro = np.exp(z) / np.exp(z).sum()
    diem = np.log(thay / tro)
    if buoc in (0, 1, 5, 20):
        print(buoc, tro.round(3), "KL", -(tro @ diem).round(3))
    z = z + tro * (diem - tro @ diem)

# trò chỉ có hai tham số: vị trí và độ rộng của một quả chuông trên 21 ô
x = np.arange(21)
thay = np.exp(-((x - 5) ** 2) / 2) + 0.6 * np.exp(-((x - 15) ** 2) / 2)
thay = thay / thay.sum() * 0.999 + 0.001 / 21
tot = {"SFT, KL(thầy || trò)": (9, None), "on-policy, KL(trò || thầy)": (9, None)}
for giua in np.arange(0, 20.1, 0.25):
    for rong in np.arange(0.5, 10, 0.25):
        tro = np.exp(-((x - giua) ** 2) / (2 * rong**2))
        tro = tro / tro.sum() * 0.999 + 0.001 / 21
        kl = (thay @ np.log(thay / tro), tro @ np.log(tro / thay))
        for ten, k in zip(tot, kl):
            if k < tot[ten][0]:
                tot[ten] = (k, (float(giua), float(rong)))
for ten, (k, chon) in tot.items():
    print(f"{ten:27s} giữa ở ô {chon[0]}, độ rộng {chon[1]}")
```

Phần sau cho thầy có hai kiểu trả lời, quanh ô 5 và quanh ô 15. Trò học theo SFT nằm ở giữa và trải rộng ra cả hai, kể cả vùng ở giữa mà thầy không viết. Trò học on-policy chọn hẳn kiểu phổ biến hơn.

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Distillation là SFT trên dữ liệu do mô hình khác sinh ra."** Đó là một dạng, và là dạng off-policy. Bài này nói về dạng mà trò tự viết.
    - **"Thầy chấm $-2.3$ nghĩa là câu đó sai."** Nó nghĩa là trò nói câu đó **nhiều hơn** thầy. Một câu đúng mà trò nói quá thường xuyên vẫn bị trừ điểm.
    - **"Có thầy thì không cần RL nữa."** Thầy từ đâu mà giỏi? Thường là từ RL.

## 9. Bài tập

1. **(Cơ bản)** Trò viết token "thì" với xác suất $0.4$, thầy với xác suất $0.4$. Trò viết token "không" với xác suất $0.9$, thầy với xác suất $0.3$. Tính điểm hai token. Token nào đáng xem lại?

    ??? success "Lời giải"
        "thì": $\ln1=0$. "không": $\ln\frac{0.3}{0.9}=-1.10$.

        Token thứ hai. Trò quá chắc chắn ở một chỗ mà thầy thấy còn hai ba khả năng.

2. **(Cơ bản)** Tính $\mathrm{KL}(\pi_S\,\|\,\pi_T)$ và $\mathrm{KL}(\pi_T\,\|\,\pi_S)$ cho thầy và trò ở mục 2. Cách học nào làm nhỏ số nào?

    ??? success "Lời giải"
        $\mathrm{KL}(\pi_S\,\|\,\pi_T)=1.099$, on-policy distillation. $\mathrm{KL}(\pi_T\,\|\,\pi_S)=0.05\ln\frac{0.05}{0.5}+0.9\ln\frac{0.9}{0.3}+0.05\ln\frac{0.05}{0.2}=-0.115+0.989-0.069=0.804$, SFT trên bài của thầy.

3. **(Trung bình)** Thầy hay viết mở đầu rườm rà, và trả lời đúng 80%. Bạn chấm mỗi câu bằng $\lambda\,r_{\text{đúng sai}}+\ln\frac{\pi_T}{\pi_S}$. Mô hình tốt nhất là gì? Trò có vượt được thầy không?

    ??? success "Lời giải"
        Đây là bài toán D3 với bản gốc là thầy, $\beta=1$ và điểm $\lambda r$. Mô hình tốt nhất: $\pi\propto\pi_T\,e^{\lambda r}$.

        Tỉ lệ đúng là $\frac{0.8e^\lambda}{0.8e^\lambda+0.2}$. Với $\lambda=2$ thì được $0.967$, vượt thầy. Phần thúc đẩy trò vượt thầy đến từ điểm đúng sai, không phải từ thầy. Trong số các câu đúng, tỉ lệ mở đầu rườm rà vẫn y như của thầy, và trong số các câu sai cũng vậy. Điểm đúng sai không dạy trò bỏ thói quen đó.

4. **(Khó)** Câu có hai token. Viết $\mathrm{KL}(\pi_S\,\|\,\pi_T)$ của cả câu theo từng token (Mệnh đề A4.2). Nếu ở token đầu chỉ dùng $r_1$ và bỏ $r_2$, thì đạo hàm bỏ sót phần nào? Cho một tình huống mà phần bỏ sót đó quan trọng.

    ??? success "Lời giải"
        $\mathrm{KL}=\mathrm{KL}_1+\sum_{y_1}\pi_S(y_1)\,\mathrm{KL}_2(y_1)$, với $\mathrm{KL}_2(y_1)$ là KL ở token thứ hai sau khi đã viết $y_1$.

        Đạo hàm của số hạng sau có hai phần: thay đổi $\mathrm{KL}_2(y_1)$, và thay đổi $\pi_S(y_1)$. Dùng riêng $r_t$ thì bỏ sót phần thứ hai: $\sum_{y_1}\nabla\pi_S(y_1)\,\mathrm{KL}_2(y_1)$, tức động lực **tránh** những token đầu dẫn tới chỗ mà trò còn viết rất khác thầy.

        Nó quan trọng khi có một hướng đi mà cả thầy lẫn trò đều hay chọn ở token đầu, nhưng về sau thì trò không theo nổi. Đúng theo toán thì trò nên né hướng đó. Nếu trò cuối cùng học được cách viết giống thầy ở mọi chỗ thì $\mathrm{KL}_2=0$, và phần bỏ sót cũng bằng 0.
