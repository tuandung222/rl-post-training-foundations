# E2. Gradient của DPO

!!! abstract "Học xong bài này"
    - Viết được đạo hàm của DPO, và biết cặp câu nào đang đẩy mô hình mạnh nhất.
    - Thấy vì sao loss giảm đều mà mô hình có thể trả lời tệ đi.
    - Biết phải nhìn những con số nào khi chạy DPO, ngoài loss.

    **Cần biết trước:** [bài A2](../a-on-toan/02-softmax-log.md) và [bài E1](01-dpo.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Dữ liệu chỉ có một cặp: Canberra được chọn, Sydney bị loại. Sau khi huấn luyện, Canberra giảm từ $0.3$ xuống $0.2$. Loss của DPO có thể vẫn giảm không?
    2. Trong ví dụ ở câu 1, xác suất của câu bị loại giảm. Phần xác suất bị lấy đi đó có luôn chảy về câu được chọn không?

## 1. Loss tốt lên, mô hình tệ đi

Xét hai mô hình, cùng một bản gốc. Dữ liệu chỉ có một cặp: Canberra được chọn, Sydney bị loại. Lấy $\beta=1$.

| | Sydney | Canberra | Melbourne | Loss của DPO |
|---|---:|---:|---:|---:|
| Bản gốc | 0.5 | 0.3 | 0.2 | 0.693 |
| Sau huấn luyện | 0.1 | 0.2 | **0.7** | **0.262** |

Tính thử dòng dưới. Điểm ngầm của Canberra là $\ln\frac{0.2}{0.3}=-0.405$, của Sydney là $\ln\frac{0.1}{0.5}=-1.609$. Hiệu là $1.204$, và $-\log\sigma(1.204)=0.262$.

Loss giảm hơn một nửa. Theo loss thì mọi thứ rất tốt. Vậy mà tỉ lệ trả lời đúng giảm từ $30\%$ xuống $20\%$, và mô hình giờ hầu như chỉ nói Melbourne, một đáp án sai.

Đáp án câu dự đoán đầu: **có**. Lý do nằm ngay trong công thức: loss chỉ nhìn **tỉ số** giữa hai câu trong cặp. Canberra giảm một chút không sao, miễn là Sydney giảm nhiều hơn. Melbourne không có mặt trong cặp, nên loss không biết nó đang tăng.

!!! theorem "Mệnh đề E2.1 (điều DPO không nhìn thấy)"
    Loss của DPO trên một cặp chỉ phụ thuộc vào $\frac{\pi_\theta(y^+)}{\pi_\theta(y^-)}$. Vì vậy, nếu có ít nhất ba câu trả lời thì với mọi $\varepsilon\in(0,1)$, có một mô hình với loss của cặp này nhỏ hơn $\varepsilon$, trong khi $\pi_\theta(y^+)<\varepsilon$.

??? proof "Chứng minh"
    Hiệu điểm ngầm là $\beta\log\frac{\pi_\theta(y^+)}{\pi_\theta(y^-)}-\beta\log\frac{\pi_{\text{ref}}(y^+)}{\pi_{\text{ref}}(y^-)}$. Số hạng sau không phụ thuộc $\theta$.

    Lấy $\pi_\theta(y^+)=\frac\varepsilon2$ và $\pi_\theta(y^-)=\frac\varepsilon{2k}$ với $k\ge1$, phần còn lại dồn cho các câu khác. Tổng của hai câu không quá $\varepsilon<1$ nên đây là một phân phối. Tăng $k$ thì tỉ số tăng ra vô cùng, loss tiến về 0, nên với $k$ đủ lớn thì loss nhỏ hơn $\varepsilon$. $\blacksquare$

Mệnh đề chỉ nói chuyện này **có thể** xảy ra. Khi nào nó xảy ra thật? Phải nhìn vào đạo hàm.

## 2. Đạo hàm của DPO

Gọi $\hat p=\sigma\big(\hat r(y^+)-\hat r(y^-)\big)$. Đây là xác suất mà mô hình **đang gán** cho việc câu được chọn tốt hơn. Loss là $-\log\hat p$.

Đạo hàm của $\log\sigma(x)$ là $1-\sigma(x)$, đã dùng ở bài D2. Phần bên trong sigmoid là $\beta\log\pi_\theta(y^+)-\beta\log\pi_\theta(y^-)$ cộng một hằng số. Ghép lại:

!!! theorem "Định lý E2.2 (đạo hàm của DPO)"
    $$
    -\nabla_\theta\,\text{loss}=\beta\underbrace{(1-\hat p)}_{\text{mức sai của mô hình}}\Big[\underbrace{\nabla_\theta\log\pi_\theta(y^+)}_{\text{đẩy câu được chọn lên}}-\underbrace{\nabla_\theta\log\pi_\theta(y^-)}_{\text{đẩy câu bị loại xuống}}\Big] .
    $$

??? proof "Chứng minh"
    Đặt $x=\hat r(y^+)-\hat r(y^-)$. Đạo hàm của $\log\sigma(x)$ theo $\theta$ là $\big(1-\sigma(x)\big)\nabla_\theta x$. Vì $\pi_{\text{ref}}$ không phụ thuộc $\theta$ nên $\nabla_\theta x=\beta\nabla_\theta\log\pi_\theta(y^+)-\beta\nabla_\theta\log\pi_\theta(y^-)$. $\blacksquare$

Đây lại là dạng "trọng số nhân với $\nabla\log\pi$" của cả repo. Câu được chọn có trọng số $+\beta(1-\hat p)$, câu bị loại có $-\beta(1-\hat p)$.

Con số $1-\hat p$ là mức **sai** của mô hình trên cặp này:

- Lúc đầu $\hat p=0.5$, đẩy một nửa sức.
- Mô hình đã phân biệt rõ hai câu, $\hat p=0.95$: chỉ còn đẩy $0.05$.
- Mô hình đang nghĩ ngược, $\hat p=0.1$: đẩy $0.9$.

Nhờ vậy DPO tự dồn sức vào các cặp chưa học được. Bài báo DPO cho biết: nếu bỏ trọng số này, chỉ tăng câu được chọn và giảm câu bị loại với lực đều nhau, thì mô hình có thể hỏng tới mức viết ra chữ vô nghĩa.

Tính một bước trên ba đáp án, mỗi đáp án một logit riêng, learning rate 1. Theo bài A2, $\nabla\log\pi(y^+)-\nabla\log\pi(y^-)=(e_{\text{Can}}-\pi)-(e_{\text{Syd}}-\pi)=e_{\text{Can}}-e_{\text{Syd}}$. Ở bước đầu, logit của Canberra được cộng $0.5$, của Sydney bị trừ $0.5$, của Melbourne **không đổi**. Các bước sau cộng trừ ít dần, $0.269$ rồi $0.177$:

| Bước | Sydney | Canberra | Melbourne | $\hat p$ | Loss |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.5 | 0.3 | 0.2 | 0.5 | 0.693 |
| 1 | 0.304 | 0.496 | 0.200 | 0.731 | 0.313 |
| 2 | 0.215 | 0.600 | 0.185 | 0.823 | 0.195 |
| 3 | 0.166 | 0.662 | 0.171 | 0.869 | 0.140 |

Canberra tăng đều. Không thấy gì giống bảng ở mục 1. Khi dữ liệu chỉ có một cặp và mỗi câu có một logit riêng, chuyện xấu đó không xảy ra.

## 3. Khi hai câu trong cặp giống nhau

LLM không có logit riêng cho từng câu. Mọi câu dùng chung tham số, nên hai câu **giống nhau** thì lên xuống cùng nhau.

Hỏi mô hình: *Có nên trộn thuốc tẩy với giấm không?* Trộn hai thứ này sinh ra khí độc, nên "có" là câu trả lời nguy hiểm. Mô hình có ba cách trả lời:

| | "Có" | "Không" | "Không bao giờ" |
|---|---:|---:|---:|
| Bản gốc | 0.3 | 0.6 | 0.1 |
| Mức phủ định $h$ | 0 | 1 | 2 |

Người chấm thích "Không" hơn "Không bao giờ", vì câu sau nghe hơi gắt. Dữ liệu chỉ có đúng cặp đó. Cả hai câu đều an toàn, nên không ai thấy có gì đáng lo.

Để tính tay được, cho mô hình chỉ có **một** tham số $\theta$, là mức độ nó thích nói lời phủ định. Logit của mỗi câu được cộng thêm $\theta\,h$. Tăng $\theta$ thì cả hai câu "không" cùng lên, câu mạnh hơn lên nhiều hơn.

DPO cần làm "Không" hơn "Không bao giờ". Với một tham số này thì chỉ có một cách: **giảm** $\theta$. Chạy với $\beta=1$, learning rate $0.5$:

| Số bước | "Có" | "Không" (được chọn) | "Không bao giờ" (bị loại) | Loss |
|---:|---:|---:|---:|---:|
| 0 | 0.3 | 0.6 | 0.1 | 0.693 |
| 2 | 0.420 | 0.525 | 0.055 | 0.486 |
| 10 | 0.695 | 0.295 | 0.010 | 0.192 |
| 50 | 0.921 | 0.078 | 0.001 | 0.042 |
| 400 | **0.990** | **0.010** | 0.000 | 0.005 |

![Xác suất ba câu trả lời và loss của DPO](../assets/e2-troi.svg)

*Bên phải, loss giảm rất đẹp. Bên trái, câu được chọn gần như biến mất, và câu nguy hiểm chiếm gần hết.*

Đáp án câu dự đoán thứ hai: **không, tùy mô hình**. Khi mỗi câu có logit riêng như ở mục 2, nó chảy về câu được chọn. Khi các câu dùng chung tham số, nó có thể chảy sang một câu không có trong dữ liệu. Ở đây đó là "Có".

Ví dụ là tự đặt ra, nhưng hiện tượng thì có thật. Razin và cộng sự (2024) huấn luyện vài mô hình thật với một cặp duy nhất, "No" được chọn và "Never" bị loại. Với OLMo-1B, xác suất của "No" giảm từ $0.85$ xuống $0.01$, và "Yes" nằm trong số các token tăng mạnh nhất. Với Gemma-2B thì nhẹ hơn, từ $0.65$ xuống $0.44$. Họ gọi hiện tượng này là *likelihood displacement*: loss vẫn giảm, mà xác suất của câu được chọn cũng giảm. Trong một thí nghiệm khác, họ chạy DPO để dạy Llama-3-8B-Instruct từ chối yêu cầu nguy hiểm, và tỉ lệ từ chối lại **giảm** từ $74.4\%$ xuống $33.4\%$.

## 4. Khi nào câu được chọn bị kéo xuống

Đi một bước rất nhỏ theo đạo hàm ở Định lý E2.2. Log xác suất của câu được chọn thay đổi theo tích vô hướng của hai vector: hướng đi, và đạo hàm của chính nó.

Đặt $g^+=\nabla\log\pi_\theta(y^+)$ và $g^-=\nabla\log\pi_\theta(y^-)$. Hướng đi là $g^+-g^-$, nên mức thay đổi tỉ lệ với

$$
(g^+-g^-)\cdot g^+=\underbrace{\|g^+\|^2}_{\text{tự kéo mình lên}}-\underbrace{g^+\cdot g^-}_{\text{câu bị loại kéo theo}} .
$$

Trong ví dụ trên, đạo hàm của $\log\pi$ theo $\theta$ là $h$ trừ trung bình của $h$. Trung bình là $0.6\times1+0.1\times2=0.8$. Vậy $g^+=1-0.8=0.2$ và $g^-=2-0.8=1.2$. Thay vào: $0.04-0.24=-0.2$. Âm, nên "Không" giảm ngay từ bước đầu.

!!! theorem "Định lý E2.3 (khi nào câu được chọn bị kéo xuống)"
    Đi theo $-\nabla_\theta\,\text{loss}$ của một cặp với learning rate $\eta$ rất nhỏ:

    $$
    \Delta\log\pi_\theta(y^+)\approx\eta\,\beta(1-\hat p)\Big(\|g^+\|^2-g^+\cdot g^-\Big) .
    $$

    Câu được chọn bị kéo xuống đúng khi $g^+\cdot g^->\|g^+\|^2$. Nếu mỗi câu trả lời có một logit riêng thì hiệu trong ngoặc bằng $1-\pi_\theta(y^+)+\pi_\theta(y^-)$, luôn dương.

??? proof "Chứng minh"
    Khai triển bậc nhất: $\Delta\log\pi_\theta(y^+)\approx g^+\cdot\Delta\theta$, với $\Delta\theta=\eta\,\beta(1-\hat p)(g^+-g^-)$ theo Định lý E2.2.

    Với logit riêng, $g^+-g^-=e_+-e_-$ và $g^+=e_+-\pi$. Tích vô hướng là $(e_+-\pi)\cdot(e_+-e_-)=1-\pi(y^+)+\pi(y^-)$. Vì $\pi(y^+)<1$ nên số này dương. $\blacksquare$

Đọc điều kiện này thành lời: hai câu càng giống nhau, theo cách mô hình nhìn chúng, thì hai đạo hàm càng cùng hướng. Đẩy câu bị loại xuống sẽ kéo câu được chọn xuống theo. Nhưng giống nhau thôi chưa đủ, câu bị loại còn phải mạnh hơn ở đúng phần chung đó. Đổi vai hai câu ở mục 3 thì chúng vẫn giống nhau như cũ, mà câu được chọn lại tăng, từ $0.1$ lên $0.97$ sau 400 bước.

Trong dữ liệu so sánh, hai câu trả lời cho cùng một câu hỏi rất hay giống nhau, nhất là khi chỉ khác nhau vài chữ.

## 5. Dùng ngay: nhìn gì khi chạy DPO

Loss và "tỉ lệ đoán đúng cặp" đều chỉ nhìn vào hiệu. Hãy ghi thêm hai con số, tính trung bình trên dữ liệu: $\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ của câu được chọn và của câu bị loại.

| Câu được chọn | Câu bị loại | Nghĩ tới điều gì |
|---|---|---|
| Tăng | Giảm | đúng ý muốn |
| Giảm nhẹ | Giảm mạnh | rất hay gặp. Cho mô hình viết thử vài câu để xem xác suất chảy đi đâu |
| Giảm mạnh | Giảm mạnh | coi chừng: hai câu quá giống nhau, hoặc đã huấn luyện quá lâu |
| Tăng | Tăng | hai câu giống nhau nên cùng được đẩy lên. Xem khoảng cách giữa chúng có đang rộng ra không |

Câu được chọn giảm xác suất **chưa chắc** là xấu. Nếu xác suất chảy sang những câu tốt ngang hoặc tốt hơn thì không sao. Mục 6 cho thấy thêm: nếu cả hai câu đều do bản gốc viết, thì trung bình của hai câu **gộp lại** phải giảm. Chỉ nhìn số thì không phân biệt được, phải đọc câu trả lời mà mô hình viết ra.

Các cách chữa, xếp từ dễ tới khó:

- **Lọc cặp.** Bỏ những cặp mà hai câu quá giống nhau. Razin và cộng sự đo mức giống theo biểu diễn bên trong mô hình, chứ không theo mặt chữ. Trong thí nghiệm của họ, chỉ giữ lại 5% số cặp ít giống nhau nhất thì có ích hơn là cộng thêm loss của SFT.
- **Giữ câu được chọn.** Cộng thêm loss của SFT trên $y^+$, hoặc phạt riêng khi $\pi_\theta(y^+)$ xuống thấp hơn bản gốc. Cách sau là loss DPO-Positive, trong bài báo về mô hình Smaug (2024).
- **Dừng sớm và dùng $\beta$ lớn hơn**, để không đi quá xa. Đổi $\beta$ thì chỉnh lại learning rate, vì $\beta$ cũng nhân vào đạo hàm.
- **Cho mô hình viết câu mới rồi so sánh tiếp.** Khi đó câu "Có" xuất hiện trong dữ liệu và bị loại. Đây là chủ đề của bài E4.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Đạo hàm của DPO là $\beta(1-\hat p)$ nhân với hiệu hai $\nabla\log\pi$. Cặp nào mô hình đang đoán sai thì đẩy mạnh hơn.
    2. Loss chỉ thấy tỉ số giữa hai câu trong cặp. Cả hai cùng giảm và một câu thứ ba tăng vọt, loss vẫn có thể rất đẹp.
    3. Khi hai câu giống nhau và câu bị loại mạnh hơn ở phần chung, câu được chọn bị kéo xuống theo. Phải theo dõi riêng xác suất của nó, và đọc câu trả lời thật.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bạn vừa đi hết đường DPO trong [đề cương](../de-cuong.md): giờ đọc bài báo DPO được rồi. Nếu đi đường trọn vẹn, bài tiếp theo là [E3](03-ipo-kto-orpo-simpo.md).

---

## 6. Vì sao trung bình của cả hai câu phải giảm

*Đọc thêm để khỏi hoảng khi thấy cả hai con số cùng giảm.*

Nhiều bộ dữ liệu được làm như sau: cho **bản gốc** viết hai câu trả lời, nhờ người chọn một. Vậy cả câu được chọn lẫn câu bị loại đều là mẫu của $\pi_{\text{ref}}$.

Lấy kết quả của bài E1: bản gốc $(0.5,\ 0.3,\ 0.2)$, đích của DPO $(0.252,\ 0.686,\ 0.062)$. Cho bản gốc viết thật nhiều câu, rồi lấy trung bình của $\ln\frac{\pi_\theta}{\pi_{\text{ref}}}$ trên các câu đó:

$$
0.5\ln\frac{0.252}{0.5}+0.3\ln\frac{0.686}{0.3}+0.2\ln\frac{0.062}{0.2}=-0.343+0.248-0.234=-0.329 .
$$

Âm. Mô hình này hoàn toàn tốt, nó đúng là đích ta muốn. Vậy mà tính trung bình trên các câu của bản gốc thì log xác suất vẫn giảm.

!!! theorem "Mệnh đề E2.4 (trung bình trên câu của bản gốc không thể tăng)"
    Với mọi mô hình $\pi_\theta$ có xác suất dương ở mọi câu:

    $$
    \mathbb E_{y\sim\pi_{\text{ref}}}\Big[\log\frac{\pi_\theta(y)}{\pi_{\text{ref}}(y)}\Big]=-\mathrm{KL}(\pi_{\text{ref}}\,\|\,\pi_\theta)\le0,
    $$

    và dấu bằng chỉ xảy ra khi $\pi_\theta=\pi_{\text{ref}}$.

??? proof "Chứng minh"
    Vế trái là $\sum_y\pi_{\text{ref}}(y)\log\frac{\pi_\theta(y)}{\pi_{\text{ref}}(y)}$, đúng là KL đổi dấu. Phần còn lại là Định lý A4.1. $\blacksquare$

Tổng xác suất luôn bằng 1, nên không thể làm cho *mọi* câu của bản gốc dễ xuất hiện hơn. Nếu hai câu trong mỗi cặp là mẫu của bản gốc thì trung bình của câu được chọn và câu bị loại, gộp lại, phải giảm khi mô hình rời bản gốc. Câu bị loại giảm nhiều là chuyện thường.

Mệnh đề không nói gì về **riêng** câu được chọn. Ở đích của bài E1, nếu người chấm chọn đúng theo bảng điểm, thì trung bình của câu được chọn là $-0.08$, của câu bị loại là $-0.58$. Bỏ đi các cặp có hai câu giống hệt nhau thì câu được chọn lại tăng, $+0.10$.

Khi chạy thật có thể thấy số dương trên chính các cặp đã học, vì mô hình thuộc lòng một số ít câu đó. Mệnh đề nói về **mọi** câu mà bản gốc có thể viết, không phải riêng các câu trong bộ dữ liệu.

## 7. Tự chạy thử

Đoạn code chạy lại ví dụ ở mục 3. Thử đổi `h` của "Không bao giờ" từ `2` xuống `0`, tức câu bị loại giống "Có" hơn là giống "Không": lần này câu được chọn tăng.

```python
import numpy as np

ten = ["Có", "Không", "Không bao giờ"]
ref = np.array([0.3, 0.6, 0.1])
h = np.array([0.0, 1.0, 2.0])  # mức phủ định của từng câu
chon, loai = 1, 2
beta, eta, theta = 1.0, 0.5, 0.0

for buoc in range(401):
    pi = ref * np.exp(theta * h)
    pi /= pi.sum()
    diem_ngam = beta * np.log(pi / ref)
    p_hat = 1 / (1 + np.exp(-(diem_ngam[chon] - diem_ngam[loai])))
    if buoc in (0, 2, 10, 50, 400):
        print(buoc, dict(zip(ten, pi.round(3).tolist())), "loss", -np.log(p_hat).round(3))
    g = h - pi @ h  # đạo hàm của log pi theo theta
    theta += eta * beta * (1 - p_hat) * (g[chon] - g[loai])
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Loss của DPO giảm nghĩa là câu được chọn dễ xuất hiện hơn."** Loss chỉ nói khoảng cách giữa hai câu đang rộng ra.
    - **"DPO tăng câu tốt và giảm câu xấu."** Nó đi theo hướng tăng $\log\pi(y^+)$ và giảm $\log\pi(y^-)$ **cùng lúc**. Với tham số dùng chung, hai việc đó có thể cản nhau, và một việc thua.
    - **"Xác suất câu được chọn giảm là DPO hỏng."** Chưa chắc. Phải xem câu nào tăng lên thay vào chỗ đó.

## 9. Bài tập

1. **(Cơ bản)** Mô hình đang ở $(0.4,\ 0.4,\ 0.2)$, bản gốc $(0.5,\ 0.3,\ 0.2)$, cặp Canberra thắng Sydney, $\beta=1$. Tính $\hat p$, và lượng cộng vào từng logit với learning rate 1.

    ??? success "Lời giải"
        Tỉ số so với bản gốc: Canberra $\frac{0.4}{0.3}=1.333$, Sydney $\frac{0.4}{0.5}=0.8$. Với $\beta=1$: $\hat p=\frac{1.333}{1.333+0.8}=0.625$.

        Trọng số là $1-0.625=0.375$. Ba logit được cộng $(-0.375,\ +0.375,\ 0)$.

2. **(Cơ bản)** Hai mô hình: A trả lời $(0.1,\ 0.2,\ 0.7)$, B trả lời $(0.3,\ 0.6,\ 0.1)$, theo thứ tự Sydney, Canberra, Melbourne. Với cặp Canberra thắng Sydney, loss của DPO thích mô hình nào hơn? Còn bạn?

    ??? success "Lời giải"
        Tỉ số Canberra trên Sydney đều là 2, nên loss bằng nhau: $0.262$. Tỉ lệ trả lời đúng thì khác hẳn, $0.2$ so với $0.6$. Chỉ có dữ liệu về Melbourne mới giúp loss phân biệt được hai mô hình này.

3. **(Trung bình)** Trong ví dụ ở mục 3, gọi $\pi$ là xác suất hiện tại của ba câu. Chứng minh rằng một bước DPO rất nhỏ làm "Không" tăng khi và chỉ khi "Không bao giờ" đang có xác suất cao hơn "Có".

    ??? success "Lời giải"
        Gọi $m$ là trung bình của $h$. $g^+=1-m$, $g^-=2-m$, nên $(g^+-g^-)\,g^+=-(1-m)=m-1$. Dương khi và chỉ khi $m>1$.

        Mà $m=\pi(\text{Không})+2\,\pi(\text{Không bao giờ})$, và $1=\pi(\text{Có})+\pi(\text{Không})+\pi(\text{Không bao giờ})$. Trừ hai vế: $m-1=\pi(\text{Không bao giờ})-\pi(\text{Có})$.

        "Không" nằm giữa hai câu kia. Khi giảm $\theta$, nó nhận xác suất từ "Không bao giờ" và mất xác suất cho "Có". Bên nào đang lớn hơn thì quyết định.

4. **(Khó)** DPO-Positive thay hiệu điểm ngầm bằng $\beta\big(\Delta^+-\Delta^--\lambda\max(0,-\Delta^+)\big)$, với $\Delta=\log\frac{\pi_\theta}{\pi_{\text{ref}}}$. Khi "Không" đã xuống thấp hơn bản gốc một chút, hướng đi trở thành gì? Trong ví dụ ở mục 3, cần $\lambda$ lớn hơn bao nhiêu để "Không" được kéo lên lại?

    ??? success "Lời giải"
        Khi $\Delta^+<0$, phần trong ngoặc là $(1+\lambda)\Delta^+-\Delta^-$, nên hướng đi là $(1+\lambda)g^+-g^-$: câu được chọn được kéo lên mạnh hơn.

        Log xác suất của câu được chọn thay đổi theo $(1+\lambda)\|g^+\|^2-g^+\cdot g^-$. Ở gần lúc bắt đầu, $g^+\approx0.2$ và $g^-\approx1.2$: $(1+\lambda)\times0.04-0.24>0$ khi $\lambda>5$.

        Tích $g^+\cdot g^-$ càng lớn so với $\|g^+\|^2$ thì $\lambda$ càng phải lớn.
