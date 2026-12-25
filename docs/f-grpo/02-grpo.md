# F2. GRPO

!!! abstract "Học xong bài này"
    - Tính tay được advantage của GRPO, và biết nó khác RLOO ở đâu.
    - Đọc được loss của GRPO trong bài báo, từng ký hiệu một.
    - Biết GRPO khác PPO ở những chỗ nào, và khoản phạt KL của nó thật ra kéo mô hình về đâu.

    **Cần biết trước:** [bài C5](../c-policy-gradient/05-ppo.md) và [bài F1](01-rloo.md). Mục 6 dùng thêm [bài A4](../a-on-toan/04-kl.md) và [bài D3](../d-rl-cho-llm/03-phat-kl.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. RLOO trừ trung bình của các câu **kia**. GRPO trừ trung bình của **cả nhóm**, kể cả câu đang xét. Cách sau có làm mô hình học lệch hướng không?
    2. Nhóm 4 câu có 1 câu đúng. Chấm theo thang 0 và 1, rồi chấm lại theo thang 0 và 100. Advantage của GRPO thay đổi thế nào?

## 1. Trừ trung bình cả nhóm

Dùng lại bốn câu trả lời ở bài F1, điểm $0,\ 1,\ 0,\ 0$. Trung bình cả nhóm là $0.25$:

| Câu trả lời | Điểm | RLOO: trừ trung bình các câu kia | Trừ trung bình cả nhóm |
|---|---:|---:|---:|
| Sydney | 0 | $-0.33$ | $-0.25$ |
| Canberra | 1 | $+1$ | $+0.75$ |
| Sydney | 0 | $-0.33$ | $-0.25$ |
| Melbourne | 0 | $-0.33$ | $-0.25$ |

So hai cột cuối: $0.75$ là $\frac34$ của $1$, và $0.25$ là $\frac34$ của $0.33$. Mọi dòng đều nhân với cùng một số.

Bài F1 đã lo rằng trung bình cả nhóm chứa điểm của chính câu đang xét, nên vi phạm điều kiện của Định lý C2.1. Vi phạm thật, nhưng hậu quả rất nhẹ: hướng đi giữ nguyên, độ dài còn $\frac34$. Đáp án câu dự đoán đầu: **không lệch hướng**.

!!! theorem "Định lý F2.1 (trừ trung bình cả nhóm)"
    Gọi $\bar r$ là trung bình của cả nhóm $G$ câu trả lời, và $\hat g$ là hướng cập nhật của RLOO. Với **mọi** nhóm:

    $$
    \frac1G\sum_{i=1}^G(r_i-\bar r)\,\nabla_\theta\log\pi_\theta(y_i)=\frac{G-1}G\;\hat g .
    $$

    Vì vậy, với các giả thiết của Định lý F1.1, trung bình của vế trái là $\frac{G-1}G\nabla_\theta J$.

??? proof "Chứng minh"
    Gọi $b_i$ là trung bình các câu kia. Tổng điểm là $G\bar r=r_i+(G-1)b_i$, nên

    $$
    r_i-\bar r=r_i-\frac{r_i+(G-1)b_i}G=\frac{G-1}G\,(r_i-b_i) .
    $$

    Hệ số $\frac{G-1}G$ giống nhau ở mọi câu, nên đưa ra ngoài tổng. Câu cuối dùng Định lý F1.1. $\blacksquare$

Hệ số đó bằng nhau cho mọi câu hỏi, nên chỉ như giảm learning rate một chút. Với nhóm 16 câu thì là $\frac{15}{16}$, chẳng đáng kể.

## 2. Chia cho độ lệch chuẩn

Trừ trung bình thì hết phụ thuộc vào **gốc** của thang điểm. Còn **độ rộng** của thang thì sao? Chấm 0 và 100 thay vì 0 và 1 thì mọi advantage gấp 100 lần, bước đi cũng dài gấp 100 lần. GRPO chia thêm cho độ lệch chuẩn của nhóm:

$$
\hat A_i=\frac{r_i-\overbrace{\bar r}^{\text{trung bình nhóm}}}{\underbrace{\operatorname{std}(r_1,\dots,r_G)}_{\text{độ lệch chuẩn của nhóm}}} .
$$

Với điểm $0,\ 1,\ 0,\ 0$: phương sai là $\frac{3\times0.25^2+0.75^2}4=0.1875$, độ lệch chuẩn là $0.433$.

- Câu sai: $\frac{-0.25}{0.433}=-0.58$.
- Câu đúng: $\frac{0.75}{0.433}=1.73$.

Chấm theo thang 0 và 100 thì cả tử lẫn mẫu đều gấp 100, kết quả vẫn là $-0.58$ và $1.73$. Đáp án câu dự đoán thứ hai: **không đổi gì cả**.

Hai chi tiết khi viết code:

- Có hai công thức độ lệch chuẩn, chia cho $G$ hoặc cho $G-1$. Bài báo không nói rõ dùng cái nào. Chia cho $G-1$ thì được $-0.5$ và $1.5$. Khác biệt này cũng chỉ là một hệ số chung.
- Cả nhóm cùng điểm thì độ lệch chuẩn bằng 0. Người ta cộng thêm một số rất nhỏ vào mẫu để khỏi chia cho 0, và mọi advantage bằng 0.

Khác với phép trừ, phép chia này có tác dụng phụ: hệ số chia **khác nhau** giữa các câu hỏi. Bài F3 bàn riêng về nó.

![Một nhóm bốn câu trả lời trong GRPO](../assets/f2-mot-nhom.svg)

*Chỉ cần điểm của bốn câu trong cùng một nhóm là tính được advantage.*

## 3. Ghép với PPO

GRPO là viết tắt của *Group Relative Policy Optimization*: tối ưu policy theo điểm tương đối trong nhóm. Có advantage rồi, phần còn lại gần như lấy nguyên từ PPO ở bài C5. Đây là hàm cần làm **lớn**, cho một câu hỏi:

$$
\frac1G\sum_{i=1}^G\underbrace{\frac1{|y_i|}\sum_{t=1}^{|y_i|}}_{\text{trung bình qua các token}}\Big\{\underbrace{\min\big(w_{i,t}\hat A_i,\ \text{clip}(w_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i\big)}_{\text{phép clip của PPO}}-\underbrace{\beta\,\widehat{\mathrm{KL}}_{i,t}}_{\text{phạt khi rời bản gốc}}\Big\} .
$$

Đọc từng phần:

| Ký hiệu | Nghĩa | Bài |
|---|---|---|
| $\hat A_i$ | advantage của câu $i$. Mọi token trong câu dùng **chung** một số | F1, mục 2 |
| $w_{i,t}=\frac{\pi_\theta(y_{i,t}\mid\dots)}{\pi_{\text{cũ}}(y_{i,t}\mid\dots)}$ | tỉ số xác suất của token $t$, giữa mô hình đang học và mô hình đã sinh câu này | A6, C5 |
| $\min$ và $\text{clip}$ | thôi đẩy khi token đã đi đủ xa theo hướng đúng | C5 |
| $\frac1{\lvert y_i\rvert}$ | chia cho số token của câu $i$ | F3 |
| $\widehat{\mathrm{KL}}_{i,t}$ | ước lượng mức khác nhau giữa $\pi_\theta$ và bản gốc $\pi_{\text{ref}}$ tại token $t$ | A4, mục 6 |

**Bản gốc** $\pi_{\text{ref}}$ là bản chép của mô hình trước khi bắt đầu RL, được khóa lại. KL đo mô hình đang học đã khác nó bao nhiêu. Phạt khoản này để mô hình không đánh mất những gì đã biết khi chạy theo điểm.

Họ ước lượng KL ở mỗi token bằng công thức sau. Đặt $\rho=\frac{\pi_{\text{ref}}}{\pi_\theta}$ tại token đang xét:

$$
\widehat{\mathrm{KL}}=\rho-\ln\rho-1 .
$$

| $\rho$ | 0.5 | 1 | 2 | 4 |
|---|---:|---:|---:|---:|
| $\rho-\ln\rho-1$ | 0.193 | 0 | 0.307 | 1.614 |

Hai mô hình giống nhau ở token đó thì phạt bằng 0, khác nhau theo chiều nào cũng bị phạt, nên con số này không bao giờ âm. Khi hai mô hình còn gần nhau, nó cũng ít dao động hơn cách lấy thẳng $-\ln\rho$. Khi mô hình đã gần như bỏ hẳn một token mà bản gốc hay dùng thì $\rho$ rất lớn, và lợi thế đó mất đi.

## 4. Một vòng GRPO

1. Lấy một batch câu hỏi. Với mỗi câu, mô hình hiện tại viết $G$ câu trả lời, lưu lại log xác suất của từng token.
2. Máy chấm điểm từng câu.
3. Trong **từng nhóm**, trừ trung bình rồi chia độ lệch chuẩn.
4. Đi một hoặc vài bước theo hàm ở mục 3.
5. Bỏ batch, quay lại bước 1.

Không có critic, không có GAE. Nếu chấm bằng luật thì cũng không có reward model. Hai mạng còn lại là mô hình đang học và bản gốc, và nếu đặt $\beta=0$ thì chỉ còn đúng một mạng.

Bài báo DeepSeekMath (2024), nơi GRPO ra đời, dùng 64 câu trả lời cho mỗi câu hỏi, $\beta=0.04$, learning rate $10^{-6}$, và chỉ cập nhật một lần trên mỗi batch. Nếu mỗi batch chỉ đi **đúng một bước**, thì ở bước đó $\pi_\theta=\pi_{\text{cũ}}$, mọi tỉ số $w$ bằng 1, và phép clip không có tác dụng gì. Khi ấy GRPO là REINFORCE với baseline của nhóm, cộng khoản phạt KL. Bài báo này vẫn chấm điểm bằng một reward model.

DeepSeek-R1-Zero (2025) dùng cùng giải thuật này để dạy suy luận, và chấm thẳng bằng luật: điểm đúng sai cộng điểm định dạng. Họ dùng 16 câu trả lời mỗi câu hỏi, $\beta=0.001$, và cứ 400 bước lại lấy mô hình hiện tại làm bản gốc mới. Bản gốc ở đây chỉ còn giữ cho mô hình không đi quá nhanh. Kết quả: tỉ lệ đúng trên đề thi AIME 2024 tăng từ $15.6\%$ lên $77.9\%$ trong lúc huấn luyện.

## 5. Dùng ngay: GRPO khác PPO ở đâu

| | PPO cho LLM (bài D4) | GRPO |
|---|---|---|
| Mức so sánh | critic, một mạng riêng | trung bình của nhóm |
| Advantage | mỗi token một số | cả câu chung một số |
| Phạt KL | trừ vào **điểm** của từng token | cộng thẳng vào **loss** |
| Mỗi câu hỏi | một câu trả lời là đủ | cần nhiều câu trả lời |
| Bộ nhớ | bốn mạng | một hoặc hai mạng |

Bốn mạng của PPO là mô hình đang học, bản gốc, critic, và reward model. Nếu chưa học bài D4 thì chỉ cần nhìn cột GRPO.

Khi nào GRPO hợp: chấm điểm rẻ và chính xác, sinh nhiều câu trả lời cho một câu hỏi không quá tốn. Khi nào không hợp: mỗi câu trả lời rất dài hoặc rất đắt, như một agent phải chạy hàng giờ, vì phải nhân chi phí đó với $G$.

Vài con số nên theo dõi khi chạy:

- **Tỉ lệ nhóm có cả đúng lẫn sai.** Chỉ những nhóm này mới dạy được điều gì. Quá thấp thì đổi câu hỏi hoặc tăng $G$.
- **Tỉ lệ đúng trên câu hỏi không dùng để huấn luyện.** Điểm trung bình lúc huấn luyện có thể tăng vì thuộc bài.
- **Độ dài câu trả lời và entropy.** Hai thứ này hay trôi đi khi chạy lâu. Bài F3 và F5 giải thích.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. GRPO là PPO bỏ critic. Advantage là điểm so với trung bình nhóm, chia cho độ lệch chuẩn của nhóm.
    2. Trừ trung bình cả nhóm chỉ nhân hướng của RLOO với $\frac{G-1}G$, không làm lệch.
    3. Mọi token trong câu nhận chung một advantage, và khoản phạt KL nằm trong loss chứ không nằm trong điểm.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bạn vừa đi hết đường GRPO trong [đề cương](../de-cuong.md): giờ đọc phần GRPO trong bài báo DeepSeekMath được rồi. Nếu đi đường trọn vẹn, bài tiếp theo là [F3](03-dr-grpo-dapo.md).

---

## 6. Khoản phạt KL của GRPO kéo về đâu

*Đọc thêm, cần bài A4 và D3. Dùng lại ở bài G3.*

Ở PPO, khoản phạt được trừ vào điểm, và bài D3 cho biết đích đến là $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$. GRPO đặt khoản phạt thẳng vào loss, rồi lấy đạo hàm qua nó. Đích có còn như vậy không?

Tính đạo hàm của $\rho-\ln\rho-1$ với $\rho=\frac{\pi_{\text{ref}}}{\pi_\theta}$. Vì $\nabla_\theta\rho=-\rho\,\nabla_\theta\log\pi_\theta$ và $\nabla_\theta\ln\rho=-\nabla_\theta\log\pi_\theta$:

$$
\nabla_\theta(\rho-\ln\rho-1)=(1-\rho)\,\nabla_\theta\log\pi_\theta .
$$

Lấy trung bình khi câu trả lời được sinh từ $\pi_\theta$. Số 1 cho ra 0 theo Định lý A2.2. Còn $\mathbb E_{\pi_\theta}[\rho\,\nabla\log\pi_\theta]=\sum_y\pi_{\text{ref}}(y)\,\nabla\log\pi_\theta(y)$: trung bình đã chuyển sang lấy theo **bản gốc**. Đó là đạo hàm của KL theo chiều **ngược lại**.

!!! theorem "Định lý F2.2 (khoản phạt trong loss đổi chiều KL)"
    Cho hữu hạn câu trả lời, $\pi_\theta$ và $\pi_{\text{ref}}$ dương ở mọi câu, $\rho(y)=\frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)}$. Khi mẫu được sinh từ $\pi_\theta$:

    1. Giá trị trung bình của $\rho-\ln\rho-1$ là $\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})$.
    2. Đạo hàm trung bình, khi coi mẫu là cố định, là đạo hàm của $\mathrm{KL}(\pi_{\text{ref}}\,\|\,\pi_\theta)$:

    $$
    \mathbb E_{y\sim\pi_\theta}\big[\nabla_\theta(\rho-\ln\rho-1)\big]=\nabla_\theta\,\mathrm{KL}(\underbrace{\pi_{\text{ref}}\,\|\,\pi_\theta}_{\text{chiều ngược lại}}) .
    $$

??? proof "Chứng minh"
    **Ý 1.** $\mathbb E_{\pi_\theta}[\rho]=\sum_y\pi_{\text{ref}}(y)=1$, nên trung bình của $\rho-1$ bằng 0, còn lại $-\mathbb E_{\pi_\theta}[\ln\rho]=\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})$.

    **Ý 2.** Theo phép tính ở trên, vế trái là $-\sum_y\pi_{\text{ref}}(y)\,\nabla_\theta\log\pi_\theta(y)$. Mặt khác $\mathrm{KL}(\pi_{\text{ref}}\,\|\,\pi_\theta)=\sum_y\pi_{\text{ref}}(y)\big(\log\pi_{\text{ref}}(y)-\log\pi_\theta(y)\big)$, chỉ số hạng sau phụ thuộc $\theta$. Hai vế bằng nhau. $\blacksquare$

Con số in ra màn hình đo một chiều, còn lực kéo thì theo chiều kia. Vì mẫu được coi là cố định, đạo hàm bỏ qua việc $\pi_\theta$ cũng quyết định câu nào được sinh ra.

Với câu nhiều token, GRPO phạt ở từng token, nên ý 2 đúng ở **từng vị trí**, khi phần đã viết trước đó được coi là cố định. Cộng lại thì nó không phải đạo hàm của KL ngược chiều tính trên cả câu.

Hệ quả là đích khác đi. Trên ba đáp án, $\beta=1$, với nhóm rất lớn, tính trung bình chính xác và chạy tới khi dừng:

| | Sydney | Canberra | Melbourne |
|---|---:|---:|---:|
| Phạt trong điểm, như PPO: $\pi^*$ | 0.330 | 0.538 | 0.132 |
| Phạt trong loss như GRPO, chỉ trừ trung bình | 0.323 | 0.548 | 0.129 |
| Như trên, có chia độ lệch chuẩn | 0.186 | 0.739 | 0.075 |

Hai dòng đầu gần nhau, nên chuyện đổi chiều ít quan trọng trong ví dụ này. Dòng thứ ba mới khác hẳn: chia cho độ lệch chuẩn làm điểm to lên, nên cùng một $\beta$ mà mức phạt yếu đi nhiều. Vì vậy **đừng mang $\beta$ của PPO sang GRPO**, hay ngược lại. Đoạn code ở mục 7 dùng nhóm 16 câu nên ra khoảng $0.72$ thay vì $0.739$.

## 7. Tự chạy thử

Đoạn code tính advantage theo hai cách, rồi chạy GRPO với mẫu thật trên ba đáp án. Thử đổi `cham` thành thang 0 và 100: kết quả không đổi. Rồi thử `beta = 0`.

```python
import numpy as np

r = np.array([0.0, 1.0, 0.0, 0.0])
kia = (r.sum() - r) / (len(r) - 1)
print("RLOO:", (r - kia).round(2), " GRPO:", ((r - r.mean()) / r.std()).round(2))

rng = np.random.default_rng(0)
ref, cham = np.array([0.5, 0.3, 0.2]), np.array([0.0, 1.0, 0.0])
G, beta, eps, eta = 16, 1.0, 0.2, 0.05
z = np.log(ref)
gan_day = []
for batch in range(4000):
    cu = np.exp(z) / np.exp(z).sum()
    y = rng.choice(3, size=G, p=cu)
    diem = cham[y]
    A = (diem - diem.mean()) / (diem.std() + 1e-8)
    for luot in range(2):  # hai lượt trên cùng một batch
        pi = np.exp(z) / np.exp(z).sum()
        w = (pi / cu)[y]
        du_xa = ((A > 0) & (w > 1 + eps)) | ((A < 0) & (w < 1 - eps))
        rho = (ref / pi)[y]
        trong_so = np.where(du_xa, 0, w * A) - beta * (1 - rho)
        z = z + eta * (trong_so[:, None] * (np.eye(3)[y] - pi)).mean(axis=0)
    gan_day.append(pi)
print("trung bình 2000 batch cuối:", np.mean(gan_day[2000:], axis=0).round(2))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"GRPO tốt hơn PPO vì không cần critic."** Bỏ critic thì gọn hơn, nhưng cũng mất khả năng chấm từng token. Với câu trả lời dài hàng nghìn token, đó là một mất mát thật.
    - **"GRPO phải đi với suy luận và toán."** Nó dùng được với mọi cách chấm điểm, kể cả reward model.
    - **"Advantage $1.73$ nghĩa là câu này rất tốt."** Nó chỉ nói câu này hơn các câu **cùng nhóm**. Trong nhóm bốn câu cùng dở, câu ít dở nhất vẫn có advantage dương.

## 9. Bài tập

1. **(Cơ bản)** Nhóm 4 câu có 3 câu đúng. Tính advantage của GRPO, dùng độ lệch chuẩn chia cho $G$. So với trường hợp có 1 câu đúng.

    ??? success "Lời giải"
        Trung bình $0.75$, phương sai $0.75\times0.25=0.1875$, độ lệch chuẩn $0.433$. Câu đúng: $0.58$. Câu sai: $-1.73$.

        Đối xứng với trường hợp 1 câu đúng. Bên nào hiếm hơn thì có trọng số lớn hơn: câu đúng hiếm thì được đẩy lên mạnh, câu sai hiếm thì bị đẩy xuống mạnh.

2. **(Cơ bản)** Một nhóm có điểm $0.2,\ 0.2,\ 0.2,\ 0.21$. Tính advantage. Có điều gì đáng ngại?

    ??? success "Lời giải"
        Trung bình $0.2025$, độ lệch chuẩn $0.00433$. Advantage: $-0.58,\ -0.58,\ -0.58,\ 1.73$, y hệt nhóm $0,0,0,1$.

        Câu cuối chỉ hơn $0.01$ điểm mà được đẩy mạnh như một câu đúng giữa ba câu sai. Khi điểm đến từ một reward model, chênh lệch nhỏ như vậy thường chỉ là nhiễu, và phép chia đã phóng to nó lên.

3. **(Trung bình)** Dùng Định lý F2.2 để viết điều kiện dừng của GRPO, khi mỗi câu có một logit riêng và chỉ trừ trung bình. Với ba đáp án và $\beta=1$, chứng minh xác suất Canberra ở điểm dừng là $\sqrt{0.3}$.

    ??? success "Lời giải"
        Lực đẩy lên logit $a$ là $\pi_a(r_a-J)$ từ điểm (bỏ qua hệ số $\frac{G-1}G$), và $-\beta(\pi_a-\pi_{\text{ref},a})$ từ khoản phạt. Dừng khi $\pi_a(r_a-J)=\beta(\pi_a-\pi_{\text{ref},a})$ với mọi $a$.

        Với Canberra, $J=\pi_{\text{Can}}$, gọi là $p$. $p(1-p)=p-0.3$, nên $p^2=0.3$ và $p=0.548$. Hai đáp án kia: $-\pi_a\,p=\pi_a-\pi_{\text{ref},a}$, nên $\pi_a=\frac{\pi_{\text{ref},a}}{1+p}$: $0.323$ và $0.129$. Tổng bằng 1.

4. **(Khó)** Một batch có nhiều câu hỏi, mỗi câu hỏi một nhóm câu trả lời. Người viết code trừ nhầm trung bình của **cả batch** thay vì của từng nhóm. Hướng đi có bị chệch không khi batch rất lớn? Vậy vì sao vẫn nên trừ theo nhóm?

    ??? success "Lời giải"
        Batch rất lớn thì trung bình cả batch gần như một hằng số, không phụ thuộc một câu trả lời cụ thể. Theo Định lý C2.1, trừ một hằng số không làm lệch hướng trung bình.

        Nhưng nó dao động mạnh hơn. Với thang điểm như ở bài C2 (8, 9 và 1, 2), câu hỏi dễ thì mọi câu trả lời đều hơn trung bình batch, kể cả câu kém. Câu hỏi khó thì ngược lại. Đây là ví dụ câu chào và lời chứng minh ở mục 3 bài C2: các lực đẩy vô ích chỉ triệt tiêu khi tính trung bình, còn từng batch thì bị xô lệch.
