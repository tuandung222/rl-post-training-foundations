# D4. PPO cho LLM

!!! abstract "Học xong bài này"
    - Biết bốn mạng trong RLHF làm gì, mạng nào học, mạng nào đứng yên.
    - Tính trọn một câu ba token: điểm, phạt KL, TD error, advantage.
    - Hiểu vì sao phạt KL chia được về từng token, và token nào chịu phạt nhiều nhất.

    **Cần biết trước:** [bài C3](../c-policy-gradient/03-gae.md), [bài C5](../c-policy-gradient/05-ppo.md), [bài D1](01-llm-la-policy.md) và [bài D3](03-phat-kl.md). Mục 6 dùng thêm [bài B3](../b-nen-tang-rl/03-bellman-optimality.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Muốn chạy RLHF bằng PPO, lúc huấn luyện phải giữ mấy mạng?
    2. Reward model chỉ chấm một điểm khi câu viết xong. Còn phạt KL thì sao: dồn hết vào token cuối, hay token nào cũng có phần?

## 1. Bốn mạng

Các bài trước đã gặp từng mảnh rời. Ghép lại, PPO cho LLM cần:

| Mạng | Nhận vào | Trả ra | Có học không? | Học ở bài |
|---|---|---|---|---|
| **Policy** $\pi_\theta$ | câu đang viết dở | xác suất token kế tiếp | có | C5 |
| **Bản gốc** $\pi_{\text{ref}}$ | câu đang viết dở | xác suất token kế tiếp | không | D3 |
| **Reward model** $r$ | cả câu trả lời | một điểm | không | D2 |
| **Critic** $V$ | câu đang viết dở | điểm dự đoán về sau | có | C2, C3 |

Đáp án câu dự đoán đầu: **bốn**. Bản gốc thường chính là mô hình sau SFT, được chép ra và khóa lại. Policy cũng xuất phát từ đó.

![Bốn mạng và đường đi của dữ liệu](../assets/d4-bon-mang.svg)

*Hai mạng viền xanh được cập nhật. Hai mạng viền xám đứng yên.*

PPO còn cần policy của **đầu batch**, $\pi_{\text{cũ}}$, để tính tỉ số xác suất. Nhưng không phải giữ thêm mạng thứ năm: chỉ cần lưu lại log xác suất của các token đã sinh.

Đừng nhầm hai mốc so sánh. $\pi_{\text{cũ}}$ đổi sau mỗi batch, dùng để từng bước không quá dài. $\pi_{\text{ref}}$ giữ nguyên trong suốt một lần huấn luyện, dùng để cả quá trình không đi quá xa.

## 2. Chia phạt KL về từng token

Hỏi *thủ đô của Úc*, policy viết: "Là", "Canberra", "‹hết›". Ba token, token cuối là token báo hết câu. Lấy mức phạt $\beta=0.5$, reward model chấm cả câu được 1 điểm.

Theo bài D3, cả câu phải đóng phí $\beta\log\frac{\pi_\theta(y)}{\pi_{\text{ref}}(y)}$. Xác suất của câu là tích xác suất các token, nên log của nó là tổng, và khoản phí **tự chia** ra từng token:

| | "Là" | "Canberra" | "‹hết›" | Cả câu |
|---|---:|---:|---:|---:|
| Policy | 0.6 | 0.5 | 0.9 | 0.27 |
| Bản gốc | 0.5 | 0.3 | 0.9 | 0.135 |
| $\log$ tỉ số | 0.182 | 0.511 | 0 | 0.693 |
| Trừ phí: $-0.5\times\log$ tỉ số | $-0.091$ | $-0.255$ | 0 | $-0.347$ |
| Điểm của reward model | 0 | 0 | 1 | 1 |
| **Điểm của token** $\tilde r_t$ | $-0.091$ | $-0.255$ | 1 | 0.653 |

Đáp án câu dự đoán thứ hai: **mỗi token được tính phí riêng**, và phần lớn rơi vào "Canberra", chỗ policy đổi ý nhiều nhất so với bản gốc. Ở "‹hết›", hai mô hình đồng ý với nhau nên phí bằng 0. Lấy trung bình qua nhiều câu trả lời thì tổng phí là $\beta$ nhân với tổng KL ở từng token, đúng như mục 7 [bài A4](../a-on-toan/04-kl.md).

Vậy một bài toán chỉ có điểm ở cuối đã thành bài toán có điểm ở **mọi** bước. Đó là dạng mà critic và GAE xử lý được.

!!! theorem "Định lý D4.1 (phạt KL theo từng token)"
    Với các giả thiết của Định lý D1.1 và D3.1, đặt điểm của token $t$ là

    $$
    \tilde r_t=\underbrace{-\beta\log\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_{\text{ref}}(y_t\mid x,y_{<t})}}_{\text{trừ phí của token}}+\underbrace{\mathbf 1[t=T]\;r(x,y)}_{\text{điểm, chỉ ở token cuối}} .
    $$

    Khi đó $F(\pi_\theta)=\mathbb E_{y\sim\pi_\theta}\big[\sum_t\tilde r_t\big]$, và không cần lấy đạo hàm qua các $\tilde r_t$:

    $$
    \nabla_\theta F=\mathbb E_{y\sim\pi_\theta}\Big[\sum_{t=1}^T\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\underbrace{\sum_{k\ge t}\tilde r_k}_{\text{điểm từ token }t\text{ về sau}}\Big] .
    $$

??? proof "Chứng minh"
    Log của tích là tổng các log, nên $\sum_t\tilde r_t=r(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$, đúng là $\tilde r(y)$ ở bài D3. Lấy trung bình được $F$.

    Theo Định lý D3.1 và D1.1, $\nabla_\theta F=\mathbb E\big[\big(\sum_k\tilde r_k\big)\sum_t\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\big]$. Các tích có $k<t$ có trung bình bằng 0: khi đã viết tới trước token $t$ thì $\tilde r_k$ là con số đã biết, còn trung bình của $\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})$ bằng 0. Đây là cùng một lập luận với Định lý C1.2. $\blacksquare$

## 3. Từ điểm của token tới advantage

Critic nhìn câu trước mỗi token và đoán tổng $\tilde r$ từ đó về sau. Giả sử nó đoán $0.3$, $0.4$ và $0.6$. Ta làm đúng như bài C3, với $\gamma=1$ và $\lambda=0.95$:

| | "Là" | "Canberra" | "‹hết›" |
|---|---:|---:|---:|
| Critic đoán trước token, $V_t$ | 0.3 | 0.4 | 0.6 |
| Critic đoán sau token, $V_{t+1}$ | 0.4 | 0.6 | 0 |
| $\delta_t=\tilde r_t+V_{t+1}-V_t$ | 0.009 | $-0.055$ | 0.4 |
| $\hat A_t=\delta_t+0.95\,\hat A_{t+1}$ | 0.317 | 0.325 | 0.4 |

Tính từ cuối lên, giữ bốn chữ số: $0.4$, rồi $-0.0554+0.95\times0.4=0.3246$, rồi $0.0088+0.95\times0.3246=0.3172$.

Nhìn cột "Canberra". Critic thấy tình hình tốt lên $0.2$ sau khi viết token này, nhưng phí là $0.255$, nên $\delta$ hơi âm. Chỉ khi cộng thêm tin tốt ở cuối câu, advantage mới dương rõ. Nói cách khác, policy vẫn được khuyến khích viết "Canberra", nhưng ít hơn so với khi không có phí.

Từ đây trở đi là bài C5, không có gì mới: mỗi token một tỉ số xác suất, một advantage, và một phép clip.

## 4. Một vòng đầy đủ

| Bước | Làm gì | Mạng nào chạy |
|---|---|---|
| 1. Sinh | viết một batch câu trả lời, lưu log xác suất | policy |
| 2. Chấm | một điểm cho mỗi câu | reward model |
| 3. Tính phí | log xác suất của cùng các token đó theo bản gốc | bản gốc |
| 4. Đoán | giá trị trước mỗi token | critic |
| 5. Tính advantage | bảng ở mục 2 và 3, cho mọi câu trong batch | không mạng nào |
| 6. Cập nhật | vài lượt PPO trên batch này | policy và critic |
| 7. Bỏ batch | quay lại bước 1 | |

Khoản phí ở bước 3 được tính **một lần** từ policy lúc sinh mẫu, rồi giữ nguyên như một phần của điểm. Ở lần cập nhật đầu tiên trên batch, cách này chính xác theo Định lý D3.1. Từ lần thứ hai, policy đã đổi mà phí vẫn là phí cũ, nên chỉ còn gần đúng.

Batch đầu tiên cho thấy rõ nhất. Lúc đó policy còn trùng với bản gốc, nên mọi khoản phí bằng 0. Lặp thật nhiều lượt trên batch này mà không có clip thì policy cứ thế chạy theo điểm, như thể không hề có phạt KL. Sang batch sau, phí mới được tính lại. Đây là thêm một lý do để chỉ lặp vài lượt rồi bỏ batch.

InstructGPT làm theo đúng khung này: phạt KL từng token so với mô hình SFT, và critic được khởi tạo từ reward model. Khởi tạo như vậy hợp lý, vì reward model đã biết nhìn một câu và đoán người chấm thích hay không, mà critic cũng cần gần đúng khả năng đó.

## 5. Dùng ngay: đọc các con số khi huấn luyện

Bốn mạng cùng chạy thì có nhiều chỗ để hỏng. Vài con số nên theo dõi, và cách đọc chúng:

| Thấy gì | Nghĩ tới điều gì trước |
|---|---|
| Điểm không tăng, KL gần 0 | $\beta$ quá lớn so với thang điểm, hoặc learning rate quá nhỏ |
| Điểm tăng, KL tăng rất nhanh | mô hình đang bỏ xa bản gốc, có thể đang khai thác lỗi của reward model (bài D5) |
| KL so với $\pi_{\text{cũ}}$ vọt lên trong một batch | bước quá dài: giảm learning rate hoặc số lượt (bài C4, C5) |
| Độ dài câu trả lời tăng đều | reward model có thể đang thích câu dài |
| Critic đoán ngày càng sai | advantage không đáng tin, nhất là ở các token đầu câu (bài C3) |

Hãy đọc thử vài câu trả lời thật sau mỗi khoảng thời gian. Các con số trên chỉ cho biết **có chuyện**, còn chuyện gì thì phải đọc mới biết.

Bốn mạng cũng rất tốn bộ nhớ và rất khó chỉnh. Phần còn lại của repo có thể xem là hai cách bỏ bớt:

- **DPO** (phần E) bỏ reward model và critic, bỏ luôn việc sinh mẫu. Chỉ còn policy và bản gốc.
- **GRPO** (phần F) bỏ critic. Với toán và code, điểm do máy chấm, nên bỏ được cả reward model.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. RLHF bằng PPO có bốn mạng: policy và critic thì học, bản gốc và reward model thì đứng yên.
    2. Log của tích là tổng các log, nên phạt KL tự chia về từng token. Token nào policy đổi ý nhiều so với bản gốc thì chịu phạt nhiều.
    3. Sau khi trộn điểm với phí, phần còn lại là PPO bình thường: critic, GAE, clip.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [D5](05-reward-hacking.md): điểm cứ tăng mà chất lượng lại giảm.

---

## 6. Mô hình tốt nhất, viết theo từng token

*Dùng lại ý của bài B3: chọn tốt ở từng bước thì cả câu cũng tốt.*

Bài D3 cho mô hình tốt nhất ở mức **cả câu**: $\pi^*(y)\propto\pi_{\text{ref}}(y)\,e^{r(y)/\beta}$. LLM thì viết từng token. Vậy ở mỗi token nó phải chọn thế nào để cả câu ra đúng phân phối đó?

Lấy lại ví dụ $17+25$ ở bài D1 làm bản gốc: "4" có $0.75$, rồi "2" có $0.8$. Chỉ câu "42" được 1 điểm, $\beta=1$. Đi từ cuối lên, dùng công thức giá trị tốt nhất của bài D3 ở từng chỗ viết dở:

- Đã viết "4": $V(\text{"4"})=\ln(0.2+0.8e)=0.865$.
- Đã viết "3": viết gì tiếp cũng được 0 điểm, nên $V(\text{"3"})=0$.
- Chưa viết gì: $V=\ln(0.25+0.75\,e^{0.865})=0.709$.

Ở mỗi bước, logit của mỗi token được cộng thêm giá trị của nơi nó dẫn tới, chia cho $\beta$ (ở đây $\beta=1$). Từ đó:

- Token "4": $0.75\,e^{0.865-0.709}=0.877$, tăng từ $0.75$.
- Sau "4", token "2": $0.8\,e^{1-0.865}=0.916$, tăng từ $0.8$.

Nhân lại: $0.877\times0.916=0.803$. Tính thẳng ở mức cả câu: $\frac{0.6e}{0.4+0.6e}=0.803$. Cùng một mô hình.

!!! theorem "Định lý D4.2 (tốt nhất ở từng token)"
    Với mỗi phần đã viết $s$, đặt $V(s)=\beta\log\mathbb E_{y\sim\pi_{\text{ref}}}\big[e^{r(y)/\beta}\,\big|\,y\text{ bắt đầu bằng }s\big]$, và $V(y)=r(y)$ khi $y$ đã viết xong. Khi đó

    $$
    V(s)=\beta\log\sum_a\pi_{\text{ref}}(a\mid s)\,e^{V(sa)/\beta},
    $$

    và mô hình tốt nhất $\pi^*(y)\propto\pi_{\text{ref}}(y)\,e^{r(y)/\beta}$ viết từng token theo

    $$
    \pi^*(a\mid s)=\underbrace{\pi_{\text{ref}}(a\mid s)}_{\text{bản gốc}}\;\underbrace{e^{(V(sa)-V(s))/\beta}}_{\text{thưởng theo nơi token dẫn tới}} .
    $$

??? proof "Chứng minh"
    **Công thức của $V$.** Lấy trung bình của $e^{r(y)/\beta}$ khi câu bắt đầu bằng $s$, chia theo token kế tiếp $a$:

    $$
    e^{V(s)/\beta}=\sum_a\pi_{\text{ref}}(a\mid s)\,\mathbb E_{\pi_{\text{ref}}}\big[e^{r(y)/\beta}\,\big|\,sa\big]=\sum_a\pi_{\text{ref}}(a\mid s)\,e^{V(sa)/\beta} .
    $$

    **Đó là một phân phối.** Chia hai vế cho $e^{V(s)/\beta}$, thấy các $\pi_{\text{ref}}(a\mid s)\,e^{(V(sa)-V(s))/\beta}$ cộng lại bằng 1.

    **Nhân dọc theo câu.** Các số mũ nối tiếp nhau và triệt tiêu, chỉ còn đầu và cuối. Gọi $V_0$ là giá trị khi chưa viết gì:

    $$
    \prod_t\pi_{\text{ref}}(y_t\mid y_{<t})\,e^{(V(y_{\le t})-V(y_{<t}))/\beta}=\pi_{\text{ref}}(y)\,e^{(r(y)-V_0)/\beta} .
    $$

    Theo định nghĩa, $e^{V_0/\beta}=\mathbb E_{\pi_{\text{ref}}}[e^{r/\beta}]$, đúng là hằng số chia của $\pi^*$. $\blacksquare$

Công thức của $V$ là phương trình Bellman optimality ở bài B3, với phép max được thay bằng "log của trung bình các $e$ mũ". Khi $\beta$ tiến về 0, nó trở lại thành max.

## 7. Tự chạy thử

Đoạn code tính lại hai bảng ở mục 2 và 3. Thử cho reward model chấm `0` điểm. Sau đó trả lại `diem = 1.0`, thử `beta = 2` và xem advantage của "Canberra" đổi dấu.

```python
import numpy as np

policy = np.array([0.6, 0.5, 0.9])
goc = np.array([0.5, 0.3, 0.9])
V = np.array([0.3, 0.4, 0.6, 0.0])  # số cuối: sau khi viết xong
diem, beta, lam = 1.0, 0.5, 0.95

diem_token = -beta * np.log(policy / goc)
diem_token[-1] += diem
delta = diem_token + V[1:] - V[:-1]
advantage, sau = np.zeros(3), 0.0
for t in reversed(range(3)):
    sau = advantage[t] = delta[t] + lam * sau
print("điểm từng token:", diem_token.round(3), "tổng", diem_token.sum().round(3))
print("TD error:       ", delta.round(3))
print("advantage:      ", advantage.round(3))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Phép clip của PPO đã giữ mô hình ở gần bản gốc rồi."** Clip so với policy lúc sinh batch này. Mỗi batch đi một bước ngắn, nhưng 1000 batch thì đi được rất xa. Giữ ở gần bản gốc là việc của phạt KL.
    - **"Critic và reward model là một."** Reward model chấm câu **đã viết xong**. Critic đoán xem từ chỗ **đang viết dở**, policy hiện tại sẽ được bao nhiêu, đã trừ phí.
    - **"Token bị phạt là token sai."** Phí chỉ đo mức khác bản gốc. "Canberra" là token đúng mà vẫn chịu phí nhiều nhất. Nó vẫn được khuyến khích khi phần thưởng lớn hơn phí.

## 9. Bài tập

1. **(Cơ bản)** Giữ nguyên ví dụ, đổi $\beta$ thành $0.1$. Tính điểm của từng token và tổng của cả câu.

    ??? success "Lời giải"
        Trừ phí: $-0.018$, $-0.051$, $0$. Điểm từng token: $-0.018$, $-0.051$, $1$. Tổng: $1-0.1\times0.693=0.931$.

2. **(Cơ bản)** Giữ $\beta=0.5$, nhưng reward model chấm câu này 0 điểm. Tính lại $\delta$ và advantage của ba token.

    ??? success "Lời giải"
        Chỉ $\delta$ của token cuối thay đổi: $0+0-0.6=-0.6$.

        Từ cuối lên: $-0.6$, rồi $-0.055+0.95\times(-0.6)=-0.625$, rồi $0.009+0.95\times(-0.625)=-0.585$.

        Cả ba token đều bị đẩy xuống. Critic đã hy vọng khá nhiều ở cuối câu, nên thất vọng lan ngược về cả câu.

3. **(Trung bình)** Một câu trả lời có 200 token, ở mỗi token policy cao hơn bản gốc 1%, tức log tỉ số khoảng $0.01$. Cả câu lệch bao nhiêu? Với $\beta=0.02$ thì phí là bao nhiêu? Nếu câu trả lời dài 2000 token thì sao? Có phải phạt KL làm mô hình thích viết ngắn không?

    ??? success "Lời giải"
        200 token: log tỉ số của cả câu là $2$, tức xác suất cả câu cao gấp $e^2\approx7.4$ lần bản gốc. Phí: $0.04$.

        2000 token: log tỉ số là $20$, phí $0.4$, gấp 10 lần.

        Phí cộng dồn theo độ dài, nên với cùng một mức phạt, câu dài chỉ được lệch rất ít ở mỗi token.

        Nhưng phạt KL không thích câu ngắn. Theo công thức $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$, hai câu cùng điểm giữ nguyên tỉ lệ như ở bản gốc, dù dài hay ngắn. Nó kéo mô hình về phân phối độ dài **của bản gốc**. Bản gốc hay viết dài thì nó cũng giữ thói quen đó.

4. **(Khó)** Thay vì dùng log tỉ số của token vừa bốc, ta có thể dùng KL của cả phân phối tại chỗ đó, $\sum_a\pi_\theta(a\mid s)\log\frac{\pi_\theta(a\mid s)}{\pi_{\text{ref}}(a\mid s)}$. Tính cả hai cho một chỗ có hai lựa chọn, policy $(0.5,\ 0.5)$ và bản gốc $(0.3,\ 0.7)$. Chúng có cùng trung bình không, và cách nào ít dao động hơn? Nếu dùng cách thứ hai thì có còn coi khoản phạt là một con số được không?

    ??? success "Lời giải"
        Log tỉ số: $\ln\frac{0.5}{0.3}=0.511$ hoặc $\ln\frac{0.5}{0.7}=-0.336$, mỗi giá trị một nửa số lần. Trung bình $0.087$, đúng bằng KL của phân phối.

        Cách thứ hai luôn cho $0.087$, không dao động ở bước này. Cách thứ nhất dao động giữa hai giá trị, với phương sai $0.179$.

        Nhưng cách thứ hai **không** coi là con số được. Khi đã biết phần viết trước, KL của cả phân phối là như nhau dù bốc trúng token nào. Đem nó nhân với $\nabla\log\pi$ của chính token đó thì trung bình bằng 0, tức khoản phạt ở chỗ này không có tác dụng gì. Phải lấy đạo hàm thẳng qua công thức KL.

        Cách thứ nhất đơn giản hơn: mỗi token chỉ cần một con số từ mỗi mô hình, và trộn được vào điểm như ở Định lý D4.1.
