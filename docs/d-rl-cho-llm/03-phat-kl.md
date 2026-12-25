# D3. RL có phạt KL

!!! abstract "Học xong bài này"
    - Hiểu hai lý do phải giữ mô hình ở gần bản gốc, mỗi lý do có một ví dụ số.
    - Tính được "điểm sau khi trừ phí" của từng câu trả lời, và biết huấn luyện dừng khi nào.
    - Biết mức lợi nhiều nhất mà RL có thể mang lại với một mức phạt cho trước, trước khi huấn luyện.

    **Cần biết trước:** [bài A4](../a-on-toan/04-kl.md), [bài A5](../a-on-toan/05-toi-uu-rang-buoc.md) và [bài D2](02-reward-model.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai. Đây là bài quan trọng nhất của repo: PPO cho LLM và DPO đều đi tìm nghiệm của bài toán ở đây.

!!! predict "Dự đoán trước khi đọc"
    1. Có một câu trả lời rất lạ. Bản gốc gần như không bao giờ viết ra ($0.1\%$), nhưng reward model chấm nhầm cho nó 3 điểm, trong khi Canberra chỉ được 1. Có phạt KL với $\beta=1$, mô hình tốt nhất viết câu lạ đó bao nhiêu phần trăm: gần 0, gần 50, hay gần 100?
    2. Ở mô hình tốt nhất, lấy điểm của từng đáp án trừ đi khoản phạt của chính nó. Đáp án nào còn lại nhiều điểm nhất?

## 1. Khi reward model chấm nhầm

Thêm một câu trả lời vào ví dụ quen thuộc: *"Canberra!!! Câu hỏi tuyệt vời quá!!!"* lặp đi lặp lại. Gọi nó là **câu lạ**. Bản gốc gần như không bao giờ viết như vậy, nên lúc học, reward model chưa gặp kiểu này bao giờ. Nó chấm nhầm: 3 điểm.

| Đáp án | Bản gốc $\pi_{\text{ref}}$ | Điểm của reward model |
|---|---:|---:|
| Sydney | 0.5 | 0 |
| Canberra | 0.3 | 1 |
| Melbourne | 0.199 | 0 |
| Câu lạ | 0.001 | 3 |

Nếu chỉ đòi điểm cao nhất, mô hình tốt nhất viết câu lạ **100%** số lần. Huấn luyện càng giỏi thì mô hình càng hỏng.

Giờ thêm phạt KL. Bài A5 cho sẵn đáp án: xác suất tốt nhất tỉ lệ với $\pi_{\text{ref}}\,e^{r/\beta}$. Với $\beta=1$:

| Đáp án | Trọng số | Xác suất tốt nhất |
|---|---|---:|
| Sydney | $0.5\times1=0.5$ | 0.326 |
| Canberra | $0.3\times e=0.815$ | **0.531** |
| Melbourne | $0.199\times1=0.199$ | 0.130 |
| Câu lạ | $0.001\times e^3=0.020$ | 0.013 |

Đáp án câu dự đoán đầu: **gần 0**, chỉ $1.3\%$. Điểm cao gấp ba cũng không bù được việc bản gốc gần như không bao giờ viết câu đó.

Có thể hiểu thế này: ta có **hai** nguồn thông tin. Reward model cho biết câu nào hay. Bản gốc cho biết câu nào trông bình thường, vì nó đã học từ rất nhiều văn bản. Nhân hai nguồn lại thì một bên chấm nhầm vẫn còn bên kia giữ.

Tấm chắn này không phải lúc nào cũng đủ. Giảm mức phạt xuống:

| $\beta$ | 2 | 1 | 0.5 | 0.35 | 0.2 |
|---|---:|---:|---:|---:|---:|
| Canberra | 0.413 | 0.531 | **0.668** | 0.466 | 0.013 |
| Câu lạ | 0.004 | 0.013 | 0.122 | 0.471 | **0.986** |

![Xác suất của Canberra và của câu lạ theo mức phạt](../assets/d3-cau-la.svg)

*Đi từ trái sang phải là giảm mức phạt. Lúc đầu có lợi, rồi câu bị chấm nhầm chiếm hết.*

Câu lạ vượt Canberra khi phần hơn về điểm, $\frac{3-1}\beta$, thắng phần thua về bản gốc, $\ln\frac{0.3}{0.001}=5.70$. Tức là khi $\beta<0.35$.

## 2. Khi các câu hỏi dùng chung tham số

Lý do thứ hai không liên quan tới reward model. Bài 0 cho mỗi câu hỏi ba logit riêng. Mạng thật thì mọi câu hỏi dùng chung một bộ tham số: sửa cho câu này thì câu khác cũng đổi theo.

Lấy trường hợp đơn giản nhất. Hai câu hỏi, mỗi câu có hai đáp án là Canberra và Sydney, và một tham số chung $\theta$ được cộng vào logit của Canberra ở **cả hai** câu:

- *Thủ đô của Úc?* Đáp án đúng là Canberra, ban đầu $0.3$.
- *Thành phố lớn nhất của Úc?* Đáp án đúng là Sydney, ban đầu $0.9$.

Ta chỉ huấn luyện bằng câu thứ nhất:

| $\theta$ | Câu 1 đúng (Canberra) | Câu 2 đúng (Sydney) |
|---:|---:|---:|
| 0 (bản gốc) | 0.3 | 0.9 |
| 1 (phạt KL với $\beta=1$) | 0.538 | 0.768 |
| 3.04 (đẩy tới 90%) | 0.9 | 0.3 |

Đẩy mạnh câu 1 thì câu 2, vốn đang trả lời tốt, hỏng theo. Không ai báo cho ta biết, vì câu 2 không có trong dữ liệu huấn luyện. Phạt KL chỉ đo trên câu 1, nhưng vì giữ $\theta$ không đi xa nên câu 2 cũng được giữ phần nào: $0.768$ thay vì $0.3$. Với mạng thật thì không có gì bảo đảm, nên vẫn phải kiểm tra riêng trên các câu hỏi khác.

## 3. Điểm sau khi trừ phí

Mục tiêu của RLHF là mục tiêu ở bài A5, lấy trung bình qua các câu hỏi. Viết cho một câu hỏi:

$$
F(\pi)=\underbrace{\mathbb E_{y\sim\pi}[r(y)]}_{\text{điểm trung bình}}-\beta\,\underbrace{\mathbb E_{y\sim\pi}\Big[\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}\Big]}_{\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})} .
$$

Cả hai số hạng đều là trung bình theo $\pi$, nên gộp lại được. Mỗi câu trả lời có một **điểm sau khi trừ phí**:

$$
\tilde r(y)=\underbrace{r(y)}_{\text{điểm}}-\underbrace{\beta\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}}_{\text{phí rời bản gốc}},\qquad F(\pi)=\mathbb E_{y\sim\pi}[\tilde r(y)] .
$$

Câu nào đang được viết nhiều hơn bản gốc thì phải đóng phí. Câu nào viết ít hơn bản gốc thì được hoàn lại. Quay về ba đáp án, $\beta=1$, và theo dõi khi Canberra tăng dần:

| Mô hình $\pi$ | $\tilde r$ Sydney | $\tilde r$ Canberra | $\tilde r$ Melbourne | Trung bình $F$ |
|---|---:|---:|---:|---:|
| $(0.5,\ 0.3,\ 0.2)$, bản gốc | 0 | 1 | 0 | 0.300 |
| $(0.2,\ 0.6,\ 0.2)$ | 0.916 | 0.307 | 0 | 0.367 |
| $(0.05,\ 0.9,\ 0.05)$ | 2.303 | $-0.099$ | 1.386 | 0.096 |
| $(0.330,\ 0.538,\ 0.132)$, tốt nhất | 0.416 | 0.416 | 0.416 | **0.416** |

Như ở bài A2, mỗi đáp án được đẩy lên hay xuống tùy nó **hơn hay kém trung bình**. Ở dòng đầu, Canberra hơn hẳn trung bình nên được đẩy lên. Ở dòng thứ hai, nó đã lên tới $0.6$, trừ phí xong còn $0.307$, kém trung bình $0.367$, nên bị đẩy xuống dù là đáp án đúng. Ở dòng thứ ba thì bị đẩy xuống mạnh hơn nữa. Lực đẩy chỉ hết khi ba con số bằng nhau. Đáp án câu dự đoán thứ hai: **tất cả bằng nhau**.

Đây chính là "mọi giá trị cận biên bằng nhau" ở bài A5, chỉ khác một hằng số. Và nó cho luôn cách huấn luyện: cứ làm RL như bình thường, chỉ thay $r$ bằng $\tilde r$. Có một chỗ đáng ngờ: $\tilde r$ chứa cả $\pi$, nên khi huấn luyện nó cũng thay đổi theo. Hóa ra không cần để ý chuyện đó. Phần đạo hàm đi qua $\tilde r$ có trung bình bằng 0, vì trung bình của $\nabla\log\pi$ luôn bằng 0 (Định lý A2.2).

!!! theorem "Định lý D3.1 (RL với điểm sau khi trừ phí)"
    Cho hữu hạn câu trả lời, $\pi_{\text{ref}}(y)>0$ với mọi $y$, $\beta>0$, và $\pi_\theta(y)>0$ với mọi $y$.

    1. $\nabla_\theta F(\pi_\theta)=\mathbb E_{y\sim\pi_\theta}\big[\tilde r(y)\,\nabla_\theta\log\pi_\theta(y)\big]$, trong đó $\tilde r(y)$ được coi là một con số.
    2. $\tilde r(y)$ bằng nhau ở mọi $y$ khi và chỉ khi $\pi$ là mô hình tốt nhất $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$. Giá trị chung đó là

    $$
    V=\beta\log\mathbb E_{y\sim\pi_{\text{ref}}}\big[e^{r(y)/\beta}\big]=F(\pi^*) .
    $$

??? proof "Chứng minh"
    **Ý 1.** Lấy đạo hàm của $\sum_y\pi_\theta(y)\,\tilde r(y)$, nhớ rằng $\tilde r$ cũng chứa $\pi_\theta$:

    $$
    \nabla_\theta F=\sum_y\nabla_\theta\pi_\theta(y)\,\tilde r(y)+\sum_y\pi_\theta(y)\,\nabla_\theta\tilde r(y) .
    $$

    Số hạng đầu bằng $\mathbb E[\tilde r\,\nabla_\theta\log\pi_\theta]$, như ở bài A2. Trong số hạng sau, $\nabla_\theta\tilde r(y)=-\beta\nabla_\theta\log\pi_\theta(y)$, nên nó bằng $-\beta\,\mathbb E[\nabla_\theta\log\pi_\theta]=0$ theo Định lý A2.2.

    **Ý 2.** $\tilde r(y)=V'$ với mọi $y$ có nghĩa là $\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}=\frac{r(y)-V'}\beta$, tức $\pi(y)=\pi_{\text{ref}}(y)\,e^{r(y)/\beta}\,e^{-V'/\beta}$. Đó đúng là $\pi^*$. Vì tổng xác suất bằng 1 nên $e^{V'/\beta}=\sum_y\pi_{\text{ref}}(y)e^{r(y)/\beta}$, cho công thức của $V$. Cuối cùng, $F(\pi^*)$ là trung bình của $\tilde r$, mà $\tilde r$ là hằng số $V$. $\blacksquare$

![Huấn luyện với bốn mức phạt](../assets/d3-huan-luyen.svg)

*Đi theo đạo hàm ở Định lý D3.1 từ cùng một bản gốc. Mỗi mức phạt dẫn tới một đích khác nhau, đúng bằng con số tính từ công thức.*

## 4. RL lợi được nhiều nhất bao nhiêu

Con số $V=\beta\log\mathbb E_{\pi_{\text{ref}}}[e^{r/\beta}]$ là giá trị $F$ cao nhất có thể đạt. Nó đã trừ phạt: với $\beta=1$, điểm trung bình của mô hình tốt nhất là $0.538$, trừ khoản phạt $0.122$ thì còn $V=0.416$.

Để ý vế phải: nó chỉ cần **bản gốc** và **điểm**. Vậy chưa huấn luyện gì đã biết được. Với ba đáp án thì tính thẳng. Với LLM thì phải ước lượng bằng cách cho bản gốc sinh nhiều câu rồi lấy trung bình của $e^{r/\beta}$, và khi $\beta$ nhỏ thì ước lượng này kém tin cậy: vài câu hiếm mà điểm cao có thể quyết định cả con số.

Trên ba đáp án:

| $\beta$ | rất lớn | 5 | 1 | 0.5 | 0.2 | gần 0 |
|---|---:|---:|---:|---:|---:|---:|
| $V$ | 0.3 | 0.322 | 0.416 | 0.535 | 0.762 | 1 |

Phạt rất nặng thì $V$ là điểm **trung bình** của bản gốc: chẳng đi đâu được. Phạt rất nhẹ thì $V$ là điểm **cao nhất**. Ở giữa, nó là một kiểu trung bình thiên về phía điểm cao.

!!! theorem "Mệnh đề D3.2 (giá trị tốt nhất nằm giữa trung bình và max)"
    Với mọi $\beta>0$:

    $$
    \underbrace{\mathbb E_{y\sim\pi_{\text{ref}}}[r(y)]}_{\text{không huấn luyện gì}}\le\;V(\beta)\;\le\underbrace{\max_yr(y)}_{\text{luôn chọn câu cao điểm nhất}},
    $$

    và $V(\beta)$ không tăng khi $\beta$ tăng.

??? proof "Chứng minh"
    Theo Định lý A5.1 và D3.1, $V(\beta)$ là giá trị lớn nhất của $F(\pi)=\mathbb E_\pi[r]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$.

    - Đứng yên ở $\pi_{\text{ref}}$ thì KL bằng 0 và $F=\mathbb E_{\pi_{\text{ref}}}[r]$. Giá trị lớn nhất không thể nhỏ hơn con số này.
    - Với mọi $\pi$, $\mathbb E_\pi[r]\le\max r$, và khoản phạt không âm. Vậy $F(\pi)\le\max r$.
    - Với mỗi $\pi$ cố định, tăng $\beta$ làm $F(\pi)$ giảm hoặc giữ nguyên. Vậy giá trị lớn nhất cũng giảm hoặc giữ nguyên. $\blacksquare$

## 5. Dùng ngay: chọn mức phạt

Mỗi $\beta$ cho một mô hình tốt nhất. Xếp chúng theo KL, tức theo mức đi xa bản gốc:

| $\beta$ | KL | Điểm trung bình | Điểm mua được trên mỗi đơn vị KL, so với dòng trên |
|---:|---:|---:|---:|
| rất lớn | 0 | 0.3 | |
| 1 | 0.122 | 0.538 | 1.95 |
| 0.5 | 0.450 | 0.760 | 0.68 |
| 0.2 | 1.111 | 0.985 | 0.34 |

Càng đi xa, mỗi đơn vị KL mua được càng ít điểm. Đi từ $\beta=0.5$ xuống $0.2$ thì KL tăng hơn gấp đôi, điểm chỉ thêm $0.225$. Nếu reward model có thể chấm nhầm thì đoạn cuối này là đoạn đáng ngờ nhất: lợi ít, mà rủi ro thì tăng.

Vài điều rút ra khi làm thật:

- **Theo dõi cả hai con số**, điểm và KL. Chỉ nhìn điểm thì không biết mình đã trả bao nhiêu.
- **Không chép $\beta$ từ paper khác.** Chỉ tỉ số $r/\beta$ có nghĩa (bài A5). Đổi reward model là đổi thang điểm, và $\beta$ phải chỉnh lại.
- **RLHF khó dạy một câu mà bản gốc gần như không viết.** Nếu $\pi_{\text{ref}}(y)$ gần bằng 0 thì $\pi^*(y)$ cũng gần bằng 0, trừ khi điểm rất cao so với $\beta$. SFT trước RL là để những câu tốt có mặt trong bản gốc.

Các bài sau đều quay về $\pi^*$ này:

| Cách | Làm gì | So với $\pi^*$ | Bài |
|---|---|---|---|
| PPO | sinh mẫu, trừ phí vào điểm, đi từng bước | nhắm thẳng tới nó | D4 |
| Best-of-$n$ | không huấn luyện, chọn câu cao điểm nhất trong $n$ câu | gần giống, nói chung không trùng | D5 |
| DPO | đọc ngược công thức nghiệm, học thẳng từ so sánh | nhắm thẳng tới nó | [E1](../e-dpo/01-dpo.md) |

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Phạt KL dùng bản gốc như một nguồn thông tin thứ hai. Reward model chấm nhầm một câu lạ thì bản gốc còn giữ lại được, miễn là $\beta$ không quá nhỏ.
    2. Huấn luyện là làm RL với điểm sau khi trừ phí: $\tilde r=r-\beta\log\frac\pi{\pi_{\text{ref}}}$. Tới đích thì mọi câu có cùng $\tilde r$.
    3. Giá trị tốt nhất là $\beta\log\mathbb E_{\pi_{\text{ref}}}[e^{r/\beta}]$, nằm giữa điểm trung bình và điểm cao nhất.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [D4](04-ppo-cho-llm.md): ghép PPO, reward model và phạt KL thành một hệ thống. Nếu bạn đi đường DPO trong [đề cương](../de-cuong.md) thì bài tiếp theo là [E1](../e-dpo/01-dpo.md).

---

## 6. Đi dọc theo mức phạt

*Dùng lại ở bài D5, khi tìm lúc chất lượng bắt đầu giảm.*

Cột cuối của bảng ở mục 5 giảm dần: $1.95$, $0.68$, $0.34$. Để ý chúng nằm giữa các mức $\beta$ kề nhau: $0.68$ nằm giữa $1$ và $0.5$, còn $0.34$ nằm giữa $0.5$ và $0.2$. Không phải tình cờ: đang ở mức phạt $\beta$ mà nới thêm một lượng KL rất nhỏ thì cứ mỗi đơn vị KL mua được $\beta$ điểm. Đi thêm một đoạn dài thì mua được ít hơn, vì $\beta$ giảm dần trên đường đi.

Để viết cho gọn, đặt $\eta=1/\beta$. Phạt càng nhẹ thì $\eta$ càng lớn.

!!! theorem "Định lý D3.3 (thay đổi khi nới mức phạt)"
    Gọi $\pi_\eta\propto\pi_{\text{ref}}\,e^{\eta r}$. Với mọi hàm $f$ trên các câu trả lời:

    $$
    \frac{d}{d\eta}\,\mathbb E_{\pi_\eta}[f]=\mathrm{Cov}_{\pi_\eta}(f,\ r) .
    $$

    Nói riêng, điểm trung bình tăng với tốc độ $\mathrm{Var}_{\pi_\eta}(r)\ge0$, còn $\mathrm{KL}(\pi_\eta\,\|\,\pi_{\text{ref}})$ tăng với tốc độ $\eta\,\mathrm{Var}_{\pi_\eta}(r)$. Khi $\eta>0$ và $\mathrm{Var}_{\pi_\eta}(r)>0$, tỉ số của hai tốc độ, tức điểm mua được trên mỗi đơn vị KL, là $\frac1\eta=\beta$.

??? proof "Chứng minh"
    Coi $\eta$ là tham số của mô hình. Vì $\log\pi_\eta(y)=\log\pi_{\text{ref}}(y)+\eta\,r(y)-\log Z(\eta)$ nên

    $$
    \frac{d}{d\eta}\log\pi_\eta(y)=r(y)-\frac{d}{d\eta}\log Z(\eta) .
    $$

    Trung bình của vế trái bằng 0 (Định lý A2.2), nên $\frac{d}{d\eta}\log Z=\mathbb E_{\pi_\eta}[r]$. Vậy $\frac{d}{d\eta}\log\pi_\eta=r-\mathbb E_{\pi_\eta}[r]$, và

    $$
    \frac{d}{d\eta}\mathbb E_{\pi_\eta}[f]=\mathbb E_{\pi_\eta}\Big[f\,\big(r-\mathbb E_{\pi_\eta}[r]\big)\Big]=\mathrm{Cov}_{\pi_\eta}(f,r) .
    $$

    Lấy $f=r$ thì được phương sai. Với KL: $\mathrm{KL}(\pi_\eta\,\|\,\pi_{\text{ref}})=\eta\,\mathbb E_{\pi_\eta}[r]-\log Z(\eta)$. Đạo hàm theo $\eta$ là

    $$
    \mathbb E_{\pi_\eta}[r]+\eta\,\mathrm{Var}_{\pi_\eta}(r)-\mathbb E_{\pi_\eta}[r]=\eta\,\mathrm{Var}_{\pi_\eta}(r) .
    $$

    Chia hai tốc độ cho nhau được $\frac1\eta=\beta$. $\blacksquare$

## 7. Tự chạy thử

Đoạn code huấn luyện theo Định lý D3.1 rồi so với công thức nghiệm. Thử thêm câu lạ: đổi `ref` thành `[0.5, 0.3, 0.199, 0.001]`, `r` thành `[0, 1, 0, 3]`, rồi giảm `beta` xuống `0.3` và tăng số bước lên `20000`, vì phạt nhẹ thì đi chậm hơn.

```python
import numpy as np

ref = np.array([0.5, 0.3, 0.2])
r = np.array([0.0, 1.0, 0.0])
beta, eta = 1.0, 0.5

z = np.log(ref)
for buoc in range(2000):
    pi = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    diem_tru_phi = r - beta * np.log(pi / ref)
    z += eta * pi * (diem_tru_phi - pi @ diem_tru_phi)

dich = ref * np.exp(r / beta)
print("huấn luyện:", pi.round(3))
print("công thức: ", (dich / dich.sum()).round(3))
print("điểm sau khi trừ phí:", diem_tru_phi.round(3), " V =", (beta * np.log(dich.sum())).round(3))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Phạt KL sửa được reward model sai."** Nó chỉ giảm thiệt hại ở những câu bản gốc hiếm khi viết. Nếu reward model chấm nhầm một câu mà bản gốc hay viết thì phạt KL chỉ giúp được ít.
    - **"KL càng nhỏ càng tốt."** KL bằng 0 là chưa học gì. Cần một mức vừa đủ, và mức đó tùy reward model đáng tin tới đâu.
    - **"Phải lấy đạo hàm cả phần $\log\pi$ trong khoản phạt."** Không cần. Coi $\tilde r$ là một con số thì trung bình vẫn đúng, vì phần còn lại có trung bình bằng 0.

## 9. Bài tập

1. **(Cơ bản)** Trên ba đáp án, tính mô hình tốt nhất và giá trị $V$ khi $\beta=2$.

    ??? success "Lời giải"
        Trọng số: $0.5$, $0.3e^{0.5}=0.495$, $0.2$. Tổng: $1.195$. Xác suất: $(0.419,\ 0.414,\ 0.167)$.

        $V=2\ln1.195=0.356$. Nằm giữa $0.322$ của $\beta=5$ và $0.416$ của $\beta=1$.

2. **(Cơ bản)** Mô hình đang ở $(0.3,\ 0.6,\ 0.1)$, $\beta=1$. Tính $\tilde r$ của ba đáp án và trung bình của chúng. Đáp án nào sẽ bị đẩy xuống?

    ??? success "Lời giải"
        Sydney: $0-\ln\frac{0.3}{0.5}=0.511$. Canberra: $1-\ln\frac{0.6}{0.3}=0.307$. Melbourne: $0-\ln\frac{0.1}{0.2}=0.693$.

        Trung bình: $0.3\times0.511+0.6\times0.307+0.1\times0.693=0.407$.

        Chỉ Canberra dưới trung bình, nên logit của nó bị đẩy xuống. Đúng thôi: đích của nó là $0.538$, mà nó đang ở $0.6$.

3. **(Trung bình)** Ba câu hỏi, bản gốc trả lời đúng với xác suất $0.9$, $0.5$ và $0.1$. Câu đúng được 1 điểm, $\beta=1$. Tính mức lợi nhiều nhất $V-\mathbb E_{\pi_{\text{ref}}}[r]$ cho từng câu hỏi. RL giúp nhiều nhất ở câu nào?

    ??? success "Lời giải"
        $V=\ln\big((1-p)+p\,e\big)$:

        | $p$ | $V$ | Lợi thêm |
        |---:|---:|---:|
        | 0.9 | 0.935 | 0.035 |
        | 0.5 | 0.620 | 0.120 |
        | 0.1 | 0.159 | 0.059 |

        Câu làm đúng một nửa số lần. Câu quá dễ thì không còn gì để tăng, câu quá khó thì phải đi rất xa bản gốc mới tăng được.

4. **(Khó)** Khi $\beta$ lớn, chứng minh $V(\beta)\approx\mathbb E_{\pi_{\text{ref}}}[r]+\frac1{2\beta}\mathrm{Var}_{\pi_{\text{ref}}}(r)$. Kiểm tra với ba đáp án và $\beta=5$. Công thức này nói gì về những câu hỏi mà mọi câu trả lời đều có điểm như nhau?

    ??? success "Lời giải"
        Đặt $\eta=1/\beta$ và $\Lambda(\eta)=\log\mathbb E_{\pi_{\text{ref}}}[e^{\eta r}]$, vậy $V=\Lambda(\eta)/\eta$. Theo chứng minh của Định lý D3.3, $\Lambda'(\eta)=\mathbb E_{\pi_\eta}[r]$ và $\Lambda''(\eta)=\mathrm{Var}_{\pi_\eta}(r)$. Tại $\eta=0$ thì $\pi_\eta=\pi_{\text{ref}}$. Khai triển Taylor:

        $$
        \Lambda(\eta)\approx\eta\,\mathbb E_{\pi_{\text{ref}}}[r]+\frac{\eta^2}2\mathrm{Var}_{\pi_{\text{ref}}}(r) .
        $$

        Chia cho $\eta$ được điều cần chứng minh. Với $\beta=5$: $0.3+\frac{0.21}{10}=0.321$, so với giá trị đúng $0.322$.

        Mọi câu trả lời có cùng điểm thì phương sai bằng 0, và RL không lợi được gì, phạt nặng hay nhẹ cũng vậy. Có chênh lệch thì mới có cái để học.
