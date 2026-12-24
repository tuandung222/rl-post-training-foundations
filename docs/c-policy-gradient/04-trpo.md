# C4. Bước dài bao nhiêu thì an toàn

!!! abstract "Học xong bài này"
    - Hiểu vì sao trong RL, một bước quá dài nguy hiểm hơn hẳn so với trong SFT.
    - Biết vì sao learning rate không cho biết mô hình thay đổi nhiều hay ít, còn KL thì có.
    - Tính được bước tốt nhất trong một giới hạn KL cho trước. Đó là natural gradient, và là lõi của TRPO.

    **Cần biết trước:** mục 6 của [bài A2](../a-on-toan/02-softmax-log.md) (ma trận Fisher), [bài A4](../a-on-toan/04-kl.md) (KL) và [bài C2](02-baseline-critic.md). Mục 6 cần thêm [bài A5](../a-on-toan/05-toi-uu-rang-buoc.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai. Bài này nhiều toán nhất phần C. Nếu thấy nặng thì sang [C5](05-ppo.md) trước, rồi quay lại sau.

!!! predict "Dự đoán trước khi đọc"
    1. Mô hình có hai lựa chọn. Tăng logit của lựa chọn thứ nhất thêm 1, một lần khi xác suất của nó đang là $0.5$, một lần khi đang là $0.99$. Lần nào mô hình thay đổi nhiều hơn?
    2. SFT lỡ đi một bước quá dài. RL cũng vậy. Bên nào dễ cứu hơn?

## 1. Đi quá tay một lần

Lấy lại thang 10 và 11 ở bài C2, không trừ baseline. Giả sử batch đầu chỉ có một câu trả lời, và nó là Sydney, được 10 điểm. Với learning rate bằng 1, logit thay đổi

$$
10\times(0.5,\ -0.3,\ -0.2)=(5,\ -3,\ -2) .
$$

| | Sydney | Canberra | Melbourne |
|---|---:|---:|---:|
| Trước | 0.5 | 0.3 | 0.2 |
| Sau một bước | 0.9994 | 0.0002 | 0.0004 |

Từ giờ, trung bình phải hỏi khoảng 5000 lần mới gặp lại Canberra một lần.

Nếu đây là SFT thì chưa có gì nghiêm trọng. Batch sau vẫn có câu mẫu "Canberra", vì dữ liệu nằm sẵn trên đĩa. Mô hình càng sai thì đạo hàm càng mạnh, và nó được kéo về.

RL thì khác: batch sau do **chính mô hình vừa hỏng** sinh ra. Nó chỉ toàn Sydney. Đáp án câu dự đoán thứ hai: **SFT dễ cứu hơn nhiều**.

Baseline làm chuyện này ít xảy ra, nhưng không loại trừ được. Ta cần một giới hạn cho mỗi bước. Vấn đề là: giới hạn **cái gì**?

## 2. Cùng một bước, thay đổi khác nhau

Cách nghĩ đầu tiên: giới hạn learning rate, tức là giới hạn tham số được đổi bao nhiêu. Thử với một mô hình chỉ có hai lựa chọn. Khi đó xác suất của lựa chọn thứ nhất là $\frac{e^z}{1+e^z}$, với $z$ là hiệu của hai logit. Tăng $z$ thêm 1:

| Xác suất trước | Xác suất sau | Thay đổi |
|---:|---:|---:|
| 0.5 | 0.731 | $+0.231$ |
| 0.99 | 0.996 | $+0.006$ |

![Cùng một bước trên logit, ở hai chỗ khác nhau của đường cong](../assets/c4-buoc-logit.svg)

*Hai đoạn cam cùng dài 1 đơn vị theo chiều ngang. Chiều dọc thì khác hẳn.*

Đáp án câu dự đoán đầu: **ở 0.5**, thay đổi gấp hơn 35 lần.

Xa hơn logit một bước nữa là tham số của mạng, và ở đó càng khó đoán. Giả sử $z=w\,x$, với $w$ là tham số và $x$ là đầu vào. Cùng tăng $w$ thêm $0.1$: khi $x=1$ thì logit tăng $0.1$, khi $x=10$ thì logit tăng 1.

Vậy cùng một learning rate có thể gần như không đổi gì, hoặc đổi rất nhiều, tùy chỗ mô hình đang đứng và tùy câu hỏi. Thay vì đo tham số đổi bao nhiêu, ta nên đo **policy** đổi bao nhiêu. Bài A4 đã có dụng cụ cho việc đó: KL.

## 3. Với bước ngắn, KL là một parabol

Đo KL giữa policy cũ và policy mới cho các bước khác nhau, xuất phát từ $\pi=0.5$:

| Bước trên logit $d$ | 0.1 | 0.5 | 1 | 2 |
|---|---:|---:|---:|---:|
| $\mathrm{KL}(\pi_{\text{cũ}}\,\|\,\pi_{\text{mới}})$ | 0.00125 | 0.0309 | 0.120 | 0.434 |
| $\frac12\times0.25\times d^2$ | 0.00125 | 0.0313 | 0.125 | 0.500 |

Hai dòng gần như trùng nhau khi $d$ nhỏ. Số $0.25$ từ đâu ra? Đó là $\pi(1-\pi)$ tại $\pi=0.5$. Bài A2 đã gọi tên nó: **ma trận Fisher**, ở đây chỉ có một ô.

Tại $\pi=0.99$, Fisher là $0.99\times0.01=0.0099$, nhỏ hơn 25 lần. Cùng một bước trên logit thì KL cũng nhỏ hơn cỡ đó. Đây là lý do bảng ở mục 2 chênh nhau như vậy.

Vì sao là parabol? KL bằng 0 khi không đi đâu cả, và không bao giờ âm. Vậy $d=0$ là đáy, độ dốc ở đó bằng 0. Phần đầu tiên còn lại trong khai triển Taylor là phần bậc hai.

!!! theorem "Định lý C4.1 (Fisher là độ cong của KL)"
    Cho policy $\pi_\theta$ trên hữu hạn lựa chọn, mọi xác suất đều dương và có đạo hàm liên tục tới cấp ba theo $\theta$. Đặt $F(\theta)=\mathbb E_{a\sim\pi_\theta}\big[\nabla\log\pi_\theta(a)\,\nabla\log\pi_\theta(a)^\top\big]$. Khi $d$ nhỏ:

    $$
    \mathrm{KL}(\pi_\theta\,\|\,\pi_{\theta+d})=\underbrace{\tfrac12\,d^\top F(\theta)\,d}_{\text{một parabol}}+\text{phần dư cỡ }\|d\|^3 .
    $$

??? proof "Chứng minh"
    Đặt $f(d)=\mathrm{KL}(\pi_\theta\,\|\,\pi_{\theta+d})=\sum_a\pi_\theta(a)\big[\log\pi_\theta(a)-\log\pi_{\theta+d}(a)\big]$. Khai triển Taylor quanh $d=0$, cần ba thứ.

    **Giá trị:** $f(0)=0$.

    **Đạo hàm bậc nhất:** $\nabla f(0)=-\sum_a\pi_\theta(a)\nabla\log\pi_\theta(a)=0$, theo Định lý A2.2.

    **Đạo hàm bậc hai:** $\nabla^2f(0)=-\mathbb E[\nabla^2\log\pi_\theta(a)]$. Lấy đạo hàm của $\nabla\log\pi=\frac{\nabla\pi}\pi$ thêm một lần:

    $$
    \nabla^2\log\pi=\frac{\nabla^2\pi}\pi-\nabla\log\pi\,\nabla\log\pi^\top .
    $$

    Trung bình của số hạng đầu là $\sum_a\nabla^2\pi_\theta(a)=\nabla^2\sum_a\pi_\theta(a)=\nabla^21=0$. Vậy $\nabla^2f(0)=\mathbb E[\nabla\log\pi\,\nabla\log\pi^\top]=F(\theta)$. $\blacksquare$

## 4. Đi xa nhất trong giới hạn

Giờ đặt bài toán cho đúng. Cho phép KL tối đa là $\delta$ (trong bài này $\delta$ là giới hạn KL, không phải TD error). Trong giới hạn đó, đi hướng nào và đi bao xa để điểm tăng nhiều nhất?

Với bước ngắn, điểm tăng gần bằng $g^\top d$, trong đó $g=\nabla J$. KL gần bằng $\frac12d^\top Fd$. Vậy ta giải:

$$
\max_d\;\underbrace{g^\top d}_{\text{điểm tăng thêm}}\quad\text{với}\quad\underbrace{\tfrac12\,d^\top F\,d}_{\text{policy đổi bao nhiêu}}\le\delta .
$$

**Trường hợp một tham số.** Giới hạn là $\frac12Fd^2\le\delta$, nên bước dài nhất là $d=\sqrt{2\delta/F}$. Với $\delta=0.01$:

| $\pi$ | Fisher $\pi(1-\pi)$ | Bước dài nhất trên logit |
|---:|---:|---:|
| 0.5 | 0.25 | 0.28 |
| 0.9 | 0.09 | 0.47 |
| 0.99 | 0.0099 | 1.42 |

Chỗ nào policy nhạy thì bước ngắn, chỗ nào ít nhạy thì bước dài.

**Trường hợp nhiều tham số.** Không chỉ độ dài mà **hướng** cũng đổi:

!!! theorem "Định lý C4.2 (bước tốt nhất trong giới hạn KL)"
    Cho $F$ là ma trận đối xứng với $v^\top Fv\ge0$ với mọi $v$, $\delta>0$ và $g\ne0$. Giả sử có $h$ thỏa $Fh=g$. Khi $F$ khả nghịch thì $h=F^{-1}g$. Trong mọi $d$ thỏa $\frac12d^\top Fd\le\delta$, $g^\top d$ lớn nhất tại

    $$
    d^*=\underbrace{\sqrt{\frac{2\delta}{g^\top h}}}_{\text{đi bao xa}}\;\underbrace{h}_{\text{hướng nào}} .
    $$

??? proof "Chứng minh"
    **Một bất đẳng thức.** Với mọi $u,v$ và mọi số $x$, ta có $(u+xv)^\top F(u+xv)\ge0$. Đây là một tam thức bậc hai theo $x$ không bao giờ âm, nên

    $$
    (u^\top Fv)^2\le(u^\top Fu)\,(v^\top Fv) .
    $$

    Đây là bất đẳng thức Cauchy-Schwarz, với $F$ đóng vai trò của tích vô hướng.

    **Mẫu số khác 0.** Vì $Fh=g$ nên $g^\top h=h^\top Fh\ge0$. Nếu nó bằng 0 thì bất đẳng thức trên cho $u^\top Fh=0$ với mọi $u$, tức $g=Fh=0$, trái giả thiết.

    **Chặn trên.** Với mọi $d$ trong giới hạn:

    $$
    g^\top d=h^\top Fd\le\sqrt{h^\top Fh}\,\sqrt{d^\top Fd}\le\sqrt{g^\top h}\,\sqrt{2\delta} .
    $$

    **Đạt được.** Thay $d^*$ vào: $g^\top d^*=\sqrt{2\delta\,g^\top h}$, đúng bằng chặn trên, và ${d^*}^\top Fd^*=\frac{2\delta}{g^\top h}\,h^\top Fh=2\delta$. $\blacksquare$

Hướng $F^{-1}g$ gọi là **natural gradient**. Nó là đạo hàm thường, sau khi được chỉnh lại theo độ nhạy của policy.

**Thử với ba đáp án.** Ma trận $F$ ở bài A2 là

$$
F=\begin{pmatrix}0.25&-0.15&-0.10\\-0.15&0.21&-0.06\\-0.10&-0.06&0.16\end{pmatrix},\qquad g=\begin{pmatrix}-0.15\\0.21\\-0.06\end{pmatrix} .
$$

Cột thứ hai của $F$ chính là $g$. Vậy $F\,(0,1,0)^\top=g$, và hướng cần tìm là $(0,\ 1,\ 0)$: **chỉ đẩy mỗi logit của Canberra**. (Ở đây $F$ không khả nghịch, vì cộng cùng một số vào ba logit thì xác suất không đổi. Định lý chỉ cần một vector $h$ thỏa $Fh=g$, và ta vừa có nó.)

Với $\delta=0.01$, đi bao xa? Hướng này có $d^\top Fd=0.21\,s^2$ khi đi một đoạn $s$. Vậy $s=\sqrt{0.02/0.21}=0.309$. Policy mới là $(0.451,\ 0.368,\ 0.180)$. Tính KL thật thì được $0.0104$, hơi vượt giới hạn $0.01$, vì parabol chỉ là gần đúng.

**TRPO** (*trust region policy optimization*) làm đúng các bước trên, rồi thêm một bước kiểm tra:

1. Tính $g$ từ mẫu, và tìm hướng $F^{-1}g$.
2. Lấy độ dài theo Định lý C4.2.
3. Thử đi. Đo KL thật, lấy trung bình trên các câu hỏi trong batch, và ước tính điểm của policy mới từ chính batch đó. Nếu KL vượt $\delta$, hoặc điểm ước tính không tăng, thì rút ngắn bước và thử lại.

Ở ví dụ trên, rút $s$ xuống $0.302$ thì KL còn $0.0099$, đạt yêu cầu.

## 5. Dùng ngay: KL là đồng hồ đo khi huấn luyện

Mô hình hàng tỉ tham số thì ma trận $F$ có hàng tỉ nhân hàng tỉ ô, không lưu nổi. TRPO tránh việc đó bằng cách chỉ tính tích của $F$ với từng vector, qua một thuật toán lặp (conjugate gradient). Cách này chạy được, nhưng phức tạp, và theo nhóm tác giả PPO thì khó ghép với các kỹ thuật quen dùng như dropout hay dùng chung tham số giữa actor và critic.

Vì vậy trong post-training LLM, bạn hiếm khi gặp TRPO. Nhưng câu hỏi của nó thì gặp hằng ngày: *sau bước này, policy đã đổi bao nhiêu?*

- **Theo dõi KL.** Nhiều bản cài đặt PPO và GRPO ghi lại KL ước lượng giữa policy trước và sau khi cập nhật. KL tăng vọt là dấu hiệu bước quá dài, thường thấy được trước khi điểm rơi.
- **Dừng sớm.** Một số bản cài đặt đặt sẵn một ngưỡng KL, vượt thì ngừng cập nhật trên batch này và sinh mẫu mới.
- **Clip.** PPO thay cả bộ máy trên bằng một phép cắt trong loss. Bài C5 nói về nó.

Đừng nhầm với KL ở bài A5. Ở đó, KL so với **bản gốc**, để cả quá trình huấn luyện không đi quá xa. Ở đây, KL so với **policy ngay trước đó**, để từng bước không quá dài. Chiều cũng khác: ở đây trung bình lấy theo policy cũ, còn ở bài A5 lấy theo policy đang học. Huấn luyện LLM thường cần cả hai.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Trong RL, mô hình hỏng thì dữ liệu cũng hỏng theo, nên phải giới hạn từng bước.
    2. Đo bước bằng KL giữa policy cũ và mới, không đo bằng tham số. Với bước ngắn, KL là một parabol có độ cong là ma trận Fisher.
    3. Bước tốt nhất trong giới hạn KL đi theo $F^{-1}g$. TRPO làm việc này, PPO tìm cách đơn giản hơn.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là C5: PPO.

---

## 6. Natural gradient gặp lại nghiệm có phạt KL

*Nối bài này với bài A5 và D3.*

Ở ví dụ ba đáp án, natural gradient là $(0,\ 1,\ 0)$, trùng với bảng điểm. Có phải ngẫu nhiên?

!!! theorem "Mệnh đề C4.3 (natural gradient trên logit)"
    Với softmax trên logit và bảng điểm $r$, đặt $J=\sum_a\pi_ar_a$ và $F=\operatorname{diag}(\pi)-\pi\pi^\top$. Khi đó $F\,r=\nabla_zJ$. Vì vậy, một bước natural gradient với learning rate $\eta$ là $z\leftarrow z+\eta\,r$, và policy mới là

    $$
    \pi_{\text{mới}}(a)\;\propto\;\pi_{\text{cũ}}(a)\,e^{\eta\,r_a} .
    $$

    Đây cũng là nghiệm của bài toán có phạt KL ở bài A5, với bản gốc là $\pi_{\text{cũ}}$ và mức phạt $\beta=1/\eta$.

??? proof "Chứng minh"
    Thành phần thứ $a$ của $F\,r$ là $\pi_ar_a-\pi_a\sum_b\pi_br_b=\pi_a(r_a-J)$, đúng Mệnh đề 0.1.

    Vậy $d=\eta\,r$ thỏa $Fd=\eta\,\nabla_zJ$. Cộng vào logit thì trọng số $e^{z_a}$ được nhân với $e^{\eta r_a}$, rồi chia cho tổng. So với Định lý A5.1, đó là $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$ với $\pi_{\text{ref}}=\pi_{\text{cũ}}$ và $\beta=1/\eta$. $\blacksquare$

Khoản phạt ở bài A5 dùng chiều KL ngược với mục 3. Với bước ngắn thì hai chiều gần bằng nhau (bài tập 4), nên không có gì mâu thuẫn.

Đạo hàm thường là $\pi_a(r_a-J)$, có thừa số $\pi_a$. Bài 0 đã cho thấy hậu quả: đáp án đúng mà hiếm thì được đẩy rất yếu. Natural gradient bỏ đi đúng thừa số đó. So số bước để Canberra vượt $0.5$, cùng $\eta=1$:

| Xác suất đúng ban đầu | Đạo hàm thường (bài 0) | Natural gradient |
|---:|---:|---:|
| 0.3 | 3 | 1 |
| 0.1 | 9 | 3 |
| 0.01 | 69 | 5 |
| 0.001 | 627 | 7 |

Khác biệt rất lớn, nhưng cần đọc cho đúng:

- **Phần lớn là do độ dài bước.** Cùng $\eta$ không có nghĩa là policy đổi như nhau. Nếu chỉnh để mỗi bước của cả hai cách đều có KL bằng $0.01$, thì ở mọi dòng hai cách chỉ hơn kém nhau nhiều nhất vài bước. Khi đáp án đúng còn hiếm, đạo hàm thường đi những bước quá ngắn mà không ai hay.
- **Bảng giả sử ta biết điểm của cả ba đáp án.** Khi học từ mẫu, đáp án có xác suất $0.001$ hiếm khi được sinh ra. Không cách cập nhật nào thay được cho việc chưa từng nhìn thấy nó.

## 7. Tự chạy thử

Đoạn code tính bước natural gradient cho ba đáp án với một giới hạn KL, rồi so KL thật với giới hạn. Thử `delta = 0.1` và xem phép gần đúng bằng parabol còn tốt không.

```python
import numpy as np

pi = np.array([0.5, 0.3, 0.2])
r = np.array([0.0, 1.0, 0.0])
delta = 0.01

F = np.diag(pi) - np.outer(pi, pi)
g = pi * (r - pi @ r)
huong = np.linalg.pinv(F) @ g  # F không khả nghịch, nên dùng giả nghịch đảo
do_dai = np.sqrt(2 * delta / (g @ huong))

moi = pi * np.exp(do_dai * huong)
moi = moi / moi.sum()
print("hướng:", huong.round(3), "độ dài:", do_dai.round(3))
print("policy mới:", moi.round(3))
print("KL thật:", (pi * np.log(pi / moi)).sum().round(5), "giới hạn:", delta)
```

Hướng in ra là $(-0.333,\ 0.667,\ -0.333)$, không phải $(0,\ 1,\ 0)$. Hai hướng này chỉ lệch nhau cùng một số ở cả ba logit, nên cho cùng một policy.

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Learning rate nhỏ thì bước nào cũng an toàn."** Learning rate đo tham số, không đo policy. Cùng một learning rate, hai chỗ khác nhau có thể cho hai mức thay đổi rất khác nhau.
    - **"Natural gradient luôn học nhanh hơn."** Nó đi xa hơn trong cùng một giới hạn KL. Nó không tạo thêm thông tin, và ước lượng $F$ từ ít mẫu cũng có sai số.
    - **"KL ở TRPO và KL ở DPO, RLHF là một."** Khác mốc so sánh: một bên là policy ngay trước đó, một bên là bản gốc. Chiều của KL cũng ngược nhau.

## 9. Bài tập

1. **(Cơ bản)** Hai lựa chọn, $\pi=0.9$. Tính Fisher, rồi ước lượng KL khi tăng logit thêm $0.5$. So với KL thật.

    ??? success "Lời giải"
        Fisher: $0.9\times0.1=0.09$. Ước lượng: $\frac12\times0.09\times0.25=0.01125$.

        Xác suất mới: $0.937$. KL thật: $0.9\ln\frac{0.9}{0.9369}+0.1\ln\frac{0.1}{0.0631}=0.0099$. Gần đúng.

2. **(Cơ bản)** Hai lựa chọn, câu tốt đang có $\pi=0.2$. Giới hạn KL là $0.02$. Được tăng logit tối đa bao nhiêu theo phép gần đúng? Xác suất mới là bao nhiêu?

    ??? success "Lời giải"
        Fisher: $0.16$. Bước: $\sqrt{2\times0.02/0.16}=0.5$.

        Tỉ số hai xác suất trước là $0.25$, sau là $0.25\,e^{0.5}=0.412$, nên xác suất mới là $\frac{0.412}{1.412}=0.292$. KL thật là $0.022$, vượt nhẹ giới hạn, nên TRPO sẽ rút ngắn bước một chút.

3. **(Trung bình)** Logit là $z=w\,x$, với $x$ cố định. Tính Fisher theo $w$, rồi tính một bước natural gradient $\Delta w=F^{-1}g$. Logit thay đổi bao nhiêu, và nó có phụ thuộc $x$ không? So với đạo hàm thường.

    ??? success "Lời giải"
        Gọi $g_z$ và $F_z$ là đạo hàm và Fisher theo logit. Theo quy tắc đạo hàm hàm hợp, $g_w=x\,g_z$ và $F_w=x^2F_z$.

        Natural gradient: $\Delta w=\frac{x\,g_z}{x^2F_z}=\frac{g_z}{x\,F_z}$, nên $\Delta z=x\,\Delta w=\frac{g_z}{F_z}$. **Không** phụ thuộc $x$.

        Đạo hàm thường: $\Delta z=x\cdot x\,g_z=x^2g_z$. Khi $x=10$ thì logit đổi gấp 100 lần so với khi $x=1$. Với bước đủ ngắn, điều này đúng cho mọi cách đặt tham số, không riêng gì phép nhân: natural gradient cho cùng một thay đổi của policy.

4. **(Khó)** Bài A4 cho thấy hai chiều của KL rất khác nhau. Chứng minh rằng với bước ngắn thì không: $\mathrm{KL}(\pi_{\theta+d}\,\|\,\pi_\theta)$ cũng bằng $\frac12d^\top Fd$ cộng phần dư cỡ $\|d\|^3$. Kiểm tra bằng số với $\pi=0.5$, bước $0.1$ và bước $1$.

    ??? success "Lời giải"
        Áp dụng Định lý C4.1 với điểm xuất phát $\theta'=\theta+d$ và bước $-d$: KL bằng $\frac12d^\top F(\theta+d)\,d$ cộng phần dư cỡ $\|d\|^3$. Mà $F(\theta+d)$ chỉ khác $F(\theta)$ một lượng cỡ $\|d\|$, nên thay vào chỉ sinh thêm sai lệch cỡ $\|d\|^3$.

        Bằng số, bước $0.1$: hai chiều là $0.00125$ và $0.00125$. Bước $1$: $0.120$ và $0.111$. Chiều của KL chỉ quan trọng khi hai policy đã xa nhau.
