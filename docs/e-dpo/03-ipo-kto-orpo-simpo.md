# E3. IPO, KTO, ORPO, SimPO

!!! abstract "Học xong bài này"
    - Gặp một loss mới trong họ DPO thì biết hỏi ba câu, và tự xếp nó vào khung.
    - Tính tay được năm loss trên cùng một cặp câu, thấy chúng có thể đánh giá trái ngược nhau.
    - Chọn được loss theo loại dữ liệu và bộ nhớ đang có.

    **Cần biết trước:** [bài E1](01-dpo.md) và [bài E2](02-gradient-dpo.md).

    **Cách đọc:** mục 1 đến 6 là phần chính. Mục 7 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Trong dữ liệu, Canberra thắng Sydney 10 trên 10 lần. Với DPO, tăng mức phạt $\beta$ thật lớn có giữ được mô hình khỏi dồn hết vào Canberra không?
    2. Bạn chỉ có nút "thích" và "không thích" dưới mỗi câu trả lời, không có cặp nào. Có dùng được họ loss này không?

## 1. Ba câu hỏi cho mọi loss

Sau DPO có rất nhiều loss gần giống nó, mỗi loss một tên viết tắt. Học thuộc từng công thức thì rất nhanh quên. Thay vào đó, hãy hỏi ba câu:

1. **Đo cái gì?** Mỗi câu trả lời được quy ra một con số, tính từ log xác suất. Con số nào?
2. **Phạt bằng hàm nào?** Từ con số đó, loss được tính ra sao, và khi nào nó thôi đẩy?
3. **Có cần bản gốc không?**

Với DPO: đo $\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$, phạt bằng $-\log\sigma$ của hiệu, và cần bản gốc. Mỗi biến thể dưới đây đổi một hoặc hai câu trả lời, để chữa một điều cụ thể.

Ta dùng lại cặp câu của bài E1, thêm số token:

| | Được chọn $y^+$ | Bị loại $y^-$ |
|---|---:|---:|
| Số token | 10 | 20 |
| $\log\pi_\theta(y)$ | $-12$ | $-20$ |
| $\log\pi_{\text{ref}}(y)$ | $-13$ | $-18$ |
| $\Delta=\log\frac{\pi_\theta(y)}{\pi_{\text{ref}}(y)}$ | $+1$ | $-2$ |
| $\log\pi_\theta$ trung bình mỗi token | $-1.2$ | $-1.0$ |

Để ý hai dòng cuối. So với bản gốc thì câu được chọn đang đi lên, câu bị loại đang đi xuống. Nhưng tính theo từng token, câu bị loại vẫn dễ xuất hiện hơn. Loss nhìn vào dòng nào thì đánh giá cặp này theo dòng đó, nên hai loss có thể kết luận ngược nhau.

## 2. IPO: đặt đích hữu hạn

**Điều cần chữa.** Giả sử chỉ có hai đáp án, bản gốc $(0.7,\ 0.3)$ cho Sydney và Canberra, và Canberra thắng **mọi** lần so. Theo bài D2, hiệu điểm là log của tỉ số thắng thua. Ở đây tỉ số đó là $10:0$, nên hiệu điểm là vô hạn. DPO đuổi theo cái đích vô hạn này (mỗi đáp án một logit riêng, learning rate $0.5$):

| Số bước DPO | 0 | 10 | 100 | 1000 |
|---|---:|---:|---:|---:|
| Canberra, $\beta=1$ | 0.3 | 0.805 | 0.977 | 0.998 |
| Canberra, $\beta=0.5$ | 0.3 | 0.745 | 0.996 | 1.000 |

Đáp án câu dự đoán đầu: **không giữ được**. $\beta$ lớn tới đâu cũng thua một hiệu điểm vô hạn. $\beta$ nhỏ thì lúc đầu đẩy yếu hơn, nhưng lực đẩy tắt chậm hơn, nên về sau lại đi xa hơn. Vì vậy $\beta$ lớn vẫn có ích nếu dừng sớm (bài E2). Nó chỉ không đổi được nơi mô hình sẽ tới nếu cứ chạy mãi.

Mà trong dữ liệu thật, phần lớn các cặp chỉ được so **một lần**, và cặp nào như vậy cũng là "thắng mọi lần".

**Cách chữa.** IPO (*Identity Preference Optimization*, Azar và cộng sự, 2023) bỏ sigmoid, đặt luôn một đích cho hiệu:

$$
\text{loss}_{\text{IPO}}=\Big(\underbrace{\Delta^+-\Delta^-}_{\text{hiệu log tỉ số}}-\underbrace{\frac1{2\tau}}_{\text{đích}}\Big)^2 .
$$

$\tau$ giữ vai trò mức phạt: $\tau$ lớn thì đích gần. Ở ví dụ trên, $\tau=0.5$ cho đích bằng 1, và Canberra dừng ở $\sigma\big(\ln\frac{0.3}{0.7}+1\big)=0.538$. Vượt quá đích thì loss tăng trở lại và mô hình bị kéo về. Với dữ liệu thắng mọi lần, DPO không bao giờ bị kéo về như vậy.

Với cặp câu ở mục 1, lấy $\tau=0.1$, đích là 5. Hiệu hiện tại là 3, nên loss là $(3-5)^2=4$.

!!! theorem "Mệnh đề E3.1 (đích của DPO và IPO khi có hai câu)"
    Chỉ có hai câu trả lời, câu thứ nhất thắng với tỉ lệ $p\in(0,1]$. Gọi $h=\Delta_1-\Delta_2$. Loss trung bình trên dữ liệu:

    - **DPO** nhỏ nhất ở $h=\frac1\beta\ln\frac p{1-p}$ khi $p<1$. Khi $p=1$ thì không có chỗ nhỏ nhất: loss giảm mãi về 0 khi $h\to\infty$, với mọi $\beta$.
    - **IPO** nhỏ nhất ở $h=\frac{2p-1}{2\tau}$, hữu hạn với mọi $p$.

??? proof "Chứng minh"
    **DPO.** Loss trung bình là $-p\log\sigma(\beta h)-(1-p)\log\sigma(-\beta h)$. Đạo hàm theo $h$ là $-\beta\big(p-\sigma(\beta h)\big)$. Bằng 0 khi $\sigma(\beta h)=p$, tức $\beta h=\ln\frac p{1-p}$. Khi $p=1$ thì đạo hàm luôn âm.

    **IPO.** Đặt $a=\frac1{2\tau}$. Khi câu thứ nhất thắng, loss là $(h-a)^2$. Khi nó thua, hiệu đổi dấu, loss là $(-h-a)^2=(h+a)^2$. Đạo hàm của $p(h-a)^2+(1-p)(h+a)^2$ là $2h-2(2p-1)a$, bằng 0 khi $h=(2p-1)a$. $\blacksquare$

| Tỉ lệ thắng $p$ | 0.5 | 0.6 | 0.8 | 0.9 | 0.99 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| $\beta h$ ở đích của DPO | 0 | 0.41 | 1.39 | 2.20 | 4.60 | $\infty$ |
| $2\tau h$ ở đích của IPO | 0 | 0.2 | 0.6 | 0.8 | 0.98 | 1 |

## 3. KTO: không cần cặp

**Điều cần chữa.** Dữ liệu có sẵn nhiều nhất thường là nút thích và không thích. Mỗi câu trả lời có một nhãn, không có câu nào để so cùng.

**Cách chữa.** KTO (*Kahneman-Tversky Optimization*, Ethayarajh và cộng sự, 2024) không so hai câu với nhau, mà so từng câu với một **mức chung** $z_0$. Với điểm ngầm $\beta\Delta$:

$$
\text{loss}_{\text{KTO}}=\begin{cases}1-\sigma\big(\beta(\Delta-z_0)\big)&\text{câu được thích},\\1-\sigma\big(\beta(z_0-\Delta)\big)&\text{câu không được thích}.\end{cases}
$$

Mức $z_0$ là $\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})$, tức trung bình của $\Delta$ khi chính mô hình viết câu trả lời. Đọc thành lời: câu được thích phải hơn mức trung bình của mô hình, câu không được thích phải kém mức đó. Khi tính, họ ước lượng $z_0$ từ vài câu trong batch, và không lấy đạo hàm qua nó.

Với cặp ở mục 1, $\beta=0.1$ và giả sử $z_0=0$: câu được thích có loss $1-\sigma(0.1)=0.475$, câu kia có $1-\sigma(0.2)=0.450$. Tổng hai câu là $0.925$.

Đáp án câu dự đoán thứ hai: **có, dùng KTO**. Nếu số câu được thích và không được thích chênh nhau nhiều, bài báo khuyên nhân trọng số để hai bên gần bằng nhau.

KTO còn khác DPO ở chỗ khi nào thì thôi đẩy. DPO đẩy mạnh nhất khi mô hình sai nhiều nhất. KTO đẩy mạnh nhất khi câu ở **gần mức trung bình**, và gần như bỏ qua câu nào quá xa về cả hai phía:

| Câu được chọn hơn mức so sánh bao nhiêu ($x$) | $-6$ | $-2$ | 0 | 2 | 6 |
|---|---:|---:|---:|---:|---:|
| Lực đẩy của DPO: $1-\sigma(x)$ | 0.998 | 0.881 | 0.5 | 0.119 | 0.002 |
| Lực đẩy của KTO: $\sigma(x)\big(1-\sigma(x)\big)$ | 0.002 | 0.105 | 0.25 | 0.105 | 0.002 |

![Lực đẩy của DPO, KTO và IPO](../assets/e3-luc-day.svg)

*Trục ngang: câu được chọn đang hơn bao nhiêu. Với IPO, vẽ cho đích bằng 2: qua khỏi đích thì lực đẩy đổi dấu.*

Bỏ qua câu quá xa có lợi khi nhãn bị bấm nhầm, và có hại khi câu đó đúng là câu khó cần học.

## 4. SimPO: bỏ bản gốc, tính theo từng token

**Điều cần chữa.** Có hai điều. Phải chạy thêm bản gốc trên toàn bộ dữ liệu. Và log xác suất của cả câu phụ thuộc độ dài: câu dài hầu như luôn có tổng thấp hơn.

**Cách chữa.** SimPO (*Simple Preference Optimization*, Meng và cộng sự, 2024) đo bằng log xác suất **trung bình mỗi token**, không chia cho bản gốc, và đòi câu được chọn hơn một khoảng $\gamma$:

$$
\text{loss}_{\text{SimPO}}=-\log\sigma\Big(\underbrace{\frac\beta{|y^+|}\log\pi_\theta(y^+)}_{\text{trung bình mỗi token}}-\frac\beta{|y^-|}\log\pi_\theta(y^-)-\underbrace{\gamma}_{\text{khoảng cách tối thiểu}}\Big) .
$$

Đừng nhầm $\beta$ ở đây với mức phạt KL so với bản gốc, vì loss không còn bản gốc. Nó quyết định cả độ dốc lẫn khoảng cách cần đạt: phần trong sigmoid chỉ dương khi câu được chọn hơn ít nhất $\frac\gamma\beta$ mỗi token. Bài báo gợi ý $\beta$ từ $2$ tới $2.5$ và $\gamma$ từ $0.5$ tới $1.5$.

Với cặp ở mục 1, $\beta=2$, $\gamma=1$: phần trong sigmoid là $-2.4+2.0-1=-1.4$, loss là $1.620$. SimPO thấy cặp này đang **sai** hướng, vì tính theo từng token thì câu bị loại vẫn dễ xuất hiện hơn. DPO nhìn cùng cặp đó và cho loss $0.554$, thấp hơn mức xuất phát $0.693$: đang đi đúng hướng.

Không có bản gốc thì cái gì giữ mô hình lại? Bài E1, mục 6 đã trả lời: chỉ có learning rate nhỏ và việc dừng sớm. Bài báo SimPO cho rằng trong thực tế, learning rate nhỏ, dữ liệu đa dạng, cộng với việc LLM vốn khó quên điều đã học, là đủ để KL không tăng nhiều. Họ cũng lưu ý rằng về nguyên tắc, bỏ khoản phạt có thể dẫn tới reward hacking.

## 5. ORPO: gộp SFT và so sánh

**Điều cần chữa.** Quy trình thường có hai giai đoạn: SFT trước, rồi DPO. ORPO (*Odds Ratio Preference Optimization*, Hong và cộng sự, 2024) gộp làm một, đi thẳng từ mô hình chưa qua SFT, và cũng không cần bản gốc.

**Cách chữa.** Cộng loss SFT trên câu được chọn với một phần so sánh. Gọi $P=\exp\big(\frac1{|y|}\log\pi_\theta(y)\big)$ là trung bình nhân của xác suất các token. Thay vì so $P$, họ so **odds**, tức $\frac P{1-P}$. Đó là tỉ số giữa xác suất xảy ra và xác suất không xảy ra, giống tỉ số thắng thua ở bài D2:

$$
\text{loss}_{\text{ORPO}}=\underbrace{-\frac1{|y^+|}\log\pi_\theta(y^+)}_{\text{SFT trên câu được chọn}}-\lambda\underbrace{\log\sigma\Big(\log\frac{\text{odds}(y^+)}{\text{odds}(y^-)}\Big)}_{\text{câu được chọn phải hơn}} .
$$

Với cặp ở mục 1: $P^+=e^{-1.2}=0.301$, odds là $0.431$. $P^-=e^{-1.0}=0.368$, odds là $0.582$. Log của tỉ số odds là $-0.300$, nên phần so sánh bằng $0.855$. Với $\lambda=0.2$: $1.2+0.2\times0.855=1.371$.

(Phần SFT ở đây cũng lấy trung bình mỗi token, để hai phần nằm trên cùng một thang.) Phần SFT kéo câu được chọn lên, nên câu này **ít** bị kéo xuống theo câu bị loại hơn (bài E2). Ít hơn, chứ không phải hết: trong bài báo, với $\lambda=1$ thì xác suất của cả hai câu cùng giảm.

## 6. Dùng ngay: chọn loss nào

Đặt cả năm cạnh nhau. Hai cột số tính trên cặp ở mục 1. *Lực đẩy* là đạo hàm của loss theo log xác suất từng câu, đổi dấu. Loss của KTO là tổng hai câu:

| Loss | Đo cái gì | Phạt bằng | Bản gốc | Loss | Lực đẩy $y^+$ và $y^-$ |
|---|---|---|---|---:|---:|
| DPO, $\beta=0.1$ | $\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ | $-\log\sigma$ của hiệu | cần | 0.554 | $+0.043$, $-0.043$ |
| IPO, $\tau=0.1$ | $\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ | bình phương khoảng cách tới đích | cần | 4 | $+4$, $-4$ |
| KTO, $\beta=0.1$ | $\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ | $1-\sigma$, từng câu riêng | cần | 0.925 | $+0.025$, $-0.025$ |
| SimPO, $\beta=2$ | $\log\pi_\theta$ mỗi token | $-\log\sigma$ của hiệu, có khoảng $\gamma$ | không | 1.620 | $+0.160$, $-0.080$ |
| ORPO, $\lambda=0.2$ | odds mỗi token | SFT cộng $-\log\sigma$ | không | 1.371 | $+0.116$, $-0.009$ |

Đừng so các con số loss với nhau. Chúng nằm trên các thang khác nhau, và learning rate của mỗi cách cũng được chỉnh riêng. Hãy so **cân bằng** giữa hai câu: DPO và IPO đẩy hai câu với lực bằng nhau, còn ORPO chủ yếu kéo câu được chọn lên.

| Tình huống | Thử trước |
|---|---|
| Có cặp so sánh, có mô hình đã SFT | DPO |
| Mỗi cặp chỉ so một lần, DPO nhanh chóng đi quá xa | IPO, hoặc DPO dừng sớm |
| Chỉ có nhãn thích và không thích | KTO |
| Không muốn chạy bản gốc | Tính trước log xác suất theo bản gốc rồi lưu lại (bài E1). Nếu vẫn không được thì SimPO, và theo dõi kỹ xem mô hình có hỏng không |
| Chưa có SFT, muốn làm một lần | ORPO |

Đọc bảng so sánh trong bài báo thì nên dè dặt: mỗi nhóm chọn bộ thử của mình, và phương pháp của họ thường được chỉnh tham số kỹ nhất. Bài báo KTO nói thẳng rằng không có loss nào tốt nhất cho mọi trường hợp. Trong thực tế, chất lượng dữ liệu và việc chỉnh $\beta$ cùng learning rate thường đáng để ý trước khi đổi loss. DPO là điểm xuất phát hợp lý vì được dùng nhiều nhất và có nhiều kinh nghiệm để tra cứu.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. Mỗi loss trong họ này trả lời ba câu: đo cái gì, phạt bằng hàm nào, có cần bản gốc không.
    2. Khi một câu thắng mọi lần, đích của DPO là vô hạn với mọi $\beta$. IPO chữa bằng một đích hữu hạn.
    3. KTO dùng được nhãn thích và không thích. SimPO và ORPO bỏ bản gốc, nên không còn gì trong loss giữ mô hình ở gần chỗ xuất phát.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là [E4](04-offline-online.md): mọi loss ở đây đều học từ dữ liệu cố định, và đó là một giới hạn chung.

---

## 7. Một công thức đạo hàm cho cả họ

*Dùng lại ở bài G1.*

Ba loss DPO, IPO và SimPO có chung một dạng. Chúng tính một khoảng cách $m$ giữa hai câu, rồi đưa vào một hàm $f$:

$$
m=c_+\log\pi_\theta(y^+)-c_-\log\pi_\theta(y^-)+\text{phần không phụ thuộc }\theta,\qquad\text{loss}=f(m) .
$$

| Loss | $c_+$ | $c_-$ | $f(m)$ | $-f'(m)$ |
|---|---|---|---|---|
| DPO | $\beta$ | $\beta$ | $-\log\sigma(m)$ | $1-\sigma(m)$ |
| IPO | $1$ | $1$ | $\big(m-\frac1{2\tau}\big)^2$ | $2\big(\frac1{2\tau}-m\big)$ |
| SimPO | $\frac\beta{\lvert y^+\rvert}$ | $\frac\beta{\lvert y^-\rvert}$ | $-\log\sigma(m)$ | $1-\sigma(m)$ |

!!! theorem "Mệnh đề E3.2 (trọng số của các loss họ DPO)"
    Với loss có dạng trên:

    $$
    -\nabla_\theta\,\text{loss}=-f'(m)\Big[c_+\nabla_\theta\log\pi_\theta(y^+)-c_-\nabla_\theta\log\pi_\theta(y^-)\Big] .
    $$

    Với KTO, coi $z_0$ là một con số, trọng số của $\nabla_\theta\log\pi_\theta(y)$ là $\pm\beta\,\sigma(x)\big(1-\sigma(x)\big)$, với $x=\beta(\Delta-z_0)$, dấu cộng cho câu được thích.

    Với ORPO, trọng số của $y^+$ là $\frac1{|y^+|}\Big(1+\lambda\frac{1-\hat p}{1-P^+}\Big)$, của $y^-$ là $-\frac\lambda{|y^-|}\cdot\frac{1-\hat p}{1-P^-}$, trong đó $\hat p=\sigma\big(\log\frac{\text{odds}(y^+)}{\text{odds}(y^-)}\big)$.

??? proof "Chứng minh"
    **Dạng chung.** Đạo hàm hàm hợp: $\nabla_\theta f(m)=f'(m)\,\nabla_\theta m$.

    **KTO.** Đạo hàm của $1-\sigma(x)$ theo $x$ là $-\sigma(x)(1-\sigma(x))$, và $\nabla_\theta x=\beta\nabla_\theta\log\pi_\theta(y)$. Với câu không được thích, $x$ đổi dấu, còn $\sigma(x)(1-\sigma(x))$ không đổi khi đổi dấu $x$.

    **ORPO.** Đặt $u=\log P=\frac1{|y|}\log\pi_\theta(y)$. Khi đó $\log\text{odds}=u-\log(1-e^u)$, đạo hàm theo $u$ là $1+\frac{e^u}{1-e^u}=\frac1{1-P}$. Nhân với $\nabla_\theta u=\frac1{|y|}\nabla_\theta\log\pi_\theta(y)$, rồi với $1-\hat p$ như ở DPO. Phần SFT góp thêm $\frac1{|y^+|}$. $\blacksquare$

Mọi loss trong bài đều cho $\nabla_\theta\log\pi_\theta$ của câu tốt một trọng số dương, của câu kém một trọng số âm. (IPO đảo cả hai dấu khi đã qua khỏi đích.) Chúng khác nhau ở **độ lớn** của trọng số, và ở chỗ độ lớn đó giảm về 0 khi nào.

Vì vậy bài E2 áp dụng cho cả họ: hai câu giống nhau thì câu được chọn vẫn có thể bị kéo xuống. ORPO và các cách cộng thêm SFT ít bị hơn, nhờ trọng số của câu được chọn lớn hơn hẳn.

## 8. Tự chạy thử

Đoạn code tính năm loss và lực đẩy trên cặp ở mục 1. Thử tăng `lp[0]` từ `-12` lên `-6`: IPO bắt đầu đẩy ngược lại, vì hiệu đã vượt đích.

```python
import numpy as np

sig = lambda x: 1 / (1 + np.exp(-x))
lp = np.array([-12.0, -20.0])  # log xác suất của câu được chọn, câu bị loại
ref = np.array([-13.0, -18.0])  # theo bản gốc
dai = np.array([10, 20])


def dpo(lp, beta=0.1):
    d = lp - ref
    return -np.log(sig(beta * (d[0] - d[1])))


def ipo(lp, tau=0.1):
    d = lp - ref
    return (d[0] - d[1] - 1 / (2 * tau)) ** 2


def kto(lp, beta=0.1, z0=0.0):  # tổng của hai câu
    d = lp - ref
    return 2 - sig(beta * (d[0] - z0)) - sig(beta * (z0 - d[1]))


def simpo(lp, beta=2.0, gamma=1.0):
    tb = lp / dai
    return -np.log(sig(beta * (tb[0] - tb[1]) - gamma))


def orpo(lp, lam=0.2):
    p = np.exp(lp / dai)
    log_odds = np.log(p / (1 - p))
    return -lp[0] / dai[0] - lam * np.log(sig(log_odds[0] - log_odds[1]))


h = 1e-5
for loss in (dpo, ipo, kto, simpo, orpo):
    day = [-(loss(lp + h * e) - loss(lp - h * e)) / (2 * h) for e in np.eye(2)]
    print(f"{loss.__name__:6s} loss {loss(lp):.3f}   lực đẩy", np.round(day, 3))
```

## 9. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"SimPO có $\beta$ nên vẫn phạt KL."** Trong SimPO, $\beta$ chỉ là hệ số nhân vào log xác suất trung bình mỗi token. Loss không chứa $\pi_{\text{ref}}$, nên không có gì kéo mô hình về bản gốc.
    - **"Loss thấp hơn thì phương pháp tốt hơn."** Năm con số ở mục 6 nằm trên năm thang đo khác nhau.
    - **"KTO chỉ là DPO tách đôi."** Lực đẩy của nó tắt ở cả hai phía. Câu mà mô hình sai rất xa thì DPO đẩy hết sức, còn KTO gần như bỏ qua.

## 10. Bài tập

1. **(Cơ bản)** Một cặp có $\Delta^+=2$, $\Delta^-=-1$. Tính loss và chiều đẩy của IPO với $\tau=0.25$, và loss của DPO với $\beta=0.5$.

    ??? success "Lời giải"
        IPO: hiệu là 3, đích là $\frac1{0.5}=2$, loss là 1. Đã vượt đích, nên $-f'(m)=2(2-3)=-2$: câu được chọn bị đẩy **xuống**, câu bị loại được đẩy lên.

        DPO: $-\log\sigma(1.5)=0.201$, vẫn đẩy câu được chọn lên với lực $0.5\times0.182=0.091$.

2. **(Cơ bản)** Có 900 câu được thích và 300 câu không được thích. KTO khuyên giữ $\frac{\lambda_D n_D}{\lambda_U n_U}$ trong khoảng từ 1 tới $1.5$, với $\lambda_D$ là trọng số của câu được thích. Để $\lambda_D=1$ thì chọn $\lambda_U$ trong khoảng nào?

    ??? success "Lời giải"
        $\frac{900}{300\,\lambda_U}$ nằm giữa 1 và $1.5$, nên $\lambda_U$ nằm giữa $2$ và $3$. Nhóm ít hơn được nhân trọng số lớn hơn.

3. **(Trung bình)** Hai câu trả lời, mỗi token của câu nào cũng có xác suất $0.5$. Câu được chọn dài 10 token, câu bị loại dài 40 token. Bỏ bản gốc đi, so theo tổng log xác suất và theo trung bình mỗi token. Cách nào khiến loss tưởng rằng cặp này đã học xong? Bản gốc giải quyết chuyện này thế nào trong DPO?

    ??? success "Lời giải"
        Tổng: $10\ln0.5=-6.9$ và $40\ln0.5=-27.7$. Câu được chọn hơn $20.8$ chỉ vì ngắn hơn, với $\beta=1$ thì loss gần bằng 0 và không dạy gì. Trung bình mỗi token: bằng nhau, $-0.693$, nên loss vẫn còn đẩy.

        Trong DPO, mỗi câu được trừ đi log xác suất của chính câu đó theo bản gốc. Lúc đầu cả hai hiệu bằng 0 dù dài ngắn thế nào, nên độ dài không tạo ra lợi thế ban đầu. SimPO bỏ bản gốc nên phải chia cho độ dài để thay thế.

4. **(Khó)** Một cách khác để chữa đích vô hạn của DPO: giả định mỗi nhãn bị sai với xác suất $\varepsilon$, và dùng loss $-(1-\varepsilon)\log\sigma(m)-\varepsilon\log\sigma(-m)$. Tìm đích của $m$ khi câu được chọn thắng mọi lần. Với $\beta=0.1$ và $\varepsilon=0.1$, log tỉ số giữa hai câu dừng ở đâu? So với IPO.

    ??? success "Lời giải"
        Đây là loss của DPO với tỉ lệ thắng $p=1-\varepsilon$. Theo Mệnh đề E3.1, $m=\beta h=\ln\frac{1-\varepsilon}\varepsilon=\ln9=2.20$, nên $h=\frac{2.20}{0.1}=22$.

        Hữu hạn, và lại phụ thuộc $\beta$, đúng điều ta cần. IPO với $\frac1{2\tau}=22$ cho cùng đích. Khác nhau ở đường đi: khi còn xa đích, IPO đẩy với lực tăng đều theo khoảng cách, còn cách này đẩy với lực không quá $\beta$.
