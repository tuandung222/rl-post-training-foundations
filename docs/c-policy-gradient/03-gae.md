# C3. GAE

!!! abstract "Học xong bài này"
    - Tính được advantage của từng bước theo ba cách: tin critic hoàn toàn, tin kết quả thật hoàn toàn, và trộn cả hai.
    - Biết $\lambda$ điều chỉnh điều gì, và vì sao giá trị tốt thường nằm ở giữa.
    - Biết $\lambda=0.95$ nghĩa là gì với một câu trả lời dài hàng trăm token.

    **Cần biết trước:** [bài B4](../b-nen-tang-rl/04-mc-td.md) (Monte Carlo và TD) và [bài C2](02-baseline-critic.md). Mục 6 cần thêm [bài B5](../b-nen-tang-rl/05-advantage.md).

    **Cách đọc:** mục 1 đến 5 là phần chính. Mục 6 để dành cho lần đọc thứ hai.

!!! predict "Dự đoán trước khi đọc"
    1. Một lời giải có bước 2 viết sai, nhưng bước 3 sửa lại được, và cuối cùng ra đáp án đúng. Bước 2 nên được khen hay bị chê?
    2. Critic đang đoán chưa chuẩn. Nên bỏ hẳn nó, chỉ dùng kết quả thật, hay vẫn dùng một phần?

## 1. Một lời giải bốn bước

Mô hình giải một bài toán qua bốn bước, cuối cùng đúng, được 1 điểm. Critic nhìn lời giải trước mỗi bước và đoán khả năng ra kết quả đúng ($\gamma=1$):

| | Trước bước 1 | Trước bước 2 | Trước bước 3 | Trước bước 4 | Kết thúc |
|---|---:|---:|---:|---:|---:|
| Critic đoán $V$ | 0.5 | 0.6 | 0.4 | 0.8 | |
| Điểm nhận được | | | | | 1 |

Bước 2 làm dự đoán tụt từ $0.6$ xuống $0.4$: có vẻ nó viết sai gì đó. Bước 3 sửa lại, dự đoán lên $0.8$.

Bài B4 cho hai cách tính advantage của mỗi bước:

- **Kiểu TD:** chỉ nhìn một bước, tức mức dự đoán thay đổi ngay sau bước đó. Gọi là $\delta$.
- **Kiểu Monte Carlo:** lấy kết quả thật trừ dự đoán ngay trước bước đó.

| | Bước 1 | Bước 2 | Bước 3 | Bước 4 |
|---|---:|---:|---:|---:|
| Kiểu TD: $\delta$ | $+0.1$ | $-0.2$ | $+0.4$ | $+0.2$ |
| Kiểu Monte Carlo: $1-V$ | $+0.5$ | $+0.4$ | $+0.6$ | $+0.2$ |

Với bước 2, hai cách nói ngược nhau. TD chê, Monte Carlo khen. Ai đúng?

TD tin rằng critic đoán đúng: tụt từ $0.6$ xuống $0.4$ thì bước đó tệ. Nhưng lỡ critic đoán sai ở đúng chỗ đó thì sao? Monte Carlo không cần tin critic: cuối cùng vẫn ra đáp án đúng. Nhưng ra đúng có thể là nhờ bước 3 cứu, hoặc nhờ may.

Đáp án câu dự đoán đầu: **còn tùy ta tin critic tới đâu**. Bài này biến câu "tin tới đâu" thành một con số.

## 2. Nhìn xa mấy bước rồi mới tin critic

Giữa hai cách trên còn nhiều cách khác: đi thật $n$ bước, rồi mới dùng dự đoán của critic ở chỗ vừa tới. Với bước 1:

| Đi thật mấy bước | Tới chỗ critic đoán | Advantage của bước 1 |
|---:|---:|---:|
| 1 | 0.6 | $0.6-0.5=+0.1$ |
| 2 | 0.4 | $0.4-0.5=-0.1$ |
| 3 | 0.8 | $0.8-0.5=+0.3$ |
| 4 (tới hết) | điểm thật: 1 | $1-0.5=+0.5$ |

Dòng đầu là TD, dòng cuối là Monte Carlo. Gọi các con số này là $\hat A^{(1)},\hat A^{(2)},\hat A^{(3)},\hat A^{(4)}$.

Để ý mỗi dòng bằng dòng trước cộng thêm một $\delta$: $0.1$, rồi $0.1-0.2$, rồi cộng $0.4$, rồi cộng $0.2$. Nhìn xa thêm một bước là cộng thêm một TD error.

## 3. Trộn tất cả lại

Chọn dòng nào? Thay vì chọn một, ta lấy **trung bình có trọng số** của cả bốn. Chọn một số $\lambda$ nằm giữa 0 và 1. Dòng đầu nhận trọng số $1-\lambda$, mỗi dòng sau bằng $\lambda$ lần dòng trước, và dòng cuối nhận phần còn lại để tổng bằng 1:

- Với $\lambda=0.9$: $0.1,\ 0.09,\ 0.081$ và $0.729$. Phần lớn dồn vào kết quả thật.
- Với $\lambda=0.5$: $0.5,\ 0.25,\ 0.125$ và $0.125$.

Tính thử với $\lambda=0.5$:

$$
0.5\times0.1+0.25\times(-0.1)+0.125\times0.3+0.125\times0.5=0.05-0.025+0.0375+0.0625=0.125 .
$$

Đó là advantage của bước 1 theo **GAE** (*generalized advantage estimation*).

Có một cách tính nhanh hơn nhiều. Cộng thẳng các $\delta$, mỗi bước xa hơn thì nhân thêm $\lambda$:

$$
0.1+0.5\times(-0.2)+0.25\times0.4+0.125\times0.2=0.1-0.1+0.1+0.025=0.125 .
$$

Cùng kết quả. Không phải tình cờ:

!!! theorem "Định lý C3.1 (hai cách viết GAE)"
    Xét một bước $t$, từ đó còn $N$ bước nữa thì kết thúc. Gọi $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$, với $V=0$ sau khi kết thúc. Ước lượng khi đi thật $n$ bước là

    $$
    \hat A_t^{(n)}=r_t+\gamma r_{t+1}+\dots+\gamma^{n-1}r_{t+n-1}+\gamma^nV(s_{t+n})-V(s_t) .
    $$

    Với $0\le\lambda\le1$ (quy ước $0^0=1$):

    $$
    \underbrace{(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}\hat A_t^{(n)}+\lambda^{N-1}\hat A_t^{(N)}}_{\text{trung bình có trọng số của các cách nhìn xa}}=\underbrace{\sum_{k=0}^{N-1}(\gamma\lambda)^k\,\delta_{t+k}}_{\text{cộng dồn các TD error}} .
    $$

    Gọi giá trị chung này là $\hat A_t$, và quy ước $\hat A=0$ sau khi kết thúc, thì $\hat A_t=\delta_t+\gamma\lambda\,\hat A_{t+1}$.

??? proof "Chứng minh"
    **Nhìn thêm một bước là cộng thêm một TD error.** Trong tổng $\delta_t+\gamma\delta_{t+1}+\dots+\gamma^{n-1}\delta_{t+n-1}$, mỗi $V(s_{t+k})$ với $1\le k\le n-1$ xuất hiện hai lần, một lần cộng $\gamma^k$, một lần trừ $\gamma^k$, nên triệt tiêu. Phần còn lại đúng bằng $\hat A_t^{(n)}$.

    **Đếm hệ số.** $\gamma^k\delta_{t+k}$ có mặt trong mọi $\hat A_t^{(n)}$ với $n\ge k+1$. Vậy hệ số của nó ở vế trái là tổng trọng số của các $n\ge k+1$:

    $$
    (1-\lambda)\big(\lambda^k+\lambda^{k+1}+\dots+\lambda^{N-2}\big)+\lambda^{N-1}=(\lambda^k-\lambda^{N-1})+\lambda^{N-1}=\lambda^k .
    $$

    Nhân với $\gamma^k$ được $(\gamma\lambda)^k$, đúng vế phải.

    **Công thức truy hồi.** Tách số hạng $k=0$ ra, phần còn lại là $\gamma\lambda$ nhân với chính tổng đó tính từ bước $t+1$. $\blacksquare$

Công thức truy hồi cho cách tính gọn nhất: đi **từ cuối lên**. Với $\lambda=0.5$:

- Bước 4: $0.2$.
- Bước 3: $0.4+0.5\times0.2=0.5$.
- Bước 2: $-0.2+0.5\times0.5=0.05$.
- Bước 1: $0.1+0.5\times0.05=0.125$.

Cả bốn bước, với ba mức tin critic:

| | Bước 1 | Bước 2 | Bước 3 | Bước 4 |
|---|---:|---:|---:|---:|
| $\lambda=0$: TD | $0.1$ | $-0.2$ | $0.4$ | $0.2$ |
| $\lambda=0.5$ | $0.125$ | $0.05$ | $0.5$ | $0.2$ |
| $\lambda=1$: Monte Carlo | $0.5$ | $0.4$ | $0.6$ | $0.2$ |

Với $\lambda=0.5$, bước 2 gần như không được khen cũng không bị chê. Bước 3, bước đã cứu lời giải, được khen nhiều nhất ở cả ba dòng.

## 4. Nên chọn lambda bao nhiêu

Hai đầu có hai điểm yếu khác nhau, đúng như bài B4:

- $\lambda=0$ tin critic ngay sau một bước. Critic sai bao nhiêu thì kết quả **chệch** bấy nhiêu.
- $\lambda=1$ chờ kết quả thật, nên không bị critic làm chệch. Nhưng nó gom may rủi của mọi bước về sau, nên **dao động** mạnh.

Đo thử trên một việc dài 20 bước, mỗi bước được 0 hoặc 1 điểm như tung đồng xu. Critic đoán sai 2 điểm ở mỗi trạng thái, chỗ thì cao hơn, chỗ thì thấp hơn, ngẫu nhiên và độc lập với nhau. Ở việc này hành động không ảnh hưởng tới điểm, nên advantage thật bằng 0, và mọi con số khác 0 đều là sai số.

Với mỗi $\lambda$, đo trung bình của bình phương sai số ở bước đầu. Ta không tính phần critic đoán sai ở **chính chỗ đang đứng**: nó trừ đều cho mọi hành động, nên không làm lệch đạo hàm (Định lý C2.1). Phần còn lại tách làm hai:

| $\lambda$ | 0 | 0.5 | 0.8 | 0.95 | 1 |
|---|---:|---:|---:|---:|---:|
| Do critic sai | 4.00 | 1.33 | 0.44 | 0.09 | 0 |
| Do may rủi | 0.25 | 0.33 | 0.69 | 2.23 | 5.00 |
| **Tổng** | 4.25 | 1.67 | **1.14** | 2.32 | 5.00 |

![Sai số của GAE theo lambda](../assets/c3-lambda.svg)

*Phần do critic sai giảm dần, phần do may rủi tăng dần. Tổng thấp nhất ở giữa.*

Đáp án câu dự đoán thứ hai: **vẫn dùng một phần**. Một critic sai tới 2 điểm mà vẫn giúp giảm sai số từ $5$ xuống $1.14$.

Con số tốt nhất thay đổi theo từng việc. Critic đoán càng đúng thì $\lambda$ càng nên nhỏ. Bài báo giới thiệu GAE thử trên một bài điều khiển đơn giản (cart-pole) và thấy khoảng $0.92$ tới $0.99$ cho kết quả tốt nhất. Trong PPO, giá trị hay gặp là $0.95$.

## 5. Dùng ngay: 0.95 nghĩa là gì với một câu dài

Với LLM, mỗi bước là một token, $\gamma=1$, và điểm thường chỉ có ở cuối. Nhìn lại công thức: TD error của token cách đó $k$ vị trí được nhân với $\lambda^k$. Với $\lambda=0.95$:

| Cách bao nhiêu token | 1 | 14 | 50 | 100 |
|---|---:|---:|---:|---:|
| Trọng số $0.95^k$ | 0.95 | 0.49 | 0.077 | 0.006 |

Cứ khoảng 14 token thì trọng số giảm còn một nửa. Vậy ở một câu trả lời dài 500 token, "bất ngờ" ở cuối câu chỉ lan ngược về chừng vài chục token. Token ở đầu câu gần như không biết trực tiếp câu này đúng hay sai. Nó chỉ biết qua critic.

Từ đó có hai nhận xét hữu ích:

- PPO cho LLM **phụ thuộc nhiều vào critic**. Critic không nhận ra lời giải đang đi sai hướng thì các token đầu câu học theo tín hiệu sai.
- Lấy $\lambda=1$ thì mọi token đều thấy kết quả cuối cùng, và critic chỉ còn làm mức so sánh. RLOO và GRPO đi xa hơn một bước: bỏ luôn critic, dùng trung bình nhóm làm mức so sánh (bài F1, F2).

GAE còn cho luôn đích để dạy critic. Lấy advantage cộng lại với dự đoán cũ, $\hat A_t+V(s_t)$, ta được ước lượng mới của tổng điểm về sau. Critic được huấn luyện để đoán gần con số đó.

!!! abstract "Nếu chỉ nhớ ba điều"
    1. GAE là trung bình có trọng số của nhiều cách nhìn: tin critic sau 1 bước, 2 bước, cho tới hết.
    2. Tính từ cuối lên: $\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}$.
    3. $\lambda$ nhỏ thì chệch theo critic, $\lambda$ lớn thì dao động theo may rủi. Giá trị tốt thường ở giữa.

**Lần đọc đầu có thể dừng ở đây**, làm bài tập 1 và 2. Bài tiếp theo là C4: đã có hướng đi tốt rồi thì nên đi bao xa.

---

## 6. Khi nào GAE không chệch

*Trả lời câu hỏi bỏ ngỏ ở mục 6 bài C2.*

Bài C2 cho một ví dụ critic sai: với $17+25$, critic tưởng sau "3" vẫn còn $0.6$ cơ hội đúng, trong khi thật ra là 0. Dùng TD thì đạo hàm theo logit "4" chỉ còn $0.0375$ thay vì $0.15$.

Giờ dùng GAE. Khi mô hình chọn "3":

- Token đầu: $\delta_1=0.6-0.6=0$.
- Token sau: câu kết thúc với 0 điểm, nên $\delta_2=0-0.6=-0.6$. Đến đây critic mới "vỡ lẽ".
- GAE đưa một phần tin xấu về cho token đầu: $\hat A_1=0+\lambda\times(-0.6)$.

Khi mô hình chọn "4", critic đoán đúng, nên trung bình của $\hat A_1$ là $0.2$ với mọi $\lambda$. Đạo hàm là $0.75\times0.25\times(0.2+0.6\lambda)$:

| $\lambda$ | 0 | 0.5 | 0.95 | 1 |
|---|---:|---:|---:|---:|
| Đạo hàm theo logit "4" (đúng là 0.15) | 0.0375 | 0.0938 | 0.144 | 0.15 |

$\lambda$ càng gần 1 thì lỗi của critic càng ít ảnh hưởng.

!!! theorem "Định lý C3.2 (phần chệch của GAE)"
    Giả sử hành động được chọn theo $\pi$, episode đi tới lúc kết thúc, và critic $\hat V$ là một hàm cố định, không phụ thuộc mẫu đang xét. Gọi $e(s)=\hat V(s)-V^\pi(s)$ là phần critic đoán sai, với quy ước $e=0$ sau khi kết thúc. GAE tính bằng $\hat V$ có trung bình

    $$
    \mathbb E[\hat A_t\mid s_t,a_t]=\underbrace{A^\pi(s_t,a_t)}_{\text{điều muốn biết}}-\underbrace{e(s_t)}_{\text{vô hại}}+\underbrace{(1-\lambda)\sum_{k\ge1}\gamma^k\lambda^{k-1}\,\mathbb E\big[e(s_{t+k})\mid s_t,a_t\big]}_{\text{phần chệch, bằng 0 khi }\lambda=1} .
    $$

    Nói riêng, nếu critic đoán đúng thì GAE không chệch với **mọi** $\lambda$. Nếu critic sai mà $\lambda=1$, đạo hàm vẫn không chệch.

??? proof "Chứng minh"
    Gọi $\delta_t$ là TD error tính bằng $V^\pi$. TD error tính bằng $\hat V$ là $\hat\delta_t=\delta_t+\gamma e(s_{t+1})-e(s_t)$.

    **Phần dùng giá trị thật.** Theo Mệnh đề B5.3, $\mathbb E[\delta_t\mid s_t,a_t]=A^\pi(s_t,a_t)$. Với $k\ge1$, $\mathbb E[\delta_{t+k}\mid s_{t+k}]=0$, vì lấy trung bình của advantage theo chính policy thì được 0 (Mệnh đề B5.1). Vậy $\sum_k(\gamma\lambda)^k\delta_{t+k}$ có trung bình đúng bằng $A^\pi(s_t,a_t)$.

    **Phần sai số.** Còn lại $\sum_{k\ge0}(\gamma\lambda)^k\big(\gamma e(s_{t+k+1})-e(s_{t+k})\big)$. Gom theo từng trạng thái: $e(s_t)$ có hệ số $-1$. Với $k\ge1$, $e(s_{t+k})$ có hệ số

    $$
    \gamma(\gamma\lambda)^{k-1}-(\gamma\lambda)^k=\gamma^k\lambda^{k-1}(1-\lambda) .
    $$

    Phần $-e(s_t)$ không phụ thuộc $a_t$, nên theo Định lý C2.1 nó không làm lệch đạo hàm. Khi phần chệch bằng 0, thay $G_t$ trong Định lý C1.2 bằng $\hat A_t$ vẫn được đúng đạo hàm. $\blacksquare$

Công thức cũng giải thích vì sao ở mục 4, sai số do critic giảm nhanh khi $\lambda$ tăng: trọng số $1-\lambda$ nhỏ dần, và lấy trung bình qua nhiều trạng thái thì chỗ đoán cao bù cho chỗ đoán thấp. Nếu critic sai **cùng một phía** ở mọi nơi thì không có phần bù trừ này.

## 7. Tự chạy thử

Đoạn code tính GAE từ cuối lên cho lời giải ở mục 1. Thử `lam = 0.95`, rồi đổi điểm cuối thành `0` và xem bước nào đổi dấu.

```python
import numpy as np

V = np.array([0.5, 0.6, 0.4, 0.8, 0.0])  # số cuối: sau khi kết thúc
diem = np.array([0.0, 0.0, 0.0, 1.0])
gamma, lam = 1.0, 0.5

advantage = np.zeros(5)
for t in reversed(range(4)):
    delta = diem[t] + gamma * V[t + 1] - V[t]
    advantage[t] = delta + gamma * lam * advantage[t + 1]
print("advantage:       ", advantage[:4].round(4))
print("đích cho critic: ", (advantage[:4] + V[:4]).round(4))
```

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"$\lambda$ và $\gamma$ cùng làm một việc."** Chúng chỉ nằm cạnh nhau trong công thức. $\gamma$ thuộc về đề bài: coi trọng tương lai tới đâu. $\lambda$ thuộc về cách ước lượng: tin critic tới đâu. Khi critic đúng, đổi $\lambda$ không làm đổi trung bình, còn đổi $\gamma$ thì có.
    - **"$\lambda=1$ là tốt nhất vì không chệch."** Trong bảng ở mục 4, nó có tổng sai số lớn nhất.
    - **"GAE sửa được critic kém."** Nó chỉ giảm bớt ảnh hưởng. Critic kém thì phải huấn luyện critic tốt hơn, hoặc tăng $\lambda$ và chấp nhận dao động.

## 9. Bài tập

1. **(Cơ bản)** Cùng bốn dự đoán của critic, nhưng lời giải ra đáp án **sai**, được 0 điểm. Tính advantage bốn bước với $\lambda=0.5$.

    ??? success "Lời giải"
        Chỉ $\delta$ của bước 4 đổi: $0-0.8=-0.8$. Tính từ cuối lên:

        - Bước 4: $-0.8$.
        - Bước 3: $0.4+0.5\times(-0.8)=0$.
        - Bước 2: $-0.2+0=-0.2$.
        - Bước 1: $0.1+0.5\times(-0.2)=0$.

        Bước 4 chịu phần lớn trách nhiệm: trước nó, critic còn thấy $0.8$ cơ hội đúng.

2. **(Cơ bản)** Lấy lại lời giải đúng, với $\lambda=0.9$. Tính advantage của bước 4, bước 3 và bước 2.

    ??? success "Lời giải"
        Bước 4: $0.2$. Bước 3: $0.4+0.9\times0.2=0.58$. Bước 2: $-0.2+0.9\times0.58=0.322$.

        Với $\lambda=0.9$, bước 2 đã được khen, gần với Monte Carlo ($0.4$) hơn là TD ($-0.2$).

3. **(Trung bình)** Với $\gamma=1$, cách bao nhiêu token thì trọng số $\lambda^k$ xuống dưới 1%? Tính cho $\lambda=0.95$ và $\lambda=0.99$. Muốn token đầu của một câu dài 500 token còn nhận được một nửa tín hiệu từ cuối câu thì $\lambda$ phải bằng bao nhiêu?

    ??? success "Lời giải"
        $k>\frac{\ln0.01}{\ln\lambda}$. Với $0.95$: $k=90$. Với $0.99$: $k=459$.

        Cần $\lambda^{500}=0.5$, tức $\lambda=0.5^{1/500}=0.9986$. Con số $0.95$ quen dùng ở các bài điều khiển robot có thể là quá nhỏ với một câu trả lời dài, trừ khi critic rất tốt.

4. **(Khó)** Suy ra bảng ở mục 4. Critic sai $\pm2$ ngẫu nhiên và độc lập ở mỗi trạng thái, mỗi bước có phương sai điểm $0.25$, $\gamma=1$, còn $N=20$ bước. Dùng Định lý C3.2 để tính phần do critic sai, rồi tính phần do may rủi. Kiểm tra với $\lambda=0.8$.

    ??? success "Lời giải"
        **Do critic sai.** Bỏ phần vô hại $-e(s_t)$, phần chệch là $(1-\lambda)\sum_{k=1}^{19}\lambda^{k-1}e(s_{t+k})$. Các $e$ độc lập, trung bình 0, bình phương bằng 4, nên trung bình của bình phương là

        $$
        4(1-\lambda)^2\sum_{k=1}^{19}\lambda^{2(k-1)}=4(1-\lambda)^2\,\frac{1-\lambda^{38}}{1-\lambda^2}\approx4\,\frac{1-\lambda}{1+\lambda} .
        $$

        Với $\lambda=0.8$: $4\times\frac{0.2}{1.8}=0.44$.

        **Do may rủi.** Khi critic đúng, mỗi $\delta_{t+k}$ là điểm của bước đó trừ trung bình của nó, phương sai $0.25$, độc lập với nhau. Tổng có phương sai

        $$
        0.25\sum_{k=0}^{19}\lambda^{2k}=0.25\,\frac{1-\lambda^{40}}{1-\lambda^2} .
        $$

        Với $\lambda=0.8$: $\frac{0.25}{0.36}\approx0.69$. Tổng: $1.14$, đúng như bảng.
