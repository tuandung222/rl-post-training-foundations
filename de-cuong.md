# Toán của RL trong post-training LLM: đề cương

**Đích đến:** đọc được công thức của PPO, DPO, GRPO trong paper, tự suy ra lại trên giấy, tính tay được trên một ví dụ nhỏ, và biết mỗi số hạng có mặt để sửa vấn đề gì.

**Điểm xuất phát:** toán năm 2 đại học. Đề cương giả định bạn từng học những thứ sau, quên bớt cũng không sao:

| Đã học | Sẽ được dạy từ đầu |
|---|---|
| Đạo hàm riêng, gradient, nhân tử Lagrange, tích phân, chuỗi | Đạo hàm của log xác suất, KL, entropy |
| Ma trận, hệ phương trình, trị riêng | Phương trình Bellman, ánh xạ co, ma trận Fisher |
| Biến ngẫu nhiên, kỳ vọng, phương sai, Bayes | Kỳ vọng có điều kiện dưới dạng hàm số, importance sampling, giảm phương sai |

Không cần biết trước về RL. Chỉ cần biết LLM sinh chữ bằng cách chọn từng token theo xác suất.

## 1. Cả lộ trình trong một câu hỏi trắc nghiệm

Hỏi mô hình: *thủ đô của Úc là gì?* Giả sử nó chỉ có ba câu trả lời:

| Đáp án | Xác suất mô hình chọn | Điểm |
|---|---:|---:|
| Sydney | 0.5 | 0 |
| Canberra | 0.3 | 1 |
| Melbourne | 0.2 | 0 |

Điểm trung bình là $0.3$. Toàn bộ RL trong post-training xoay quanh một câu hỏi: **sửa mô hình thế nào để con số này tăng lên?**

Ví dụ này theo suốt cả repo. Mỗi giải thuật mới được tính tay lại trên đúng ba đáp án đó, nên bạn luôn thấy nó khác giải thuật trước ở đâu:

| Bài | Tính trên ba đáp án này | Điều nhìn thấy được |
|---|---|---|
| C1 | Gradient của điểm trung bình theo ba logit: $(-0.15,\ 0.21,\ -0.06)$ | Đúng bằng $0.3$ lần gradient của SFT, $(-0.5,\ 0.7,\ -0.2)$. Mô hình càng ít khi đúng thì RL học càng chậm |
| C2 | Cộng 10 vào mọi điểm: gradient trung bình không đổi, phương sai tăng từ $0.16$ lên $66.8$. Trừ đi điểm trung bình: còn $0.08$ | Vì sao phải có baseline |
| D3 | Thưởng theo điểm, phạt khi rời xa mô hình gốc: $0.3\to0.54$ khi phạt vừa ($\beta=1$), $0.76$ khi phạt nhẹ ($\beta=0.5$) | Nghiệm tối ưu có công thức: $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$ |
| E1 | Ở nghiệm đó, Canberra hơn Sydney đúng $1/\beta$ khi đo bằng log của tỉ số $\pi^*/\pi_{\text{ref}}$ | Đảo công thức lại thì đọc được điểm từ mô hình. Đó là DPO |
| E2 | Canberra $0.3\to0.2$, Sydney $0.5\to0.1$, Melbourne $0.2\to0.7$: loss của DPO **giảm** từ $0.69$ xuống $0.26$ | Loss tốt lên trong khi mô hình tệ đi |
| F2 | Lấy 4 câu trả lời, một câu đúng: điểm sau khi chuẩn hóa là $-0.58$ và $1.73$ | GRPO tự tạo baseline từ chính nhóm mẫu |
| F4 | 100 token, mỗi token lệch 1%: tỉ số xác suất của cả câu lệch $2.7$ lần | Vì sao GSPO ra đời |

## 2. Hai công thức xương sống

Nếu chỉ giữ lại hai dòng sau khi học hết repo, thì là hai dòng này.

**Bài toán.** Tăng điểm mà không rời quá xa mô hình gốc:

$$
\max_\pi\;\underbrace{\mathbb E_{y\sim\pi}[r(y)]}_{\text{điểm}}-\beta\,\underbrace{\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})}_{\text{độ lệch khỏi mô hình gốc}} .
$$

**Cách sửa.** Hầu hết các giải thuật đều cập nhật theo cùng một dạng, chỉ khác nhau **trọng số** $w$ và **mẫu lấy từ đâu**:

$$
\text{hướng cập nhật}=\mathbb E\big[\,w\cdot\nabla\log\pi_\theta(y)\,\big].
$$

| Giải thuật | Mẫu lấy từ | Trọng số $w$ |
|---|---|---|
| SFT | dữ liệu có sẵn | $1$ |
| REINFORCE | mô hình | điểm trừ baseline |
| PPO | mô hình ngay trước đó | tỉ số xác suất × advantage, bằng 0 khi bị clip |
| GRPO | mô hình ngay trước đó | như PPO, advantage là điểm so với trung bình nhóm |
| DPO | cặp so sánh có sẵn | $+\beta(1-\hat p)$ cho câu được chọn, $-\beta(1-\hat p)$ cho câu bị loại |
| On-policy distillation | mô hình | log xác suất của teacher trừ của student |

Ở dòng DPO, $\hat p$ là xác suất mà mô hình đang gán cho việc câu được chọn tốt hơn. Bài G1 suy ra lại cả bảng này.

## 3. Mỗi giải thuật sửa một lỗi

Lộ trình không liệt kê giải thuật theo năm. Mỗi bài bắt đầu từ chỗ hỏng của bài trước:

1. **REINFORCE** đúng về trung bình, nhưng dao động quá mạnh.
2. Thêm **baseline, critic, GAE**: bớt dao động, đổi lại có thể chệch theo critic. Và một bước quá dài vẫn làm hỏng mô hình.
3. **TRPO** giới hạn bước bằng KL: an toàn hơn, nhưng cài đặt phức tạp.
4. **PPO** thay ràng buộc bằng một phép clip. Đem sang LLM thì cần thêm reward model và phạt KL, thành một hệ thống có bốn mạng.
5. **DPO** nhận ra bài toán có phạt KL có nghiệm viết được ra giấy, nên bỏ luôn reward model và vòng lặp RL. Đổi lại, nó chỉ học từ dữ liệu cố định.
6. Với toán và code, điểm chấm được bằng máy. **RLOO, GRPO** quay lại RL nhưng bỏ critic.
7. GRPO có vài chỗ lệch: chuẩn hóa, độ dài, tỉ số theo từng token. **Dr. GRPO, DAPO, GSPO** sửa từng chỗ.

## 4. Chương trình chi tiết

Tổng cộng 35 bài. Hiện đã viết xong bài 0, phần A, phần B và phần C. Cột "Tự suy ra được" là mục tiêu của bài: gấp tài liệu lại, bạn viết lại được kết quả đó.

### Mở đầu

| Bài | Nội dung |
|---|---|
| 0 | Câu hỏi về nước Úc, làm trọn bằng tay: tính điểm trung bình, sửa ba logit, thấy điểm tăng. Chỉ dùng đạo hàm |

### Phần A. Ôn toán, mỗi bài một công cụ

Mỗi bài mở bằng một câu hỏi của RL, không mở bằng định nghĩa.

| Bài | Câu hỏi mở bài | Tự suy ra được | Toán năm 2 dùng lại |
|---|---|---|---|
| A1. Kỳ vọng và lấy mẫu | Chấm 4 câu trả lời rồi lấy trung bình thì đáng tin tới đâu? | Sai số giảm như $1/\sqrt n$ | Kỳ vọng, phương sai |
| A2. Softmax và đạo hàm của log xác suất | Tăng một logit thì các xác suất khác đổi thế nào? | $\nabla\log\pi(a)=e_a-\pi$, và trung bình của nó bằng 0 | Đạo hàm hàm hợp, gradient |
| A3. Kỳ vọng có điều kiện, giảm phương sai | Vì sao trừ đi một hằng số lại giúp ước lượng tốt hơn? | Law of total variance, hệ số tối ưu của control variate | Hiệp phương sai, cực trị hàm bậc hai |
| A4. Entropy, cross-entropy, KL | Hai mô hình khác nhau bao nhiêu? | $\mathrm{KL}\ge0$, và hai chiều của KL cho hai hành vi khác nhau | Hàm lồi, logarit |
| A5. Tối ưu có ràng buộc | Tăng điểm nhưng xác suất vẫn phải cộng lại bằng 1 thì làm sao? | Nghiệm $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$ | Nhân tử Lagrange |
| A6. Importance sampling | Dùng câu trả lời của mô hình cũ để đánh giá mô hình mới được không? | Tỉ số xác suất cho ước lượng đúng về trung bình, nhưng phương sai có thể rất lớn | Đổi biến trong tổng, phương sai |

### Phần B. Nền tảng RL

| Bài | Câu hỏi mở bài | Ví dụ tính tay | Tự suy ra được |
|---|---|---|---|
| B1. Bandit: RL chỉ có một bước | Chưa biết prompt nào tốt thì nên thử hay nên dùng cái đang tốt nhất? | Ba prompt, sáu lượt chơi | Regret của việc chỉ khai thác |
| B2. MDP và phương trình Bellman | Giá trị của một trạng thái là gì khi phần thưởng còn ở phía sau? | Hai trạng thái, một hệ hai phương trình | $V=(I-\gamma P)^{-1}r$ |
| B3. Policy tốt nhất, Bellman optimality | Policy tốt nhất tìm bằng cách nào? | Bốn ô, lặp ba vòng | Phép cập nhật Bellman là ánh xạ co: sau mỗi vòng, sai số không quá $\gamma$ lần vòng trước |
| B4. Học từ mẫu: Monte Carlo và TD | Không biết luật chơi thì học giá trị thế nào? | Một ván chơi, tính theo hai cách | Monte Carlo không chệch nhưng dao động; TD thì ngược lại |
| B5. Advantage | Hành động này tốt hơn mức bình thường bao nhiêu? | Đổi hành động ở một trạng thái | Performance difference lemma |

Bài B4 có thêm phần đọc lần hai về Q-learning, để biết vì sao post-training LLM hầu như không đi theo hướng đó.

### Phần C. Từ policy gradient tới PPO

| Bài | Câu hỏi mở bài | Ví dụ tính tay | Tự suy ra được |
|---|---|---|---|
| C1. Policy gradient và REINFORCE | Lấy đạo hàm qua một bước **chọn ngẫu nhiên** bằng cách nào? | Ba đáp án: $(-0.15,\ 0.21,\ -0.06)$ | $\nabla J=\mathbb E[r\,\nabla\log\pi]$ |
| C2. Baseline và actor-critic | Vì sao cùng một gradient mà lúc học được lúc không? | Phương sai $66.8$ xuống $0.08$ | Baseline không làm lệch gradient |
| C3. GAE | Tin critic bao nhiêu, tin kết quả thật bao nhiêu? | Một chuỗi bốn bước với $\lambda=0,\ 0.5,\ 1$ | GAE là trung bình có trọng số của các ước lượng 1 bước, 2 bước, … |
| C4. Bước dài bao nhiêu thì an toàn | Vì sao cùng một learning rate, lúc thì ổn, lúc thì hỏng cả mô hình? | Cùng một bước trên logit, ở $\pi=0.5$ và ở $\pi=0.99$ | Ma trận Fisher là đạo hàm bậc hai của KL; từ đó ra natural gradient và TRPO |
| C5. PPO | Bỏ ràng buộc KL đi mà vẫn an toàn được không? | Bốn trường hợp của phép clip, xem khi nào gradient bằng 0 | Loss của PPO, và điều nó **không** bảo đảm |

Bài C5 viết để đọc được cả khi bạn bỏ qua C4 ở lần đầu.

### Phần D. Đưa RL vào LLM

| Bài | Câu hỏi mở bài | Ví dụ tính tay | Tự suy ra được |
|---|---|---|---|
| D1. LLM là một policy | Hành động là một token hay cả câu trả lời? | Câu hai token, viết xác suất theo cả hai cách | Hai cách cho cùng một gradient; SFT là maximum likelihood |
| D2. Reward model | Con người chỉ nói "câu này hơn câu kia" thì lấy điểm ở đâu ra? | Ba lần so sánh, tính ra điểm | Mô hình Bradley-Terry là logistic regression; điểm chỉ xác định tới một hằng số cộng |
| D3. RL có phạt KL | Vì sao phải giữ mô hình ở gần bản gốc? | $\beta=5,\ 1,\ 0.5,\ 0.2$ trên ba đáp án | Nghiệm tối ưu và giá trị tối ưu $\beta\log\mathbb E_{\pi_{\text{ref}}}[e^{r/\beta}]$ |
| D4. PPO cho LLM | Bốn mạng trong RLHF làm việc với nhau ra sao? | Một câu ba token, tính đủ reward, KL, advantage | Phạt KL chia được về từng token |
| D5. Reward hacking | Điểm cứ tăng mà chất lượng lại giảm, vì sao? | Chọn câu tốt nhất trong 4 câu | Best-of-$n$ đạt được gì, và KL của nó không vượt quá $\ln n-\frac{n-1}n$ |

**D3 là bài quan trọng nhất của repo.** PPO cho LLM, DPO và best-of-$n$ đều xoay quanh nghiệm ở bài này.

### Phần E. Học thẳng từ so sánh: họ DPO

| Bài | Câu hỏi mở bài | Ví dụ tính tay | Tự suy ra được |
|---|---|---|---|
| E1. DPO | Đã biết công thức nghiệm thì cần gì chạy RL? | Đọc ngược điểm từ $\pi^*$ | Toàn bộ công thức DPO, chỉ từ D2 và D3 |
| E2. Gradient của DPO | Vì sao xác suất của câu **được chọn** cũng có thể giảm? | Melbourne tăng lên $0.7$ trong khi loss giảm | Gradient của DPO, và đại lượng mà nó không nhìn thấy |
| E3. IPO, KTO, ORPO, SimPO | Các biến thể khác nhau thật sự ở điểm nào? | Cùng một cặp câu, năm giá trị loss | Đặt năm loss vào một khung: đo cái gì, phạt bằng hàm nào, có cần mô hình gốc không |
| E4. Offline hay online | Khi nào DPO thua PPO? | Dữ liệu so sánh thiếu một đáp án | Vì sao mẫu cố định không sửa được lỗi mà mô hình mới mắc phải |

### Phần F. RL với điểm chấm được bằng máy

| Bài | Câu hỏi mở bài | Ví dụ tính tay | Tự suy ra được |
|---|---|---|---|
| F1. Bỏ critic: RLOO | Có 4 câu trả lời thì lấy ngay 3 câu kia làm baseline được không? | Advantage $1$ và $-0.33$ | Leave-one-out không làm lệch gradient |
| F2. GRPO | So với trung bình cả nhóm thì khác gì? | Advantage $1.73$ và $-0.58$ | Trừ trung bình nhóm chỉ nhân gradient của RLOO với $\frac{G-1}G$ |
| F3. Các chỗ lệch của GRPO | Chia cho độ lệch chuẩn và cho độ dài thì gradient đổi thế nào? | Một câu dễ và một câu khó | Vì sao các câu hỏi nhận trọng số khác nhau; Dr. GRPO và DAPO sửa ra sao |
| F4. Tỉ số theo token hay theo cả câu | Vì sao huấn luyện dài hơi hay mất ổn định? | 100 token lệch 1%: $2.7$ lần | Phương sai của tích các tỉ số; GSPO lấy trung bình nhân |
| F5. Huấn luyện dài hạn | Vì sao mô hình ngày càng trả lời giống nhau? | Entropy qua từng bước cập nhật | Entropy giảm khi nào; sửa lệch giữa lúc sinh và lúc huấn luyện bằng truncated importance sampling |
| F6. On-policy distillation | Có một mô hình thầy giỏi thì còn cần chấm điểm không? | Thầy và trò trên ba đáp án | Gradient của reverse KL là policy gradient, với điểm là $\log\frac{\pi_{\text{thầy}}}{\pi_{\text{trò}}}$ |

### Phần G. Tổng hợp

| Bài | Nội dung |
|---|---|
| G1 | Một công thức cho mọi giải thuật: suy ra lại từng dòng trong bảng ở mục 2 |
| G2 | Chọn giải thuật: có dữ liệu gì, chấm điểm được không, sinh mẫu đắt hay rẻ |
| G3 | Bài cuối khóa: tự viết PPO, DPO, GRPO trên một mô hình nhỏ chạy được trên CPU, rồi so kết quả với nghiệm chính xác ở bài D3 |

Phụ lục: bảng ký hiệu đối chiếu giữa các paper, và nhắc lại nhanh giải tích, đại số tuyến tính.

## 5. Ba đường học

| Đường | Các bài | Số bài |
|---|---|---:|
| **Trọn vẹn** | 0, A, B, C, D, E, F, G | 35 |
| **Hiểu DPO trước** | 0, A1, A2, A4, A5, B1, D1, D2, D3, E1, E2 | 11 |
| **Hiểu GRPO trước** | 0, A1, A2, A3, A6, B1, C1, C2, C5, D1, F1, F2 | 12 |

Vì mục tiêu là ôn toán, nên đi đường trọn vẹn. Hai đường ngắn hợp khi bạn cần đọc một paper ngay, rồi quay lại sau.

Ước lượng thô: mỗi bài khoảng 2 giờ cho lần đọc đầu, gồm cả việc tự tính lại ví dụ. Học 6 giờ mỗi tuần thì đường trọn vẹn mất khoảng 12 tuần, mỗi đường ngắn khoảng 4 tuần.

| Tuần | Bài | Dấu hiệu đã nắm được |
|---|---|---|
| 1 đến 2 | 0, A | Tự suy ra $\nabla\log\pi=e_a-\pi$ và nghiệm $\pi_{\text{ref}}\,e^{r/\beta}$ |
| 3 đến 4 | B | Giải được một MDP hai trạng thái bằng tay |
| 5 đến 6 | C | Nói được vì sao cần baseline, và khi nào clip làm gradient bằng 0 |
| 7 đến 8 | D | Viết được cả bài toán RLHF, giải thích từng số hạng |
| 9 | E | Suy ra DPO trên một tờ giấy trắng |
| 10 đến 11 | F | Chỉ ra được GRPO khác PPO ở ba chỗ nào |
| 12 | G | Ba giải thuật tự viết chạy đúng trên mô hình nhỏ |

## 6. Cách viết mỗi bài

Dùng lại khuôn đã làm ở phần A, B, C của `diffusion-math-foundations`:

1. Hai câu dự đoán, trả lời trước khi đọc.
2. Vấn đề đang vướng, nối từ bài trước.
3. Ví dụ số nhỏ, tính tay được bằng máy tính bỏ túi.
4. Công thức tổng quát, có ghi chú dưới từng số hạng. Mỗi dòng biến đổi chỉ một ý.
5. "Nếu chỉ nhớ ba điều", rồi điểm dừng cho lần đọc đầu.
6. Phần đọc lần hai: chứng minh đầy đủ và kết quả phụ.
7. Đoạn code ngắn để kiểm lại ví dụ, và bài tập có lời giải.

Mỗi định lý có một test số đi kèm, để công thức trong bài không sai mà không ai biết.

## 7. Tự kiểm tra đầu vào

Làm trong 20 phút, không tra cứu. Câu nào vướng thì bài tương ứng sẽ ôn lại, không cần học trước ở đâu khác.

1. Tung đồng xu 100 lần, mỗi lần được $+1$ hoặc $-1$. Phương sai của **trung bình** 100 lần là bao nhiêu? *(A1)*
2. Tính softmax của $(0,\ \ln2,\ \ln3)$. *(A2)*
3. Gradient của $f(x,y)=x^2+3xy$ tại $(1,2)$? *(A2)*
4. Ngày mưa chiếm 30%. Trời mưa thì An mang ô 90%, không mưa thì 20%. Thấy An mang ô, xác suất trời mưa là bao nhiêu? *(A3)*
5. Tìm giá trị lớn nhất của $xy$ khi $x+y=10$, bằng nhân tử Lagrange. *(A5)*
6. Tính $1+0.9+0.9^2+0.9^3+\dots$ *(B2)*
7. Giải hệ $V_1=1+0.5V_2$, $V_2=0.5V_1$. *(B2)*

<details markdown="1">
<summary>Đáp án</summary>

1. $0.01$. Mỗi lần có phương sai 1, trung bình của $n$ lần độc lập có phương sai $1/n$.
2. $\left(\frac16,\ \frac13,\ \frac12\right)$.
3. $(2x+3y,\ 3x)=(8,\ 3)$.
4. $\frac{0.27}{0.27+0.14}\approx0.66$.
5. $25$, tại $x=y=5$.
6. $\frac{1}{1-0.9}=10$.
7. $V_1=\frac43$, $V_2=\frac23$. Bạn vừa giải một phương trình Bellman.

</details>

- **Đúng 5 câu trở lên:** đọc lướt phần A, làm kỹ A2 và A5.
- **Đúng 3 hoặc 4 câu:** học đều từ đầu.
- **Dưới 3 câu:** vẫn bắt đầu từ bài 0, nhưng dành khoảng 3 tuần cho phần A.

## 8. Phạm vi

**Cố ý không đưa vào:** DQN, SAC, RL cho robot và trò chơi, model-based RL, lý thuyết regret đầy đủ, và kỹ thuật huấn luyện phân tán. Chúng đáng học, nhưng không giúp hiểu PPO, DPO, GRPO nhanh hơn.

**Phần dễ cũ nhất là phần F.** Trong năm 2026 vẫn có thêm nhiều biến thể của GRPO và on-policy distillation. Repo chỉ dạy những ý đã có nhiều bài dùng lại, và chừa bài G1 để bạn tự đặt một giải thuật mới vào khung chung.

## 9. Tài liệu gốc

**Sách, đều đọc miễn phí được trên mạng:**

- Shiyu Zhao, [*Mathematical Foundations of Reinforcement Learning*](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning). Gần nhất với phần B và C.
- Sutton và Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), bản thứ hai. Để tra cứu.
- Nathan Lambert, [*RLHF Book*](https://rlhfbook.com). Gần nhất với phần D tới F.

**Paper theo phần:**

| Phần | Paper |
|---|---|
| C | [GAE](https://arxiv.org/abs/1506.02438) (2015), [TRPO](https://arxiv.org/abs/1502.05477) (2015), [PPO](https://arxiv.org/abs/1707.06347) (2017) |
| D | [RL từ so sánh của con người](https://arxiv.org/abs/1706.03741) (2017), [Learning to summarize](https://arxiv.org/abs/2009.01325) (2020), [InstructGPT](https://arxiv.org/abs/2203.02155) (2022), [Scaling laws cho reward overoptimization](https://arxiv.org/abs/2210.10760) (2022), [Best-of-n](https://arxiv.org/abs/2401.01879) (2024) |
| E | [DPO](https://arxiv.org/abs/2305.18290) (2023), [IPO](https://arxiv.org/abs/2310.12036) (2023), [KTO](https://arxiv.org/abs/2402.01306) (2024), [ORPO](https://arxiv.org/abs/2403.07691) (2024), [SimPO](https://arxiv.org/abs/2405.14734) (2024), [DPO so với PPO](https://arxiv.org/abs/2404.10719) (2024) |
| F | [RLOO](https://arxiv.org/abs/2402.14740) (2024), [GRPO, trong DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024), [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025), [DAPO](https://arxiv.org/abs/2503.14476) (2025), [Dr. GRPO](https://arxiv.org/abs/2503.20783) (2025), [GSPO](https://arxiv.org/abs/2507.18071) (2025), [Entropy trong RL cho suy luận](https://arxiv.org/abs/2505.22617) (2025), [On-policy distillation](https://arxiv.org/abs/2306.13649) (2023) |
| G | [Survey về RL cho post-training](https://arxiv.org/abs/2407.16216) (2024, còn cập nhật), [Survey về on-policy distillation](https://arxiv.org/abs/2604.00626) (2026) |
