# RL Post-Training Foundations

Bài giảng tiếng Việt về toán của các giải thuật RL trong post-training LLM, đi từ toán năm 2 đại học tới PPO, DPO và GRPO.

**Đọc trên web:** https://tuandung222.github.io/rl-post-training-foundations/

Các giải thuật post-training được tính tay trên cùng một ví dụ nhỏ: hỏi mô hình *thủ đô của Úc là gì*, và mô hình chỉ có ba đáp án. Nhờ vậy bạn luôn thấy giải thuật mới khác giải thuật trước ở đâu.

- **Bắt đầu từ vấn đề và con số**, rồi mới tới công thức. Mỗi bước tính làm được bằng máy tính bỏ túi.
- **Mỗi bài có** hai câu dự đoán, điểm dừng cho lần đọc đầu, chứng minh gập lại, code chạy được, phần hiểu sai thường gặp, và bài tập có lời giải ngay dưới đề.
- **Mỗi định lý đánh số có một test cùng số hiệu.** Định lý A5.1 nằm ở `test_A5_1_*`.

## Tiến độ

Lộ trình có 35 bài, chi tiết ở [đề cương](de-cuong.md). Đã viết 12 bài:

| Bài | Tự suy ra được |
|---|---|
| [0. Một câu hỏi, ba đáp án](docs/index.md) | Đạo hàm của điểm trung bình theo từng logit |
| [A1. Kỳ vọng và lấy mẫu](docs/a-on-toan/01-ky-vong.md) | Sai số giảm như $1/\sqrt n$ |
| [A2. Softmax và đạo hàm của log xác suất](docs/a-on-toan/02-softmax-log.md) | $\nabla\log\pi_a=e_a-\pi$, và trung bình của nó bằng 0 |
| [A3. Kỳ vọng có điều kiện, giảm phương sai](docs/a-on-toan/03-giam-phuong-sai.md) | Mức trừ tốt nhất, và phương sai toàn phần |
| [A4. Entropy, cross-entropy, KL](docs/a-on-toan/04-kl.md) | $\mathrm{KL}\ge0$, và vì sao hai chiều cho hai hành vi khác nhau |
| [A5. Tối ưu có ràng buộc](docs/a-on-toan/05-toi-uu-rang-buoc.md) | $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$ |
| [A6. Importance sampling](docs/a-on-toan/06-importance-sampling.md) | Tỉ số xác suất đúng về trung bình, nhưng phương sai có thể rất lớn |
| [B1. Bandit](docs/b-nen-tang-rl/01-bandit.md) | Regret của việc chỉ khai thác tăng đều theo số lượt |
| [B2. MDP và phương trình Bellman](docs/b-nen-tang-rl/02-bellman.md) | $V=(I-\gamma P)^{-1}r$ |
| [B3. Policy tốt nhất, Bellman optimality](docs/b-nen-tang-rl/03-bellman-optimality.md) | Sau mỗi vòng lặp, sai số không quá $\gamma$ lần vòng trước |
| [B4. Monte Carlo và TD](docs/b-nen-tang-rl/04-mc-td.md) | Chênh lệch của Monte Carlo là tổng các TD error |
| [B5. Advantage](docs/b-nen-tang-rl/05-advantage.md) | Performance difference lemma |

## Đọc trên máy

Cần Python 3.11 đến 3.13 và [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run mkdocs serve
```

Rồi mở http://127.0.0.1:8000. Nên đọc bằng trang web, vì xem thẳng file trên GitHub thì một số công thức và các phần gập lại không hiển thị đúng.

Kiểm tra mọi định lý và chạy mọi đoạn code trong bài:

```bash
uv run pytest
```

Vẽ lại các hình:

```bash
uv run python scripts/ve_hinh.py
```

## Giấy phép

[CC BY 4.0](LICENSE).
