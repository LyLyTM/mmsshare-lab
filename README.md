# mmsshare-lab

Phòng thí nghiệm exact quy mô nhỏ về **công bằng maximin share (MMS) khi chia sẻ món đồ có chi phí**, dựa trên bài báo *Possibilities and Barriers in Restoring Maximin Share Fairness Through Cost-Sensitive Sharing* (Wong, Luan, Biswas; arXiv:2612.40088, nộp 23/12/2026, https://arxiv.org/abs/2612.40088). Lab đọc toàn văn để lấy đúng định nghĩa và construction của Theorem 3, nhưng không tái lập chứng minh của bài báo; mọi số liệu dưới đây là tính toán exact của lab trên instance nhỏ, bằng thư viện chuẩn Python thuần (số nguyên và `Fraction`).

## Mô hình

- `n` agent, `m` món không chia nhỏ được, tiện ích cộng tính không âm nguyên `U[i][j]`.
- `MMS_i` tính trên instance gốc trước khi chia sẻ: giá trị lớn nhất, trên mọi phân hoạch toàn bộ món thành `n` gói, của gói kém nhất theo đánh giá của agent `i`.
- Cấp phát chia sẻ mức `k`: mỗi món gán cho một tập khác rỗng tối đa `k` agent. Chi phí phẳng `t` (chia sẻ cặp, `k=2`): món chia sẻ giữ lại hệ số `1-t` cho mỗi người nhận. Chia đều (equal-share): món chia sẻ bởi `s` agent giữ hệ số `1/s` cho mỗi người.
- Câu hỏi: có cấp phát nào cho mọi agent ít nhất `MMS_i` không?

Kết quả của bài báo (khẳng định của tác giả, lab không chứng minh lại): (1) chia sẻ cặp với chi phí `t <= 1/3` luôn đủ khôi phục MMS exact; (2) với `n=3`, chia sẻ cặp chia đều (`t=1/2`) cũng đủ; (3) chia đều với `k <= sqrt(n)-1` không luôn đủ khi `n >= 4` (construction ma trận, ngưỡng `n >= (k+1)^2`).

## Cách chạy

```bash
python3 -m unittest discover -s tests   # 16 test, ~4 giây
python3 -m benchmarks.bench             # 11 bảng, ~38 giây
```

Tính khả thi được quyết bằng branch-and-bound exact có memo trạng thái chết và bound thâm hụt; khi chạm trần node, hàm trả `None` ("unresolved") thay vì đoán. `MMS_i` tính exact bằng DP trên tuple tổng gói đã sắp xếp, cap tại `floor(tổng/n)` (cap này exact vì `MMS_i` không vượt quá trung bình), có branch-and-bound dự phòng cho giá trị lớn.

## Phát hiện chính

- **MMS failure rất hiếm ở instance ngẫu nhiên/chặt thông thường.** Trong 260 instance ngẫu nhiên (giá trị 1..5, `n=3,4,5`) và 260 instance "tight" (mỗi agent có phân hoạch riêng thành `n` gói đúng `T`, tổng đúng `nT`, không một chút slack), cấp phát MMS exact tồn tại **ngay cả khi không chia sẻ** (`k=1`) ở 100% ca; chi phí phẳng chịu được tối đa `t* = 1` ở mọi mẫu đo (240 instance). Chia sẻ chỉ thật sự cần ở instance được thiết kế đối kháng.
- **Instance Feige–Sapir–Tauber là dao sắc được chia sẻ cứu trọn.** Instance kinh điển 3 agent, 9 món (arXiv:2104.04977), `MMS = 40` cho cả ba, không cấp phát không-chia-sẻ nào đạt 40 (tỉ lệ min tốt nhất 39/40). Lab tính exact: chia sẻ cặp cứu được tới chi phí phẳng **`t* = 3/4` đúng tuyệt đối** (khả thi tại `3/4`, bất khả thi tại `88/117` — phân số kế tiếp trên `3/4` với mẫu số `<= 120`, trong khi mọi bound chi phí của một cấp phát có mẫu số không quá tổng giá trị chia sẻ `<= 120`), xa trên ngưỡng bảo đảm `1/2` của `n=3`. Chỉ cần **một món chia sẻ duy nhất** ở `t=1/2`; giá phúc lợi của ràng buộc MMS bằng 0 tại `t=1/2` (122 so với 122 không ràng buộc) và chỉ 2/122 tại `t=3/4` (120 so với 122).
- **Dao sắc đó cô lập.** Cả 54 nhiễu một ô `+-1` của instance FST đều khôi phục MMS exact ngay cả khi không chia sẻ, và hai bản sao của instance (18 món) cũng không còn là phản ví dụ. Thất bại MMS cần cấu trúc tinh chỉnh, không bền dưới nhiễu hay nhân bản.
- **Chứng chỉ từng bước của construction barrier (Theorem 3) khớp hoàn toàn.** Lab dựng đúng ma trận của bài báo (giá trị tách lũy thừa `Q`, `h=(n-1,-1,...,-1)`, agent kiểu hàng/cột) và kiểm chứng số học mọi bước đại số không cần tìm kiếm trên cấp phát: tổng hàng/cột của `w`, `MMS = n*L*Q^((n-1)^2)` qua phân hoạch hàng/cột chạm bound trung bình, bound `|eta| <= L-1`, đẳng thức hiệu hỗn hợp, và hai mâu thuẫn đếm cuối — 11/11 kiểm tra đạt tại `(n,k) = (4,1), (9,2), (16,3)`, dù giá trị món tại `n=16` dài 254 chữ số. Ngược lại branch-and-bound không quyết được chính các instance barrier đó (unresolved sau 200.000 node tại `n=4,k=1` và `n=9,k=2`): tổng perfectly tight cộng giá trị tách lũy thừa làm tìm kiếm tổ hợp bất lực, đúng chỗ chứng minh đại số phải gánh. Dưới ngưỡng, construction `n=3,k=1` thì khả thi (143 node).
- **Họ hàng/cột hằng số nhỏ (hình barrier, `C=10,L=3`) phần lớn vẫn khả thi.** Chia đều `k=2`: `n=4` 29/29, `n=5` 19/19, `n=6` 11/11 ca quyết được đều khả thi; không chia sẻ `n=4` có 39 khả thi, 1 unresolved, 0 bất khả thi. Barrier thật sự cần hằng số tách lũy thừa, không chỉ hình dạng hàng/cột. Alpha đo được ở họ này có ca unresolved trong bisection (cận dưới 0,984 chưa quyết), không phải bằng chứng alpha dưới 1.
- **Benchmark mạnh hơn (proportional share `tổng/n`) mới làm chia sẻ phải làm việc.** Với giá trị `{0,0,1,10}`, `n=3`: không chia sẻ hụt 1/60 ca, chia sẻ cặp `t=1/3` cứu hết, và số món chia sẻ tối thiểu phần lớn là 0, thỉnh thoảng 1. Họ cấu trúc (tiện ích giống hệt, nhị phân, hai giá trị `{1,4}`, cyclic) đều khả thi không chia sẻ ở mọi ca đo (245/245 ca cyclic quét lưới đầy đủ).
- **Giá phúc lợi của MMS exact gần như bằng 0 ở quy mô đo.** Tỉ lệ phúc lợi tối đa dưới ràng buộc MMS so với không ràng buộc bằng 1,000 ở mọi mẫu ngẫu nhiên `n=3` đo được, và số món chia sẻ tối thiểu cho MMS trên instance tight bằng 0.

## Giới hạn

- Lab không chứng minh lại ba định lý của bài báo; construction barrier chỉ được kiểm chứng từng bước đại số, tính bất khả thi của nó vẫn dựa vào chứng minh gốc.
- Alpha và `t*` trên instance lớn dùng bisection trên tính khả thi exact, nên là cận dưới có thể unresolved khi chạm trần node; chỉ các ca ghi rõ exact (như `t*=3/4` của FST) mới là giá trị đúng tuyệt đối.
- Instance ngẫu nhiên/tight ở đây không đại diện cho phân phối đối kháng; kết luận "chia sẻ hiếm khi cần" chỉ nói về các họ đã đo.

## English summary

Exact small-instance laboratory for maximin-share fairness under cost-sensitive sharing (Wong–Luan–Biswas, arXiv:2612.40088; full text read for definitions and the Theorem-3 barrier construction, proofs not reproduced). Feasibility is decided by exact branch-and-bound with dead-state memoisation (node-capped searches return "unresolved", never a guess); MMS values are exact via a capped sorted-bundle-sum DP. Findings: on 520 random and perfectly-tight instances exact MMS already exists without any sharing (tolerable flat cost `t* = 1` throughout); the Feige–Sapir–Tauber knife-edge instance is rescued by pairwise sharing up to an exact flat cost of `t* = 3/4`, needs only one shared good at `t = 1/2`, pays zero welfare price there, and is isolated (all 54 single-entry `+-1` perturbations and the two-replica instance restore exact MMS with no sharing); every algebraic step of the paper's barrier construction verifies numerically (11/11 checks up to `n=16`, 254-digit values) while branch-and-bound cannot decide the barrier instances themselves; the small-constant row/column analogue stays feasible, so the barrier really needs the power-separated constants. Standard library only; 16 tests, 11 benchmark tables.

## Giấy phép

MIT.
