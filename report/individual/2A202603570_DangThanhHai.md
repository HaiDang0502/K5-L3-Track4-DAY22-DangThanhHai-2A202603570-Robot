# Báo cáo Day 22 · Nhánh Robot · Nhận thức 3D

Họ tên: Đặng Thanh Hải  ·  MSSV: 2A202603570  ·  Ngày: 08/12/2026

Số liệu lấy từ `src/robot/results.json`, `src/robot/results/*.csv` và `src/robot/results/ground_choice.json`, sinh bằng `python run_all.py all` và `python run_all.py ground --seeds 5 6 7 8 9 --threshold 0.1 --eps 0.4 --out results/ground_choice.json`. Sai số round-trip back-project → project trên seed 0 là `0.0` m (69870 pixel hợp lệ).

## 1. Depth và median scaling

| predictor `noisy` | AbsRel | RMSE (m) | δ1 | scale |
|---|---|---|---|---|
| none | 0.2000 | 1.1610 | 0.4993 | 1.0000 |
| median | 0.0419 | 0.2994 | 1.0000 | 1.2671 |

Sai số 3D sau căn chỉnh: `xyz_median_m` = 0.1503, `xyz_p95_m` = 0.6909 (predictor `noisy`).

- **Robot sai tối đa bao nhiêu mét?** Sau khi căn chỉnh, 95 % điểm 3D sai dưới **0.69 m**, còn điểm trung vị sai khoảng 0.15 m. Cảnh trải từ 1.38 m đến 9.03 m. Nhiễu 5 % tỉ lệ với khoảng cách, và sai số 3D còn nhân thêm độ dài tia ‖r‖ ở rìa ảnh, nên đuôi p95 nằm ở các điểm xa và ở mép ảnh. 0.69 m là quá lớn để robot đi sát vật dựa vào số này.
- **Vì sao nhân median khi chấm?** Predictor `noisy` lệch thang đo ×0.8, nên hàng `none` có AbsRel 0.2000 và δ1 chỉ 0.4993: phần lớn sai số là do sai tỉ lệ toàn cục, không phải do hình dạng. Nhân `scale = median(gt)/median(pred) = 1.2671` (≈ 1/0.8 = 1.25) bỏ phần sai tỉ lệ đó. Khi đó AbsRel còn 0.0419 ≈ mức nhiễu 5 %. Cách này cho phép so chất lượng *hình dạng* depth giữa các mô hình mà không phạt sai thang đo, theo đúng giao thức KITTI/monodepth2.
- **Vì sao không phải độ chính xác khi chạy thật?** `scale` được tính từ **GT của chính khung hình đó**. Robot không có GT dày khi chạy, nên con số dùng được là hàng `none` (AbsRel 0.2000, RMSE 1.161 m), trừ khi có cảm biến khác (LiDAR, stereo, odometry) để ước lượng thang đo. Số sau median scaling là cận dưới lạc quan.

## 2. Mô hình tương đối và điểm thưa

| predictor `relative` | AbsRel | δ1 |
|---|---|---|
| none | 0.7454 | 0.0000 |
| median | 0.1222 | 0.9434 |
| lsq_depth | 0.0786 | 0.9241 |
| lsq_disparity | 0.0397 | 1.0000 |

**Vì sao `lsq_disparity` tốt hơn?** Predictor `relative` trả về inverse depth dạng `a/depth + b`, tức đúng tới một phép affine **trên disparity**. Depth tương ứng là `1/(s·d + t)`, không viết được thành `α·d + β`, nên:
- `none` lấy `1/pred` làm depth và sai cả tỉ lệ lẫn độ dời: AbsRel 0.7454, δ1 = 0.
- `median` chỉ sửa một tỉ lệ, còn độ dời `b` để lại sai số phụ thuộc khoảng cách: AbsRel 0.1222.
- `lsq_depth` khớp hai tham số nhưng sai mô hình (affine trên depth). Sai số giảm xuống AbsRel 0.0786, nhưng δ1 lại thấp hơn `median` (0.9241) vì đường thẳng xấp xỉ một hàm hyperbol nên lệch nhiều ở hai đầu dải depth.
- `lsq_disparity` khớp `s·pred + t ≈ 1/gt`, đúng mô hình sinh dữ liệu. Phần sai hệ thống biến mất, chỉ còn nhiễu: AbsRel 0.0397, bằng mức của `noisy` sau căn chỉnh (0.0397).

**Mô hình metric** (vd. Depth Anything V2 Metric) đã cho depth theo mét. Nếu nó chỉ lệch thang đo thì median scaling (hoặc `lsq_depth`) là đủ, không cần khớp trên disparity. Khi báo cáo, phải ghi cả hàng `none`, vì đó là số dùng được khi không có GT.

**2b.** Căn chỉnh chỉ bằng điểm LiDAR thưa (`sparse_align`, predictor `relative`, trung bình seed 0–4):

| căn bằng | % pixel | AbsRel | xyz_p95 (m) |
|---|---|---|---|
| gt_dense | 90.98 | 0.0397 | 0.6929 |
| sparse, mỗi 6 hàng | 7.54 | 0.0397 | 0.6933 |
| sparse, mỗi 12 hàng | 3.76 | 0.0398 | 0.6946 |
| sparse, mỗi 24 hàng | 1.88 | 0.0399 | 0.6944 |

**Mật độ thấp nhất chấp nhận được:** trên dữ liệu tổng hợp, ngay cả **1.88 %** pixel (mỗi 24 hàng) cũng chỉ làm AbsRel tăng từ 0.0397 lên 0.0399 và `xyz_p95_m` tăng 0.0015 m. Hai tham số `s`, `t` chỉ cần vài nghìn điểm là ước lượng gần chính xác, nên tôi chấp nhận mức 1.88 %. Để an toàn trên dữ liệu thật, tôi chọn mức **3.76 %** (mỗi 12 hàng).

**Vì sao có thể không giữ trên dữ liệu thật?** Ở đây nhiễu độc lập từng pixel và mô hình sinh dữ liệu đúng là affine trên disparity, nên mọi tập con đều cho cùng `s`, `t`. Thực tế có ba điểm khác:
- Sai số của mô hình học sâu có tương quan theo vùng (mép vật, bề mặt phản xạ, vùng tối).
- Điểm LiDAR dồn vào vài hàng nên chỉ phủ một dải độ sâu.
- LiDAR và camera lệch hiệu chuẩn hoặc lệch thời gian.

Khi đó vài hàng LiDAR có thể kéo `s`, `t` theo một vùng không đại diện. TUM (Q5) cho thấy dữ liệu thật cần nhiều điểm hơn: 1 % điểm có AbsRel 0.0281, gấp ba lần mức 10 % điểm (0.0088).

## 3. Ngưỡng mặt đường

Trung bình trên seed tuning 0–4. Các cột này chỉ phụ thuộc `threshold`, giống nhau cho mọi `eps`.

| threshold | ground_recall | object_points_lost | low_obstacle_points_lost |
|---|---|---|---|
| 0.1 | 0.9665 | 0.0270 | 0.2286 |
| 0.15 | 0.9883 | 0.0505 | 0.4390 |
| 0.2 | 0.9957 | 0.0759 | 0.5866 |
| 0.3 | 0.9999 | 0.1291 | 0.9798 |

**Đánh đổi.** Ngưỡng càng lớn thì dải quanh mặt phẳng bị coi là mặt đường càng dày:
- `ground_recall` tăng từ 0.9665 lên 0.9999. Mặt đường hơi cong và hơi dốc, nên ngưỡng nhỏ bỏ sót phần mặt đường lệch khỏi mặt phẳng.
- Cái giá là phần chân của mọi vật bị xoá theo. `object_points_lost` tăng gần 5 lần (0.0270 → 0.1291).
- `low_obstacle_points_lost` tăng mạnh nhất (0.2286 → 0.9798), vì chướng ngại thấp chỉ cao 0.2–0.35 m. Ở threshold 0.3, gần như toàn bộ chướng ngại thấp biến mất trước khi gom cụm.
- Mặt đường sót lại ở ngưỡng nhỏ tạo thêm cụm giả (34.0 box/khung ở 0.1/0.4 so với 21.6 ở 0.3/0.4), nên precision giảm.

**Ngưỡng chấp nhận cho robot phải tránh vật thấp: `threshold = 0.1`.** Đây là ngưỡng duy nhất giữ được hơn 3/4 điểm của chướng ngại thấp (mất 22.9 %). Ở 0.15 đã mất 43.9 %, tức gần một nửa vật thấp có nguy cơ không thành cụm. Box giả do mặt đường sót lại làm robot đi chậm hoặc vòng tránh thừa. Va vào một vật thấp không thấy thì nguy hiểm hơn nhiều.

## 4. DBSCAN và box

**Số box mỗi khung lớn hơn số box nhãn.** Trên seed 5–9, cấu hình mặc định (0.15/0.6) cho **38.2 box/khung**, trong khi chỉ có **9.2 box nhãn/khung**. Cấu hình chọn (0.1/0.4) cho 35.2 box/khung. Có ba lý do:
1. Cột, tường và chướng ngại thấp là vật thật nhưng không có nhãn, nên mọi cụm trên chúng là FP.
2. Mặt đường còn sót (do mặt đường cong hoặc ngưỡng nhỏ) tạo thành các mảng điểm đủ dày để DBSCAN coi là cụm.
3. Một vật bị tách thành nhiều cụm. LiDAR quét theo vòng, nên trên một ô tô xa, các vòng cách nhau hơn `eps` và mỗi đoạn vòng thành một cụm riêng. Bức tường dài cũng bị cắt thành nhiều cụm.

Box thẳng trục (yaw = 0) ôm hình chữ L của ô tô xoay có IoU thấp với box nhãn xoay. Vì vậy `mean_iou` chỉ khoảng 0.49–0.50, và phải dùng ngưỡng ghép BEV IoU 0.3.

**Khi nào gộp, khi nào tách?**
- **Gộp:** hai vật cách nhau (trên mặt đất đã xoá) ít hơn `eps`, ví dụ người đứng cạnh ô tô, hai xe đỗ sát nhau. Ở cùng ngưỡng 0.1, `eps` lớn (0.6, 0.8) còn nối các mảng mặt đường sót lại với nhau và với vật, nên precision giảm (0.0657 và 0.0774 so với 0.1412 ở eps 0.4).
- **Tách:** khoảng cách giữa các điểm kề nhau trên cùng một vật lớn hơn `eps`. Điều này xảy ra ở xa (vòng quét thưa), khi vật bị che một phần, hoặc khi ngưỡng mặt đường lớn xoá mất phần chân nối hai nửa vật.

**`eps` theo khoảng cách.** Với LiDAR quay, khoảng cách giữa hai vòng kề nhau tăng xấp xỉ tuyến tính theo tầm `r` (≈ `r·Δθ`, với Δθ là góc giữa hai tia dọc). Vì vậy `eps` nên tăng theo khoảng cách, ví dụ `eps(r) = max(eps_min, k·r)`, với `k` cỡ vài lần `Δθ`. Gần thì dùng `eps` nhỏ để không gộp vật sát nhau, xa thì `eps` lớn để không tách vật thưa điểm. Một cách tương đương là gom cụm trong toạ độ cầu hoặc ảnh range (theo chỉ số vòng và góc phương vị) thay vì toạ độ Descartes.

## 5. Stereo và ảnh thật

| SGBM (chọn trên seed 0–4) | numDisparities | blockSize | độ phủ | AbsRel | xyz_p95 (m) |
|---|---|---|---|---|---|
| seed 5–9, có kết cấu | 32 | 7 | 0.8935 | 0.0428 | 0.6708 |
| seed 5–9, không kết cấu | 32 | 7 | 0.7721 | 0.2884 | 4.7306 |

Cấu hình được chọn trên seed 0–4 theo luật: `xyz_p95_m` nhỏ nhất trong các cấu hình có độ phủ ≥ 0.8. Trên tuning, 32/7 có độ phủ 0.8922, AbsRel 0.0435 và p95 0.6845 m.
- `numDisparities = 16` phủ nhiều hơn (0.92) nhưng AbsRel khoảng 0.075–0.083. Disparity tối đa 16 px ứng với `z_min = f·B/16 = 207.85·0.12/16 ≈ 1.56 m`, nên vật gần hơn mức đó (hộp gần ở khoảng 1.4 m) bị khớp sai.
- `48` có độ phủ thấp hơn (0.845), vì SGBM bỏ dải 48 cột bên trái ảnh, nơi không tìm được điểm tương ứng.
- `32` cho `z_min = 0.78 m`, đủ cho cảnh này. `blockSize 7` làm mượt hơn 3/5 nên đuôi p95 thấp nhất.

**Vì sao ảnh không kết cấu hỏng?** SGBM so khớp khối pixel dọc theo hàng. Trên mặt màu phẳng, mọi vị trí trong dải disparity có chi phí khớp gần như bằng nhau, nên điểm tương ứng không xác định được. Chỉ mép vật và vùng có bóng đổ là còn thông tin. Kết quả là SGBM khớp ngẫu nhiên hoặc lan disparity sai qua mặt phẳng nhờ số hạng mượt P1/P2: AbsRel tăng từ 0.0428 lên 0.2884, δ1 còn 0.558, `xyz_p95_m` lên 4.73 m. Độ phủ vẫn 0.77, tức SGBM vẫn trả ra depth (sai) thay vì báo thiếu, và đó là kiểu hỏng nguy hiểm nhất.

**TUM** (8 khung thật, chỉ chấm pixel không dùng làm đầu vào):

| TUM | 1 % | 5 % | 10 % |
|---|---|---|---|
| nearest: RMSE / xyz_p95 | 0.1453 / 0.1414 | 0.0922 / 0.0539 | 0.0718 / 0.0329 |
| linear: RMSE / xyz_p95 | 0.1268 / 0.2621 | 0.0811 / 0.1179 | 0.0639 / 0.0718 |

**Vì sao RMSE và p95 xếp hạng ngược nhau?** Ở mọi mật độ, `linear` có RMSE thấp hơn (ví dụ 0.0639 so với 0.0718 ở 10 %) nhưng `xyz_p95_m` cao gấp khoảng hai lần `nearest` (0.0718 so với 0.0329).
- Trên mặt phẳng và mặt cong trơn, nội suy tuyến tính xấp xỉ tốt hơn bậc thang của nearest. Đa số pixel sai ít hơn (median 0.0023 m so với 0.0036 m), nên RMSE thấp hơn.
- Ở mép vật, `linear` bắc cầu giữa tiền cảnh và hậu cảnh, tạo ra các điểm "bay" lơ lửng giữa hai mặt, sai đến hàng chục cm. Các điểm này ít nhưng nằm đúng ở đuôi phân phối, nên p95 tăng.
- `nearest` luôn gán depth của một điểm thật ở gần. Ở mép nó có thể chọn nhầm phía, nhưng điểm đó vẫn nằm trên một bề mặt có thật.

**Robot nên tin chỉ số nào?** Nên tin **`xyz_p95_m`**, và chọn `nearest` (hoặc nội suy có nhận biết mép). Va chạm và lập kế hoạch đường đi phụ thuộc vào các điểm sai nhiều nhất ở mép vật. Một điểm bay giữa không trung có thể tạo vật cản ảo hoặc che mất khe trống. RMSE trung bình hoá và giấu đúng các lỗi đó.

## 6. Đề xuất và rủi ro

| Thiết lập | threshold | eps | P | R | F1 | low lost |
|---|---|---|---|---|---|---|
| mặc định, seed 5–9 | 0.15 | 0.6 | 0.1937 | 0.8043 | 0.3122 | 0.4547 |
| chọn trên seed 0–4, báo trên seed 5–9 | 0.1 | 0.4 | 0.1648 | 0.6304 | 0.2613 | 0.2734 |

Để tham khảo: cấu hình F1 cao nhất trên seed 0–4 là 0.3/0.8 (F1 tuning 0.5045). Trên seed 5–9 nó đạt P 0.4933, R 0.8043, F1 0.6116, nhưng `low_obstacle_points_lost` = **0.9237**. Số cuối của cấu hình chọn (0.1/0.4) lấy từ `results/ground_choice.json`: mean IoU 0.4995, 35.2 box/khung so với 9.2 box nhãn, ground recall 0.9685, object points lost 0.0412.

**Lý do chọn (chỉ dùng seed 0–4).** Mục tiêu là robot tránh được vật thấp, nên tiêu chí đầu tiên là `low_obstacle_points_lost` nhỏ, F1 chỉ là tiêu chí thứ hai.
1. Trên seed 0–4, `threshold = 0.1` có `low_obstacle_points_lost` thấp nhất (0.2286, so với 0.4390 ở 0.15 và 0.9798 ở 0.3) và `object_points_lost` thấp nhất (0.0270).
2. Ở threshold 0.1, `eps = 0.4` có F1 cao nhất (0.2308 so với 0.1203 và 0.1385), precision cao nhất (0.1412) và ít box giả nhất (34.0 so với 82.2 và 64.6 box/khung). `eps` lớn hơn nối các mảng mặt đường sót lại thành nhiều cụm giả.
3. Tôi không chọn 0.3/0.8 dù F1 cao nhất. Nó đạt F1 cao bằng cách xoá gần hết chướng ngại thấp (vật không có nhãn nên không bị phạt FN). Với robot, đó là lỗi an toàn bị metric che đi.

Seed 5–9 chỉ dùng để báo số, không dùng để chọn. Trên seed 5–9, cấu hình chọn giữ hướng đánh đổi như trên tuning: `low lost` giảm từ 0.4547 (mặc định) xuống 0.2734. Đổi lại, recall giảm từ 0.8043 xuống 0.6304 (17 FN so với 9) và F1 giảm từ 0.3122 xuống 0.2613. `eps = 0.4` tách vật ở xa thành nhiều mảnh nên mất một số box khớp. Đây là cái giá tôi chấp nhận. Bước tiếp theo nên là `eps` tăng theo khoảng cách (Q4) để lấy lại recall ở xa mà không mất vật thấp ở gần.

**Rủi ro khi chuyển sang dữ liệu thật (KITTI/VinFast).** Mặt đường thật không phải một mặt phẳng: có dốc, lề, gờ giảm tốc, vỉa hè cao 10–15 cm. Một mặt phẳng RANSAC toàn cục với `threshold = 0.1` sẽ xử lý sai theo hai hướng. Ở vùng dốc, mặt đường lệch khỏi mặt phẳng hơn 0.1 m và thành hàng loạt cụm giả. Ở vùng khác, vỉa hè và vật thấp nằm trong dải 0.1 m và bị xoá. Thêm vào đó, LiDAR thật có nhiễu đo, phản xạ kém trên bề mặt tối và ướt, và mật độ điểm khác dữ liệu tổng hợp, nên cặp (0.1, 0.4) có thể không còn tối ưu. Cần đo lại trên ít nhất 20 khung thật, và cân nhắc tách mặt đường theo vùng (Patchwork++, `--ground patchwork`) thay cho một mặt phẳng duy nhất.

## Bonus (nếu làm)

Không làm.

## Dùng AI

Dùng Claude Code (trợ lý AI) để đọc yêu cầu lab, gợi ý cài đặt các TODO 1–9 theo docstring và README, chạy test, `run_all.py` và `verify.py`, và soạn nháp báo cáo từ số trong `results.json` và `results/*.csv`. Tôi đã đọc lại code và kiểm tra các số trong báo cáo khớp với file kết quả.
