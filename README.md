# Predicting Credit Card Fraud — bài nộp 0.95020

## Kết quả đã được Kaggle chấm

| Bài nộp | Public ROC AUC |
| --- | ---: |
| CSV tái tạo tại VS Code: `submission_trial_three_seed_blend50_100.csv` | **0.95020** |
| CSV từ lần thử Kaggle trước, cùng tên | 0.95016 |

Cuộc thi: **Playground Series S6E11 — Predicting Credit Card Fraud**. Mục tiêu 0.95000 đã đạt. Đây là **điểm Public** của file đã nộp, không phải cam kết rằng mỗi lần chạy lại sẽ nhận cùng điểm hoặc là Private Score.

## Cấu trúc 8 notebook hiện có

| Notebook | Nhiệm vụ |
| --- | --- |
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Kiểm tra dữ liệu, nhãn, thiếu dữ liệu và kiểu cột |
| [`02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb) | Chuẩn hóa 24 cột gốc và xác định 18 khóa target encoding |
| [`03_data_preparation.ipynb`](notebooks/03_data_preparation.ipynb) | Kiểm tra 5 fold theo seed và chống rò rỉ nhãn |
| [`04_baseline_modeling.ipynb`](notebooks/04_baseline_modeling.ipynb) | Huấn luyện seed 42 với smooth 50 (5 model) |
| [`05_feature_engineering_evaluation.ipynb`](notebooks/05_feature_engineering_evaluation.ipynb) | Huấn luyện smooth 100 và kiểm tra blend 50/100 |
| [`06_final_ensemble.ipynb`](notebooks/06_final_ensemble.ipynb) | Dùng cấu hình tốt nhất, gộp 3 seed × 2 smooth |
| [`07_model_evaluate.ipynb`](notebooks/07_model_evaluate.ipynb) | Đánh giá OOF và đối chiếu kết quả tham chiếu |
| [`08_submission.ipynb`](notebooks/08_submission.ipynb) | Căn ID và xuất CSV bài nộp |

Không có notebook mới. Chạy `01` đến `08` theo thứ tự trong **cùng phiên** để thấy đủ quá trình. Nếu chỉ cần huấn luyện từ phiên mới, notebook **06 chạy độc lập** từ dữ liệu gốc và tự huấn luyện các fold chưa có checkpoint; sau đó chạy **07** và **08** trong cùng phiên. Không cần các file `predictions.npz` của phiên Kaggle cũ. Khi chạy trên Kaggle, gắn dữ liệu cuộc thi làm Input. Khi chạy ở VS Code, đặt `train.csv`, `test.csv`, `sample_submission.csv` trong `data/`.

Đầu ra trên Kaggle: `/kaggle/working/submission_trial_three_seed_blend50_100.csv`. Đầu ra cục bộ: `submissions/submission_trial_three_seed_blend50_100.csv`. Checkpoint được lưu dưới thư mục `reproduce_three_seed_blend50_100`, giúp tiếp tục trong **cùng phiên**. Phiên Kaggle mới có thể xóa các checkpoint này.

## Quy trình

1. Chỉ đọc `train.csv`, `test.csv`, `sample_submission.csv` của cuộc thi. Không dùng dữ liệu bên ngoài hoặc LLM trong quá trình dự đoán.
2. Giữ 24 cột đầu vào gốc; chuẩn hóa 5 cột phân loại, 6 cột nhị phân và các cột số.
3. Tạo 18 khóa target encoding: 5 khóa phân loại, 12 khóa từ 6 cột số làm tròn ở 0 và 2 chữ số, và `cvv_retry_count`.
4. Dùng 5-fold CV theo từng seed. Target encoder chỉ học trên phần train của fold, còn `fit_transform` cross-fit bên trong phần train để tránh rò rỉ nhãn.
5. Huấn luyện XGBoost cho 3 seed (`42`, `2026`, `314159`) và 2 mức smoothing (`50`, `100`): tổng cộng 30 lần fit.
6. Lấy trung bình dự đoán test qua 5 fold và 6 tổ hợp seed/smooth. Ghép kết quả với `sample_submission.csv` theo `id` rồi xuất CSV.

Lần thử Kaggle trước có **OOF ROC AUC ≈ 0.949594** và Public **0.95016**. Bản 3 seed chỉ dùng smooth 50 đạt OOF ≈ 0.949579. Lần tái tạo cục bộ từ chuỗi notebook hiện tại đã chạy đủ **30 mô hình**, có **OOF ROC AUC = 0.949577081**, và CSV được Kaggle chấm **Public 0.95020** theo ảnh kết quả ngày 29/11/2026. OOF và Public được tính trên các phần dữ liệu khác nhau; lần chạy mới có OOF thấp hơn một chút nhưng Public cao hơn. Điểm Private chưa được xác nhận.

## Môi trường

Xem [`requirements.txt`](requirements.txt). Huấn luyện đủ 30 mô hình trên CPU có thể mất nhiều giờ. Không cần các notebook hoặc artifact của những hướng thử nghiệm trước.
