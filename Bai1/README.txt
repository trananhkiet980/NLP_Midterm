🧩 Cấu trúc thư mục dự án Phân loại văn bản Toxic
📁 outputs/

Chứa các kết quả trực quan hóa của mô hình:
- confusion_matrices/: Lưu trữ các ảnh biểu diễn ma trận nhầm lẫn (Confusion Matrix) để so sánh hiệu năng giữa các thuật toán.
- precisions/: Lưu trữ các biểu đồ/ảnh so sánh độ chính xác (Precision) giữa các mô hình.

📘 Embedding.ipynb

Chứa mã nguồn xây dựng mô hình phân loại văn bản toxic sử dụng PhoBERT Embedding kết hợp với Gaussian Classifier.
Notebook này tập trung vào việc tối ưu hóa đặc trưng ngôn ngữ và đánh giá độ hiệu quả của embedding trong bài toán phân loại.

📗 main.ipynb

Chứa mã nguồn xây dựng mô hình phân loại văn bản toxic bằng nhiều thuật toán khác nhau như:
Logistic Regression
Decision Tree
Gaussian Naive Bayes
Và các thuật toán truyền thống khác.
Notebook này cho phép so sánh hiệu năng giữa các mô hình.

📄 manual_label.csv

Tập dữ liệu đã được gán nhãn thủ công, dùng để huấn luyện và đánh giá mô hình phân loại.

📄 reddit_comments.csv

Tập dữ liệu thô ban đầu được thu thập từ Reddit, chứa các bình luận chưa qua xử lý.

🐍 scraper.py

Mã nguồn thu thập dữ liệu Reddit và lưu vào file reddit_comments.csv