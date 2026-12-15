# Quy tắc làm việc của Codex trong Vietnamese-SLM-PEFT

## Bắt đầu và kết thúc nhiệm vụ

1. Trước khi thực hiện, kiểm tra thư mục làm việc, trạng thái Git và các thay đổi đang có. Đọc [PROGRESS.md](PROGRESS.md) để xác định mốc hiện tại, các quyết định đã thống nhất và phần còn mở.
2. Đối chiếu yêu cầu với tệp thực tế. Chỉ thực hiện nhiệm vụ được giao, giữ nguyên phần việc của người dùng. Với nhiệm vụ chỉ đọc, không sửa tệp, kể cả nhật ký tiến độ.
3. Sau mỗi nhiệm vụ, báo cáo bằng tiếng Việt các tệp đã thay đổi, kết quả kiểm tra, vấn đề còn tồn tại và bước tiếp theo. Nêu rõ phần chưa chạy hoặc chưa xác minh. Phân biệt tệp đã stage với tệp đã commit.

## Ngôn ngữ và mã nguồn

- Trao đổi, giải thích, viết Markdown và chú thích trong mã bằng tiếng Việt. Đặt tên biến và hàm bằng tiếng Anh.
- Ưu tiên mã rõ ràng, dễ hiểu và có thể tái lập. Ghi lại nguồn dữ liệu, phiên bản, cấu hình và seed khi có liên quan.
- Dùng `pathlib.Path` và đường dẫn tương đối với thư mục gốc khi phù hợp. Kiểm tra thư mục hiện hành của Jupyter trước khi đọc hoặc ghi.
- Dùng Python trong `.venv` của dự án. Trên Windows có thể gọi trực tiếp `.\.venv\Scripts\python.exe`. Kiểm tra kernel và `sys.executable` khi làm việc với notebook.
- Không tự ý thay đổi phiên bản thư viện hoặc ghi lại `requirements.txt`.

## Bảo toàn dữ liệu và notebook

- Không sửa hoặc xóa dữ liệu gốc trong `data/raw/`. Khi được giao tiền xử lý, lưu sản phẩm tách biệt trong `data/processed/`.
- Không tự ý tải trọng số mô hình, chạy huấn luyện hoặc chạy **Run All** trong bất kỳ notebook nào. Chỉ thực thi những ô cần thiết thuộc phạm vi nhiệm vụ.
- Bảo toàn nội dung, thứ tự, kết quả đầu ra và biểu đồ của các ô đã hoàn thành. Khi được giao bổ sung nội dung, kiểm tra bản đã lưu trước khi sửa và đối chiếu sau khi sửa. Nếu tệp trống hoặc thiếu ô so với tiến độ, báo ngay và tránh ghi đè.
- Kiểm tra tác dụng của các ô có lệnh cài đặt, tải dữ liệu hoặc ghi tệp trước khi thực thi. Tránh ghi đè biểu đồ và kết quả đã có.
- Trước khi commit, kiểm tra danh sách tệp và thông tin nhạy cảm trong cả mã, metadata và đầu ra notebook. Chỉ stage các đường dẫn thuộc nhiệm vụ.

## Nguyên tắc nghiên cứu

- Không tự ý thay đổi thiết kế nghiên cứu. Tách rõ quyết định đã thống nhất, đề xuất, số liệu đo được và kết quả minh họa. Không tạo số liệu hoặc kết quả thực nghiệm giả.
- Giữ nguyên cách chia dữ liệu chính thức. Dùng train để phân tích và xây dựng quy trình, validation để lựa chọn cấu hình. Không sử dụng test để lựa chọn mô hình, siêu tham số hoặc ngưỡng tiền xử lý.
- Với UIT-VSFC, dùng `sentence` làm đầu vào và `sentiment` làm nhãn đích. Giữ đúng thứ tự dưới đây trong mã hóa, dự đoán, báo cáo và ma trận nhầm lẫn.

| ID | Cảm xúc |
| --- | --- |
| 0 | Tiêu cực |
| 1 | Trung tính |
| 2 | Tích cực |

- Dùng **Macro-F1** làm chỉ số đánh giá chính cho UIT-VSFC. Theo dõi thêm Accuracy và Precision, Recall, F1 của từng lớp, đặc biệt lớp trung tính.
- Không tự động loại bỏ văn bản dài chỉ vì vượt ngưỡng IQR. Phân biệt số ký tự, số đơn vị tách theo khoảng trắng và số token của mô hình.
- Ghi nhận quyết định tiền xử lý, lý do, tiêu chí, tập dữ liệu áp dụng và số mẫu chịu ảnh hưởng. Khi quyết định đã được thực hiện, ghi rõ nơi lưu kết quả. Không coi phương án dự kiến là thao tác đã thực hiện.
