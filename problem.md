Dựa trên nội dung tài liệu bạn cung cấp, dưới đây là trích xuất chi tiết **phần thực nghiệm (Experimental Part/ Numerical Examples)** của nghiên cứu. Phần này nằm ở **Mục IV (NUMERICAL EXAMPLE)**.

Thông tin này rất quan trọng để bạn sử dụng làm mẫu so sánh (benchmark) cho phương pháp của mình, bao gồm bài toán cụ thể, các tham số mạng nơ-ron và dữ liệu kết quả.

---

### 1. Thiết lập chung (General Setup)

Trước khi đi vào ví dụ cụ thể, tác giả sử dụng các thiết lập thống nhất cho phần thực nghiệm:

*   **Công cụ:** Chương trình được viết bằng ngôn ngữ Python.
*   **Kiến trúc mạng:** Mạng nơ-ron truyền thẳng 3 lớp (3-layer feedforward neural network):
    *   1 lớp đầu vào.
    *   1 lớp ẩn (Hidden layer).
    *   1 lớp đầu ra.
*   **Hàm kích hoạt (Activation function):** Tanh-Sigmoid.
*   **Thuật toán tối ưu:** L-BFGS (Broyden-Fletcher-Goldfarb-Shanno) để cực tiểu hóa hàm sai số.
*   **Dữ liệu huấn luyện:** 10 điểm cách đều nhau trong miền $[0, 1]$.

---

### 2. Ví dụ 4.1 (Example 4.1)

Đây là bài toán đầu tiên được giải quyết trong nghiên cứu.

**Bài toán:**
Giải phương trình vi phân phân cấp với bài toán Cauchy.
*   Phương trình: $D_{0+}^{0.5} y(x) = -\frac{2}{\sqrt{\pi}} x^{0.5} + y(x)$ *(Lưu ý: Công thức trong file PDF gốc bị lỗi ký tự, đây là dạng chuẩn thường gặp trong các bài toán này khớp với nghiệm giải tích)*.
    *   Trong tài liệu OCR ghi nhận: `( ) ( ) ( ) ( ) ( ) 0.5 0.5 2 , [0,1] d y x x x y x dx π = - + ∈`.
*   Điều kiện đầu: $D_{0+}^{-0.5} y(0) = 0$.
*   **Nghiệm giải tích (Nghiệm đúng):** $y(x) = x$.

**Thiết lập mô hình:**
*   Số nút lớp ẩn: **6 nút**.
*   Giá trị $\alpha$ được kiểm tra: $\alpha = 0.5; 0.75; 0.95$.

**Dữ liệu kết quả (Sample để so sánh):**
Bảng dưới đây thể hiện sự so sánh giữa nghiệm giải tích và nghiệm ANN tại các điểm khác nhau trong miền $[0, 1]$. Đây là dữ liệu bạn có thể dùng để so sánh độ chính xác của phương pháp mình.

**Bảng 1: Kết quả cho $\alpha = 0.75$**

| x | Nghiệm giải tích (Analytical) | Nghiệm ANN (ANN) | Sai số (Error) |
|---|---|---|---|
| 0.1 | 0.1 | 0.098366 | 0.001634 |
| 0.2 | 0.2 | 0.199878 | 0.000122 |
| 0.3 | 0.3 | 0.299794 | 0.000206 |
| 0.4 | 0.4 | 0.398923 | 0.001077 |
| 0.5 | 0.5 | 0.498303 | 0.001697 |
| 0.6 | 0.6 | 0.598746 | 0.001254 |
| 0.7 | 0.7 | 0.699843 | 0.000157 |
| 0.8 | 0.8 | 0.798521 | 0.001479 |
| 0.9 | 0.9 | 0.898314 | 0.001686 |
| 1.0 | 1.0 | 0.999891 | 0.000109 |

---

### 3. Ví dụ 4.2 (Example 4.2)

Ví dụ này phức tạp hơn và kiểm tra ảnh hưởng của số lượng nút ẩn.

**Bài toán:**
*   Phương trình: $D_{0+}^{0.75} y(x) = 1.76522 x^{1.25}$. *(Dựa trên nghiệm giải tích $y=x^2$ và đạo hàm Riemann-Liouville)*.
    *   Trong tài liệu OCR ghi nhận: `( ) 0.75 1.25 2 0.75 1.76522 , [0,1] d y x x x y x dx = - + ∈`.
*   Điều kiện đầu: $D_{0+}^{-0.25} y(0) = 0$.
*   **Nghiệm giải tích (Nghiệm đúng):** $y(x) = x^2$.

**Thiết lập mô hình:**
*   Số nút lớp ẩn: Thử nghiệm với **6, 10, và 20 nút**.
*   Tham số $\alpha = 0.75$.

**Dữ liệu kết quả (Sample để so sánh):**
Bảng dưới đây cho thấy kết quả với các cấu hình mạng khác nhau. Bạn có thể sử dụng cột "Analytical" làm chuẩn và so sánh kết quả phương pháp của bạn với cột "ANN" tương ứng.

**Bảng 2: Kết quả cho $\alpha = 0.75$**

| x | Nghiệm giải tích | Nghiệm ANN (6 nút) | Nghiệm ANN (10 nút) | Nghiệm ANN (20 nút) | Sai số (6 nút) | Sai số (10 nút) | Sai số (20 nút) |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.01 | 0.007909 | 0.006169 | 0.001865 | 0.002091 | 0.003831 | 0.008135 |
| 0.2 | 0.04 | 0.038518 | 0.040343 | 0.032515 | 0.001482 | 0.000343 | 0.007485 |
| 0.3 | 0.09 | 0.088754 | 0.089418 | 0.082107 | 0.001246 | 0.000582 | 0.007893 |
| 0.4 | 0.16 | 0.158841 | 0.156785 | 0.151414 | 0.001159 | 0.003215 | 0.008586 |
| 0.5 | 0.25 | 0.248075 | 0.245666 | 0.240878 | 0.001925 | 0.004334 | 0.009122 |
| 0.6 | 0.36 | 0.357482 | 0.357688 | 0.349838 | 0.002518 | 0.002312 | 0.010162 |
| 0.7 | 0.49 | 0.488902 | 0.49035 | 0.479006 | 0.001098 | 0.00035 | 0.010994 |
| 0.8 | 0.64 | 0.637378 | 0.635568 | 0.62793 | 0.002622 | 0.004432 | 0.01207 |
| 0.9 | 0.81 | 0.80724 | 0.806306 | 0.796375 | 0.00276 | 0.003694 | 0.013625 |
| 1.0 | 1.00 | 0.998708 | 0.999117 | 0.987286 | 0.001292 | 0.000883 | 0.012714 |

### Tóm tắt để sử dụng cho phần so sánh của bạn:

1.  **Hàm mục tiêu:** Bạn có thể sử dụng hai bài toán trên (Nghiệm $y=x$ và $y=x^2$) để chạy phương pháp của mình.
2.  **Điểm kiểm tra (Test points):** Sử dụng 10 điểm rời rạc từ 0.1 đến 1.0 (bước nhảy 0.1) như trong các bảng trên.
3.  **Thước đo so sánh:** So sánh sai số tuyệt đối (Absolute Error) giữa phương pháp của bạn và phương pháp ANN trong bảng.
4.  **Lưu ý:** Nghiên cứu này sử dụng đạo hàm Riemann-Liouville, hãy đảm bảo phương pháp của bạn cũng giải bài toán trên cùng một loại đạo hàm phân cấp này để so sánh công bằng.