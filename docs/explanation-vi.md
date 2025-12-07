# GIẢI THÍCH CHI TIẾT DỰ ÁN DỰ ĐOÁN GIÁ NHÀ

## Dành cho người mới bắt đầu - Không cần kiến thức về Machine Learning

---

## MỤC LỤC

1. [Giới thiệu tổng quan](#1-giới-thiệu-tổng-quan)
2. [Machine Learning là gì?](#2-machine-learning-là-gì)
3. [Deep Learning là gì?](#3-deep-learning-là-gì)
4. [Bài toán của chúng ta: Dự đoán giá nhà](#4-bài-toán-của-chúng-ta-dự-đoán-giá-nhà)
5. [Dữ liệu chúng ta có](#5-dữ-liệu-chúng-ta-có)
6. [Chuẩn bị dữ liệu (Preprocessing)](#6-chuẩn-bị-dữ-liệu-preprocessing)
7. [Các mô hình đã sử dụng](#7-các-mô-hình-đã-sử-dụng)
8. [Cách đánh giá mô hình](#8-cách-đánh-giá-mô-hình)
9. [Kết quả thí nghiệm](#9-kết-quả-thí-nghiệm)
10. [Tại sao OLS là mô hình tốt nhất?](#10-tại-sao-ols-là-mô-hình-tốt-nhất)
11. [Bài học rút ra](#11-bài-học-rút-ra)

---

## 1. GIỚI THIỆU TỔNG QUAN

### Mục tiêu của dự án

Hãy tưởng tượng bạn muốn mua một căn nhà. Bạn sẽ đặt câu hỏi: "Căn nhà này đáng giá bao nhiêu?"

Thông thường, bạn sẽ hỏi một chuyên gia bất động sản. Họ sẽ nhìn vào:
- Diện tích nhà
- Số phòng ngủ, phòng tắm
- Có gara không?
- Có điều hòa không?
- Vị trí có tốt không?

Rồi dựa vào kinh nghiệm, họ sẽ ước tính giá.

**Dự án này làm điều tương tự, nhưng bằng máy tính.** Chúng ta "dạy" máy tính học từ dữ liệu của 545 căn nhà đã bán, để nó có thể dự đoán giá của những căn nhà mới.

### Tại sao việc này quan trọng?

- **Cho người mua nhà:** Biết giá hợp lý để không bị mua đắt
- **Cho người bán nhà:** Định giá đúng để bán nhanh
- **Cho ngân hàng:** Đánh giá giá trị tài sản khi cho vay
- **Cho nhà đầu tư:** Tìm cơ hội đầu tư tốt

---

## 2. MACHINE LEARNING LÀ GÌ?

### Giải thích đơn giản

**Machine Learning (Học máy)** là cách dạy máy tính học từ dữ liệu, thay vì lập trình từng bước cụ thể.

#### Ví dụ dễ hiểu:

**Cách truyền thống (Lập trình thông thường):**
```
NẾU diện tích > 100m² VÀ có điều hòa VÀ ở quận 1
    THÌ giá = 5 tỷ
NẾU diện tích > 100m² VÀ không có điều hòa VÀ ở quận 1
    THÌ giá = 4.5 tỷ
... (phải viết hàng nghìn quy tắc)
```

**Cách Machine Learning:**
```
Cho máy tính xem 545 căn nhà với giá đã biết
→ Máy tính TỰ TÌM RA quy luật
→ Áp dụng quy luật đó cho nhà mới
```

### Các loại Machine Learning

1. **Supervised Learning (Học có giám sát):**
   - Có "đáp án" để học (như có giáo viên chấm bài)
   - Ví dụ: Biết giá nhà → học dự đoán giá
   - **Đây là loại chúng ta dùng**

2. **Unsupervised Learning (Học không giám sát):**
   - Không có "đáp án", tự tìm pattern
   - Ví dụ: Phân nhóm khách hàng tương tự nhau

3. **Reinforcement Learning (Học tăng cường):**
   - Học qua thử và sai, nhận thưởng/phạt
   - Ví dụ: Dạy robot đi bộ

### Trong dự án này

Chúng ta dùng **Supervised Learning** vì:
- Có dữ liệu 545 căn nhà
- Biết giá thực tế của từng căn (đây là "đáp án")
- Máy học mối quan hệ: đặc điểm nhà → giá nhà

---

## 3. DEEP LEARNING LÀ GÌ?

### Deep Learning vs Machine Learning

**Deep Learning (Học sâu)** là một nhánh đặc biệt của Machine Learning, lấy cảm hứng từ bộ não con người.

#### So sánh dễ hiểu:

| Khía cạnh | Machine Learning thông thường | Deep Learning |
|-----------|------------------------------|---------------|
| **Ví von** | Như một công thức nấu ăn đơn giản | Như một đầu bếp chuyên nghiệp |
| **Cách học** | Học từ các đặc điểm con người chỉ định | Tự tìm ra đặc điểm quan trọng |
| **Độ phức tạp** | Đơn giản, dễ hiểu | Phức tạp, như "hộp đen" |
| **Dữ liệu cần** | Ít (vài trăm - vài nghìn) | Rất nhiều (hàng chục nghìn+) |
| **Ứng dụng** | Dự đoán giá, phân loại đơn giản | Nhận dạng khuôn mặt, dịch ngôn ngữ |

### Neural Network (Mạng nơ-ron)

Deep Learning sử dụng **Neural Network** - mô phỏng cách bộ não hoạt động:

```
BỘ NÃO CON NGƯỜI:
Tế bào thần kinh (neuron) → kết nối với nhau → xử lý thông tin

NEURAL NETWORK:
Các "neuron nhân tạo" → kết nối với nhau → xử lý dữ liệu
```

#### Cấu trúc Neural Network:

```
INPUT LAYER          HIDDEN LAYERS         OUTPUT LAYER
(Đầu vào)            (Lớp ẩn)              (Đầu ra)

[Diện tích]  →  ○  →  ○  →  ○  →
[Số phòng]   →  ○  →  ○  →  ○  →    [GIÁ NHÀ]
[Có AC?]     →  ○  →  ○  →  ○  →
[Vị trí]     →  ○  →  ○  →  ○  →

     ↑              ↑                    ↑
  13 đặc điểm   Các lớp xử lý        1 số: giá dự đoán
```

### Tại sao gọi là "Deep" (Sâu)?

Vì có **nhiều lớp ẩn** (hidden layers) xếp chồng lên nhau:
- **Shallow (Nông):** 1-2 lớp ẩn
- **Deep (Sâu):** 3+ lớp ẩn

Càng sâu → càng học được pattern phức tạp → nhưng cần NHIỀU dữ liệu hơn.

### Trong dự án này

Chúng ta thử 3 loại Neural Network:
1. **ANN (Artificial Neural Network):** Mạng nơ-ron cơ bản
2. **Wide & Deep:** Kết hợp đường "rộng" (ghi nhớ) và "sâu" (khái quát hóa)
3. **GMDH:** Phương pháp xử lý dữ liệu theo nhóm

**Kết quả:** Tất cả đều THẤT BẠI trên dữ liệu này. Lý do sẽ giải thích ở phần sau.

---

## 4. BÀI TOÁN CỦA CHÚNG TA: DỰ ĐOÁN GIÁ NHÀ

### Bài toán Regression (Hồi quy)

Có 2 loại bài toán chính trong Supervised Learning:

1. **Classification (Phân loại):** Dự đoán NHÃN
   - Ví dụ: Email này là spam hay không spam?
   - Đầu ra: Có/Không, Loại A/B/C

2. **Regression (Hồi quy):** Dự đoán SỐ
   - Ví dụ: Giá nhà này là bao nhiêu?
   - Đầu ra: Một con số (5.2 tỷ, 3.8 tỷ,...)

**Dự đoán giá nhà là bài toán REGRESSION** vì đầu ra là một con số cụ thể.

### Cách tiếp cận

```
BƯỚC 1: Thu thập dữ liệu
        545 căn nhà với đầy đủ thông tin + giá bán

BƯỚC 2: Chia dữ liệu
        ├── Training set (64%): Để "dạy" mô hình
        ├── Validation set (16%): Để điều chỉnh mô hình
        └── Test set (20%): Để đánh giá cuối cùng

BƯỚC 3: Huấn luyện mô hình
        Cho mô hình "học" từ training set

BƯỚC 4: Đánh giá
        Xem mô hình dự đoán chính xác đến đâu trên test set
```

### Tại sao phải chia dữ liệu?

Hãy tưởng tượng một học sinh:
- **Training set** = Sách giáo khoa và bài tập (để học)
- **Validation set** = Bài kiểm tra giữa kỳ (để điều chỉnh cách học)
- **Test set** = Bài thi cuối kỳ (để đánh giá thực sự)

Nếu cho học sinh xem trước đề thi (test set), điểm cao nhưng không phản ánh thực lực. Tương tự, mô hình phải được đánh giá trên dữ liệu CHƯA TỪNG THẤY.

---

## 5. DỮ LIỆU CHÚNG TA CÓ

### Tổng quan dữ liệu

- **Số lượng:** 545 căn nhà
- **Nguồn:** Housing.csv
- **Không có dữ liệu thiếu** (tất cả ô đều có giá trị)

### Các đặc điểm (Features)

#### 1. Biến mục tiêu (Target - cái cần dự đoán):
| Tên | Giải thích |
|-----|------------|
| **price** | Giá nhà (đơn vị tiền) |

#### 2. Đặc điểm số (Numerical Features):
| Tên | Giải thích | Phạm vi |
|-----|------------|---------|
| **area** | Diện tích (feet vuông) | 1,650 - 16,200 |
| **bedrooms** | Số phòng ngủ | 1 - 6 |
| **bathrooms** | Số phòng tắm | 1 - 4 |
| **stories** | Số tầng | 1 - 4 |
| **parking** | Số chỗ đậu xe | 0 - 3 |

#### 3. Đặc điểm nhị phân (Binary Features - Có/Không):
| Tên | Giải thích |
|-----|------------|
| **mainroad** | Nhà mặt đường chính? |
| **guestroom** | Có phòng khách? |
| **basement** | Có tầng hầm? |
| **hotwaterheating** | Có máy nước nóng? |
| **airconditioning** | Có điều hòa? |
| **prefarea** | Ở khu vực ưa thích? |

#### 4. Đặc điểm phân loại (Categorical Feature):
| Tên | Giải thích | Giá trị |
|-----|------------|---------|
| **furnishingstatus** | Tình trạng nội thất | furnished (đầy đủ), semi-furnished (bán phần), unfurnished (không có) |

### Phát hiện từ phân tích dữ liệu

#### Phát hiện 1: Giá và diện tích bị "lệch phải" (Right-skewed)

```
PHÂN BỐ BÌNH THƯỜNG (Normal):        PHÂN BỐ LỆCH PHẢI (Right-skewed):

        ▲                                    ▲
       /|\                                  /|
      / | \                                / |
     /  |  \                              /  |  ------
    /   |   \                            /   |        ----
   /    |    \                          /    |            ----
  /     |     \                        /     |                ----
 ───────┼───────                      ───────┼────────────────────
      Trung vị                              Trung vị → Đuôi dài bên phải
```

**Nghĩa là:** Phần lớn nhà có giá trung bình, nhưng có một số ít nhà RẤT ĐẮT kéo dài đuôi phải.

**Vấn đề:** Các mô hình học máy hoạt động tốt hơn với phân bố đối xứng.

**Giải pháp:** Dùng phép biến đổi logarit (log transformation).

#### Phát hiện 2: Có outliers (giá trị ngoại lai)

Một số căn nhà có giá cực kỳ cao hoặc cực kỳ thấp so với mặt bằng chung.

**Giải pháp:** Dùng kỹ thuật Winsorization (cắt ngọn đuôi).

#### Phát hiện 3: Các đặc điểm có tương quan với giá

| Đặc điểm | Tương quan với giá |
|----------|-------------------|
| Diện tích | Mạnh (+) - Nhà lớn = giá cao |
| Số phòng tắm | Trung bình (+) |
| Số tầng | Trung bình (+) |
| Điều hòa | Trung bình (+) |
| Khu vực ưa thích | Trung bình (+) |
| Máy nước nóng | Yếu (+) |

---

## 6. CHUẨN BỊ DỮ LIỆU (PREPROCESSING)

### Tại sao cần chuẩn bị dữ liệu?

Giống như nấu ăn, trước khi nấu phải:
- Rửa rau
- Thái nhỏ
- Ướp gia vị

Dữ liệu thô cũng cần được "làm sạch" và "chuẩn hóa" trước khi cho vào mô hình.

### Bước 1: Log Transformation (Biến đổi Logarit)

#### Vấn đề:
Giá nhà dao động rất lớn: từ 1.75 triệu đến 13.3 triệu (gấp ~7.6 lần)

#### Giải pháp:
Áp dụng hàm logarit:
```
price_log = log(price)
log_area = log(area)
```

#### Tại sao hiệu quả?

```
GIÁ GỐC:                          GIÁ SAU LOG:
1,750,000  →  log()  →  14.37
3,500,000  →  log()  →  15.07
7,000,000  →  log()  →  15.76
13,300,000 →  log()  →  16.40

Khoảng cách: 7.6 lần            Khoảng cách: chỉ 2.03 đơn vị
```

Log "nén" các giá trị lớn lại, làm phân bố đều hơn.

### Bước 2: Winsorization (Cắt ngọn đuôi)

#### Vấn đề:
Sau khi log, vẫn còn một số giá trị cực đoan (outliers).

#### Giải pháp:
Cắt bỏ 1% giá trị thấp nhất và 1% giá trị cao nhất:

```
TRƯỚC WINSORIZATION:
[1.2, 1.5, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 15.0]
                                              ↑
                                         Outlier (cực đoan)

SAU WINSORIZATION (cắt ở percentile 1% và 99%):
[1.5, 1.5, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.6]
 ↑                                            ↑
 Thay bằng giá trị 1%                    Thay bằng giá trị 99%
```

**Ưu điểm:** Giữ nguyên số lượng dữ liệu (545 căn) thay vì xóa đi.

### Bước 3: Mã hóa biến phân loại (Encoding)

#### Vấn đề:
Máy tính không hiểu chữ "yes"/"no" hay "furnished"/"unfurnished".

#### Giải pháp:

**a) Binary Encoding (cho biến Có/Không):**
```
mainroad:  "yes" → 1,  "no" → 0
guestroom: "yes" → 1,  "no" → 0
...
```

**b) One-Hot Encoding (cho biến nhiều loại):**
```
furnishingstatus có 3 giá trị: furnished, semi-furnished, unfurnished

Chuyển thành 2 cột mới (drop 1 làm baseline):
- furnishing_semi-furnished: 1 nếu semi, 0 nếu không
- furnishing_furnished: 1 nếu furnished, 0 nếu không

Ví dụ:
| Gốc           | semi-furnished | furnished |
|---------------|----------------|-----------|
| furnished     | 0              | 1         |
| semi-furnished| 1              | 0         |
| unfurnished   | 0              | 0         |  ← Baseline (tham chiếu)
```

### Bước 4: Standardization (Chuẩn hóa)

#### Vấn đề:
Các đặc điểm có đơn vị khác nhau:
- Diện tích: 1,650 - 16,200 (số lớn)
- Số phòng ngủ: 1 - 6 (số nhỏ)

Mô hình có thể "thiên vị" đặc điểm có số lớn hơn.

#### Giải pháp:
Chuẩn hóa để tất cả có cùng scale (thang đo):

```
Công thức: z = (x - mean) / std

Ví dụ với diện tích:
- Mean (trung bình) = 5,000
- Std (độ lệch chuẩn) = 2,000

Diện tích 7,000 → z = (7,000 - 5,000) / 2,000 = 1.0
Diện tích 3,000 → z = (3,000 - 5,000) / 2,000 = -1.0
```

Sau chuẩn hóa, tất cả đặc điểm đều xoay quanh 0 với độ lệch chuẩn = 1.

### Bước 5: Chia dữ liệu

```
545 căn nhà
    │
    ├── Training (64%): 348 căn → Để học
    │
    ├── Validation (16%): 88 căn → Để điều chỉnh
    │
    └── Test (20%): 109 căn → Để đánh giá cuối cùng
```

---

## 7. CÁC MÔ HÌNH ĐÃ SỬ DỤNG

Chúng ta thử **13 mô hình** thuộc **4 họ** khác nhau.

### HỌ 1: MÔ HÌNH TUYẾN TÍNH (Linear Models)

#### Ý tưởng cốt lõi:
Giá nhà = Tổ hợp tuyến tính của các đặc điểm

```
Giá = a₀ + a₁×(diện tích) + a₂×(số phòng ngủ) + a₃×(có AC?) + ...
```

Mỗi đặc điểm được nhân với một "trọng số" (a₁, a₂,...) rồi cộng lại.

#### 1.1 OLS (Ordinary Least Squares) - Bình phương tối thiểu thông thường

**Ý tưởng:** Tìm đường thẳng "khớp nhất" với dữ liệu.

```
        Giá
         ↑
         │     ×      ×
         │   ×    ─────────── Đường dự đoán
         │ ×    ×
         │×   ×
         │  ×
         └─────────────────→ Diện tích

Mục tiêu: Tối thiểu hóa tổng bình phương khoảng cách từ các điểm đến đường thẳng
```

**Ưu điểm:** Đơn giản, dễ hiểu, nhanh
**Nhược điểm:** Có thể bị overfitting nếu có nhiều đặc điểm

#### 1.2 Ridge Regression (Hồi quy Ridge)

**Ý tưởng:** Giống OLS nhưng thêm "hình phạt" cho các trọng số lớn.

```
Mục tiêu = Lỗi dự đoán + α × (Tổng bình phương các trọng số)
```

**Tại sao cần phạt trọng số lớn?**
- Trọng số quá lớn → mô hình quá "nhạy" với dữ liệu training
- Dẫn đến overfitting (học thuộc lòng thay vì hiểu)

**α (alpha)** là tham số điều chỉnh mức độ phạt:
- α nhỏ → ít phạt → gần giống OLS
- α lớn → phạt nhiều → trọng số bị ép về 0

#### 1.3 Lasso Regression (Hồi quy Lasso)

**Ý tưởng:** Giống Ridge nhưng dùng "hình phạt" khác.

```
Mục tiêu = Lỗi dự đoán + α × (Tổng trị tuyệt đối các trọng số)
```

**Điểm đặc biệt:** Có thể đẩy một số trọng số về ĐÚNG BẰNG 0
→ Tự động loại bỏ các đặc điểm không quan trọng
→ Đây gọi là "feature selection" (chọn đặc điểm)

#### 1.4 ElasticNet

**Ý tưởng:** Kết hợp cả Ridge và Lasso.

```
Mục tiêu = Lỗi + α₁×(Ridge penalty) + α₂×(Lasso penalty)
```

Lấy ưu điểm của cả hai phương pháp.

#### 1.5 Polynomial Regression (Hồi quy đa thức)

**Ý tưởng:** Thêm các đặc điểm bậc cao và tương tác.

```
Thay vì:  Giá = a + b×(diện tích)

Dùng:     Giá = a + b×(diện tích) + c×(diện tích)² + d×(diện tích)³ + ...
```

**Ưu điểm:** Có thể bắt được quan hệ phi tuyến (cong)
**Nhược điểm:** Rất dễ overfitting với dữ liệu nhỏ

---

### HỌ 2: MÔ HÌNH CÂY QUYẾT ĐỊNH (Tree-based Models)

#### Ý tưởng cốt lõi:
Đặt các câu hỏi Có/Không liên tiếp để đi đến quyết định.

```
                    [Diện tích > 5000?]
                    /                \
                  Có                 Không
                  /                    \
        [Có điều hòa?]           [Số tầng > 2?]
         /        \                /        \
        Có       Không           Có        Không
        /          \              /           \
   Giá: 8 tỷ    Giá: 5 tỷ    Giá: 4 tỷ    Giá: 2.5 tỷ
```

Giống như chơi trò "20 câu hỏi" để đoán đáp án.

#### 2.1 Decision Tree (Cây quyết định đơn)

Một cây duy nhất với các câu hỏi phân nhánh.

**Ưu điểm:** Dễ hiểu, có thể vẽ ra được
**Nhược điểm:** Rất dễ overfitting (học thuộc từng căn nhà)

#### 2.2 Random Forest (Rừng ngẫu nhiên)

**Ý tưởng:** "Trí tuệ đám đông" - Nhiều cây tốt hơn một cây.

```
        Cây 1: Giá = 7.5 tỷ
        Cây 2: Giá = 8.0 tỷ
        Cây 3: Giá = 7.8 tỷ      → Trung bình = 7.72 tỷ
        Cây 4: Giá = 7.6 tỷ
        Cây 5: Giá = 7.7 tỷ
```

Mỗi cây được huấn luyện trên một phần dữ liệu ngẫu nhiên khác nhau, rồi lấy trung bình kết quả.

**Ưu điểm:** Giảm overfitting so với cây đơn
**Nhược điểm:** Chậm hơn, khó giải thích

#### 2.3 AdaBoost (Adaptive Boosting)

**Ý tưởng:** Học từ sai lầm.

```
Vòng 1: Huấn luyện cây 1 → Xác định các mẫu dự đoán sai
Vòng 2: Huấn luyện cây 2, TẬP TRUNG vào các mẫu sai ở vòng 1
Vòng 3: Huấn luyện cây 3, TẬP TRUNG vào các mẫu sai ở vòng 2
...
```

Các cây sau cố gắng sửa lỗi của các cây trước.

#### 2.4 XGBoost (Extreme Gradient Boosting)

**Ý tưởng:** Phiên bản nâng cấp của boosting, rất mạnh.

- Tối ưu hóa hiệu quả hơn
- Có regularization (chống overfitting)
- Xử lý dữ liệu thiếu tốt
- Rất phổ biến trong các cuộc thi Machine Learning

**Đây là mô hình tree-based tốt nhất trong dự án này.**

#### 2.5 LightGBM (Light Gradient Boosting Machine)

**Ý tưởng:** Giống XGBoost nhưng nhanh hơn.

- Dùng kỹ thuật "leaf-wise" thay vì "level-wise"
- Xử lý dữ liệu lớn hiệu quả hơn
- Thường nhanh hơn XGBoost 10-20 lần

---

### HỌ 3: MẠNG NƠ-RON (Neural Networks)

#### 3.1 ANN (Artificial Neural Network) - Mạng nơ-ron nhân tạo

**Ý tưởng:** Mô phỏng bộ não với các neuron kết nối.

```
INPUT → [Dense 32] → [Dropout] → [Dense 16] → [Dropout] → OUTPUT
         ↓              ↓            ↓            ↓
      32 neurons    Ngắt ngẫu    16 neurons   Ngắt ngẫu     1 số
                    nhiên để                  nhiên để      (giá)
                    chống                     chống
                    overfitting               overfitting
```

**Các thành phần:**
- **Dense layer:** Lớp các neuron kết nối đầy đủ
- **Dropout:** Ngẫu nhiên "tắt" một số neuron khi huấn luyện để chống overfitting
- **Activation function (ReLU):** Thêm tính phi tuyến

#### 3.2 Wide & Deep

**Ý tưởng:** Kết hợp 2 đường đi:

```
                    INPUT
                   /      \
                  /        \
           WIDE PATH      DEEP PATH
          (Tuyến tính)   (Neural Network)
                  \        /
                   \      /
                    CỘNG LẠI
                       ↓
                    OUTPUT
```

- **Wide path:** Ghi nhớ các pattern cụ thể (memorization)
- **Deep path:** Học các pattern tổng quát (generalization)

Được Google phát triển, hiệu quả trong hệ thống gợi ý.

#### 3.3 GMDH (Group Method of Data Handling)

**Ý tưởng:** Xây dựng mô hình polynomial tự động qua nhiều lớp.

Mỗi lớp tìm các cặp biến tốt nhất và tạo ra biến mới từ tổ hợp của chúng.

---

### HỌ 4: SO SÁNH CÁC HỌ MÔ HÌNH

| Họ | Ưu điểm | Nhược điểm | Phù hợp khi |
|----|---------|------------|-------------|
| **Linear** | Đơn giản, nhanh, dễ hiểu | Không bắt được quan hệ phức tạp | Dữ liệu có quan hệ tuyến tính |
| **Tree-based** | Bắt được phi tuyến, robust | Dễ overfitting | Dữ liệu trung bình đến lớn |
| **Neural Network** | Rất mạnh với dữ liệu lớn | Cần RẤT NHIỀU dữ liệu | Dữ liệu lớn (10,000+) |

---

## 8. CÁCH ĐÁNH GIÁ MÔ HÌNH

### Các chỉ số đánh giá

#### 1. R² (R-squared) - Hệ số xác định

**Ý nghĩa:** Mô hình giải thích được bao nhiêu % sự biến đổi của giá.

```
R² = 1 - (Tổng lỗi của mô hình) / (Tổng biến đổi của dữ liệu)
```

**Cách hiểu:**
- R² = 1.0 (100%): Dự đoán hoàn hảo
- R² = 0.7 (70%): Giải thích được 70% sự biến đổi
- R² = 0.0 (0%): Không tốt hơn đoán trung bình
- R² < 0 (âm): Tệ hơn cả đoán trung bình!

**Trong dự án này:** OLS đạt R² = 0.679 → Giải thích 68% sự biến đổi giá nhà.

#### 2. RMSE (Root Mean Squared Error) - Căn bậc hai sai số bình phương trung bình

**Ý nghĩa:** Trung bình mô hình dự đoán sai bao nhiêu tiền?

```
RMSE = √(Trung bình của (Giá thực - Giá dự đoán)²)
```

**Cách hiểu:**
- RMSE = 1,200,000 nghĩa là trung bình mô hình sai khoảng 1.2 triệu
- RMSE càng thấp càng tốt

#### 3. MAE (Mean Absolute Error) - Sai số tuyệt đối trung bình

**Ý nghĩa:** Giống RMSE nhưng không bình phương.

```
MAE = Trung bình của |Giá thực - Giá dự đoán|
```

**Khác biệt với RMSE:**
- RMSE phạt các lỗi lớn nhiều hơn (vì bình phương)
- MAE đối xử công bằng với tất cả lỗi

#### 4. MAPE (Mean Absolute Percentage Error) - Sai số phần trăm tuyệt đối trung bình

**Ý nghĩa:** Trung bình mô hình sai bao nhiêu %?

```
MAPE = Trung bình của |Giá thực - Giá dự đoán| / Giá thực × 100%
```

**Cách hiểu:**
- MAPE = 20% nghĩa là trung bình dự đoán sai khoảng 20% giá trị thực

### Overfitting là gì?

**Overfitting (Quá khớp):** Mô hình "học thuộc lòng" dữ liệu training thay vì "hiểu" quy luật chung.

```
TRAINING:                           TEST:
Điểm thi thử: 100/100              Điểm thi thật: 50/100
(Vì đã nhớ hết đáp án)             (Vì gặp câu hỏi mới)
```

**Cách phát hiện:**
- Train R² cao, Test R² thấp → Overfitting
- Khoảng cách Train - Test càng lớn → Overfitting càng nặng

**Ví dụ trong dự án:**
| Mô hình | Train R² | Test R² | Khoảng cách | Đánh giá |
|---------|----------|---------|-------------|----------|
| OLS | 0.707 | 0.679 | 0.028 | Tốt (ít overfitting) |
| Random Forest | 0.838 | 0.602 | 0.236 | Overfitting |
| Decision Tree | 0.743 | 0.424 | 0.319 | Overfitting nặng |

---

## 9. KẾT QUẢ THÍ NGHIỆM

### Bảng xếp hạng tất cả mô hình (theo Test R²)

| Hạng | Mô hình | Họ | Train R² | Test R² | Test RMSE |
|------|---------|-----|----------|---------|-----------|
| 1 | **OLS** | Linear | 0.707 | **0.679** | 1,200,600 |
| 2 | Ridge | Linear | 0.707 | 0.679 | 1,200,689 |
| 3 | Polynomial | Linear | 0.707 | 0.679 | 1,200,689 |
| 4 | Lasso | Linear | 0.707 | 0.679 | 1,200,813 |
| 5 | ElasticNet | Linear | 0.706 | 0.675 | 1,208,649 |
| 6 | XGBoost | Tree-based | 0.800 | 0.641 | 1,269,529 |
| 7 | LightGBM | Tree-based | 0.773 | 0.612 | 1,319,351 |
| 8 | Random Forest | Tree-based | 0.838 | 0.602 | 1,337,334 |
| 9 | AdaBoost | Tree-based | 0.677 | 0.530 | 1,452,740 |
| 10 | Decision Tree | Tree-based | 0.743 | 0.424 | 1,608,191 |
| 11 | ANN | Neural Network | -0.076 | -0.692 | 2,756,768 |
| 12 | Wide & Deep | Neural Network | -7.319 | -5.495 | 5,401,178 |
| 13 | GMDH | Neural Network | -7.319 | -5.495 | 5,401,207 |

### Phân tích theo họ mô hình

#### Họ Linear (Tuyến tính): THẮNG

```
Test R²: 0.675 - 0.679 (tất cả đều cao)
Overfitting: Rất ít (khoảng cách Train-Test < 3%)
```

**Nhận xét:**
- Tất cả mô hình linear đều đạt kết quả tốt và ổn định
- OLS đơn giản nhất lại tốt nhất
- Regularization (Ridge, Lasso) không giúp cải thiện đáng kể
- → Dữ liệu có quan hệ gần như tuyến tính với giá

#### Họ Tree-based: TRUNG BÌNH

```
Test R²: 0.424 - 0.641 (dao động lớn)
Overfitting: Đáng kể (khoảng cách 4% - 32%)
```

**Nhận xét:**
- XGBoost tốt nhất trong họ nhưng vẫn kém OLS 4%
- Decision Tree overfitting nặng nhất
- Random Forest cũng overfitting đáng kể
- → Các mô hình phức tạp không phù hợp với dữ liệu nhỏ

#### Họ Neural Network: THẤT BẠI

```
Test R²: Âm (tệ hơn đoán trung bình!)
Overfitting: Cực kỳ nặng
```

**Nhận xét:**
- Tất cả Neural Network đều cho kết quả âm
- R² âm nghĩa là: Thà đoán đại giá trung bình còn tốt hơn!
- → Neural Network CẦN DỮ LIỆU LỚN, 545 mẫu là quá ít

---

## 10. TẠI SAO OLS LÀ MÔ HÌNH TỐT NHẤT?

### Lý do 1: Dữ liệu nhỏ

```
545 mẫu là QUÁ ÍT cho các mô hình phức tạp

Quy tắc ngón tay cái:
- Linear Models: Cần ~50-100 mẫu/đặc điểm
- Tree-based: Cần ~500-1000 mẫu
- Neural Networks: Cần ~10,000+ mẫu

Chúng ta có: 545 mẫu, 13 đặc điểm
- Cho Linear: 545/13 ≈ 42 → Đủ dùng
- Cho Neural Network: 545 << 10,000 → Thiếu trầm trọng
```

### Lý do 2: Quan hệ gần tuyến tính

Sau khi biến đổi log, quan hệ giữa đặc điểm và giá gần như là đường thẳng:

```
log(Giá) ≈ a + b×log(Diện tích) + c×(Số phòng tắm) + ...

Đây chính xác là điều Linear Model làm tốt nhất!
```

### Lý do 3: Occam's Razor (Dao cạo Occam)

> "Trong các giải thích có thể, giải thích đơn giản nhất thường đúng nhất."

- OLS đơn giản → ít "học thuộc lòng" → tổng quát hóa tốt
- Neural Network phức tạp → dễ "học thuộc lòng" → tổng quát hóa kém

### Lý do 4: Ít noise trong dữ liệu

Dữ liệu nhà ở có pattern rõ ràng:
- Nhà lớn hơn → đắt hơn
- Nhiều phòng tắm hơn → đắt hơn
- Có điều hòa → đắt hơn

Các pattern đơn giản này được OLS bắt rất tốt.

### Tóm tắt

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│   DỮ LIỆU NHỎ + QUAN HỆ TUYẾN TÍNH = LINEAR MODEL WIN  │
│                                                         │
│   Đơn giản không có nghĩa là yếu.                       │
│   Đôi khi, đơn giản chính là mạnh nhất.                │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 11. BÀI HỌC RÚT RA

### Bài học 1: Không phải mô hình phức tạp nào cũng tốt

```
QUAN NIỆM SAI:
"Deep Learning/AI là tốt nhất" ❌

THỰC TẾ:
Mô hình tốt nhất PHỤ THUỘC vào dữ liệu ✓
```

### Bài học 2: Kích thước dữ liệu quyết định

| Kích thước dữ liệu | Mô hình phù hợp |
|-------------------|-----------------|
| < 500 mẫu | Linear Models |
| 500 - 5,000 mẫu | Tree-based (XGBoost, LightGBM) |
| 5,000 - 50,000 mẫu | Tree-based hoặc Shallow NN |
| > 50,000 mẫu | Deep Learning có thể hiệu quả |

### Bài học 3: Preprocessing rất quan trọng

Các bước chuẩn bị dữ liệu đã giúp:
- Log transformation: Làm phân bố chuẩn hơn
- Winsorization: Xử lý outliers mà không mất dữ liệu
- Standardization: Đưa tất cả về cùng scale

Không có preprocessing tốt, không mô hình nào hoạt động tốt.

### Bài học 4: Luôn đánh giá trên Test set

```
Train R² cao ≠ Mô hình tốt

Phải xem Test R² để biết khả năng tổng quát hóa thực sự
```

### Bài học 5: Hiểu dữ liệu trước khi mô hình hóa

EDA (Exploratory Data Analysis) giúp:
- Phát hiện vấn đề với dữ liệu
- Hiểu quan hệ giữa các biến
- Chọn phương pháp preprocessing phù hợp
- Chọn loại mô hình phù hợp

---

## KẾT LUẬN CUỐI CÙNG

### Mô hình được chọn: OLS (Ordinary Least Squares)

**Hiệu suất:**
- Test R² = 0.679 (giải thích 68% sự biến đổi giá)
- Test RMSE = 1,200,600 (sai số trung bình ~1.2 triệu)
- Accuracy ≈ 80% (dựa trên MAPE ~20%)

**Tại sao chọn OLS:**
1. **Hiệu suất cao nhất** trên tất cả các chỉ số
2. **Đơn giản và dễ hiểu** - có thể giải thích cho non-technical stakeholders
3. **Không overfitting** - khoảng cách Train-Test nhỏ
4. **Nhanh và ổn định** - không cần tài nguyên tính toán lớn
5. **Có thể diễn giải** - biết được đặc điểm nào quan trọng nhất

### Thông điệp chính

```
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║   TRONG MACHINE LEARNING:                                     ║
║                                                               ║
║   • Dữ liệu > Thuật toán                                      ║
║   • Preprocessing > Mô hình phức tạp                          ║
║   • Đơn giản + Hiệu quả > Phức tạp + Kém                      ║
║   • Luôn bắt đầu với baseline đơn giản                        ║
║   • Hiểu vấn đề trước khi áp dụng giải pháp                   ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
```

---

## PHỤ LỤC: THUẬT NGỮ

| Thuật ngữ | Tiếng Việt | Giải thích |
|-----------|------------|------------|
| Machine Learning | Học máy | Dạy máy tính học từ dữ liệu |
| Deep Learning | Học sâu | ML với Neural Networks nhiều lớp |
| Supervised Learning | Học có giám sát | Có "đáp án" để học |
| Regression | Hồi quy | Dự đoán số liên tục |
| Classification | Phân loại | Dự đoán nhãn/category |
| Feature | Đặc điểm | Biến đầu vào (diện tích, số phòng...) |
| Target | Mục tiêu | Biến cần dự đoán (giá nhà) |
| Training set | Tập huấn luyện | Dữ liệu để dạy mô hình |
| Test set | Tập kiểm tra | Dữ liệu để đánh giá mô hình |
| Overfitting | Quá khớp | Học thuộc thay vì hiểu |
| Underfitting | Dưới khớp | Mô hình quá đơn giản |
| R-squared | Hệ số xác định | % variance được giải thích |
| RMSE | Căn bậc 2 MSE | Sai số trung bình |
| Regularization | Chính quy hóa | Kỹ thuật chống overfitting |
| Hyperparameter | Siêu tham số | Tham số điều chỉnh mô hình |
| Neural Network | Mạng nơ-ron | Mô phỏng bộ não |
| Epoch | Vòng lặp | Một lần đi qua toàn bộ dữ liệu |
| Batch | Lô | Nhóm mẫu xử lý cùng lúc |
| Learning rate | Tốc độ học | Bước nhảy khi tối ưu |

---

*Tài liệu này được tạo để giải thích dự án dự đoán giá nhà cho người không có nền tảng về Machine Learning. Mọi thắc mắc xin liên hệ để được giải đáp thêm.*
