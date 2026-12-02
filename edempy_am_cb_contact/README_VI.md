# EDEMpy AM–CB Contact Analysis — EDEM 2023.1

## File

- `edem_contact_analysis.py`: tính contact snapshot AM–CB, lưu CSV.
- `test_edem_contact_analysis.py`: unit-test NumPy + EDEMpy giả lập, không cần license.
- `requirements.txt`: NumPy; EDEMpy lấy từ EDEM 2023.1.

## 1. Yêu cầu từ file DEM

- AM là particle type `AM`.
- CB tetra **constituent sphere** là particle type `CB_SubParticle`, không phải tên cluster `CB_tetra`.
- Bật `Data Save > Contacts (Particle-Particle)` ở các saved timesteps cần phân tích. Nếu dùng **Selective Save**, Full Save thường có nhiều trường hơn Partial Save: kiểm tra thực tế cấu hình dữ liệu.
- `Track Collisions` KHÔNG thay thế `Contacts (Particle–Particle)`. Collisions là sự kiện va chạm, Contacts là mạng tiếp xúc hiện thời.
- Đặt toàn bộ `.dem` cùng các file dữ liệu mô phỏng liên quan ở đúng thư mục.
- Chương trình chỉ đọc file (`Deck(..., mode="r")`) và không thay đổi EDEM.

## 2. Cài đặt và chạy trên Windows

Mở terminal trong môi trường Python đã cài **EDEMpy 2023.1** và NumPy. Xem tài liệu EDEMpy kèm bộ cài nếu chưa biết đường dẫn Python thích hợp. **Đừng tự ý cập nhật/cài thêm vào Python nội bộ Altair**.

Chạy unit-test trước:

```powershell
python -m unittest -v test_edem_contact_analysis.py
```

Liệt kê tên particle type trong deck:

```powershell
python edem_contact_analysis.py --deck "D:\EDEM_sim\Mixing.dem" --list-types
```

Chạy thử frame cuối và xuất CSV theo định nghĩa EDEM-detected contact:

```powershell
python edem_contact_analysis.py --deck "D:\EDEM_sim\Mixing.dem" --am AM --cb CB_SubParticle --last-only --output ".\results_test" --per-am-last
```

Chạy toàn giai đoạn mixing (ví dụ sau 12 s; phân tích mỗi 5 saved timestep):

```powershell
python edem_contact_analysis.py --deck "D:\EDEM_sim\Mixing.dem" --first-time 12 --every 5 --output ".\results_mixing"
```

Chỉ đếm những contacts có **EDEM-reported** normal overlap dương (không đồng nghĩa với đo độ phủ vật lý):

```powershell
python edem_contact_analysis.py --deck "D:\EDEM_sim\Mixing.dem" --last-only --contact-definition overlap --output ".\results_overlap"
```

Nếu Analyst trên cùng frame báo **1.234** AM–CB contacts, có thể tự động kiểm tra bằng:

```powershell
python edem_contact_analysis.py --deck "D:\EDEM_sim\Mixing.dem" --last-only --expected-last-count 1234
```

**Lưu ý:** Khi chọn `--contact-definition overlap`, chỉ số có thể không khớp Analyst mặc định vì đang áp dụng thêm điều kiện `getNormalOverlap() > 0`.

## 3. Output

- `am_cb_summary.csv`: theo timestep, tổng contact, trung bình trên AM, tỷ lệ AM có ít nhất 1 CB contact, v.v.
- `am_cb_Pk.csv`: phân bố P(k), bao gồm k = 0 (AM chưa có CB contact).
- `analysis_metadata.json`: ghi cấu hình, giới hạn diễn giải.
- `am_cb_per_AM_last.csv`: tùy chọn `--per-am-last` (có thể rất lớn với ~874.000 AM).

## 4. Diễn giải KPI

- `am_cb_contact_records`: số cặp ID AM–CB trong **snapshot**, không phải tổng collision tích lũy.
- `mean_am_cb_contacts_per_am`: tổng AM–CB contact records / tổng AM spheres.
- `fraction_am_contacted`: số AM có ít nhất 1 contact / tổng AM spheres.
- `P(k)`: xác suất một AM bất kỳ có k contact records tại frame đó.
- Nhiều AM–CB contacts **không chứng minh** độ phủ CB thật hoặc độ dẫn điện tử. JKR cho phép tiếp xúc có lực dính khi hai bề mặt có thể chưa overlap.
- Các ID trong contact arrays thuộc **sphere độc lập**; CB tetra gồm 4 sphere (và một cluster ban đầu có thể biến thành nhiều fragments).

## 5. Bảo đảm chất lượng

- Unit-tests kiểm tra hoán đổi thứ tự hai ID, lọc AM–AM/CB–CB/third-type, không-contact, overlap dương, ID lớn, trùng ID, trường hợp số hạt nhiều, so sánh với thuật toán vòng lặp Python, CSV và mock EDEMpy.
- Có kiểm tra số contact cuối cùng so với Analyst (`--expected-last-count`).
- **Chưa có integration test trên bộ cài EDEM 2023.1 của người dùng hoặc `.dem` thực tế**. Một số deck có tên loại hạt khác `AM`/`CB_SubParticle` hoặc không lưu contact ở Partial Save.
- Nếu **tất cả các frame** cho 0 contacts, chương trình cảnh báo vì không thể phân biệt không tiếp xúc thực và không lưu dữ liệu. Dùng `--error-on-all-zero` để biến cảnh báo thành lỗi.

## Tài liệu Altair chính thức

- [EDEM 2023.1 — Reading Contact, Bond, and Collision Data](https://help.altair.com/2023.1/EDEM/EDEMpy/Reading_contact%2C_bond%2C_and_collision_data.htm)
- [EDEM 2023.1 — Reading Particle Data](https://help.altair.com/2023/EDEM/EDEMpy/Reading_particle_data.htm)
- [EDEM 2023.1 — Simulator Settings / Selective Save](https://2023.help.altair.com/2023.1/EDEM/Simulator.htm)

**Chú ý JKR V2:** `getNormalOverlap() > 0` dựa trên đại lượng do EDEM lưu. Với Contact Radius mở rộng của CB, cần đối chiếu định nghĩa Normal Overlap trong tài liệu mô hình trước khi coi đây là tiếp xúc bề mặt vật lý theo nghĩa thực nghiệm.
