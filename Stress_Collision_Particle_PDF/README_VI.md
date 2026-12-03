# Phân tích va chạm hạt–hạt trong EDEMpy

Bản này dùng trực tiếp file `Stress_settings.txt` bạn gửi. Cửa sổ phân tích là 4–8 s, xuất chi tiết ở khung đã lưu gần 6 s nhất trong cửa sổ, host là loại hạt NCM và ngưỡng lực là 80 N. Điều kiện vượt ngưỡng là lớn hơn 80 N. Kiểm tra tên loại hạt NCM trong EDEM Creator vì chương trình so theo tên loại hạt.

## Chạy theo hai giai đoạn

Giải nén và giữ hai script chạy cùng file lõi `stress_collision_based.py`. Chạy bằng Python có EDEMpy và NumPy. Đặt khoảng phân tích và thời điểm extract trong cấu hình phù hợp với mỗi giai đoạn. Có thể sửa lần lượt cùng một file cấu hình hoặc dùng hai file riêng với `--settings`.

```bash
python stress_collision_binary.py --deck "Mixing.dem" --settings "Stress_settings_binary.txt"
python stress_collision_after_binder.py --deck "Mixing.dem" --settings "Stress_settings_after_binder.txt"
```

Hai tên file cấu hình trên là ví dụ. Tạo chúng bằng cách sao chép `Stress_settings.txt` và sửa các mốc thời gian, hoặc bỏ `--settings` để dùng file mặc định.

Script binary dành cho cửa sổ chỉ có AM và CB. Script after Binder dành cho cửa sổ sau khi thêm Binder. Mặc định cả hai đọc tất cả các khung có thời gian nằm trong cửa sổ cấu hình, gồm hai đầu nếu có khung đã lưu tại đó. Tên giai đoạn dùng để đặt tên kết quả. Script thống kê toàn bộ các cặp hạt–hạt trong cửa sổ và dựa vào cửa sổ bạn chọn để xác định giai đoạn. Nếu cần giữ hành vi cũ, có thể truyền thêm `--binder-start` để lọc tiếp theo mốc cấp Binder.

Mỗi script chọn khung extract gần thời gian yêu cầu nhất trong cửa sổ đã chọn. Công thức stress có thể dùng khung lưu liền trước để ghép sự kiện tại khung đầu. Thống kê tích lũy host bắt đầu lại ở mỗi lần chạy.

Có thể bỏ `--deck` để quét các file .dem trong thư mục hiện tại và các thư mục con. Deck được mở chỉ đọc. Kết quả ghi cạnh deck, có hậu tố `_AM_CB` hoặc `_AM_CB_Binder` ngay sau tên deck. Khi bật `Generate_plots?`, cần Matplotlib để có PNG.

- `*_collision_over_timeAllparticle.csv` chứa thống kê từng khung. Tùy chọn tính số va chạm trung bình theo hạt đã có cột `Ave_number_of_collisions_per_particle`.
- `*_collision_extracted_at_*.csv` chứa các va chạm ở khung được chọn, với thời gian lưu thực tế trong tên file. Nếu khung đó rỗng, chương trình báo và bỏ qua xuất chi tiết.
- `*_collision_over_time.png` vẽ tần suất va chạm, stress proxy trung bình và power proxy tổng khi bật đồ thị.

## Cách tính và hiệu năng

Giữ diện tích proxy và công thức C9–C11 của report. Dùng khung liền trước làm dữ liệu ghép cho khung phân tích đầu tiên, nếu có. Ghép bằng cặp ID không thứ tự và thời điểm bắt đầu chính xác theo dữ liệu lưu. Dùng vị trí để phân biệt các bản ghi trùng khóa. Với sự kiện thiếu bản ghi trước, công thức giữ quy ước lực trước bằng 0. Kiểm tra ý nghĩa trường lực và năng lượng trên deck EDEMpy 2023.1 trước khi diễn giải các giá trị proxy như đại lượng vật lý theo thời gian.

Chương trình chỉ dựng bảng chi tiết ở khung extract, ghi CSV theo dòng và tính SI trung bình theo hạt từ đầu mút va chạm. Metadata khối lượng được dùng lại khi danh sách ID giữ nguyên, và cập nhật khi có hạt được cấp thêm hoặc rời hệ. Nếu bản ghi va chạm chứa ID đã vắng mặt ở khung hiện tại, SI báo lỗi kèm ID do thiếu khối lượng tại khung đó. Chỉ số quay của host áp dụng cho loại hạt có một bán kính cầu cho mỗi hạt.

Phạm vi là dữ liệu `collision.surfSurf`. Tần suất vẫn tính từ các bản ghi của khung hiện tại theo C4. Các sự kiện hiển thị trễ hơn khoảng bắt đầu có thể bị bỏ sót. Đỉnh lực dùng proxy tổng vector cực đại thành phần theo C6.

## Kiểm thử

```bash
python -m unittest -v
```

Bộ kiểm thử dùng deck giả lập. Cần NumPy và Matplotlib cho toàn bộ test. Xem `UNIT_TEST_RESULTS.txt` để biết kết quả.

## Phân bố stress theo hạt tại khung extract

Khi `Stress tensor calculation` bật, mỗi script xuất thêm hai CSV ở khung extract:

- `*_particle_stress_extracted_at_*.csv` có một dòng cho mỗi hạt có mặt tại khung lưu. Mỗi va chạm hạt–hạt đóng góp stress proxy của nó cho cả hai hạt tham gia. Với mỗi hạt, script cộng riêng các giá trị normal, shear và total qua tất cả va chạm của hạt đó trong khung. Hạt không có va chạm có stress bằng 0. Cột `collision_count` đếm bản ghi có hạt đó, kể cả bản ghi có stress proxy bằng 0.
- `*_particle_stress_pdf_at_*.csv` chứa histogram cho toàn bộ hạt ở khung đó. Vẽ `density_per_pa` theo `bin_center_pa` cho các dòng `positive_bin`. Dòng `zero_mass` ghi chính xác xác suất stress bằng 0 trong cột `probability`, với ô mật độ để trống. Với mỗi thành phần, xác suất tại 0 cộng với diện tích dưới histogram bằng 1. Mỗi thành phần dùng 50 bin từ 0 đến giá trị lớn nhất của thành phần trong khung, nên mép bin có thể thay đổi giữa hai giai đoạn. Khi cần so sánh trên cùng mép bin, dùng CSV theo hạt để dựng lại cả hai phân bố.

Đây là tổng **stress proxy vô hướng** theo hạt tại **một khung extract**, có đơn vị Pa. Cột total cộng trực tiếp stress tổng của từng va chạm. Phép cộng dùng các giá trị C11 đã tính, không cộng vector lực hoặc tính tensor stress. Giá trị trung bình theo thời gian hiện có trong CSV summary vẫn là trung bình trên các bản ghi va chạm.
