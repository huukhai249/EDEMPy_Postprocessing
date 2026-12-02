# GNN Mixing Index cho AM, CB và Binder

Script tính công thức (19) của Nadeem et al. cho từng khung thời gian đã lưu trong EDEM. Công thức trong code là tổng ba số hạng dạng `C_s / [k × (N_total − N_s)]`. Với mỗi loại hạt `s`, `C_s` đếm số lượt láng giềng thuộc hai loại còn lại trong các danh sách láng giềng của hạt loại `s`.

## Chạy trên EDEM

Dùng môi trường Python có EDEMpy, NumPy và SciPy. Cần Matplotlib để xuất đồ thị PNG. Giải nén gói trước khi chạy.

Có thể thử liệt kê tên loại hạt trong deck bằng lệnh sau. Nếu deck không cung cấp tên qua EDEMpy, đối chiếu trong EDEM Creator.

```bash
python gnn_nadeem_eq19.py --deck "Mixing.dem" --list-types
```

Sửa tên loại hạt và mốc thời gian trong file cấu hình mẫu cho khớp deck. Các mốc 0 và 14 giây là giá trị mẫu. Sau đó chạy:

```bash
python gnn_nadeem_eq19.py --deck "Mixing.dem" --settings "GNNMixingIdx_Eq19_settings.txt"
```

Dùng `--plots no` để chạy khi không cần PNG. Dùng `--k` để đổi số láng giềng hoặc chỉnh `k_neighbors` trong cấu hình.

## Đọc kết quả

- `gnn_eq19_by_time.csv` ghi chỉ số, số hạt từng loại, số láng giềng thực dùng và thống kê láng giềng khác loại theo từng hệ hạt.
- `gnn_eq19_plot.png` vẽ chỉ số và đạo hàm theo thời gian.
- `analysis_metadata.json` ghi cấu hình phân tích.
- `random_reference` bằng `N/(N−1)`, là kỳ vọng khi xáo nhãn trên cùng vị trí tâm hạt. Chỉ số thô có thể vượt 1.
- Khung thiếu một trong ba loại hạt được gắn `missing_species` và có giá trị chỉ số `NaN`. Dùng bản Eq. (18) cho giai đoạn chỉ có AM và CB.
- Mỗi tọa độ EDEMpy trả về được tính là một hạt. Láng giềng được chọn theo khoảng cách tâm–tâm 3D. Khi có đồng hạng khoảng cách, lựa chọn láng giềng có thể phụ thuộc phiên bản SciPy.

## Chạy kiểm thử

Bộ test dùng `unittest` chuẩn của Python cùng NumPy và SciPy. Phần kiểm tra luồng đọc deck dùng deck giả lập và không cần EDEMpy.

```bash
python -m unittest -v test_gnn_nadeem_eq19
```

Xem `UNIT_TEST_RESULTS.txt` để biết kết quả chạy.
