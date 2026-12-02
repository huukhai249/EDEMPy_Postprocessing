# EDEMpy — Generalized Nearest Neighbor Mixing Index (Nadeem Eq. 18)
## Phiên bản cuối cho **hai loại hạt AM + CB**, EDEM 2023.1

### 1. Phạm vi

Mã `gnn_nadeem_eq18.py` là bản viết lại của `Optimal_GNN.py` mà bạn gửi. Phần tính chỉ số sử dụng **đúng công thức (18)** trên ảnh bạn cung cấp:

\[
M_{GNN}=\frac{1}{N_B}\sum_{i\in A}\frac{n^B_i}{k} + \frac{1}{N_A}\sum_{j\in B}\frac{n^A_j}{k}.
\]

- `A` = AM, `B` = CB; `N_A`, `N_B` là số hạt của từng loại **tại frame đang xét**.
- `k` = số neighbor gần nhất **khác chính hạt đang xét**, tính theo khoảng cách tâm–tâm Euclidean trong 3D, không phải danh sách tiếp xúc cơ học.
- Nếu số hạt `N` quá nhỏ để có `k` neighbors: `k_effective=min(k,N-1)`; CSV ghi lại trạng thái `k_reduced_small_system`.
- Nếu một loại hạt không tồn tại trong frame: GNN = `NaN`, **không tự gán bằng 0**.
- **Không `clip` giá trị về [0,1]**. Trong cấu hình đặc biệt (ví dụ chỉ có hai hạt khác loại), Eq. 18 có thể > 1. Giá trị kỳ vọng của phép gán nhãn trộn ngẫu nhiên ở N hữu hạn là `N/(N-1)`.
- Chỉ áp dụng **2 loại hạt**. Không có code tính mixing cho PTFE hay loại thứ ba.

**Bài báo:** Humair Nadeem và cộng sự, *A particle scale mixing measurement method using a generalized nearest neighbor mixing index*, *Advanced Powder Technology* 34(2), 103933 (2023), DOI: https://doi.org/10.1016/j.apt.2022.103933.

### 2. Danh sách file

| File | Mục đích |
|---|---|
| `gnn_nadeem_eq18.py` | Chương trình tính GNN Eq. 18, đọc EDEM `.dem`, xuất CSV/PNG và metadata |
| `test_gnn_nadeem_eq18.py` | Unit tests và test đối chiếu với phép tính brute-force độc lập |
| `GNNMixingIdx_settings.txt` | Cấu hình mặc định 0.8–14 s, k=12, 2 loại AM/CB |
| `requirements.txt` | Yêu cầu NumPy, SciPy, Matplotlib (để biểu đồ) |
| `UNIT_TEST_RESULTS.txt` | Log kiểm thử thực tế trong môi trường tạo mã |
| `RUN_TESTS.bat` | Test nhanh trên Windows |

### 3. Cài đặt môi trường trên Windows

Tốt nhất dùng **Python environment có EDEMpy của Altair**, hoặc một virtual environment theo hướng dẫn chính thức. EDEMpy 2023.1 dùng Python 3.8; **không tự cài đè NumPy/SciPy trong thư mục Altair** vì có thể gây xung đột. Nếu chưa có SciPy, cài trong virtual environment riêng có truy cập EDEMpy.

Thử trong PowerShell/CMD:

```powershell
python -c "import edempy, numpy, scipy; print('EDEMpy / NumPy / SciPy OK')"
python -m unittest -v test_gnn_nadeem_eq18.py
```

Nếu `import edempy` lỗi, cần kích hoạt môi trường có EDEMpy của máy bạn. Unit tests **không cần EDEMpy**, nhưng chạy với file `.dem` thật thì cần.

### 4. Xác nhận particle types trước khi chạy

```powershell
python gnn_nadeem_eq18.py --deck "D:\Huu-Khai\EDEM_sim\Mixing.dem" --list-types
```

Tên `AM` và `CB_SubParticle` chỉ là **ví dụ từ mô hình bạn mô tả**. Hãy đổi nếu tên trong deck khác. Chương trình chấp nhận tên (`--am AM --cb CB_SubParticle`) **hoặc chỉ số** (`--am 0 --cb 1`). Nếu file không cho phép liệt kê tên, kiểm tra trong EDEM Creator.

Đối với CB_tetra: Meta-Particle gồm **4 CB constituent spheres**. Chương trình chỉ phân tích đúng ở cấp constituent sphere nếu **dữ liệu EDEMpy cung cấp tọa độ của từng sphere CB**. Khi `55% fill`, dự kiến khoảng 874.152 AM và 74.296 CB sphere (trong điều kiện không mất hạt). **Bắt buộc kiểm tra** cột `n_CB`: nếu kết quả gần 18.574 (số cluster) thay vì 74.296, nghĩa là dữ liệu đang được đọc ở cấp cluster, không phải constituent sphere. Khi đó không được diễn giải kết quả là GNN trên CB constituent spheres; cần xem lại particle type và representation.

### 5. Chạy một file DEM

**Lệnh ưu tiên** (dùng settings):

```powershell
python gnn_nadeem_eq18.py --deck "D:\Huu-Khai\EDEM_sim\Mixing.dem" --settings GNNMixingIdx_settings.txt --am AM --cb CB_SubParticle
```

**Chạy không có settings** (ghi đè trực tiếp):

```powershell
python gnn_nadeem_eq18.py --deck "D:\Huu-Khai\EDEM_sim\Mixing.dem" --start 0.8 --end 14 --k 12 --am 0 --cb 1 --batch-size 20000 --workers 8 --plots yes
```

**Nhiều file DEM trong cùng thư mục**:

```powershell
python gnn_nadeem_eq18.py --folder "D:\Huu-Khai\EDEM_sim" --recursive --settings GNNMixingIdx_settings.txt --am AM --cb CB_SubParticle
```

Nếu không cung cấp `--settings`, chương trình tự tìm `GNNMixingIdx_settings.txt` cạnh `.dem`; nếu không có, dùng mặc định. File settings gốc kiểu **hai dòng/tên khóa** vẫn đọc được.

### 6. Kết quả đầu ra

Với deck `Mixing.dem`, file kết quả xuất vào `Mixing_GNN_Nadeem/` cạnh file `.dem`:

- `gnn_eq18_by_time.csv`: thời gian, chỉ số GNN Eq.18, số AM/CB, sums của cross-species neighbors, hai local fractions, derivative dGNN/dt và status.
- `gnn_eq18_plot.png`: GNN(t), kỳ vọng random reference và dGNN/dt(t).
- `analysis_metadata.json`: các thiết lập và phiên bản thư viện.

**Mốc `end_time` được bao gồm** nếu có saved frame đúng tại mốc đó; thuật toán **không nội suy** hoặc tự bịa frame còn thiếu. Nếu không có frame trong khoảng, báo lỗi thay vì xuất file rỗng.

**Lưu ý:** Với nhiều saved frames và gần 1 triệu hạt, chạy full nearest-neighbor có thể mất đáng kể thời gian. `batch_size` kiểm soát RAM ở khâu query; `workers` kiểm soát CPU của KDTree. Cả hai **không thay đổi công thức hoặc tập hạt được tính**.

### 7. Điều đã được unit-test

- Eq.18 với hai mẫu số đúng `N_B`/`N_A`; có test để ngăn tái phát lỗi đảo mẫu số trong code cũ.
- Phân lớp hoàn toàn, k=1, nhiều tỷ lệ NA:NB, kiểm tra M>1 khi phù hợp.
- So sánh cKDTree với **reference O(N²)** triển khai riêng từ Eq.18 trên nhiều tập random/tỷ lệ loài khác nhau.
- Tính bất biến theo kích thước batch.
- Tọa độ trùng, tọa độ sai/NaN, hệ nhỏ hơn k, khuyết loài.
- Đọc cả file settings cũ và settings mới; mốc thời gian cuối; đạo hàm với timestamps không đều.
- EDEMpy *giả lập* `Deck`, đọc tên/index, chế độ chỉ đọc, CSV và lỗi thiếu type.

**Chưa thể khẳng định đã tích hợp thành công với EDEMpy thật** trên máy của bạn vì tại đây không có EDEM 2023.1 và file `.dem` thực. Trước khi dùng trong bài báo, chạy trên pilot `1.000 AM + 20 CB_tetra`, kiểm tra `n_AM, n_CB, k_effective` và đối chiếu một frame với phép tìm neighbor độc lập.

### 8. Giới hạn khoa học cần ghi trong paper

1. **Center-based kNN** không tính đến radius, contact geometry và hình dạng CB aggregate. Nếu AM lớn hơn CB, neighbor-by-center có thể tạo thiên lệch hình học.
2. **CB tetra:** ba sphere cùng agglomerate có thể là nearest neighbors; GNN có thể thay đổi cả do deagglomeration, không chỉ spatial mixing.
3. Với số AM >> CB, phân tích độ nhạy ở `k = 6, 12, 24, 48`; giữ cùng chuẩn particle counting, khối lượng/thành phần và fill cho hai impeller.
4. Random-label reference `N/(N-1)` là lý thuyết cho việc gán nhãn ngẫu nhiên lên các vị trí cố định, **không phải** một calibration vật lý của các CB cluster có tính kết dính.
5. Không cần bật Track Collisions hoặc lưu P–P Contacts chỉ để tính GNN; chương trình đọc particle positions trong các saved frames. CB breakage và AM–CB contact cần KPI riêng.

### 9. Link tài liệu Altair

- https://help.altair.com/2023.1/EDEM/EDEMpy/Loading_a_Deck.htm
- https://help.altair.com/2023.1/EDEM/EDEMpy/Reading_particle_data.htm
- https://2023.help.altair.com/2023.1/EDEM/EDEMpy/EDEMpy_Introduction.htm
