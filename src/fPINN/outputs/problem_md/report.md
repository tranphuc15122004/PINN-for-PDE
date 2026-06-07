# Bao Cao So Sanh fPINN Voi Ket Qua Tham Chieu

## Cau Hinh Thuc Nghiem

Thuc nghiem nay su dung cac bai toan trong `problem.md`, voi dao ham phan cap trai Riemann-Liouville `D_{0+}^alpha`.

- Mien tinh: `[0, 1]`
- Bac phan cap: `alpha = 0.75`
- So diem luoi: `240`
- Toi uu: Adam `1500` epoch, sau do L-BFGS `200` iteration toi da
- Diem so sanh: `x = 0.1, 0.2, ..., 1.0`
- Metric chinh:
  - `MAE`: trung binh sai so tuyet doi tai 10 diem so sanh
  - `max_abs`: sai so tuyet doi lon nhat tai 10 diem so sanh
  - `relative_l2_error`: sai so L2 tuong doi cua fPINN

Lenh da chay:

```bash
python -m src.fPINN.main_problem --num-points 240 --adam-epochs 1500 --lbfgs-max-iter 200
```

Luu y: trong `problem.md`, Example 4.1 co dau hieu OCR lan giua `D^0.5` va bang ket qua `alpha = 0.75`. Thuc nghiem nay chay theo bang so sanh `alpha = 0.75` de doi chieu cong bang voi cot ANN tham chieu.

## Tong Hop Ket Qua

| Bai toan | Width | fPINN MAE | ANN tham chieu MAE | fPINN max_abs | ANN tham chieu max_abs | Ket luan |
|---|---:|---:|---:|---:|---:|---|
| Example 4.1, alpha=0.75 | 6 | 9.6498e-04 | 9.4210e-04 | 1.2334e-03 | 1.6970e-03 | Gan tuong duong; fPINN kem nhe ve MAE nhung tot hon ve max_abs |
| Example 4.2 | 6 | 1.7060e-03 | 1.8193e-03 | 3.0634e-03 | 2.7600e-03 | fPINN tot hon ve MAE, kem nhe ve max_abs |
| Example 4.2 | 10 | 1.7129e-03 | 2.3976e-03 | 3.0749e-03 | 4.4320e-03 | fPINN tot hon ca MAE va max_abs |
| Example 4.2 | 20 | 1.7060e-03 | 1.0079e-02 | 3.0898e-03 | 1.3625e-02 | fPINN tot hon ro ret |

## Nhan Xet Chinh

Qua 4 cau hinh so sanh, fPINN cho ket qua **tot hon hoac gan tuong duong** voi ket qua ANN tham chieu trong `problem.md`.

- Theo `MAE`, fPINN tot hon trong `3/4` cau hinh.
- O Example 4.1, fPINN co `MAE = 9.6498e-04`, gan sat ANN tham chieu `9.4210e-04`; chen lech rat nho.
- O Example 4.2 width 10 va width 20, fPINN tot hon ro rang, dac biet width 20:
  - fPINN MAE: `1.7060e-03`
  - ANN tham chieu MAE: `1.0079e-02`
  - fPINN giam sai so trung binh khoang `83%` so voi ANN tham chieu.
- Sai so cua fPINN o Example 4.2 co xu huong tang dan ve gan `x=1.0`. Nguyen nhan kha hop ly la sai so roi rac hoa cua cong thuc Grunwald-Letnikov mot phia cho dao ham Riemann-Liouville.

## Chi Tiet Example 4.1

Bai toan co nghiem giai tich `y(x)=x`.

| x | Analytical | fPINN | ANN tham chieu | Error fPINN | Error ANN |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.100000 | 0.100322 | 0.098366 | 3.2223e-04 | 1.6340e-03 |
| 0.2 | 0.200000 | 0.200597 | 0.199878 | 5.9703e-04 | 1.2200e-04 |
| 0.3 | 0.300000 | 0.300824 | 0.299794 | 8.2366e-04 | 2.0600e-04 |
| 0.4 | 0.400000 | 0.401001 | 0.398923 | 1.0014e-03 | 1.0770e-03 |
| 0.5 | 0.500000 | 0.501129 | 0.498303 | 1.1294e-03 | 1.6970e-03 |
| 0.6 | 0.600000 | 0.601207 | 0.598746 | 1.2070e-03 | 1.2540e-03 |
| 0.7 | 0.700000 | 0.701233 | 0.699843 | 1.2334e-03 | 1.5700e-04 |
| 0.8 | 0.800000 | 0.801208 | 0.798521 | 1.2079e-03 | 1.4790e-03 |
| 0.9 | 0.900000 | 0.901130 | 0.898314 | 1.1297e-03 | 1.6860e-03 |
| 1.0 | 1.000000 | 1.000998 | 0.999891 | 9.9806e-04 | 1.0900e-04 |

Nhan xet: ANN tham chieu co MAE nho hon mot chut, nhung fPINN co sai so lon nhat nho hon. Hai ket qua co the xem la canh tranh truc tiep.

## Chi Tiet Example 4.2, Width 20

Bai toan co nghiem giai tich `y(x)=x^2`. Day la cau hinh ma fPINN tot hon ANN tham chieu ro nhat.

| x | Analytical | fPINN | ANN tham chieu | Error fPINN | Error ANN |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.010000 | 0.010279 | 0.001865 | 2.7874e-04 | 8.1350e-03 |
| 0.2 | 0.040000 | 0.040616 | 0.032515 | 6.1583e-04 | 7.4850e-03 |
| 0.3 | 0.090000 | 0.090960 | 0.082107 | 9.6014e-04 | 7.8930e-03 |
| 0.4 | 0.160000 | 0.161277 | 0.151414 | 1.2775e-03 | 8.5860e-03 |
| 0.5 | 0.250000 | 0.251562 | 0.240878 | 1.5624e-03 | 9.1220e-03 |
| 0.6 | 0.360000 | 0.361837 | 0.349838 | 1.8368e-03 | 1.0162e-02 |
| 0.7 | 0.490000 | 0.492135 | 0.479006 | 2.1345e-03 | 1.0994e-02 |
| 0.8 | 0.640000 | 0.642475 | 0.627930 | 2.4749e-03 | 1.2070e-02 |
| 0.9 | 0.810000 | 0.812830 | 0.796375 | 2.8296e-03 | 1.3625e-02 |
| 1.0 | 1.000000 | 1.003090 | 0.987286 | 3.0898e-03 | 1.2714e-02 |

Nhan xet: fPINN bam sat nghiem giai tich hon ANN tham chieu tai tat ca 10 diem so sanh.

## Ket Luan

Ket qua thuc nghiem cho thay fPINN la phuong phap **hieu qua va canh tranh tot** tren cac bai toan Riemann-Liouville trong `problem.md`.

Danh gia tong quat:

- Example 4.1: fPINN gan tuong duong voi ANN tham chieu.
- Example 4.2 width 6: fPINN tot hon nhe theo MAE.
- Example 4.2 width 10: fPINN tot hon ro hon.
- Example 4.2 width 20: fPINN vuot troi so voi ANN tham chieu.

Do do, voi cau hinh hien tai, co the ket luan rang **fPINN dat ket qua tot hon ket qua so sanh trong phan lon thuc nghiem**, va trong truong hop con lai thi sai khac rat nho.

