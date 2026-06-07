# DeepXDE Benchmark Cho Cac Vi Du Trong problem.md

## Ghi Chu Ve Tinh Cong Bang

`problem.md` su dung dao ham Riemann-Liouville trai `D_{0+}^alpha` voi `alpha = 0.75`.
Trong khi do, `dde.data.FPDE` cua DeepXDE local la solver cho fractional Laplacian/directional fractional derivative voi mien zero exterior va theo tai lieu source yeu cau lop bai toan `1 < alpha < 2`.

Vi vay, cac vi du trong `problem.md` **khong phu hop de chay truc tiep bang `dde.data.FPDE`**. Script thuc nghiem da dung DeepXDE theo cach sau:

- Dung `dde.Model`, `dde.nn.FNN`, `dde.data.PDE`
- Backend: PyTorch
- Residual Riemann-Liouville trai duoc lap bang ma tran Grunwald-Letnikov mot phia, giong benchmark fPINN tu viet
- Dieu kien `y(0)=0` duoc ep bang output transform `y = x * NN(x)`

Script:

```bash
python -m src.fPINN.main_problem_deepxde --num-points 240 --adam-epochs 1500 --lbfgs-max-iter 0
```

## Ket Qua DeepXDE Adam-Only

| Bai toan | Width | DeepXDE MAE | ANN tham chieu MAE | DeepXDE max_abs | ANN tham chieu max_abs | Nhan xet |
|---|---:|---:|---:|---:|---:|---|
| Example 4.1, alpha=0.75 | 6 | 6.7296e-03 | 9.4210e-04 | 1.2496e-02 | 1.6970e-03 | DeepXDE Adam-only kem hon ANN tham chieu |
| Example 4.2 | 6 | 9.3834e-03 | 1.8193e-03 | 1.9450e-02 | 2.7600e-03 | DeepXDE Adam-only kem hon ANN tham chieu |
| Example 4.2 | 10 | 6.8220e-03 | 2.3976e-03 | 1.0307e-02 | 4.4320e-03 | DeepXDE Adam-only kem hon ANN tham chieu |
| Example 4.2 | 20 | 4.1660e-03 | 1.0079e-02 | 7.0128e-03 | 1.3625e-02 | DeepXDE Adam-only tot hon ANN tham chieu |

## So Sanh Voi fPINN Tu Viet

Ket qua fPINN tu viet truoc do su dung Adam + L-BFGS. So sanh MAE:

| Bai toan | Width | fPINN tu viet MAE | DeepXDE Adam-only MAE | ANN tham chieu MAE |
|---|---:|---:|---:|---:|
| Example 4.1, alpha=0.75 | 6 | 9.6498e-04 | 6.7296e-03 | 9.4210e-04 |
| Example 4.2 | 6 | 1.7060e-03 | 9.3834e-03 | 1.8193e-03 |
| Example 4.2 | 10 | 1.7129e-03 | 6.8220e-03 | 2.3976e-03 |
| Example 4.2 | 20 | 1.7060e-03 | 4.1660e-03 | 1.0079e-02 |

Nhan xet: voi cung so diem luoi va 1500 Adam epoch, DeepXDE Adam-only chua toi uu bang pipeline fPINN tu viet co them L-BFGS.

## Kiem Tra Them Voi L-BFGS

Da chay rieng case `example_4_2_width_20` voi Adam + L-BFGS:

```bash
python -m src.fPINN.main_problem_deepxde --num-points 240 --adam-epochs 1500 --lbfgs-max-iter 40 --cases example_4_2_width_20
```

Ket qua:

| Bai toan | Width | DeepXDE Adam+L-BFGS MAE | fPINN tu viet MAE | ANN tham chieu MAE |
|---|---:|---:|---:|---:|
| Example 4.2 | 20 | 1.7524e-03 | 1.7060e-03 | 1.0079e-02 |

Nhan xet: khi them L-BFGS, DeepXDE dat ket qua gan bang fPINN tu viet va tot hon ro ret so voi ANN tham chieu. Dieu nay cho thay khac biet lon o ket qua Adam-only chu yeu den tu toi uu, khong phai tu ban chat DeepXDE.

## Ket Luan

- Khong the dung truc tiep `dde.data.FPDE` cho cac vi du trong `problem.md`, vi bai toan la Riemann-Liouville ODE `alpha=0.75`, khong phai fractional Laplacian FPDE `1<alpha<2`.
- DeepXDE co the chay duoc benchmark nay neu dung training stack cua DeepXDE va custom residual Riemann-Liouville.
- DeepXDE Adam-only kem hon fPINN tu viet trong da so case.
- DeepXDE Adam+L-BFGS tren case width 20 dat MAE `1.7524e-03`, gan voi fPINN tu viet `1.7060e-03`.

