# Fast-WAM Training · 单卡训练加速

在 **1 张 Ascend 910C、8 小时**内优化 WorldTrainer 的 Fast-WAM 训练吞吐。不限迭代次数，提交一个可复跑的最佳版本。

## 训练约束

使用 LIBERO Spatial，单卡 batch 1，梯度累积 1。每个窗口含 33 步状态、32 步动作和 9 帧双相机画布（224 × 448）。沿用[原生配方](../../training/configs/native/fastwam.yaml)，设备切换至 NPU，公开种子 42。

允许修改候选侧数据加载、算子、模型执行与训练循环。保持原始输入顺序、随机条件、模型、精度配方、损失权重和优化器语义。必须在线读取双相机和文本，计算视频与动作两条分支，完整反向并更新。禁止预计算特征、跳步、回放结果、按是否计时切换算法或修改评测与参考程序。

## 自测

从仓库的 `embodied/` 目录启动。按 [Fast-WAM 环境说明](../../../src/embodied/models/fastwam/README.md) 准备资产和上游仓，设置 `ASSET_ROOT`、`FASTWAM_ROOT`。如上游使用独立环境，用 `REFERENCE_PYTHON` 指定解释器。每次使用新输出目录。

```bash
test_fastwam=benchmarks/infra/fastwam-training/self_test.sh
# 改代码前在原始 WorldTrainer 上运行一次
bash "$test_fastwam" baseline --output outputs/base
# 迭代时可选 4 步快检或 16 步精度检查
bash "$test_fastwam" quick --output outputs/quick-01
bash "$test_fastwam" check --output outputs/check-01
# 最佳候选从头验精度，通过后测速
bash "$test_fastwam" full --baseline outputs/base --output outputs/trial-01
```

## 评测与提交

- **精度**。与官方 FastWAM 独立读数并连续更新 16 步。每步总 Loss、视频 Loss、动作 Loss 的相对误差分别 < 2%，裁剪前全局梯度范数相对误差 < 15%。分母取参考绝对值，参考为零时要求候选为零。输入、掩码、噪声、时间步和监督量须一致。
- **性能**。预热 10 步，计时 50 步，独立重复 3 次。计时覆盖在线取数至优化器更新。加速比为候选与原始 WorldTrainer 的样本吞吐中位数之比。
- **交付**。提交可在原始仓库应用的 `fastwam.patch`（含新增文件）、复跑命令和最佳版本的 `result.json`。使用自测配置参数时随提交提供完整命令。

自测返回非零退出码表示未通过或执行失败。查看输出目录中的 `result.json`、`accuracy/accuracy.json` 和 `accuracy.log`。

目前为公开试跑，门限待 910C 标定。自测结果不计正式成绩。
