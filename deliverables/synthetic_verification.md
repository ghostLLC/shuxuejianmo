# 合成检验的打印数值

脚本是 `workspace/tests/test_core.py`。下面是单独运行

```
python workspace/tests/test_core.py
```

时终端原样打出的数。这些数来自固定随机种子的合成数据，不是十炉实测。

```
orthonormal_max_abs_error 4.566429e-08
recovery ok
derivative_max_abs_error 9.722621e-05
derivative ok
monotone_min_step 3.003768e-02
monotone ok
surface_spike_recall 1.000000
surface_rmse 2.620655
surface_censored_min 65535.000000
surface_isolated_ceiling_is_spike True
surface ok
prefix_sigma 2.472508
whole_sigma 23.838904
sigma_ratio 9.641589
frozen_sigma_gap 0.000000e+00
prefix scale ok
```

通过线仍然是：正交恢复误差小于 1e-5，直线导数误差小于 1e-4，单调拟合的相邻差分不小于 −1e-8，尖峰召回率不低于 0.8，可比较位置的均方根误差小于 12，删失平台上的报告值不低于 65535，整段尺度大于前缀尺度的 5 倍，冻结尺度与前缀尺度之差小于 1e-12。
