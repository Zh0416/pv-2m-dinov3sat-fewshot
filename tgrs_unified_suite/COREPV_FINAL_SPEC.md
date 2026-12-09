# CorePV-Final 定版说明

CorePV-Final 使用冻结的 DINOv3-SAT ViT-L/16、末四层平均特征、统一双尺度 M1、线性软置信度 M2 和像素级 RGB Guided Filter。正式推理的默认配置与三分辨率收口实验中的 `V3_4Layer_GF` 对齐。以下公式以 [正式核心模块](core/corepv_final.py) 为准。

## 1. 特征与三阶段计算

**特征。** DINOv3-SAT 的 0 基索引 20–23 对应末四层。`deep_32` 来自 512 输入，`deep_64` 来自 1024 输入。特征缓存保存四层平均后 L2 归一化的特征图。`encode_features` 读取通道优先 `[C,H,W]` 图，将其展开为按 `(y,x)` 排序的 float32 token 并再次 L2 归一化。正式版只使用这两路。`last_layer` 对照读取索引 23 的 `deep_32_s1` 和 `deep_64_s1`。

**M1 匹配。** 对支持掩膜按网格做面积池化，得到 token 前景覆盖率 $\rho$. 当 $\rho>0$ 时进入前景库，$\rho=0$ 时进入背景库。`weighted_topk_match` 以 $[c_{ij}]_+w_j$ 排序，保留 Top-3 后用完整带符号余弦 $c_{ij}$ 加权。

$$
A_i=\frac{\sum_{j\in\mathcal T_i} w_j c_{ij}}{\sum_{j\in\mathcal T_i} w_j+\epsilon},
\qquad \mathcal T_i=\operatorname{Top3}_{j\ \mathrm{available}}([c_{ij}]_+w_j).
$$

`geometric_shot_aggregate` 将各 shot 的前景分数按查询位置降序排列，以归一化权重 $2^{-k}$ 聚合，其中 $k=0,\ldots,K-1$。背景来自所有支持纯背景 token 的原始余弦 Top-3 均值。`run_m1_semantic` 融合两尺度。

$$
S_r=s_r^+-0.5s_r^-,\qquad
S_{\rm sem}=\omega S_{64}+(1-\omega)\,\operatorname{Bilinear}_{32\to64}(S_{32}).
$$

**M1 定标。** `calibrate_from_support` 在多 shot 时跨图留一，在单 shot 时按切比雪夫半径排邻自留一。细网格半径为 2，粗网格半径为 1。单图自定标与多图留一、正式推理统一使用 `align_corners=False` 双线性上采样融合粗细尺度分数。若某行没有远邻，使用去掉自身后的候选，只有一个前景 token 时以该 token 给出前景锚点。每张支持图优先在 $\rho\ge0.5$ 的位置取前景中位数，集合为空时使用 $\rho>0$ 的位置。对各图中位数取均值，背景分数在全部支持纯背景位置上取分位数。

$$
\mu_{\rm fg}=\operatorname{mean}_j Q_{0.50}(S_{{\rm fg},j}),\qquad
\mu_{\rm bg}=Q_{q_b}(\textstyle\bigcup_j S_{{\rm bg},j}),
$$

$$
m=\mu_{\rm fg}-\mu_{\rm bg},\quad
b=(\mu_{\rm fg}+\mu_{\rm bg})/2,\quad
T=\max\!\left(\frac{m}{2\log 4},\,0.04\right),\quad
P_{\rm sem}=\sigma((S_{\rm sem}-b)/T).
$$

**M2 自救。** `run_m2_soft_rescue` 从 $[2P_{\rm sem}-1]_+$ 和 $[1-2P_{\rm sem}]_+$ 得到查询前景及背景权重，使用同一 Top-3 原语。前景按权重取最多 256 个，背景按位置均匀取最多 1024 个。任一侧少于 3 个时沿用 M1 输出。满足条件时，前景种子统计对前景匹配排邻，背景统计使用查询自匹配分数 $S_q=s_q^+-s_q^-$。均值和标准差均按软权重计算。

$$
a_q=\frac{\mu_+\sigma_-+\mu_-\sigma_+}{\sigma_++\sigma_-+\epsilon},\qquad
\delta_q=\min\{[S_q-a_q]_+,\;[\mu_+-\mu_-]_+\},
$$

$$
S_{\rm res}=S_{\rm sem}+\lambda_{\rm pos}\delta_q,\qquad
P_{\rm res}=\sigma((S_{\rm res}-b)/T).
$$

**M3 Guided Filter。** `run_m3_guided_refinement` 以 `align_corners=False` 双线性上采样到 512×512。引导图为对齐原始 RGB，转换为 float32，最大值大于 1.5 时除以 255。以反射填充的 17×17 方窗计算下式，最后把概率截到 `[0,1]` 并按 `>=0.50` 输出掩膜。

$$
\mathbf a=(\operatorname{Cov}(I,I)+\epsilon_{\rm GF}\mathbf I_3)^{-1}\operatorname{Cov}(I,p),\quad
\beta=\overline p-\mathbf a^\top\overline I,\quad
P_{\rm final}=\operatorname{clip}_{[0,1]}(\overline{\mathbf a}^{\,\top}I+\overline\beta).
$$

`CorePVFinalPipeline.fit_support` 每个 episode 预计算支持库与定标。`predict_query` 返回 `mask`、`prob_final`、`prob_m1`、`prob_m2` 和 `diagnostics`，四张图均在 512×512 网格。支持项传入 `features` 和原始掩膜 `mask`，查询项传入 `features` 和 `rgb_512`。

## 2. 参数与常数审计

| 层级 | 字段或常数 | 默认值 | 用途 |
| --- | --- | --- | --- |
| 核心超参数 | `omega`, `q_b`, `lambda_pos` | 0.75, 0.95, 0.40 | 分别控制细尺度融合、背景定标和 M2 增益 |
| 标准 GF 参数 | `gf_radius`, `gf_eps` | 8 px, 0.001 | 一步细网格 token 的滤波半径与颜色协方差正则项 |
| 匹配算子 | `top_m`, `bg_weight`, shot 衰减 | 3, 0.50, $2^{-k}$ | Top-3 匹配、背景扣减与无参 shot 聚合 |
| 定标统计 | `fg_quantile`, `calib_logit_span` | 0.50, $2\log 4$ | 前景中位数，及 0.2–0.8 的对称 logit 间距 |
| 排邻与判决 | `exclude_radius_fine`, `exclude_radius_coarse`, `threshold` | 2, 1, 0.50 | 相同像素尺度排邻，最终零 logit 判决 |
| 数值防护 | `eps`, `min_temp` | $10^{-6}$, 0.04 | L2/匹配分母、M2 中点以及温度下限 |
| 查询采样上限 | `max_pos_seeds`, `max_neg_seeds` | 256, 1024 | 前景按置信权重取样，背景在展平网格上均匀取样 |
| GF 数值防护 | RGB 归一化判断、协方差行列式下限 | 1.5, $10^{-12}$ | 兼容 uint8 与 [0,1] RGB，并保护 float32 伴随矩阵求解 |
| 对照开关 | `feature_mode`, `enable_m2`, `refiner` | `4layer_mean`, `True`, `guided_filter` | 全量主表统一使用默认值 |

收口实验中，两套特征底座各有 9 个数据集 × shot 组合，GF 在 18 个对应对照中均提高 BF1@2。PV01 K=5 的四层平均路线从 M1 到 M1+M2 再到 GF，Dice 为 `0.7836 → 0.7965 → 0.8083`，BF1@2 为 `0.3361 → 0.4006 → 0.4940`。两套 GF 直接比较时，四层平均在 9 组中有 7 组 Dice 更高。PV03 与 PV08 的 K=1 为 LastLayer Dice 更高的两组。证据来自 [收口报告](outputs/cross_res_100q_gf_closure/gf_closure_report.md) 与 [收口结果 JSON](outputs/cross_res_100q_gf_closure/gf_closure.json)。

## 3. 资产地图

| 资产 | 定位 |
| --- | --- |
| [corepv_final.py](core/corepv_final.py) | 正式推理实现和唯一默认模型配置，输入为缓存特征、支持掩膜与 RGB |
| [run_corepv_final.py](experiments/run_corepv_final.py) | 正式评测、逐项回归、消融、敏感性和可选样本图入口 |
| [corepv_minimal_gf.py](core/corepv_minimal_gf.py)、[corepv_minimal_v2.py](core/corepv_minimal_v2.py) | 历史 GF/V2 算子与回归追溯。`pbdc_v2` 对照按需调用后者，连续输出保留滤波前概率 |
| [run_cross_res_100q_minimal_v2.py](experiments/run_cross_res_100q_minimal_v2.py) | 复用历史 split 读取、样本抽取、特征缓存接入和指标聚合 |
| [run_frontend_closure_100q.py](experiments/run_frontend_closure_100q.py)、[run_cross_res_100q_gf_closure.py](experiments/run_cross_res_100q_gf_closure.py) | 历史前端验证与 GF 收口实验 |
| [正式回归产物](outputs/corepv_final/summary_report.md) | 每集指标 JSON、回归差值及汇总报告 |

## 4. 100 图数值回归

回归先检查 split、查询和支持 episode 清单的 SHA-256，逐项比较完整精度 JSON 中的 Dice、IoU、BF1@1、BF1@2、Prec、Rec、Sm<5R。阈值为每项绝对误差不超过 $10^{-4}$。计时单独报告。三套完整 query 集分别为 PV01 515 张、PV03 561 张、PV08 544 张，每档使用各自的 5 个锁定支持 episodes。PV03 的场景指标和 Sm<5R 延续历史逐图加权协议，其余总体指标使用站点宏平均。

| 数据集 | K=1 最大绝对误差 | K=3 最大绝对误差 | K=5 最大绝对误差 | 状态 |
| --- | ---: | ---: | ---: | --- |
| PV01 | — | — | — | 本地缺少完整的锁定查询和支持图，待 Kaggle 验证 |
| PV03 | — | — | — | 本地缺少完整的锁定查询和支持图，待 Kaggle 验证 |
| PV08 | $4.04033\times10^{-4}$ | $9.36169\times10^{-5}$ | $3.31223\times10^{-5}$ | K=3 和 K=5 通过，K=1 对 Kaggle 锚点超差 |

PV08 复用 RTX 3050 Ti 上生成的 125 份既有特征缓存。归档锚点在 Tesla T4 上重新提取了四层平均特征，K=1 的最大差值出现在 Recall。以同一份本地缓存复跑历史 `V3_4Layer_GF` 和正式版，K=1 的 500 次预测中，支持定标、M1/M2 和 GF 概率逐元素一致，七项指标最大绝对误差为 0。两份本地结果相对归档锚点有相同偏差。复核记录见 [跨环境逐项差值](outputs/corepv_final/pv08_metrics.json) 和 [同缓存诊断](outputs/corepv_final/pv08_same_cache_check.json)。

PV01 完成了单张真实图的正式推理、计分和写盘检查。全量、消融及敏感性入口分别用这张图通过运行检查。全量论文实验与其余三分辨率回归需使用完整挂载数据及与锚点一致的编码环境。

## 5. 复现命令

在仓库根目录使用同一已锁定的 DINOv3-SAT 权重和 ESSD 数据。Kaggle 挂载路径自动发现。本地使用 `--essd-root` 指定包含 `PV01`、`PV03`、`PV08` 的目录。可用 `--cache-source` 指定只读特征来源。缺失特征由 [原四层提取器](core/features_4layer.py) 生成，使用 DINOv3 源码提交 `6876159a11b4df116f30f667f8c9888617df0751` 和 SHA-256 前缀 `eadcf0ff` 的权重。离线提取可用 `--weights` 和 `--source-dir` 指向该 checkpoint 和已有的锁定源码工作树。

```powershell
# 本地回归，用当前可用数据校验三档 K
python tgrs_unified_suite/experiments/run_corepv_final.py --mode verify_100q --datasets pv01 pv03 pv08 --essd-root E:/PV-DINOV3SAT/tmp/corepv_minimal_essd

# 挂载完整数据后运行全三集回归
python tgrs_unified_suite/experiments/run_corepv_final.py --mode verify_100q --datasets pv01 pv03 pv08 --shots 1 3 5 --output-dir tgrs_unified_suite/outputs/corepv_final/verify_all

# 完整论文主表
python tgrs_unified_suite/experiments/run_corepv_final.py --mode full --datasets pv01 pv03 pv08 --shots 1 3 5 --num-workers 4 --output-dir tgrs_unified_suite/outputs/corepv_final/full

# 模块消融和可选后端、底座对照
python tgrs_unified_suite/experiments/run_corepv_final.py --mode ablation --datasets pv01 pv03 pv08 --shots 1 3 5 --include-pbdc --include-last-layer --save-visuals --output-dir tgrs_unified_suite/outputs/corepv_final/ablation

# 全量单因素敏感性
python tgrs_unified_suite/experiments/run_corepv_final.py --mode sensitivity --datasets pv01 pv03 pv08 --shots 1 3 5 --sensitivity-params omega q_b lambda_pos gf_radius --output-dir tgrs_unified_suite/outputs/corepv_final/sensitivity
```

敏感性每行只改变一个参数，三分辨率与所有 K 共用同一组候选值。默认扫描 `omega={0.50, 0.625, 0.75, 0.875, 1}`、`q_b={0.85, 0.90, 0.95, 0.975, 0.99}`、`lambda_pos={0, 0.20, 0.40, 0.60, 0.80}`、`gf_radius={4, 6, 8, 10, 12}`，每个扫描与同一默认结果对照。指定一个 `--sensitivity-params` 参数时，可以用 `--values` 替换该参数的扫描网格。
