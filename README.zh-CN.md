![Passenger Experience Reliability](reports/figures/research_header.svg)

# 乘客体验可靠性分析

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10–3.14-356C8C)](pyproject.toml)
[![MIT](https://img.shields.io/badge/Code-MIT-00877e)](LICENSE)

**一份不完整的问卷，什么时候不该被模型自动判定？**

项目研究缺题、概率校准与复核成本，严格区分三条证据：航空问卷受控实验、官方 SFO 年度机场调查、
机制已知的虚构数据。总评已有时直接读取答案；模型估计不能冒充受访者的真实回答。

[English](README.md) · [文档导航](docs/INDEX.md) · [研究故事](docs/RESEARCH_STORY.zh-CN.md) · [版本变化](CHANGELOG.md)

## 两分钟开始

克隆仓库后，使用 Python 3.10–3.14：

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
experience-reliability inspect-quality --input examples/reliability_inputs.csv
```

不需要 GPU、真实数据、账号或模型。六条手写示例区分缺题、非法评分、不适用 0 和总评已知。
这只是**输入检查**，不是准确率或可靠性保证。

**浏览已完成的实验：**[下载离线证据页](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)，
用浏览器打开即可切换模型、缺题场景、策略与复核成本。只有聚合数据，不上传问卷、不启动服务器、无需联网。
[页面源码](research/experience_reliability/controlled_results/evidence.html)。

[![离线证据页预览](reports/figures/explorer_preview.png)](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)

## 改变项目方向的发现

首轮完整问卷 AUROC 约 0.994，但模拟三项关键评分缺失后，原始流程仍自动接受 **99.81%** 的记录，
其中 **56.02%** 判断错误。最初 TabM 看似更稳健；事后诊断发现，中位数填补就能让 CatBoost 恢复大部分差距。
因此，我们先控制预处理混杂，而不是直接宣称新架构获胜。

### 缺题增强有用，但不是免费提升

四组实验共享训练中位数与 14 项缺题指示，三个训练种子使用同一份 20,000 条同来源留出。
不使用旧 teacher 或外部 OOF。

| 流程 | 完整问卷 NLL ↓ | 30% 缺题 NLL ↓ |
|---|---:|---:|
| CatBoost，无增强 | 0.09976 | 0.24971 |
| CatBoost，有增强 | 0.10758 | 0.16818 |
| TabM，无增强 | 0.09542 | 0.25520 |
| TabM，有增强 | 0.09674 | 0.15657 |

增强改善了模拟缺题，却使完整问卷表现略降。简单质量门也未必划算：TabM 增强流程在 30% 缺题时，
质量加置信度只接受 14.24%，单纯置信度接受 85.77%。假设自动错误代价为 1、完美人工复核代价为 0.05，
两者每条成本分别 **0.04496** 与 **0.02613**。这不是实测金额或经营收益。
全部转人工意味着复核率 100%、接受错误率 **NA**，不是“零错误模型”。

[受控结果](research/experience_reliability/controlled_results/REPORT.zh-CN.md) ·
[冻结协议](research/experience_reliability/CONTROLLED_V2.md) ·
[首轮探索](research/experience_reliability/results/REPORT.zh-CN.md) ·
[事后诊断](research/experience_reliability/POSTHOC_DIAGNOSTIC.md)

### 总体覆盖率可能掩盖最关心的人群

官方 SFO 任务按 2016 年调查批次隔离训练和校准，以 2017 年 2,688 条有效总评测试。
目标另行定义为**低总体机场评级（Q7ALL 1–3）**，不是航空公司“不满意”。0 未答与 6 不适用分别编码。

| 模型 | 2017 AUROC | NLL ↓ | LAC 总体覆盖 | LAC 低评级类覆盖 |
|---|---:|---:|---:|---:|
| 逻辑回归 | 0.9055 | 0.28581 | 90.51% | 66.18% |
| CatBoost | 0.9114 | 0.27231 | 90.29% | 63.35% |
| TabM | 0.9070 | 0.27782 | 91.01% | 68.40% |

**总体接近 90%，不代表低评级类也有 90% 覆盖。**预设非随机 APS 变体全部返回两个类别：覆盖 100%，
但没有单标签区分力。全部负结果保留，不根据测试结果重新选方法，也不宣称 SOTA。

[官方年度研究](research/sfo_transfer/README.md) · [完整报告](research/sfo_transfer/results/REPORT.zh-CN.md) ·
[来源、许可和哈希](research/sfo_transfer/source_manifest.json)

## 复现、查看或扩展

| 目的 | 入口 |
|---|---|
| CPU 冒烟或完整实验 | [使用指南](docs/RESEARCH_USAGE.md)：安装 `.[research]`，冒烟默认 CPU，完整实验支持 `--device cpu` |
| 获取官方 SFO 数据 | `experience-reliability fetch-sfo`：固定文件哈希，可显式指定代理，无隐式下载 |
| 自主生成机制数据 | [合成机制](research/synthetic_mechanisms/README.md)：9,500 个独立虚构 ID，含配对版本共 18,500 行 |
| 检查证据链 | [证据地图](docs/EVIDENCE_MAP.md)与[协议导航](docs/INDEX.md#protocols-and-results) |
| 贡献或维护 | [贡献指南](CONTRIBUTING.md)、[维护政策](MAINTENANCE.md)、[安全说明](SECURITY.md) |

```bash
# 先安装与硬件兼容的 PyTorch，再安装研究依赖：
python -m pip install -e ".[research,dev]"
experience-reliability study --smoke --device cpu --out artifacts/my_smoke
# 已准备源数据时，完整运行需新输出目录：
experience-reliability study --device cpu --out artifacts/my_controlled_run
```

在仓库根目录运行。原始问卷、ID、逐人预测和下载权重不进入发布树；有效配置会记录在新运行目录，
已完成结果不静默覆盖。公开指标属于当时的环境，升级依赖不等于逐位复现。[环境说明](docs/ENVIRONMENTS.md)

## 方法与边界

基于 [CatBoost（NeurIPS 2018）](https://arxiv.org/abs/1706.09516)、
[普通 TabM（ICLR 2025）](https://arxiv.org/abs/2410.24210)、
[温度校准（ICML 2017）](https://proceedings.mlr.press/v70/guo17a.html)及
[LAC／明确标注的非随机 APS 变体（NeurIPS 2020）](https://arxiv.org/abs/2006.02544)。
这是受控应用与失效分析，不是新分类器或新定理。

航空问卷采集来源仍未独立核实；SFO 有官方出处，但只有两个历史年份、研究者定义的阈值和不完整抽样设计。
两项研究都不证明因果服务改善、未来年份可靠性、生产安全或真实运营收益。合成记录不是真实旅客，
从未混入官方年度测试。[数据权利与限制](data/README.md)

保留仓库和包名以兼容历史。[比赛版本](docs/legacy/INDEX.md)有明确边界；旧二进制模型与原始行输出
已从当前发布树移除，Git 历史和原标签保持不变。代码使用 [MIT](LICENSE) 许可。
