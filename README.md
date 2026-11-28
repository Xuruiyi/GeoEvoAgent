# GeoEvoAgent

GeoEvoAgent 研究机器人如何从示范和自主试做中学习可复用的操纵技能，并将这些技能用于新工单。系统采用 Code as Policies（CaP），由冻结的语言或视觉语言模型编写和调用控制程序，结合几何动作原语与执行反馈完成操作。经验库保留经过执行验证的程序、适用条件和可观测的动作效果，例如撤手后工件是否稳定留在目标区域。[框架设计与实施路线](项目文档/项目框架整体设计方案与具体实施路线.md)

## 研究问题

在相同的模型、工具和来源经历下，比较**空库、成功程序库、程序加效果证据**三种记忆条件。实验追踪额外的效果证据是否改变机器人实际发出的动作，以及这种变化能否提高首试成功率或降低执行成本。[技能学习与效果检验](项目文档/02_技能学习与效果检验.md)

| 评测方向 | 计划 |
| --- | --- |
| 熟悉任务提升 | 从 Object 示范和练习积累技能，在独立的 LIBERO-Pro Object 初态上评估。 |
| 同基准迁移 | 将同一批冻结版本用于留出的 LIBERO-Pro Goal 工单。 |
| 跨基准迁移 | 从原版 LIBERO 四类任务学习，在 robosuite 单臂工单上评估。 |

每次首试从指定冻结版本开始，可以在同一回合继续观察和纠偏。评测报告工单成功率、达到可靠性要求的工单覆盖及成本。[实验设计与验收协议](项目文档/03_实验设计与验收协议.md)

## 当前进展

仓库已有工单接入、回合执行与评分、冻结程序调用和证据归档实现，包含按钮按压、载台操纵和工件找正等仿真专项。公开基准的数据和运行接口正在准备，三项正式评测待执行。下一步是在 LIBERO-Pro Object 的独立开发初态上验收 CaP 抓放闭环，记录成功、失败和冻结程序重载。[实施状态](项目文档/04_实施路线与执行状态.md) · [项目总纲](项目文档/00_项目总纲与研究边界.md)

| 目录 | 内容 |
| --- | --- |
| [`src/geoevo/`](src/geoevo/) | GeoEvoAgent 的研究实现，包括工单、冻结程序和评测逻辑。 |
| [`configs/geoevo/`](configs/geoevo/) | 任务、实验和评测配置。 |
| [`src/cap_harness/`](src/cap_harness/) | 从 ASPIRE 复用的控制接口、仿真适配和运行记录。 |
| [`项目文档/`](项目文档/) | 研究动机、系统架构、实验协议与实施记录。 |

<a id="quick-start"></a>

## 快速开始

在安装了 `uv` 的环境中克隆仓库，建立 robosuite 开发环境，然后运行工单接入和找正评分的离线测试。

```bash
git clone https://github.com/Xuruiyi/GeoEvoAgent.git
cd GeoEvoAgent
scripts/bootstrap_robosuite.sh
.venv-robosuite/bin/python -m pytest tests/test_workorder_intake.py tests/test_alignment_score.py
```

仿真运行、LIBERO-Pro 安装及历史复现入口见环境手册。[运行环境](docs/environments.md) · [robosuite 指南](docs/robosuite.md) · [GeoEvoAgent 环境与复现](项目文档/05_环境安装与M0复现.md)

## 上游与许可

GeoEvoAgent 基于 NVIDIA ASPIRE 的 Code-as-Policy 运行底座。ASPIRE 代码采用 Apache License 2.0，第三方组件遵循各自的许可条款。[ASPIRE 仓库](https://github.com/NVlabs/ASPIRE) · [ASPIRE 论文](https://arxiv.org/abs/2607.00272) · [LICENSE](LICENSE) · [NOTICE](NOTICE)
