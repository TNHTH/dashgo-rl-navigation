# DashGo Platform Baselines

本目录收纳此前独立托管的三个 DashGo 同平台对比基线仓库，通过无压缩 `git subtree` 完整保留各自原始 Git 提交历史与文档，与主项目 GeoNav/PPO 源码及测试保持物理隔离。

| 子目录 | 原独立仓库 | 原始 `main` 提交 / 锚点标签 | 保真度 (Fidelity) | 上游出处 | 许可证边界 |
|---|---|---|---|---|---|
| [`navrl/`](./navrl/) | `TNHTH/dashgo-navrl` | `c233a4a7` · `archive/dashgo-navrl-main` | F3 | NavRL-style stack（上游 commit 未解析） | 见子目录说明（无单独根 LICENSE） |
| [`neupan/`](./neupan/) | `TNHTH/dashgo-neupan` | `16ab1dd9` · `archive/dashgo-neupan-main` | F1 | `hanruihua/NeuPAN@579e7afa` | **GPL-3.0**（独立见 [`neupan/LICENSE`](./neupan/LICENSE)） |
| [`sea-nav/`](./sea-nav/) | `TNHTH/dashgo-sea-nav` | `0c517d34` · `archive/dashgo-sea-nav-main` | F2 | `11chens/SEA-Nav-Code@fbce672c` | 见子目录上游说明 |

## 隔离与使用边界

- **协议边界**：各基线子目录独立沿用其各自上游许可证（特别是 `baselines/neupan/` 独立适用 GPL-3.0），不影响主仓其他目录的权属边界。
- **环境与测试隔离**：主仓根目录 `pytest.ini` 已将 `baselines` 加入 `norecursedirs`，避免不同仿真依赖（如 Isaac Gym / Isaac Lab / ROS 2）互相干扰；如需运行某个基线的独立测试，请进入对应子目录并激活其声明的环境。
- **对比口径**：完整基线登记与保真度定义见 [`benchmarks/protocol.md`](../benchmarks/protocol.md) 与 [`benchmarks/registry.md`](../benchmarks/registry.md)。
