# Baseline registry

Protocol version: 2026-10-12.1 (consolidated into `baselines/` on 2026-12-09)

| Baseline | In-repo path | Consolidated tip / Archive tag | Fidelity | Upstream commit | Notes |
|---|---|---|---|---|---|
| DashGo-RL / GeoNav (mainline) | repo root (`apps/`, `src/`, `workspaces/`) | `ad9cf5a1b021687862a8abb9a9ab315ca54e72c2` | not a paper baseline | none | Native DashGo PPO stack. Consolidation does not alter mainline code. |
| DashGo-NavRL (formerly `TNHTH/dashgo-navrl`) | [`baselines/navrl/`](../baselines/navrl/) | `c233a4a765a5d36a022396f9a45a51afce53aa59` (`archive/dashgo-navrl-main`) | F3 | unknown/unresolved | Platform, action, observation, and reward differ from the local NavRL checkout named in that repo. |
| DashGo-SEA-Nav (formerly `TNHTH/dashgo-sea-nav`) | [`baselines/sea-nav/`](../baselines/sea-nav/) | `0c517d349e4b6400dd5faafbd312ab80a8259ec3` (`archive/dashgo-sea-nav-main`) | F2 | `fbce672c22d432e0ba8c9ef1b1e822f8fbd3ec96` | `11chens/SEA-Nav-Code`. DashGo actor, CBF, and reward path are modified. |
| DashGo-NeuPAN (formerly `TNHTH/dashgo-neupan`) | [`baselines/neupan/`](../baselines/neupan/) | `16ab1dd9745838fc47172f85278ea9b1aac8a727` (`archive/dashgo-neupan-main`) | F1 | `579e7afa239cd7ff61f7f63fbd4aaaecbb136d3b` | `hanruihua/NeuPAN` (GPL-3.0 in `baselines/neupan/LICENSE`). The `neupan` package tree matches; DashGo files are examples. |

Hardware, Isaac, and robot runs were not executed for this registry. Those rows stay at V0.
