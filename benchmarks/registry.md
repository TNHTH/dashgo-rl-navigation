# Baseline registry

Protocol version: 2026-10-12.1

| Repository | Exact commit | Fidelity | Upstream commit | Notes |
|---|---|---|---|---|
| TNHTH/dashgo-rl-navigation | ad9cf5a1b021687862a8abb9a9ab315ca54e72c2 | not a paper baseline | none | Native DashGo PPO stack. This registry commit does not change that code. |
| TNHTH/dashgo-navrl | 2168d02b382a2b69ec24790be6920da266e091bb | F3 | unknown/unresolved | Platform, action, observation, and reward differ from the local NavRL checkout named in that repo. |
| TNHTH/dashgo-sea-nav | 1efffd6072667258c612b2cf0e4d85269da114e2 | F2 | fbce672c22d432e0ba8c9ef1b1e822f8fbd3ec96 | 11chens/SEA-Nav-Code. DashGo actor, CBF, and reward path are modified. |
| TNHTH/dashgo-neupan | 7751527450e7349ec3b2ec5562cdd3aa0fd427e8 | F1 | 579e7afa239cd7ff61f7f63fbd4aaaecbb136d3b | hanruihua/NeuPAN. The neupan package tree matches; DashGo files are examples. |

Hardware, Isaac, and robot runs were not executed for this registry. Those rows stay at V0.
