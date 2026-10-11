# Benchmark protocol 2026-10-12.1

This directory records where a baseline lives. It does not copy source code from the other repositories.

A row has four fields:

- repository
- exact commit
- fidelity, using F0-F3 for a paper-derived tree
- protocol version

F0 means upstream-like compatibility edits. F1 means a platform adaptation. F2 means an algorithm-modified derivative. F3 means the tree is no longer a fair original baseline. If the upstream commit cannot be proven, the field says unknown/unresolved.
