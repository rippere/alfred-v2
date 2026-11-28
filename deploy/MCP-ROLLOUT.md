# MCP servers on `.venv-mcp` (fastmcp 4.x): rollout gates

The daemons keep running on `/home/rippere/alfred-v2/.venv` (fastmcp 3.2.4).
The MCP servers move to the separate `/home/rippere/alfred-v2/.venv-mcp`
(fastmcp 4.x) one at a time. The same `src/` must work on both.

## Gate 0: re-point the editable install at the master checkout

`.venv-mcp` was built while the feature branch was in a git worktree, so its
editable install may still point at `.claude/worktrees/...`. A server repointed
at that venv would serve frozen branch code, and it would fail with
`ModuleNotFoundError` once the worktree is removed. Under
`Restart=on-failure`, alfred-mcp-http would then crash-loop.

Run this after the PR is merged into the master checkout and before any repoint:

```sh
uv pip install --python /home/rippere/alfred-v2/.venv-mcp/bin/python \
    --no-deps -e /home/rippere/alfred-v2
cd /home/rippere/alfred-v2 && .venv-mcp/bin/python -m alfred.mcp.compat
# expect: [ok] alfred imported from /home/rippere/alfred-v2/src/alfred
```

`python -m alfred.mcp.compat [ROOT]` exits 1 unless `alfred` is imported from
`ROOT/src/alfred` (ROOT defaults to the current directory). Every server also
logs `mcp.alfred_from_worktree` at startup if it is running worktree code.

Never `uv sync`, `uv lock --upgrade` or install into `.venv`.

## Repoint order

1. Meta (`alfred`) registration onto `.venv-mcp`. It gets skills, no tasks.
2. `alfred-mcp-http.service` ExecStart onto `.venv-mcp` (needs Ben's go: restart).
   Then run the 401/401/200 self-probe.
3. `alfred-vault` stays on `.venv` (3.2.4) for now. Tasks stay off
   (`ALFRED_MCP_TASKS` unset) until a latency measurement justifies them.

## Rollback

Point the registration or ExecStart back at `/home/rippere/alfred-v2/.venv`.
Nothing was ever installed into `.venv`, so there is nothing to undo there.
