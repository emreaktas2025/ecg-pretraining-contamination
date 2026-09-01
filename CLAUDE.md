# ml4h-contamination — project instructions

## CIRC / BlueHive login-node policy (BINDING)

BlueHive 3's MOTD, verified 2026-08-31:

> **WARNING: Please do not run codex or claude agents on the login node.**
> Running these assistants on the login node can cause performance degradation.
> The login node is a shared resource for editing files, submitting jobs, and
> light file management. AI coding assistants can spawn parallel search
> processes, compile code, run test suites, and perform heavy filesystem I/O.

Policy: <https://info.circ.rochester.edu/AI/Coding_Assistants/> — **sessions on
the login node may be killed without notice.**

**Why this binds you even though you run on the user's Mac.** You are never
literally "on" the login node, so the rule does not read as being about you.
It is. Every `ssh bh3 '<cmd>'` executes `<cmd>` *there*. The unit the policy
governs is the individual command, not the session. `/scratch` and `/home` are
shared GPFS: one recursive walk costs every user on the system.

The login-node hosts are `bluehive` (RHEL 7, cannot run slurm) and `bh3`
(RHEL 9, the submit node). Both are login nodes. Neither is a compute node.

### Tier 1 — PERMITTED directly on the login node

`squeue`, `sacct`, `sinfo`, `scontrol show job`, `circ-quota`, `sbatch`,
`scancel`, `ls`, `cat`/`head`/`tail` on **small** files, `df`, small `rsync` or
`scp` of a source tree.

### Tier 2 — NEVER on the login node; wrap in an allocation

Recursive `find`. `du` over a large tree. Checksums of large files. Bulk
deletes. Running a test suite. **Executing any analysis script** — including
one-liners: `python -c`, `uv run python -c`, and anything that loads a `.npy`,
a dataframe, or a model. Repeated/sustained polling loops, which are heavy in
aggregate even when each call is tier 1.

Wrap them:

```bash
ssh bh3 'srun -p interactive -c 4 --mem=8G -t 00:30:00 <cmd>'
```

That allocates a compute node, runs, and exits in seconds — no persistent
session to manage. **When in doubt about a command's filesystem cost, `srun`
it.** The interactive partition is rarely full. Requesting 32 cores on
`interactive` parks silently as `QOSMaxCpuPerUserLimit`; stay at or below 24.

### Tier 3 — REAL COMPUTE

Always `sbatch` onto a compute node. Never inline over ssh.

### Persistent agent shell, if one is ever wanted

CIRC's own recommendation: `smux -c 8 --mem=16G -t 08:00:00 -J ai-dev` (smux
wraps sbatch, defaulting to `-p interactive -t 60`), or the `salloc`
equivalent. Only a tmux session *holding* the allocation may sit on the login
node — the agent itself runs on the allocated node.

### Monitoring long jobs

Poll with `squeue` at intervals of **10 minutes or more**, never 30–120s. To
watch job output, prefer a `tail` of one known log file (tier 1) over a `grep`
across a glob of growing logs. Better still, have the job itself write a small
status file and read that.

### If you catch yourself mid-violation

Stop the command or monitor immediately, say so plainly, and re-run the work
under `srun`. Do not finish "just this one" first.

## Project plan documents

`PLAN.md` and `DONE_STATE.md` are paired and are never edited as a side effect
of unrelated work. See the `done-state` skill.
