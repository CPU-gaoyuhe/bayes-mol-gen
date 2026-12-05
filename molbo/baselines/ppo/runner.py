"""在线 PPO 运行循环（记账层，不依赖 torch）。

一次 run 的落盘
---------------
``out_dir/``
- ``ledger.jsonl``  逐次评分事件（append-only，**唯一真相**）
- ``trace.jsonl``   逐轮摘要（解码数、计费数、当轮最优）
- ``metrics.json``  最终指标
- ``manifest.json`` ``RunRecord``，可直接被组长脚本汇总

断点恢复
--------
重跑同一 ``out_dir`` 时从 ``ledger.jsonl`` 重放预算与缓存，从 ``trace.jsonl``
恢复轮次号，**不会重复计费、不会重复评分同一结构**。

一个待确认的口径
----------------
定稿写「逐轮解码 2,000 候选」，预算却是 B∈{100,500} oracle 调用——
即一轮的候选数远大于预算。若照字面实现，第一轮就会把预算用光，
"逐轮"没有意义。这里用 ``per_round_quota`` 显式化：
每轮至多消耗这么多预算，默认 None（一直跑到预算耗尽）。
**该参数属于待冻结口径**，已列入问题清单。
"""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from molbo.contracts import RunRecord, sha256_text

from .budget import BudgetLedger, ChargePolicy
from .scoring import AccountingScorer

#: numpy 2.x 把 trapz 改名为 trapezoid，两个版本都要能跑
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


@dataclass
class RoundStats:
    round: int
    proposed: int
    charged: int
    budget_used: int
    best: Optional[float]
    mean_reward: float

    def to_dict(self) -> dict:
        return {
            "round": self.round,
            "proposed": self.proposed,
            "charged": self.charged,
            "budget_used": self.budget_used,
            "best": self.best,
            "mean_reward": self.mean_reward,
        }


class OnlineRunner:
    """在线生成循环：提案 → 解码 → 记账评分 → 更新策略。"""

    def __init__(
        self,
        backbone,
        oracle,
        policy,
        out_dir: str | Path,
        *,
        run_id: str,
        oracle_name: str,
        seed: int,
        budget: int,
        n_candidates: int = 2000,
        per_round_quota: Optional[int] = None,
        n_rounds: Optional[int] = None,
        selector: Optional[object] = None,
        charge_policy: Optional[ChargePolicy] = None,
        env_id: str = "E2",
        git_commit: Optional[str] = None,
        pool_sha256: Optional[str] = None,
        hit_threshold: Optional[float] = None,
        note: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not run_id.startswith("A_"):
            raise ValueError("A 席的 run_id 必须以 A_ 开头")
        self.backbone = backbone
        self.oracle = oracle
        self.policy = policy
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # 硬约束（组长 v1 §1-#13 / §5）：在线与 PPO 的 run 一律写 runs_online/，
        # 禁止写 runs/。写进 runs/ 会被 load_runs() 当成池化实验做配对检验，
        # 结果错且不报错——所以这里直接拒绝，不靠自觉。
        resolved = self.out_dir.resolve()
        if "runs" in {p.lower() for p in resolved.parts}:
            raise ValueError(
                f"在线 run 不允许写到 runs/ 下（{resolved}）。"
                "池化 run 才进 runs/，在线与 PPO 一律进 runs_online/。"
            )
        self.run_id = run_id
        # 组长 v1.1 §5：在线/PPO 的 oracle 字段必须带命名空间前缀
        # （ppo:drd2 / ppo:jnk3 / ppo:gsk3b），否则会被当成池化实验参与配对检验。
        self.oracle_name = oracle_name if ":" in oracle_name else f"ppo:{oracle_name}"
        self.seed = int(seed)
        self.budget = int(budget)
        self.n_candidates = int(n_candidates)
        self.per_round_quota = per_round_quota
        self.selector = selector
        self.n_rounds = None if n_rounds is None else int(n_rounds)
        if self.n_rounds is not None:
            if self.n_rounds <= 0:
                raise ValueError("n_rounds 必须为正")
            if self.n_rounds > self.budget:
                raise ValueError(
                    f"n_rounds={self.n_rounds} 大于 budget={self.budget}，每轮配额会是 0"
                )
            # 组长 §3.1：要求 budget % n_rounds == 0，避免余数进最后一轮造成轮次不均
            if self.budget % self.n_rounds != 0:
                raise ValueError(
                    f"budget={self.budget} 不能被 n_rounds={self.n_rounds} 整除；"
                    "四个在线方法必须共用同一 n_rounds，且轮次配额要均等"
                )
        self.charge_policy = charge_policy or ChargePolicy()
        self.env_id = env_id
        self.git_commit = git_commit or _git_commit()
        self.pool_sha256 = pool_sha256 or sha256_text(
            f"online:{oracle_name}:{seed}"
        )
        self.hit_threshold = hit_threshold
        self.note = note
        self.extra = dict(extra or {})

        self.ledger = BudgetLedger.resume(
            self.out_dir / "ledger.jsonl", self.budget, self.charge_policy
        )
        self._check_run_config()
        self.scorer = AccountingScorer(oracle, self.ledger)
        self.rng = self._load_or_init_rng()
        self.rounds: List[RoundStats] = []

    # ------------------------------------------------------------------ #
    def _check_run_config(self) -> None:
        """首次运行写 ``run_config.json``；恢复时校验不可变项。

        ``budget`` / ``n_rounds`` 一变，配额分配就变，与已落盘的账本对不上，
        所以宁可报错也不"继续跑"。要换预算就换一个 out_dir 重开一次 run。
        """
        path = self.out_dir / "run_config.json"
        cfg = {
            "budget": self.budget,
            "n_rounds": self.n_rounds,
            "n_candidates": self.n_candidates,
            "seed": self.seed,
            "charge_policy": self.charge_policy.to_dict(),
            "policy": self.policy.state_dict(),
            "selector": getattr(self.selector, "state_dict", lambda: None)() if self.selector else None,
        }
        if path.is_file():
            old = json.loads(path.read_text(encoding="utf-8"))
            for key in ("budget", "n_rounds", "n_candidates", "seed"):
                if old.get(key) != cfg[key]:
                    raise ValueError(
                        f"断点恢复的配置不一致：{key} 旧={old.get(key)!r} 新={cfg[key]!r}。"
                        "换配置请换 out_dir，不要在同一目录续跑。"
                    )
        else:
            path.write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def _quotas(self) -> Optional[List[int]]:
        """``quota = budget // n_rounds``，余数进最后一轮（组长 v1 §0-#24）。"""
        if self.n_rounds is None:
            return None
        base = self.budget // self.n_rounds
        quotas = [base] * self.n_rounds
        quotas[-1] += self.budget - base * self.n_rounds
        return quotas

    def _load_or_init_rng(self) -> np.random.Generator:
        """断点恢复必须连 RNG 状态一起恢复。

        否则重跑会用同一 seed 重新播种，提案与上一段完全相同——全部命中缓存，
        预算不再推进，看起来"在跑"其实在原地打转。
        """
        path = self.out_dir / "rng.json"
        if path.is_file():
            state = json.loads(path.read_text(encoding="utf-8"))
            gen = np.random.default_rng()
            gen.bit_generator.state = state
            return gen
        return np.random.default_rng(self.seed)

    def _save_rng(self) -> None:
        (self.out_dir / "rng.json").write_text(
            json.dumps(self.rng.bit_generator.state, ensure_ascii=False),
            encoding="utf-8",
        )

    def _last_round(self) -> int:
        trace = self.out_dir / "trace.jsonl"
        if not trace.is_file():
            return -1
        last = -1
        with trace.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = int(json.loads(line)["round"])
        return last

    def _append_trace(self, stats: RoundStats) -> None:
        with (self.out_dir / "trace.jsonl").open("a", encoding="utf-8", newline="") as fh:
            fh.write(json.dumps(stats.to_dict(), ensure_ascii=False) + "\n")
        self.rounds.append(stats)

    def _load_trace(self) -> None:
        trace = self.out_dir / "trace.jsonl"
        self.rounds = []
        if not trace.is_file():
            return
        with trace.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                self.rounds.append(
                    RoundStats(
                        round=int(d["round"]),
                        proposed=int(d["proposed"]),
                        charged=int(d["charged"]),
                        budget_used=int(d["budget_used"]),
                        best=d["best"],
                        mean_reward=float(d["mean_reward"]),
                    )
                )

    # ------------------------------------------------------------------ #
    def run(self, max_rounds: int = 100) -> RunRecord:
        self._load_trace()
        start = self._last_round() + 1
        if start:
            print(f"[resume] 从第 {start} 轮继续，已用预算 {self.ledger.used}/{self.budget}")

        quotas = self._quotas()
        if quotas is not None:
            if start >= self.n_rounds:
                print(f"[完成] 已跑满 {self.n_rounds} 轮，预算 {self.ledger.used}/{self.budget}")
                return self._finalise()
            plan = [
                (r, quotas[r] - self.ledger.charged_in_round(r))
                for r in range(start, self.n_rounds)
            ][:max_rounds]
        else:
            plan = [(r, None) for r in range(start, start + max_rounds)]

        idle = 0
        for r, quota in plan:
            if self.ledger.exhausted:
                break
            if quota is not None and quota <= 0:
                continue  # 该轮配额已在上一段用掉
            used_before = self.ledger.used
            latents = self.policy.propose(self.n_candidates, self.rng)
            smiles = self.backbone.decode(latents)
            if len(smiles) != len(latents):
                raise ValueError(
                    f"backbone.decode 返回 {len(smiles)} 条，与入参 {len(latents)} 不符"
                )
            if self.selector is not None:
                # 先按选点器排序，计分只覆盖它挑出的前若干条
                want = quota if quota is not None else len(smiles)
                picked = self.selector.select(smiles, want)
                smiles = [smiles[i] for i in picked]
                latents = latents[picked]
            rewards = self.scorer.score_batch(smiles, round_idx=r, limit=quota)
            if self.selector is not None:
                self.selector.observe(smiles, rewards)
            diag = self.policy.update(latents, rewards)

            charged = self.ledger.used - used_before
            finite = rewards[np.isfinite(rewards)]
            stats = RoundStats(
                round=r,
                proposed=len(smiles),
                charged=charged,
                budget_used=self.ledger.used,
                best=self.ledger.best,
                mean_reward=float(finite.mean()) if finite.size else float("nan"),
            )
            self._append_trace(stats)
            self._save_rng()
            tag = f" 配额 {quota}" if quota is not None else ""
            print(
                f"[round {r}] 解码 {stats.proposed}  计费 {charged}{tag}  "
                f"累计 {stats.budget_used}/{self.budget}  best={stats.best}"
                + (f"  {diag}" if diag else "")
            )

            if stats.charged == 0:
                idle += 1
                if idle >= 3:
                    print("[停止] 连续 3 轮零计费（候选已全部命中缓存/无效），提前结束")
                    break
            else:
                idle = 0

        return self._finalise()

    # ------------------------------------------------------------------ #
    def _best_curve(self):
        """(累计计费次数, 当次之后的 best)，用于 AUC 与曲线复核。"""
        xs, ys = [], []
        best = None
        used = 0
        for ev in self.ledger.events:
            if not ev.charged:
                continue
            if ev.status == "ok" and ev.score is not None:
                best = ev.score if best is None else max(best, ev.score)
            xs.append(len(xs) + 1)
            ys.append(best if best is not None else np.nan)
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)

    def _finalise(self) -> RunRecord:
        xs, ys = self._best_curve()
        if xs.size:
            auc = float(_trapz(ys, xs) / max(xs[-1], 1.0))
            best_value = float(ys[-1])
        else:  # pragma: no cover - 空 run
            auc, best_value = float("nan"), float("nan")

        calls_to_threshold = float("nan")
        if self.hit_threshold is not None and np.isfinite(ys).any():
            hit = np.where(ys >= self.hit_threshold)[0]
            calls_to_threshold = float(xs[hit[0]]) if hit.size else float("nan")

        tally = self.ledger.tally()
        metrics = {
            "run_id": self.run_id,
            "oracle": self.oracle_name,
            "seed": self.seed,
            "budget": self.budget,
            "charged": tally["charged"],
            "best_value": best_value,
            "best_so_far_auc": auc,
            "calls_to_threshold": calls_to_threshold,
            "n_events": tally["events"],
            "status_counts": {k: tally[k] for k in ("ok", "invalid", "duplicate", "cached", "failed")},
            "rounds": [r.to_dict() for r in self.rounds],
            "charge_policy": self.charge_policy.to_dict(),
        }
        (self.out_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        try:
            ckpt_sha = self.backbone.checkpoint_sha256
        except Exception:
            ckpt_sha = ""
        try:
            import torch

            torch_ver = torch.__version__
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        except Exception:
            torch_ver, gpu = "", "cpu"
        try:
            import rdkit

            rdkit_ver = rdkit.__version__
        except Exception:
            rdkit_ver = ""

        record = RunRecord(
            run_id=self.run_id,
            seat="A",
            method=self.policy.name,
            oracle=self.oracle_name,
            budget=self.budget,
            seed=self.seed,
            pool_sha256=self.pool_sha256,
            config_sha256=sha256_text(
                json.dumps(
                    {
                        "n_candidates": self.n_candidates,
                        "per_round_quota": self.per_round_quota,
                        "charge_policy": self.charge_policy.to_dict(),
                        "policy": self.policy.state_dict(),
                        "hit_threshold": self.hit_threshold,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
            ),
            git_commit=self.git_commit,
            ckpt_sha256=ckpt_sha,
            env_id=self.env_id,
            host=platform.node(),
            gpu=gpu,
            rdkit=rdkit_ver,
            torch=torch_ver,
            cuda="",
            status="ok",
            metrics_path=str(self.out_dir / "metrics.json"),
            trace_path=str(self.out_dir / "trace.jsonl"),
            note=self.note
            or (
                "在线生成；pool_sha256 暂填 online 标识（填法待组长确认）；"
                f"计费口径 {self.charge_policy.to_dict()}"
            ),
            extra={
                **self.extra,
                "status_counts": metrics["status_counts"],
                "rounds": len(self.rounds),
            },
        )
        record.dump(self.out_dir / "manifest.json")
        return record
