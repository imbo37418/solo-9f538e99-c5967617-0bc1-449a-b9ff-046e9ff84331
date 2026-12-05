"""复判调度引擎。

关键规则落地：

1. 全局只有两个推理名额：一个 ThreadPoolExecutor(max_workers=2) 就是两个名额；
   每个路线推理任务在工作线程内真正开始时才登记 active，在函数返回/抛异常的
   finally 中注销 —— 推理实际退出（含模拟延时结束、故障抛出）才腾位。
2. 每件工件收件时一次性向池中派发 C1/C2/C3 三个路线任务；池队列 FIFO，
   因此多件工件之间天然共用这两个名额并形成排队争用。
3. 任一路线返回后在锁内计票：同一标签出现两票 -> 立即回报（reported），
   递增全局回报序号，并取消该件仍在队列中、尚未开始的路线 Future。
4. 守护线程每 50ms 检查时限：到达 deadline 仍未形成两票一致 -> 标为
   待人工复检（manual），同样取消未派发任务。
5. 工件进入终态（reported/manual）后，仍在运行的路线无法强杀，会继续跑到
   实际退出；其结果只记为 late 迟到票，绝不改写终态、不参与结论。
"""
from __future__ import annotations

import itertools
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from . import classifiers

SLOT_COUNT = 2
WATCH_INTERVAL_SEC = 0.05
MAX_EVENTS = 200

STATUS_QUEUED = "queued"          # 已入池队列，尚未被工作线程取走
STATUS_RUNNING = "running"        # 推理实际执行中（名额被占用）
STATUS_DONE = "done"              # 推理正常返回
STATUS_ERROR = "error"            # 模拟故障 / 推理异常
STATUS_CANCELLED = "cancelled"    # 终态后仍在队列，Future 取消成功，未派发

JOB_PENDING = "pending"
JOB_REPORTED = "reported"
JOB_MANUAL = "manual"


@dataclass
class RouteConfig:
    delay_sec: float = 0.0          # 模拟推理耗时（秒），在 NumPy 推理前后整体占位
    fault: str = "none"             # none | error
    fault_message: str = "模拟故障：该路线推理进程异常退出（注入故障）"

    def to_dict(self) -> dict[str, Any]:
        return {"delay_sec": self.delay_sec, "fault": self.fault,
                "fault_message": self.fault_message}


@dataclass
class Vote:
    route_id: str
    status: str = STATUS_QUEUED
    started_at: float | None = None
    ended_at: float | None = None
    cancelled_at: float | None = None
    duration_ms: float | None = None
    label: int | None = None
    label_name: str | None = None
    probability: float | None = None
    score: float | None = None
    error: str | None = None
    late: bool = False
    future: Future | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "cancelled_at": self.cancelled_at,
            "duration_ms": self.duration_ms,
            "label": self.label,
            "label_name": self.label_name,
            "probability": self.probability,
            "score": self.score,
            "error": self.error,
            "late": self.late,
        }


@dataclass
class Job:
    id: str
    seq: int
    features: list[float]
    limit_sec: float
    received_at: float
    deadline_at: float
    status: str = JOB_PENDING
    result_label: int | None = None
    result_name: str | None = None
    result_code: str | None = None
    report_seq: int | None = None
    reported_at: float | None = None
    manual_at: float | None = None
    manual_reason: str | None = None
    consensus_routes: list[str] = field(default_factory=list)
    votes: dict[str, Vote] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "seq": self.seq,
            "features": self.features,
            "limit_sec": self.limit_sec,
            "received_at": self.received_at,
            "deadline_at": self.deadline_at,
            "status": self.status,
            "result_label": self.result_label,
            "result_name": self.result_name,
            "result_code": self.result_code,
            "report_seq": self.report_seq,
            "reported_at": self.reported_at,
            "manual_at": self.manual_at,
            "manual_reason": self.manual_reason,
            "consensus_routes": self.consensus_routes,
            "votes": {rid: v.to_dict() for rid, v in self.votes.items()},
        }


class Engine:
    """线程安全的复判调度引擎；整个应用应只创建一个实例（全局名额唯一）。"""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self.job_order: list[str] = []
        self.route_configs: dict[str, RouteConfig] = {
            rid: RouteConfig() for rid in classifiers.ROUTE_IDS
        }
        # 当前真正在执行推理的路线：key=(job_id, route_id) -> 开始时间。
        # 长度即“已占用名额”，只在推理任务实际退出的 finally 中移除。
        self.active: dict[tuple[str, str], float] = {}
        self.reports: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

        self._job_counter = itertools.count(1)
        self._report_counter = itertools.count(1)
        self._pool = ThreadPoolExecutor(
            max_workers=SLOT_COUNT, thread_name_prefix="route-infer"
        )
        self._stop = threading.Event()
        self._watcher = threading.Thread(
            target=self._deadline_loop, name="deadline-watcher", daemon=True
        )
        self._watcher.start()
        self._log("system", f"调度器启动：全局推理名额 {SLOT_COUNT} 个，接入分类器 "
                           + " / ".join(classifiers.ROUTE_IDS))

    # ------------------------------------------------------------ 事件日志

    def _log(self, kind: str, text: str, job_id: str | None = None,
             route_id: str | None = None) -> None:
        self.events.append({
            "t": time.time(), "kind": kind, "text": text,
            "job_id": job_id, "route_id": route_id,
        })
        if len(self.events) > MAX_EVENTS:
            del self.events[: len(self.events) - MAX_EVENTS]

    # ------------------------------------------------------------ 路线配置

    def apply_route_config(self, updates: dict[str, dict[str, Any]]) -> None:
        """批量更新路线延时 / 故障注入配置。updates: {route_id: {delay_sec, fault}}。"""
        with self.lock:
            for rid, cfg_raw in updates.items():
                if rid not in self.route_configs:
                    raise ValueError(f"未知路线: {rid}")
                cfg = self.route_configs[rid]
                if "delay_sec" in cfg_raw:
                    delay = cfg_raw["delay_sec"]
                    if isinstance(delay, bool) or not isinstance(delay, (int, float)):
                        raise ValueError(f"{rid} delay_sec 必须是数字")
                    delay = float(delay)
                    if not (0.0 <= delay <= 120.0) or delay != delay:  # NaN 检查
                        raise ValueError(f"{rid} delay_sec 允许范围 [0, 120] 秒")
                    cfg.delay_sec = delay
                if "fault" in cfg_raw:
                    fault = cfg_raw["fault"]
                    if fault not in ("none", "error"):
                        raise ValueError(f"{rid} fault 只能是 none / error")
                    cfg.fault = fault
                self._log(
                    "config",
                    f"路线 {rid} 配置更新：延时 {cfg.delay_sec:.2f}s，"
                    f"故障注入={'开启' if cfg.fault == 'error' else '关闭'}",
                    route_id=rid,
                )

    # ------------------------------------------------------------ 提交工件

    def submit_job(self, features: list[float], limit_sec: float) -> Job:
        now = time.time()
        with self.lock:
            seq = next(self._job_counter)
            job_id = f"J{seq:04d}"
            job = Job(
                id=job_id, seq=seq, features=list(features),
                limit_sec=limit_sec, received_at=now, deadline_at=now + limit_sec,
            )
            for rid in classifiers.ROUTE_IDS:
                job.votes[rid] = Vote(route_id=rid)
            self.jobs[job_id] = job
            self.job_order.append(job_id)
            self._log(
                "submit",
                f"收件 {job_id}：判定时限 {limit_sec:g}s（截止 "
                f"{_hhmmss(job.deadline_at)}），向三路派发复判任务",
                job_id=job_id,
            )
            # 一次性入池；池只有 2 个工作线程，多余任务在队列中等待名额。
            for rid in classifiers.ROUTE_IDS:
                vote = job.votes[rid]
                vote.future = self._pool.submit(self._run_route, job_id, rid)
            return job

    # ------------------------------------------------------------ 路线执行

    def _run_route(self, job_id: str, route_id: str) -> None:
        """工作线程执行体：占用名额 -> 模拟延时/故障 -> NumPy 推理 -> 释放名额。"""
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return  # reset 已清空，任务直接退出（不占登记）
            vote = job.votes[route_id]
            if vote.status == STATUS_CANCELLED:
                return  # 理论上 Future 取消后 WorkItem 不会再执行，双保险
            vote.status = STATUS_RUNNING
            vote.started_at = time.time()
            self.active[(job_id, route_id)] = vote.started_at
            cfg = self.route_configs[route_id]
            delay = cfg.delay_sec
            fault = cfg.fault
            fault_message = cfg.fault_message
            features = list(job.features)
        self._log("route_start",
                  f"{route_id.upper()} 开始推理（模拟延时 {delay:.2f}s"
                  f"{ '，注入故障' if fault == 'error' else '' }）",
                  job_id=job_id, route_id=route_id)

        try:
            # 模拟推理耗时：这段时间内名额一直被占用，任务未退出。
            if delay > 0:
                time.sleep(delay)
            if fault == "error":
                raise RuntimeError(fault_message)
            result = classifiers.infer(route_id, features)
            with self.lock:
                vote.ended_at = time.time()
                vote.duration_ms = (vote.ended_at - vote.started_at) * 1000.0
                vote.status = STATUS_DONE
                vote.label = result["label"]
                vote.label_name = result["label_name"]
                vote.probability = result["probability"]
                vote.score = result["score"]
                self.active.pop((job_id, route_id), None)
                self._log(
                    "route_done",
                    f"{route_id.upper()} 推理结束：{result['label_name']} "
                    f"(p={result['probability']:.3f}, 耗时 {vote.duration_ms:.0f}ms)",
                    job_id=job_id, route_id=route_id,
                )
                self._finalize_vote(job, vote)
        except Exception as exc:  # 故障注入或推理异常：任务同样要实际退出并腾位
            with self.lock:
                vote.ended_at = time.time()
                if vote.started_at is not None:
                    vote.duration_ms = (vote.ended_at - vote.started_at) * 1000.0
                vote.status = STATUS_ERROR
                vote.error = f"{type(exc).__name__}: {exc}"
                self.active.pop((job_id, route_id), None)
                self._log(
                    "route_error",
                    f"{route_id.upper()} 推理失败退出：{vote.error}",
                    job_id=job_id, route_id=route_id,
                )
                # 注入的模拟故障是预期内的，错误信息已记账/上屏；
                # 其余意外异常打印堆栈便于排障。
                if fault != "error":
                    traceback.print_exc()
                self._finalize_vote(job, vote)

    # ------------------------------------------------------------ 计票 / 终态

    def _finalize_vote(self, job: Job, vote: Vote) -> None:
        """调用方必须持有 self.lock。处理一票到达后的共识 / 迟到判定。"""
        if job.status != JOB_PENDING:
            # 工件已回报或已超时复检：这张票（可能来自仍在运行的慢路线）是迟到票。
            vote.late = True
            self._log(
                "vote_late",
                f"{job.id} 已终态（{job.status}），{vote.route_id.upper()} 的"
                f"{'结果票' if vote.status == STATUS_DONE else '故障'}到达，"
                f"记为迟到票，不改变结果、不再派发新模型",
                job_id=job.id, route_id=vote.route_id,
            )
            return

        # 统计所有已成功返回的票（故障票不计入共识）。
        tally: dict[int, list[str]] = {}
        for v in job.votes.values():
            if v.status == STATUS_DONE and v.label is not None:
                tally.setdefault(v.label, []).append(v.route_id)

        for label, rid_list in tally.items():
            if len(rid_list) >= 2:
                # 两票一致：立即回报。
                ordered = [rid for rid in classifiers.ROUTE_IDS if rid in rid_list]
                job.status = JOB_REPORTED
                job.result_label = label
                job.result_name = classifiers.LABEL_NAMES[label]
                job.result_code = classifiers.LABEL_CODES[label]
                job.consensus_routes = ordered
                job.reported_at = vote.ended_at or time.time()
                job.report_seq = next(self._report_counter)
                self.reports.append({
                    "seq": job.report_seq,
                    "job_id": job.id,
                    "result_label": label,
                    "result_name": job.result_name,
                    "result_code": job.result_code,
                    "at": job.reported_at,
                    "consensus_routes": ordered,
                    "received_at": job.received_at,
                })
                self._cancel_queued(job)
                self._log(
                    "report",
                    f"★ 回报（第 {job.report_seq} 号）：{job.id} 两票一致 → "
                    f"{job.result_name}（{'+'.join(r.upper() for r in ordered)}），"
                    f"收件后 {(job.reported_at - job.received_at):.3f}s 回报",
                    job_id=job.id,
                )
                return

        # 尚未凑齐两票一致：记录当前票数分布，继续等待 / 等时限巡检处理。
        dist = "、".join(
            f"{classifiers.LABEL_NAMES[l]}×{len(rs)}" for l, rs in sorted(tally.items())
        ) or "暂无成功票"
        self._log("vote_wait", f"{job.id} 当前计票：{dist}，继续等待一致票或时限到期",
                  job_id=job.id)

    def _cancel_queued(self, job: Job) -> None:
        """取消该件仍在池队列中、尚未开始的路线；已在运行的无法取消，继续跑完。

        调用方必须持有 self.lock。Future.cancel() 仅对 PENDING（未开始）任务成功；
        返回 False 说明工作线程已经取走（推理已实际开始、名额已占用）。
        """
        for rid, vote in job.votes.items():
            if vote.status != STATUS_QUEUED or vote.future is None:
                continue
            cancelled = vote.future.cancel()
            if cancelled:
                vote.status = STATUS_CANCELLED
                vote.cancelled_at = time.time()
                self._log(
                    "route_cancel",
                    f"{job.id} 的 {rid.upper()} 尚未开始，已取消派发（不占名额）",
                    job_id=job.id, route_id=rid,
                )
            # cancel 返回 False：任务已被工作线程取走，_run_route 会把状态置 running，
            # 其结果按迟到票处理，名额直到该任务实际退出才释放。

    def _deadline_loop(self) -> None:
        while not self._stop.wait(WATCH_INTERVAL_SEC):
            now = time.time()
            with self.lock:
                for job in list(self.jobs.values()):
                    if job.status == JOB_PENDING and now >= job.deadline_at:
                        self._expire_job(job, now)

    def _expire_job(self, job: Job, now: float) -> None:
        """时限到达仍未两票一致 -> 待人工复检。调用方持有 lock。"""
        done_votes = [v for v in job.votes.values() if v.status == STATUS_DONE]
        error_votes = [v for v in job.votes.values() if v.status == STATUS_ERROR]
        running = [v.route_id for v in job.votes.values() if v.status == STATUS_RUNNING]
        tally: dict[int, int] = {}
        for v in done_votes:
            if v.label is not None:
                tally[v.label] = tally.get(v.label, 0) + 1
        if not done_votes and not error_votes:
            reason = "时限到达：三路推理均未返回，无法形成两票一致"
        elif len(done_votes) < 2:
            reason = (f"时限到达：仅 {len(done_votes)} 票成功返回"
                      f"（故障 {len(error_votes)} 路），未凑齐两票")
        else:
            dist = " / ".join(
                f"{classifiers.LABEL_NAMES[l]} {n} 票" for l, n in sorted(tally.items())
            )
            reason = f"时限到达：已返回 {len(done_votes)} 票但未形成两票一致（{dist}）"
        if running:
            reason += f"；{'/'.join(r.upper() for r in running)} 仍在推理中，其迟到结果将仅记录"
        job.status = JOB_MANUAL
        job.manual_at = now
        job.manual_reason = reason
        self._cancel_queued(job)
        self._log(
            "manual",
            f"⚠ {job.id} 时限 {job.limit_sec:g}s 到期，标记为「待人工复检」：{reason}",
            job_id=job.id,
        )

    # ------------------------------------------------------------ 快照 / 维护

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            jobs = [self.jobs[jid].to_dict() for jid in reversed(self.job_order)]
            routes = {}
            for rid in classifiers.ROUTE_IDS:
                routes[rid] = {
                    "meta": classifiers.ROUTE_META[rid],
                    "config": self.route_configs[rid].to_dict(),
                    "model": classifiers.model_public(rid),
                }
            return {
                "server_time": time.time(),
                "slot_count": SLOT_COUNT,
                "active_count": len(self.active),
                "active": [
                    {"job_id": jid, "route_id": rid, "started_at": started}
                    for (jid, rid), started in sorted(self.active.items(),
                                                       key=lambda kv: kv[1])
                ],
                "queue_depth": sum(
                    1 for job in self.jobs.values()
                    for v in job.votes.values() if v.status == STATUS_QUEUED
                ),
                "routes": routes,
                "jobs": jobs,
                "reports": list(self.reports),
                "events": list(reversed(self.events[-80:])),
            }

    def job_dict(self, job: Job) -> dict[str, Any]:
        with self.lock:
            return job.to_dict()

    def reset(self) -> None:
        """清空页面记录（演示 / 复测用）。队列中未开始的任务会被取消；

        已经在运行的推理无法强杀，仍会实际跑完并释放名额，其结果落到已脱离
        字典的旧 Job 对象上，不影响新记录。
        """
        with self.lock:
            for job in self.jobs.values():
                self._cancel_queued(job)
            self.jobs.clear()
            self.job_order.clear()
            self.reports.clear()
            self.events.clear()
            self.active.clear()
            self._job_counter = itertools.count(1)
            self._report_counter = itertools.count(1)
            self._log("system", "记录已清空；仍在运行的推理将在实际退出后释放名额")

    def shutdown(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)


def _hhmmss(ts: float) -> str:
    lt = time.localtime(ts)
    return time.strftime("%H:%M:%S", lt)
