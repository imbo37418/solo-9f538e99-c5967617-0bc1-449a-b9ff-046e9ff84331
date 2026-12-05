#!/usr/bin/env python3
"""交付前端到端实测脚本。

会以子进程方式启动真实的 Flask 服务（`python -m app.web`，与 Docker CMD 一致），
通过 HTTP API 连续验证：

  S0 页面 / 静态资源 / 元数据
  S1 两票判件：三路实际 NumPy 推理，两票一致立即回报、回报序号正确
  S2 两件争用：两件工件共用全局 2 名额，并发永不超过 2，后件路线明显排队、回报先后正确
  S3 超时未退出：时限到期转「待人工复检」时慢路线仍在运行并占名额；
     推理实际退出后才腾位，迟到票不改状态
  S4 迟到票不改结果：C1/C2 快速一致回报后，慢的 C3 给出相反票，仅记 late
  S5 模拟故障 + 入参校验
  S6 争用中到期：排队未开始的三路全部取消派发，名额仍被先到的长任务占用，
     长任务实际退出后才腾位并正常回报
  S7 /api/reset 清空记录、序号重新计数

用法：
    python3 tests/run_checks.py
环境变量 CHECK_PORT 可指定端口。退出码 0 表示全部断言通过。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import classifiers  # noqa: E402

PORT = int(os.environ.get("CHECK_PORT", "0") or "0")
if PORT == 0:
    _s = socket.socket()
    _s.bind(("127.0.0.1", 0))
    PORT = _s.getsockname()[1]
    _s.close()
BASE = f"http://127.0.0.1:{PORT}"

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  | {detail}" if detail else ""))
    return bool(ok)


# ---------------------------------------------------------------- HTTP

def http(method: str, path: str, payload=None, timeout: float = 15.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw": body[:300]}
        return exc.code, parsed


def get_state() -> dict:
    status, state = http("GET", "/api/state")
    assert status == 200, f"/api/state HTTP {status}"
    return state


def wait_until(predicate, timeout: float, interval: float = 0.1):
    end = time.time() + timeout
    last = None
    while time.time() < end:
        last = get_state()
        if predicate(last):
            return last
        time.sleep(interval)
    return last


def job_of(state: dict, job_id: str) -> dict:
    for job in state["jobs"]:
        if job["id"] == job_id:
            return job
    raise KeyError(job_id)


def set_config(routes: dict) -> None:
    status, body = http("POST", "/api/routes/config", {"routes": routes})
    assert status == 200, f"config 失败: {status} {body}"


def submit(features, deadline: float) -> dict:
    status, body = http("POST", "/api/jobs",
                        {"features": features, "deadline_sec": deadline})
    assert status == 201, f"提交失败: {status} {body}"
    return body


def wait_drained(timeout: float = 20.0) -> dict:
    """等到没有任何运行中 / 排队路线（所有任务实际退出、队列清空）。"""
    return wait_until(lambda s: s["active_count"] == 0 and s["queue_depth"] == 0,
                      timeout=timeout, interval=0.1)


# ---------------------------------------------------------------- 主流程

def main() -> int:
    print("=" * 78)
    print("工件三分类复判台 · 交付前实测")
    print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}  Python: {sys.version.split()[0]}")
    print(f"服务: {BASE}  (python -m app.web, cwd={ROOT})")
    print("=" * 78)

    # 先打印 NumPy 权重对预置样本的真实判定，确认场景设计与权重一致。
    print("\n[模型自检] 内置权重对预置样本的 NumPy 推理标签：")
    expected: dict[str, dict[str, int]] = {}
    for preset_name, vec in classifiers.PRESETS.items():
        row = {rid: classifiers.infer(rid, vec)["label"] for rid in classifiers.ROUTE_IDS}
        expected[preset_name] = row
        cells = "  ".join(
            f"{rid}={row[rid]}({classifiers.LABEL_NAMES[row[rid]]})"
            for rid in classifiers.ROUTE_IDS
        )
        print(f"  - {preset_name:<15s} {cells}")
    print()

    server_log = open(ROOT / "tests" / "server.log", "wb")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PORT"] = str(PORT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.web"],
        cwd=str(ROOT), env=env, stdout=server_log, stderr=subprocess.STDOUT,
    )
    try:
        # 等待健康检查
        healthy = False
        for _ in range(150):
            try:
                st, _ = http("GET", "/api/health", timeout=2)
                if st == 200:
                    healthy = True
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                print("服务进程提前退出，tests/server.log 末尾：")
                print((ROOT / "tests" / "server.log").read_text(errors="replace")[-3000:])
                return 2
            time.sleep(0.1)
        check("S0-健康检查 /api/health", healthy, "服务子进程已启动")
        if not healthy:
            return 2

        # S0 页面与静态资源（首页是 HTML，直接用 urllib 取文本）
        with urllib.request.urlopen(BASE + "/", timeout=5) as r:
            html_text = r.read().decode("utf-8")
        check("S0-首页 HTML 可访问且含标题",
              r.status == 200 and "工件三分类复判台" in html_text, f"HTTP {r.status}")
        for path, needle in (("/static/app.js", "SCENARIOS"),
                             ("/static/style.css", ":root"),
                             ("/api/meta", "presets")):
            with urllib.request.urlopen(BASE + path, timeout=5) as r:
                txt = r.read().decode("utf-8")
            check(f"S0-资源 {path}", r.status == 200 and needle in txt, f"{len(txt)} bytes")

        # ------------------------------------------------------------ S1 两票判件
        print("\n----- S1 两票判件（clear_pass，三路低延时） -----")
        cfg_fast = {rid: {"delay_sec": 0.1, "fault": "none"} for rid in classifiers.ROUTE_IDS}
        set_config(cfg_fast)
        exp_pass = expected["clear_pass"]
        check("S1-设计前提：三路对 clear_pass 一致",
              len(set(exp_pass.values())) == 1, str(exp_pass))

        t_submit = time.time()
        job_a = submit(classifiers.PRESETS["clear_pass"], 5.0)
        jid1 = job_a["id"]
        state = wait_until(lambda s: job_of(s, jid1)["status"] == "reported", timeout=6)
        j1 = job_of(state, jid1)
        report_latency = j1["reported_at"] - j1["received_at"]
        check("S1-工件状态为 reported", j1["status"] == "reported",
              f"status={j1['status']}")
        check("S1-回报结论与 NumPy 权重一致",
              j1["result_label"] == exp_pass["c1"],
              f"result={j1['result_label']} expected={exp_pass['c1']}")
        check("S1-回报序号为全局第 1 号（新服务）", j1["report_seq"] == 1,
              f"report_seq={j1['report_seq']}")
        check("S1-至少两条路线形成一致票", len(j1["consensus_routes"]) >= 2,
              f"consensus={j1['consensus_routes']}")
        done_votes = [v for v in j1["votes"].values() if v["status"] == "done"]
        check("S1-完成票均有起止时间与耗时",
              all(v["started_at"] and v["ended_at"] and v["duration_ms"] is not None
                  for v in done_votes),
              f"完成 {len(done_votes)} 路")
        check("S1-收件后 1s 内立即回报", 0 < report_latency < 1.0,
              f"回报延迟 {report_latency*1000:.0f} ms")
        state = wait_drained()
        check("S1-全部任务退出后名额归零", state["active_count"] == 0,
              f"active={state['active_count']}")

        # ------------------------------------------------------------ S2 两件争用
        print("\n----- S2 两件争用（A 先提交 0.15s 后提交 B，各路延时 1.5s） -----")
        cfg_slow = {rid: {"delay_sec": 1.5, "fault": "none"} for rid in classifiers.ROUTE_IDS}
        set_config(cfg_slow)
        job_a = submit(classifiers.PRESETS["clear_pass"], 10.0)
        id_a = job_a["id"]
        recv_a = job_a["received_at"]
        time.sleep(0.15)
        job_b = submit(classifiers.PRESETS["clear_pass"], 10.0)
        id_b = job_b["id"]
        recv_b = job_b["received_at"]

        # 采样 5s：记录每瞬间占用名额的路线，验证并发上限与争用过程。
        samples: list[tuple[float, list[tuple[str, str]], int]] = []
        sample_end = time.time() + 5.0
        while time.time() < sample_end:
            s = get_state()
            samples.append((time.time(),
                            [(x["job_id"], x["route_id"]) for x in s["active"]],
                            s["active_count"]))
            time.sleep(0.05)

        state = wait_until(
            lambda s: (job_of(s, id_a)["status"] == "reported"
                       and job_of(s, id_b)["status"] == "reported"),
            timeout=12)
        ja = job_of(state, id_a)
        jb = job_of(state, id_b)

        max_active = max((c for _, _, c in samples), default=0)
        check("S2-采样期间并发名额从不超过 2", all(c <= 2 for _, _, c in samples),
              f"采样 {len(samples)} 次，峰值占用 {max_active}/2")
        check("S2-两个名额确实同时被占用过", max_active == 2, f"峰值={max_active}")

        a_starts = [v["started_at"] for v in ja["votes"].values() if v["started_at"]]
        b_starts = [v["started_at"] for v in jb["votes"].values() if v["started_at"]]
        check("S2-A 件提交后 0.6s 内即有路线开跑",
              bool(a_starts) and min(a_starts) - recv_a < 0.6,
              f"A 最早启动偏移 {(min(a_starts)-recv_a)*1000:.0f} ms")
        check("S2-B 件最早路线被 A 占名额阻塞（相对 A 收件 >=0.9s 才启动）",
              bool(b_starts) and min(b_starts) - recv_a >= 0.9,
              f"B 最早启动相对 A 收件 {(min(b_starts)-recv_a):.2f}s；"
              f"B 收件偏移 {(min(b_starts)-recv_b):.2f}s")
        check("S2-B 存在路线排队约 2s 以上才启动（三件任务+两件争用）",
              bool(b_starts) and max(b_starts) - recv_b >= 1.8,
              f"B 最晚启动相对自身收件 {(max(b_starts)-recv_b):.2f}s")
        check("S2-A 早于 B 回报（回报序号递增）",
              ja["status"] == "reported" and jb["status"] == "reported"
              and ja["report_seq"] < jb["report_seq"],
              f"A seq={ja.get('report_seq')} B seq={jb.get('report_seq')}")
        reports = state["reports"]
        seqs = [r["seq"] for r in reports]
        check("S2-回报顺序列表包含 A 后 B 且序号连续",
              any(r["job_id"] == id_a for r in reports)
              and any(r["job_id"] == id_b for r in reports)
              and seqs == list(range(1, len(seqs) + 1)),
              f"reports={[(r['seq'], r['job_id']) for r in reports]}")
        state = wait_drained(timeout=25)
        check("S2-争用结束后所有推理实际退出、名额释放",
              state["active_count"] == 0 and state["queue_depth"] == 0,
              f"active={state['active_count']} queue={state['queue_depth']}")

        # ------------------------------------------------------------ S3 超时未退出
        print("\n----- S3 超时未退出（C1/C2 快而分歧，C3 延时 4s，时限 1s） -----")
        set_config({
            "c1": {"delay_sec": 0.15, "fault": "none"},
            "c2": {"delay_sec": 0.15, "fault": "none"},
            "c3": {"delay_sec": 4.0, "fault": "none"},
        })
        reports_before = len(get_state()["reports"])
        job_t = submit(classifiers.PRESETS["split"], 1.0)
        id_t = job_t["id"]
        recv_t = job_t["received_at"]
        exp_split = expected["split"]
        check("S3-设计前提：split 样 C1/C2 标签分歧",
              exp_split["c1"] != exp_split["c2"], str(exp_split))

        # 等到收件后约 1.7s：时限（1s）已过，C3（约 0.15s 启动、4s 延时）仍在跑。
        target = recv_t + 1.7
        sleep_for = target - time.time()
        if sleep_for > 0:
            time.sleep(sleep_for)
        s_mid = get_state()
        jt_mid = job_of(s_mid, id_t)
        c3_mid = jt_mid["votes"]["c3"]
        held = any(a["job_id"] == id_t and a["route_id"] == "c3" for a in s_mid["active"])
        check("S3-到期后工件标记为待人工复检", jt_mid["status"] == "manual",
              f"status={jt_mid['status']} reason={jt_mid['manual_reason']}")
        check("S3-超时时刻慢路线 C3 仍在 running（推理未退出）",
              c3_mid["status"] == "running" and c3_mid["started_at"] is not None
              and c3_mid["ended_at"] is None,
              f"c3 status={c3_mid['status']} started={fmt(c3_mid['started_at'])}")
        check("S3-C3 未退出前名额仍被占用（active=1 且含该路线）",
              s_mid["active_count"] == 1 and held,
              f"active={s_mid['active_count']} {s_mid['active']}")
        c1c2 = [jt_mid["votes"][r]["status"] for r in ("c1", "c2")]
        check("S3-C1/C2 已快速返回且结论分歧（故未凑齐一致票）",
              all(x == "done" for x in c1c2) and jt_mid["manual_reason"],
              f"c1/c2={c1c2}")

        # 等 C3 真正跑完（约收件后 4.2s）
        s_end = wait_until(
            lambda s: job_of(s, id_t)["votes"]["c3"]["status"] in ("done", "error"),
            timeout=8)
        jt_end = job_of(s_end, id_t)
        c3_end = jt_end["votes"]["c3"]
        check("S3-C3 实际退出后记录了起止与约 4s 耗时",
              c3_end["status"] == "done" and c3_end["duration_ms"] is not None
              and 3900 < c3_end["duration_ms"] < 4800,
              f"duration={c3_end['duration_ms']:.0f} ms label={c3_end['label']}")
        check("S3-C3 迟到票被标记 late 且不改变人工复检结论",
              c3_end["late"] is True and jt_end["status"] == "manual"
              and jt_end["result_label"] is None,
              f"late={c3_end['late']} status={jt_end['status']}")
        s_drain = wait_drained(timeout=6)
        reports_after = len(s_drain["reports"])
        check("S3-C3 退出后名额才释放（active=0）且未产生回报",
              s_drain["active_count"] == 0 and reports_after == reports_before
              and not any(r["job_id"] == id_t for r in s_drain["reports"]),
              f"active={s_drain['active_count']} reports {reports_before}->{reports_after}")

        # ------------------------------------------------------------ S4 迟到票
        print("\n----- S4 迟到票不改结果（C1=C2=FAIL 快，C3=PASS 慢 3s） -----")
        set_config({
            "c1": {"delay_sec": 0.1, "fault": "none"},
            "c2": {"delay_sec": 0.15, "fault": "none"},
            "c3": {"delay_sec": 3.0, "fault": "none"},
        })
        exp_late = expected["late_disagree"]
        check("S4-设计前提：C1=C2 且与 C3 相反",
              exp_late["c1"] == exp_late["c2"] and exp_late["c1"] != exp_late["c3"],
              str(exp_late))
        job_l = submit(classifiers.PRESETS["late_disagree"], 10.0)
        id_l = job_l["id"]
        s_rep = wait_until(lambda s: job_of(s, id_l)["status"] == "reported", timeout=5)
        jl_rep = job_of(s_rep, id_l)
        check("S4-C1/C2 两票一致快速回报不合格",
              jl_rep["status"] == "reported" and jl_rep["result_label"] == 0
              and set(jl_rep["consensus_routes"]) >= {"c1", "c2"}
              and jl_rep["reported_at"] - jl_rep["received_at"] < 1.0,
              f"result={jl_rep['result_label']} consensus={jl_rep['consensus_routes']} "
              f"latency={(jl_rep['reported_at']-jl_rep['received_at'])*1000:.0f}ms")
        seq_l = jl_rep["report_seq"]
        reported_at_l = jl_rep["reported_at"]

        s_late = wait_until(
            lambda s: job_of(s, id_l)["votes"]["c3"]["status"] in ("done", "error"),
            timeout=7)
        jl_late = job_of(s_late, id_l)
        c3_late = jl_late["votes"]["c3"]
        check("S4-慢 C3 最终给出相反票且被记为迟到",
              c3_late["status"] == "done" and c3_late["late"] is True
              and c3_late["label"] == exp_late["c3"] and c3_late["label"] != jl_late["result_label"],
              f"c3 label={c3_late['label']} late={c3_late['late']}")
        check("S4-迟到票到达后结果 / 回报序号 / 回报时刻均未改变",
              jl_late["status"] == "reported" and jl_late["result_label"] == 0
              and jl_late["report_seq"] == seq_l and jl_late["reported_at"] == reported_at_l,
              f"result={jl_late['result_label']} seq={jl_late['report_seq']}")
        wait_drained(timeout=6)

        # ------------------------------------------------------------ S5 故障 + 校验
        print("\n----- S5 模拟故障与入参校验 -----")
        set_config({
            "c1": {"delay_sec": 0.05, "fault": "error"},
            "c2": {"delay_sec": 0.1, "fault": "none"},
            "c3": {"delay_sec": 0.1, "fault": "none"},
        })
        job_f = submit(classifiers.PRESETS["clear_pass"], 5.0)
        id_f = job_f["id"]
        s_f = wait_until(lambda s: job_of(s, id_f)["status"] == "reported", timeout=5)
        jf = job_of(s_f, id_f)
        c1f = jf["votes"]["c1"]
        check("S5-C1 注入故障后状态 error 并记录原因",
              c1f["status"] == "error" and c1f["error"] and "模拟故障" in c1f["error"],
              f"error={c1f['error']}")
        check("S5-C2/C3 正常两票一致仍完成回报",
              jf["status"] == "reported" and jf["result_label"] == 1
              and len(jf["consensus_routes"]) >= 2,
              f"consensus={jf['consensus_routes']}")
        wait_drained(timeout=6)

        st_bad, body_bad = http("POST", "/api/jobs",
                                 {"features": [1.0] * 5, "deadline_sec": 5})
        check("S5-特征长度非法返回 400", st_bad == 400, str(body_bad.get("error")))
        st_bad, body_bad = http("POST", "/api/jobs",
                                 {"features": classifiers.PRESETS["clear_pass"],
                                  "deadline_sec": 0.01})
        check("S5-时限越界返回 400", st_bad == 400, str(body_bad.get("error")))
        st_bad, body_bad = http("POST", "/api/routes/config",
                                 {"routes": {"c9": {"delay_sec": 1}}})
        check("S5-未知路线返回 400", st_bad == 400, str(body_bad.get("error")))
        st_bad, body_bad = http("POST", "/api/routes/config",
                                 {"routes": {"c1": {"delay_sec": 999}}})
        check("S5-延时越界返回 400", st_bad == 400, str(body_bad.get("error")))

        # ------------------------------------------------------------ S6 未派发取消
        print("\n----- S6 争用中到期：Y 件排队的三路必须取消派发 -----")
        set_config({rid: {"delay_sec": 3.0, "fault": "none"} for rid in classifiers.ROUTE_IDS})
        job_x = submit(classifiers.PRESETS["clear_pass"], 10.0)
        id_x = job_x["id"]
        job_y = submit(classifiers.PRESETS["clear_pass"], 0.5)
        id_y = job_y["id"]
        s_y = wait_until(lambda s: job_of(s, id_y)["status"] == "manual", timeout=4)
        jy = job_of(s_y, id_y)
        check("S6-排队中的 Y 件 0.5s 时限到期转待人工复检", jy["status"] == "manual",
              f"reason={jy['manual_reason']}")
        y_statuses = {rid: v["status"] for rid, v in jy["votes"].items()}
        check("S6-Y 的三路均未开始即取消（尚未运行的模型不再派发）",
              all(st == "cancelled" for st in y_statuses.values()), str(y_statuses))
        check("S6-Y 取消时未占用推理名额",
              all(a["job_id"] != id_y for a in s_y["active"]),
              f"active={s_y['active']}")
        s_x = get_state()
        x_active = sorted((a["job_id"], a["route_id"]) for a in s_x["active"])
        check("S6-两个名额仍被先提交 X 件实际运行的路线占用（退出才腾位）",
              s_x["active_count"] == 2 and all(j == id_x for j, _ in x_active),
              f"active={x_active}")
        s_drain6 = wait_drained(timeout=15)
        jx_end = job_of(s_drain6, id_x)
        check("S6-X 件长推理实际退出、名额释放后正常两票回报",
              jx_end["status"] == "reported" and s_drain6["active_count"] == 0
              and s_drain6["queue_depth"] == 0,
              f"X status={jx_end['status']} seq={jx_end.get('report_seq')} "
              f"active={s_drain6['active_count']}")

        # ------------------------------------------------------------ S7 清空记录
        print("\n----- S7 /api/reset 清空记录与序号 -----")
        st_reset, body_reset = http("POST", "/api/reset", {})
        check("S7-reset 返回 200", st_reset == 200 and body_reset.get("ok") is True,
              str(body_reset))
        s_after_reset = get_state()
        check("S7-工件与回报记录已清空",
              len(s_after_reset["jobs"]) == 0 and len(s_after_reset["reports"]) == 0,
              f"jobs={len(s_after_reset['jobs'])} reports={len(s_after_reset['reports'])}")
        set_config({rid: {"delay_sec": 0.05, "fault": "none"} for rid in classifiers.ROUTE_IDS})
        job_z = submit(classifiers.PRESETS["clear_pass"], 2.0)
        id_z = job_z["id"]
        s_z = wait_until(lambda s: job_of(s, id_z)["status"] == "reported", timeout=5)
        jz = job_of(s_z, id_z)
        check("S7-清空后新工件号与回报序号从 1 重新开始且正常回报",
              id_z == "J0001" and jz["report_seq"] == 1 and jz["status"] == "reported",
              f"id={id_z} seq={jz.get('report_seq')}")
        wait_drained(timeout=6)

        # 汇总
        print("\n" + "=" * 78)
        passed = sum(1 for _, ok, _ in CHECKS if ok)
        failed = len(CHECKS) - passed
        print(f"实测断言合计 {len(CHECKS)} 项：PASS {passed}，FAIL {failed}")
        if failed:
            print("失败项：")
            for name, ok, detail in CHECKS:
                if not ok:
                    print(f"  - {name} | {detail}")
        print("=" * 78)
        return 0 if failed == 0 else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        server_log.close()


def fmt(ts):
    if ts is None:
        return "—"
    return time.strftime("%H:%M:%S", time.localtime(ts)) + f".{int((ts % 1) * 1000):03d}"


if __name__ == "__main__":
    sys.exit(main())
