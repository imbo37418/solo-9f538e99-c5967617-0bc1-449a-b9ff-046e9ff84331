"""Flask 本地网页与 JSON API。

启动：
    python -m app.web                 # 监听 0.0.0.0:8000（PORT 可覆盖）
    或 docker compose up --build

整个进程只创建一个 Engine 实例 -> 全局两个推理名额在所有请求 / 工件间共享。
"""
from __future__ import annotations

import os
import time
from typing import Any

from flask import Flask, jsonify, render_template, request

from . import classifiers
from .engine import Engine


def create_app(engine: Engine | None = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    try:  # Flask 2.3+ 的 JSON Provider
        app.json.ensure_ascii = False
    except AttributeError:  # 旧版本回退到 config
        pass
    app.engine = engine if engine is not None else Engine()  # type: ignore[attr-defined]

    # ------------------------------------------------------------ 页面

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    # ------------------------------------------------------------ 健康 / 元数据

    @app.get("/api/health")
    def health() -> tuple[Any, int]:
        return jsonify({
            "ok": True,
            "service": "classifier-recheck-workbench",
            "server_time": time.time(),
            "slot_count": 2,
        }), 200

    @app.get("/api/meta")
    def meta() -> tuple[Any, int]:
        return jsonify({
            "features": classifiers.FEATURES,
            "route_ids": list(classifiers.ROUTE_IDS),
            "route_meta": classifiers.ROUTE_META,
            "presets": classifiers.PRESETS,
            "preset_labels": classifiers.PRESET_LABELS,
            "label_names": classifiers.LABEL_NAMES,
        }), 200

    @app.get("/api/state")
    def state() -> tuple[Any, int]:
        return jsonify(app.engine.snapshot()), 200  # type: ignore[attr-defined]

    # ------------------------------------------------------------ 提交工件

    @app.post("/api/jobs")
    def create_job() -> tuple[Any, int]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400
        try:
            features = classifiers.parse_features(data.get("features"))
            limit_sec = classifiers.parse_limit(
                data.get("deadline_sec", data.get("limit_sec"))
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        job = app.engine.submit_job(features, limit_sec)  # type: ignore[attr-defined]
        return jsonify(app.engine.job_dict(job)), 201  # type: ignore[attr-defined]

    # ------------------------------------------------------------ 路线设置

    @app.post("/api/routes/config")
    def update_routes() -> tuple[Any, int]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400
        raw_routes = data.get("routes", data)
        if not isinstance(raw_routes, dict) or not raw_routes:
            return jsonify({"error": "需要提供 routes: {c1: {...}, c2: {...}, ...}"}), 400
        updates: dict[str, dict[str, Any]] = {}
        for rid, cfg in raw_routes.items():
            if rid not in classifiers.ROUTE_IDS:
                return jsonify({"error": f"未知路线: {rid}"}), 400
            if not isinstance(cfg, dict):
                return jsonify({"error": f"路线 {rid} 的配置必须是对象"}), 400
            updates[rid] = cfg
        try:
            app.engine.apply_route_config(updates)  # type: ignore[attr-defined]
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, "routes": app.engine.snapshot()["routes"]}), 200  # type: ignore[attr-defined]

    # ------------------------------------------------------------ 清空记录

    @app.post("/api/reset")
    def reset() -> tuple[Any, int]:
        app.engine.reset()  # type: ignore[attr-defined]
        return jsonify({"ok": True}), 200

    # ------------------------------------------------------------ 错误处理

    @app.errorhandler(404)
    def not_found(_err: Any) -> tuple[Any, int]:
        if request.path.startswith("/api/"):
            return jsonify({"error": "接口不存在"}), 404
        return ("Not Found", 404)

    return app


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    app = create_app()
    # threaded=True：页面轮询与推理后台线程互不阻塞；推理并发由 Engine 的池控制。
    app.run(host=host, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
