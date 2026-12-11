#!/usr/bin/env python
"""分层压测：Tier 1 本地链路吞吐 / Tier 2 端到端 verify 对比。

Tier 1（隔离外部 LLM）
    服务端以 ``KAG_LLM_STUB=1`` 启动，压 FastAPI + BGE Embedder + ChromaDB + KG-PPR。
    5 / 10 / 20 三档并发，每档持续 30s，记录 QPS、P50/P95/P99、错误率、进程峰值 RSS。

Tier 2（真实链路）
    并发 3，verify=false 与 verify=true 各跑 15 条真实查询，对比端到端 P50/P95
    与 retrieval_ms / kg_ms / llm_ms / verifier_ms 四段均值占比。

用法::

    # Tier 1（先在另一个终端把服务跑起来）：
    KAG_LLM_STUB=1 uvicorn frontend.server:app --port 8000
    python benchmarks/run_load_test.py --tier 1 --server-pid $(pgrep -f "uvicorn frontend.server")

    # Tier 2（真实 DeepSeek）：
    python benchmarks/run_load_test.py --tier 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import httpx

DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "load_test_report.json"

# Tier 2 用的固定查询集（覆盖多学科、单跳/多跳，控制 API 费用）
TIER2_QUERIES = [
    "一元二次方程的判别式是什么？",
    "牛顿第二定律的表达式和适用条件是什么？",
    "光合作用的光反应和暗反应分别在哪里进行？",
    "鸦片战争对中国社会性质有什么影响？",
    "等差数列的通项公式如何推导？",
    "勾股定理的逆定理如何判断直角三角形？",
    "细胞膜的流动镶嵌模型有哪些要点？",
    "欧姆定律的内容是什么？",
    "唐朝三省六部制的运行机制是怎样的？",
    "概率的加法公式在什么条件下成立？",
    "化学反应平衡常数的物理意义是什么？",
    "DNA 复制为什么是半保留复制？",
    "辛亥革命的历史意义是什么？",
    "函数的单调性与导数的关系是什么？",
    "季风气候对我国农业生产有什么影响？",
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 1)
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 1)


def summarize(latencies: list[float], errors: int, total: int, duration: float) -> dict:
    return {
        "requests": total,
        "errors": errors,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "qps": round(total / duration, 2) if duration else 0.0,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "mean_ms": round(statistics.fmean(latencies), 1) if latencies else 0.0,
        "max_ms": round(max(latencies), 1) if latencies else 0.0,
    }


def process_rss_mb(pid: int) -> float | None:
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return round(int(out) / 1024, 1) if out else None
    except (subprocess.SubprocessError, ValueError):
        return None


class RssSampler:
    """后台线程式采样：压测期间每 0.5s 记录一次服务进程 RSS。"""

    def __init__(self, pid: int | None):
        self.pid = pid
        self.samples: list[float] = []
        self._task: asyncio.Task | None = None

    async def _loop(self):
        while True:
            if self.pid:
                rss = process_rss_mb(self.pid)
                if rss is not None:
                    self.samples.append(rss)
            await asyncio.sleep(0.5)

    def start(self):
        if self.pid:
            self._task = asyncio.create_task(self._loop())

    def stop(self):
        if self._task:
            self._task.cancel()
            self._task = None

    @property
    def peak_mb(self) -> float | None:
        return round(max(self.samples), 1) if self.samples else None


async def _tier1_worker(client, sem, deadline, payload, latencies, stats):
    async with sem:
        while time.perf_counter() < deadline:
            t0 = time.perf_counter()
            try:
                resp = await client.post("/api/query", json=payload)
                elapsed = (time.perf_counter() - t0) * 1000
                if resp.status_code == 200:
                    latencies.append(elapsed)
                else:
                    stats["errors"] += 1
            except httpx.HTTPError:
                stats["errors"] += 1
            finally:
                stats["total"] += 1


async def run_tier1(base_url: str, concurrency: int, duration: float, server_pid: int | None,
                    question: str) -> dict:
    payload = {"question": question, "verify": False}
    latencies: list[float] = []
    stats = {"total": 0, "errors": 0}
    sampler = RssSampler(server_pid)
    sampler.start()

    async with httpx.AsyncClient(base_url=base_url, timeout=120.0) as client:
        # 预热：模型/向量库首次查询有一次性开销，不计入稳态指标
        await client.post("/api/query", json=payload)

        sem = asyncio.Semaphore(concurrency)
        deadline = time.perf_counter() + duration
        t_start = time.perf_counter()
        await asyncio.gather(*[
            _tier1_worker(client, sem, deadline, payload, latencies, stats)
            for _ in range(concurrency)
        ])
        elapsed = time.perf_counter() - t_start

    sampler.stop()
    result = summarize(latencies, stats["errors"], stats["total"], elapsed)
    result.update({
        "concurrency": concurrency,
        "duration_s": round(elapsed, 1),
        "rss_peak_mb": sampler.peak_mb,
        "rss_samples": len(sampler.samples),
    })
    return result


async def _tier2_worker(client, sem, query, verify, out):
    async with sem:
        t0 = time.perf_counter()
        record = {"query": query, "verify": verify, "ok": False, "ms": 0.0, "timings": {}}
        try:
            resp = await client.post(
                "/api/query", json={"question": query, "verify": verify}, timeout=180.0,
            )
            record["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            record["status"] = resp.status_code
            if resp.status_code == 200:
                body = resp.json()
                record["ok"] = bool(body.get("answer"))
                record["timings"] = body.get("timings") or {}
                record["verdict"] = (body.get("verification") or {}).get("verdict")
                record["stage"] = body.get("stage")
                record["answer_len"] = len(body.get("answer") or "")
                # llm_ms≈0 表示走了澄清/缓存等非生成分支，单独统计才有意义
                record["generated"] = float(record["timings"].get("llm_ms", 0) or 0) > 50
        except httpx.HTTPError as e:
            record["error"] = type(e).__name__
            record["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out.append(record)


def _stage_means(records: list[dict]) -> dict:
    keys = ["retrieval_ms", "kg_ms", "llm_ms", "verifier_ms"]
    means = {}
    for k in keys:
        vals = [float(r["timings"].get(k, 0) or 0) for r in records if r.get("timings")]
        means[k] = round(statistics.fmean(vals), 1) if vals else 0.0
    total = sum(means.values()) or 1.0
    return {
        "means_ms": means,
        "share_pct": {k: round(v / total * 100, 1) for k, v in means.items()},
    }


async def run_tier2(base_url: str, concurrency: int, n: int,
                    modes: tuple[bool, ...] = (False, True)) -> dict:
    queries = (TIER2_QUERIES * ((n // len(TIER2_QUERIES)) + 1))[:n]
    report: dict = {}
    async with httpx.AsyncClient(base_url=base_url, timeout=180.0) as client:
        for verify in modes:
            records: list[dict] = []
            sem = asyncio.Semaphore(concurrency)
            t_start = time.perf_counter()
            await asyncio.gather(*[
                _tier2_worker(client, sem, q, verify, records) for q in queries
            ])
            elapsed = time.perf_counter() - t_start
            ok = [r for r in records if r["ok"]]
            latencies = [r["ms"] for r in ok]
            summary = summarize(latencies, len(records) - len(ok), len(records), elapsed)
            generated = [r for r in ok if r.get("generated")]
            gen_lat = [r["ms"] for r in generated]
            summary.update({
                "verify": verify,
                "concurrency": concurrency,
                "generated_requests": len(generated),
                "generated_only": {
                    "p50_ms": percentile(gen_lat, 50),
                    "p95_ms": percentile(gen_lat, 95),
                    "mean_ms": round(statistics.fmean(gen_lat), 1) if gen_lat else 0.0,
                },
                "stages": _stage_means(generated),
                "records": records,
            })
            report["verify_true" if verify else "verify_false"] = summary
    if "verify_false" not in report or "verify_true" not in report:
        return report
    base = report["verify_false"]["p50_ms"] or 1.0
    report["delta"] = {
        "p50_ms": round(report["verify_true"]["p50_ms"] - report["verify_false"]["p50_ms"], 1),
        "p50_slowdown_x": round(report["verify_true"]["p50_ms"] / base, 2),
        "p95_ms": round(report["verify_true"]["p95_ms"] - report["verify_false"]["p95_ms"], 1),
    }
    return report


async def main_async(args) -> dict:
    report: dict = {
        "base_url": args.base_url,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "server_pid": args.server_pid,
        "env": {"KAG_LLM_STUB": os.getenv("KAG_LLM_STUB", "")},
    }
    if args.tier in ("1", "both"):
        report["tier1"] = {"question": args.question, "runs": []}
        for c in args.concurrency:
            print(f"[Tier1] concurrency={c} duration={args.duration}s ...", flush=True)
            run = await run_tier1(args.base_url, c, args.duration, args.server_pid, args.question)
            print(json.dumps(run, ensure_ascii=False), flush=True)
            report["tier1"]["runs"].append(run)
    if args.tier in ("2", "both"):
        print(f"[Tier2] n={args.tier2_n} concurrency={args.tier2_concurrency} ...", flush=True)
        modes = {"both": (False, True), "true": (True,), "false": (False,)}[args.verify_mode]
        report["tier2"] = await run_tier2(
            args.base_url, args.tier2_concurrency, args.tier2_n, modes,
        )
        slim = {
            k: {kk: vv for kk, vv in v.items() if kk != "records"}
            for k, v in report["tier2"].items() if k != "delta"
        }
        print(json.dumps({"summary": slim, "delta": report["tier2"].get("delta")},
                         ensure_ascii=False, indent=2))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved -> {args.out}")
    return report


def main():
    parser = argparse.ArgumentParser(description="KAG-Pro 分层压测")
    parser.add_argument("--tier", choices=["1", "2", "both"], default="both")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--tier2-concurrency", type=int, default=3)
    parser.add_argument("--tier2-n", type=int, default=15)
    parser.add_argument("--verify-mode", choices=["both", "true", "false"], default="both",
                        help="Tier 2 只跑某一组（用于单独重跑 verify=true）")
    parser.add_argument("--server-pid", type=int, default=None, help="uvicorn 进程 PID，用于采样 RSS")
    parser.add_argument("--question", default="一元二次方程的判别式是什么？")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
