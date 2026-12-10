"""Time one full promotion-gate window, split by step.

Runs the production CLI on a copy of cotrain_v8_rulesfix.yaml (scratch run dir,
critic warm-up off) for 2 iterations with greedy_every=2, so exactly one
full-size gate window (4096 deals x2 vs every opponent) runs. Wraps the export,
tournament, worker-pool and verdict steps with timers. Prints and saves JSON.

usage: gate_window_timer.py OUT_DIR
"""
import json, sys, time, pathlib, yaml


def _run():
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
    cfg["run_dir"] = str(out / "run")
    cfg["critic"]["warmup_iters"] = 0
    cfg["ppo"]["iterations"] = 2
    cfg["promotion_gate"]["greedy_every"] = 2
    cfg_path = out / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))

    import tichu_training.ppo.greedy_gate as gg
    import tichu_training.ppo.promotion_gate as pg
    import tichu_eval.tournament as tour

    T = {}

    def wrap(obj, name, key):
        fn = getattr(obj, name)

        def w(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                T.setdefault(key, []).append(time.perf_counter() - t)
        setattr(obj, name, w)

    wrap(gg, "export_live_models", "export_nets (learner + each opponent)")
    wrap(gg, "export_opponent", "export_opponent total (incl. rebuild)")
    wrap(gg, "collect_pair_deltas", "tournament per opponent (pool spawn + play)")
    wrap(gg, "record_greedy_window", "WHOLE gate window")
    wrap(pg.PromotionGate, "verdict", "verdict (bootstrap)")
    wrap(pg.PromotionGate, "record", "gate.record")

    # Split pool start-up from play inside each tournament: time from Pool() to
    # the first finished chunk is not exposed, so time an empty pool separately.
    orig_pool_cls = None
    import multiprocessing.pool as mpp
    orig_init = mpp.Pool.__init__

    def pool_init(self, *a, **k):
        t = time.perf_counter()
        orig_init(self, *a, **k)
        T.setdefault("Pool() constructor (spawn only, not init)", []).append(time.perf_counter() - t)
    mpp.Pool.__init__ = pool_init

    from tichu_training.cli import train_cotrain as cli
    t0 = time.perf_counter()
    cli.main(["--config", str(cfg_path)])
    T["total run"] = [time.perf_counter() - t0]
    json.dump(T, open(out / "gate_window_timing.json", "w"), indent=1)
    for k, v in T.items():
        print(f"{k:55s} n={len(v):2d} sum={sum(v):8.1f}s  " + " ".join(f"{x:.1f}" for x in v))


if __name__ == "__main__":
    _run()
