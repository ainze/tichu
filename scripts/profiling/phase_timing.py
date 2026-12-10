"""Time the phases of real co-train iterations (rollout / batch build / update / rest).

Runs the production CLI on a COPY of cotrain_v8_rulesfix.yaml with run_dir in
scratch, gate off, critic warmup off, a few iterations. Wraps the three phase
functions with timers. Does not touch the real run dir.
"""
import json, sys, time, pathlib, yaml

def _run():
    out = pathlib.Path(sys.argv[1]); n_iters = int(sys.argv[2])
    cfg = yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
    cfg["run_dir"] = str(out / "run")
    cfg["promotion_gate"]["enabled"] = False
    cfg["critic"]["warmup_iters"] = 0
    cfg["ppo"]["iterations"] = n_iters
    cfg["resume"] = "off"
    cfg_path = out / "cfg.yaml"; out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(cfg_path, "w"))

    import tichu_training.ppo.cotrain as ct
    import tichu_training.ppo.rollout_parallel as rp

    T = {"rollout": [], "batch": [], "update": [], "bundle_save": [], "weights_save": [], "positions": []}
    def wrap(fn, key):
        def w(*a, **k):
            t = time.perf_counter(); r = fn(*a, **k); T[key].append(time.perf_counter() - t); return r
        return w
    rp.ParallelRollout.collect = wrap(rp.ParallelRollout.collect, "rollout")
    ct.build_cotrain_batch = wrap(ct.build_cotrain_batch, "batch")
    ct.cotrain_update = wrap(ct.cotrain_update, "update")

    from tichu_training.cli import train_cotrain as cli
    rp.save_rollout_weights = wrap(rp.save_rollout_weights, "weights_save")
    cli.save_resume_bundle = wrap(cli.save_resume_bundle, "bundle_save")
    cli.generate_full_position_pool = wrap(cli.generate_full_position_pool, "positions")
    t0 = time.perf_counter(); iter_t = []
    orig = ct.train_cotrain
    def tc(*a, **k):
        cb = k.get("on_iteration")
        last = [time.perf_counter()]
        def on_it(it, stats):
            if cb: cb(it, stats)
            now = time.perf_counter(); iter_t.append(now - last[0]); last[0] = now
        k["on_iteration"] = on_it
        return orig(*a, **k)
    cli.train_cotrain = tc
    main = getattr(cli, "main")
    main(["--config", str(cfg_path)])
    res = {k: v for k, v in T.items()}
    res["iter"] = iter_t
    json.dump(res, open(out / "timing.json", "w"), indent=1)
    skip = 2  # warm-up iterations (worker spawn, CUDA init)
    for k, v in list(res.items()):
        v = v[skip:]
        print(k, "mean %.3f s over %d" % (sum(v) / max(1, len(v)), len(v)))

if __name__ == "__main__":
    _run()
