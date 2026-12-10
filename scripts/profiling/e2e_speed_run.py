"""Short real co-train run on a scratch copy of cotrain_v8_rulesfix.yaml with the
speed options on, to time iterations and gate windows end to end.

usage: e2e_speed_run.py OUT_DIR ITERS GREEDY_EVERY ROLLOUT_DEVICE GREEDY_DEVICE OBSERVE_EVERY
"""
import sys, pathlib, yaml


def main():
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    iters, every = int(sys.argv[2]), int(sys.argv[3])
    cfg = yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
    cfg["run_dir"] = str(out / "run")
    cfg["critic"]["warmup_iters"] = 0
    cfg["ppo"]["iterations"] = iters
    cfg["rollout_device"] = sys.argv[4]
    g = cfg["promotion_gate"]
    g["greedy_every"] = every
    g["greedy_device"] = sys.argv[5]
    g["greedy_observe_every"] = int(sys.argv[6])
    g["greedy_shared_pool"] = len(sys.argv) > 7 and sys.argv[7] == "shared"
    cfg_path = out / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    from tichu_training.cli import train_cotrain as cli
    cli.main(["--config", str(cfg_path)])


if __name__ == "__main__":
    main()
