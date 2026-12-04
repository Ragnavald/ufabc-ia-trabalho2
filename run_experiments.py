"""Executa os grupos de experimentos e salva um JSON por execução em results/runs/.

Uso:
    python run_experiments.py                  # todos os grupos
    python run_experiments.py main arch        # grupos específicos
    python run_experiments.py --list           # mostra grupos e nº de execuções
    python run_experiments.py main --epochs 3 --max-seeds 1 --runs-dir /tmp/smoke   # teste rápido

Execuções já concluídas (mesma configuração) são puladas, então o script pode ser
interrompido e retomado sem perder trabalho.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from src.config import RUNS_DIR
from src.data import make_bundle
from src.experiments import GROUPS, expand
from src.train import train_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="*", default=list(GROUPS), help=f"grupos: {', '.join(GROUPS)}")
    ap.add_argument("--list", action="store_true", help="lista os grupos e sai")
    ap.add_argument("--epochs", type=int, help="sobrescreve o nº de épocas (apenas para testes rápidos)")
    ap.add_argument("--max-seeds", type=int, help="limita o nº de sementes por variante")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--threads", type=int, help="threads de CPU do PyTorch")
    ap.add_argument("--verbose", action="store_true", help="imprime métricas a cada época")
    args = ap.parse_args()

    if args.list:
        for name, g in GROUPS.items():
            print(f"{name:9s} {g['title']:28s} {len(expand(name)):3d} execuções")
        return
    unknown = set(args.groups) - set(GROUPS)
    if unknown:
        ap.error(f"grupos desconhecidos: {sorted(unknown)}")
    if args.threads:
        torch.set_num_threads(args.threads)

    # Lista única de execuções (configs repetidas entre grupos rodam uma vez só).
    todo, seen = [], set()
    for group in args.groups:
        seeds = GROUPS[group]["seeds"][: args.max_seeds] if args.max_seeds else GROUPS[group]["seeds"]
        for model, variant, cfg in expand(group):
            if cfg.seed not in seeds:
                continue
            if args.epochs:
                cfg = replace(cfg, epochs=args.epochs)
            if cfg.key() not in seen:
                seen.add(cfg.key())
                todo.append((group, model, variant, cfg))

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    pending = [t for t in todo if not (args.runs_dir / f"{t[3].key()}.json").exists()]
    print(f"{len(todo)} execuções no total, {len(todo) - len(pending)} já prontas, "
          f"{len(pending)} a rodar (torch {torch.__version__}, {torch.get_num_threads()} threads)", flush=True)

    bundles: dict[tuple, object] = {}
    t_start = time.perf_counter()
    for i, (group, model, variant, cfg) in enumerate(pending, 1):
        bkey = (cfg.img_size, cfg.train_fraction, cfg.seed if cfg.train_fraction < 1 else 0)
        if bkey not in bundles:
            bundles[bkey] = make_bundle(cfg.img_size, cfg.train_fraction, fraction_seed=bkey[2])
        res = train_run(cfg, bundles[bkey], verbose=args.verbose)
        out = args.runs_dir / f"{cfg.key()}.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res), encoding="utf-8")
        tmp.replace(out)  # escrita atômica: arquivo parcial nunca conta como concluído
        elapsed = time.perf_counter() - t_start
        print(f"[{i:3d}/{len(pending)}] {group:8s} {model} {variant:22s} seed={cfg.seed} | "
              f"test acc={res['test']['acc']:.3f} F1={res['test']['f1_macro']:.3f} | "
              f"melhor época={res['best_epoch']:3d} | {res['time_total']:6.1f}s | total {elapsed / 60:5.1f} min",
              flush=True)


if __name__ == "__main__":
    main()
