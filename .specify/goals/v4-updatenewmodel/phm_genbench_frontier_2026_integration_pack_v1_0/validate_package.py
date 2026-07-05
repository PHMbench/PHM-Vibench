#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path

REQUIRED = [
    ".specify/goals/v3/phm_genbench_frontier_2026/GOAL_REGISTRY.yaml",
    ".specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md",
    "projects/phm_generative/frontier_2026/METHOD_MAP.md",
    "configs/registry/generative_frontier_methods.yaml",
    "docs/schemas/generative_frontier_method.schema.json",
    "configs/paper/phm_generative/frontier_2026_pilot_matrix.template.yaml",
]

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    args = p.parse_args()
    repo = Path(args.repo).resolve()
    missing = [item for item in REQUIRED if not (repo / item).exists()]
    goals = sorted((repo / '.specify/goals/v3/phm_genbench_frontier_2026').glob('GEN26-*.md'))
    cards = sorted((repo / 'projects/phm_generative/frontier_2026/method_cards').glob('*.md'))
    print(json.dumps({
        'repo': str(repo),
        'missing': missing,
        'goal_count': len(goals),
        'method_card_count': len(cards),
        'ok': not missing and len(goals) >= 13 and len(cards) == 10,
    }, indent=2, ensure_ascii=False))
    return 0 if not missing and len(goals) >= 13 and len(cards) == 10 else 1

if __name__ == '__main__':
    raise SystemExit(main())
