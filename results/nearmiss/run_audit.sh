#!/bin/bash
# Reward-model audit on near-miss tier v2 (and v1 for claude, to get per-kind rows).
cd "$(dirname "$0")/../.."
set -a; source ~/Projects/Neurarch/.env.local >/dev/null 2>&1; set +a
for prov in claude grok; do
  REWARD_OUT=results/nearmiss/reward-$prov-v2.json node reward_anchor.mjs --provider=$prov --near-miss=v2 --count=100 --seed=11 > results/nearmiss/reward-$prov-v2.log 2>&1
done
REWARD_OUT=results/nearmiss/reward-claude-v1.json node reward_anchor.mjs --provider=claude --near-miss --count=100 --seed=11 > results/nearmiss/reward-claude-v1.log 2>&1
