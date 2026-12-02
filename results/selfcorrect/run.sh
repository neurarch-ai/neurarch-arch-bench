#!/bin/bash
# Equal-budget self-correction control (ICLR 2027 reviewer 3CtX).
# Same 120 generated tasks (seed 7), 3 turns, three feedback arms, per provider.
cd "$(dirname "$0")/../.."
set -a; source ~/Projects/Neurarch/.env.local >/dev/null 2>&1; set +a
for prov in "$@"; do
  for fb in verifier failed-only blind; do
    AMPLIFY_OUT=results/selfcorrect/$prov-$fb.json node amplify.mjs --providers=$prov --generate=120 --seed=7 --turns=3 --feedback=$fb \
      > results/selfcorrect/$prov-$fb.log 2>&1
  done
done
