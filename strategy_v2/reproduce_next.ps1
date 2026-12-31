# 在项目根目录执行本脚本。复用已保存的权重，完整重跑会占用 GPU。
param([string]$OutputFolder = "strategy_v2/results/next_reproduction")
$ErrorActionPreference = 'Stop'
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
if (!(Test-Path -LiteralPath $py)) { throw 'Run in the project root.' }
if (!(Test-Path -LiteralPath 'strategy_v2/results/strategy_next/gold_train/policy_final.pt')) {
    throw 'Requires the fixed archived gold checkpoint.'
}
if (!(Test-Path -LiteralPath (Join-Path $OutputFolder 'goal_audit/summary.json'))) {
    & $py -m strategy_v2.goal_audit --out (Join-Path $OutputFolder 'goal_audit')
    if ($LASTEXITCODE -ne 0) { throw 'Goal audit failed.' }
}
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'screen') --arms base guard stage brake guard_slow stage_slow rush_guard rush_stage --batch 4 --seed 9100000 --layouts 8
if ($LASTEXITCODE -ne 0) { throw 'screen failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'gold_screen') --arms ppo fine rule --batch 3 --seed 9100000 --layouts 12 --gold
if ($LASTEXITCODE -ne 0) { throw 'gold_screen failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'openings') --arms base guard rush_guard scatter_guard exile_guard rush --batch 3 --seed 9115000 --layouts 12
if ($LASTEXITCODE -ne 0) { throw 'openings failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'gold_validation') --arms ppo fine --batch 2 --seed 9130000 --layouts 24 --opponents buzzer br3 ppo raid --gold
if ($LASTEXITCODE -ne 0) { throw 'gold_validation failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'bank') --arms base guard bank4 bank8 bank14 rush_bank8 counter late_counter --batch 4 --seed 9135000 --layouts 12 --opponents buzzer br3 ppo
if ($LASTEXITCODE -ne 0) { throw 'bank failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'bank_gold') --arms ppo fine --batch 2 --seed 9135000 --layouts 12 --opponents buzzer br3 ppo --gold
if ($LASTEXITCODE -ne 0) { throw 'bank_gold failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'held') --arms base bank8 --batch 2 --seed 9160000 --layouts 24 --opponents buzzer br3 ppo raid
if ($LASTEXITCODE -ne 0) { throw 'held failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'gold_held') --gold --arms ppo fine --batch 2 --seed 9160000 --layouts 24 --opponents buzzer br3 ppo raid
if ($LASTEXITCODE -ne 0) { throw 'gold_held failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'held_dr') --dr --arms base bank8 --batch 2 --seed 9220000 --layouts 16 --opponents buzzer br3 ppo raid
if ($LASTEXITCODE -ne 0) { throw 'held_dr failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'gold_held_dr') --gold --dr --arms ppo fine --batch 2 --seed 9220000 --layouts 16 --opponents buzzer br3 ppo raid
if ($LASTEXITCODE -ne 0) { throw 'gold_held_dr failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'stress') --arms base bank8 --batch 2 --seed 9270000 --layouts 12 --opponents mirror defender legacy
if ($LASTEXITCODE -ne 0) { throw 'stress failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'stress_gold') --gold --arms ppo fine --batch 2 --seed 9270000 --layouts 12 --opponents mirror defender legacy
if ($LASTEXITCODE -ne 0) { throw 'stress_gold failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'late') --dr --arms base bank8 after20 after40 after20_bank4 after20_bank8 decay bank_late_counter --batch 4 --seed 9330000 --opponents buzzer br3 ppo raid --layouts 10
if ($LASTEXITCODE -ne 0) { throw 'late failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'late_gold') --gold --dr --arms ppo --seed 9330000 --opponents buzzer br3 ppo raid --layouts 10
if ($LASTEXITCODE -ne 0) { throw 'late_gold failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'latecheck') --arms base after20_bank4 --seed 9400000 --layouts 24 --opponents buzzer br3 ppo raid
if ($LASTEXITCODE -ne 0) { throw 'latecheck failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'latecheck_gold') --gold --arms ppo --seed 9400000 --layouts 24 --opponents buzzer br3 ppo raid
if ($LASTEXITCODE -ne 0) { throw 'latecheck_gold failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'latecheck_dr') --dr --arms base after20_bank4 --seed 9450000 --layouts 24 --opponents buzzer br3 ppo raid
if ($LASTEXITCODE -ne 0) { throw 'latecheck_dr failed.' }
& $py -u -m strategy_v2.strategy_trials --out (Join-Path $OutputFolder 'latecheck_gold_dr') --dr --gold --arms ppo --seed 9450000 --layouts 24 --opponents buzzer br3 ppo raid
if ($LASTEXITCODE -ne 0) { throw 'latecheck_gold_dr failed.' }
& $py -m strategy_v2.trial_index --root $OutputFolder
if ($LASTEXITCODE -ne 0) { throw 'Trial index failed.' }
