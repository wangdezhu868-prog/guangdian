# Run from a clean project copy with the same trained BR2/Flow and base ZIP.
# Bulk reproduction costs several minutes of GPU time. Never overwrite trial data.
[CmdletBinding()]
param([switch]$ReportsOnly)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $python = (Resolve-Path '.\.venv-strategy-gpu\Scripts\python.exe').Path
    function Invoke-FeintModule([string]$module, [string[]]$parameters) {
        & $python -u -m "strategy_v2.$module" @parameters
        if ($LASTEXITCODE -ne 0) { throw "$module exited with $LASTEXITCODE" }
    }
    $out = 'strategy_v2/results/feint'
    if (-not $ReportsOnly) {
        if (Test-Path -LiteralPath $out) {
            throw 'Run the full experiment in a fresh copy without strategy_v2/results/feint. Use -ReportsOnly to read existing games.'
        }
        $rivals = @('buzzer','br3','ppo','raid','br2','shadow','mirror','defender')
        $dev = @('bank','direct','read','blind','recall','draw')
        foreach ($suffix in @('', '_dr')) {
            $noise = @()
            $delta = 0
            if ($suffix) { $noise = @('--dr'); $delta = 10000 }
            foreach ($stage in @('dev','test')) {
                $layouts = 8
                $seed = 12100000 + $delta
                if ($stage -eq 'test') { $layouts = 24; $seed = 12200000 + $delta }
                $options = @('--gold','--arms','ppo','--out',"$out/$stage${suffix}_gold",'--seed',$seed,'--layouts',$layouts,'--opponents') + $rivals + $noise
                Invoke-FeintModule 'strategy_trials' $options
            }
            Invoke-FeintModule 'feint_arena' (@("pool$suffix",'--seed',(12000000 + $delta),'--layouts','8') + $noise)
        }
        Invoke-FeintModule 'feint_league' @('freeze')
        Invoke-FeintModule 'feint_arena' (@('dev','--gold','dev','--seed','12100000','--layouts','8','--arms') + $dev)
        Invoke-FeintModule 'feint_arena' (@('dev_dr','--gold','dev_dr','--seed','12110000','--layouts','8','--dr','--arms') + $dev)
        Invoke-FeintModule 'feint_report' @('dev')
        Invoke-FeintModule 'feint_extra' @('prepare')
        Invoke-FeintModule 'feint_fork' @('fork','--seed','12300000','--layouts','24')
        foreach ($stage in @('test','test_dr')) { Invoke-FeintModule 'feint_league' @($stage) }
        foreach ($stage in @('test','test_dr')) { Invoke-FeintModule 'feint_extra' @($stage) }
        Invoke-FeintModule 'feint_package' @()
    }
    Invoke-FeintModule 'feint_report' @('dev')
    Invoke-FeintModule 'feint_fork_report' @('fork')
    Invoke-FeintModule 'feint_view' @("$out/fork/cases.json","$out/fork/replay.html")
    Invoke-FeintModule 'feint_report' @('test')
    Invoke-FeintModule 'feint_extra' @('report')
    Invoke-FeintModule 'feint_audit' @()
} finally {
    Pop-Location
}
