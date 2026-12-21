$s=(Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples
$ids=@(Get-Process AnyDesk -ErrorAction SilentlyContinue | ForEach-Object Id)
$t=0; foreach($x in $s){ if($x.InstanceName -match 'pid_(\d+)_' -and $ids -contains [int]$matches[1]){ $t+=$x.CookedValue } }
[math]::Round($t,2)
