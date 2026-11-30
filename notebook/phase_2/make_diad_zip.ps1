# Packs the downloaded DIAD__*.csv files (from get_diad.js) into data\DIAD.zip, then deletes the loose copies.
# Run in PowerShell:  powershell -ExecutionPolicy Bypass -File make_diad_zip.ps1
$Downloads = Join-Path $env:USERPROFILE "Downloads"
$Dest      = "D:\ML\ML_Research_Implementation\data\DIAD.zip"     # change if your BASE_DIR is different

$files = Get-ChildItem -Path $Downloads -Filter "DIAD__*.csv"
$dupes = $files | Where-Object { $_.Name -match '\(\d+\)\.csv$' }
if ($dupes) { Write-Host "Removing $($dupes.Count) duplicate downloads named '(1).csv'"; $dupes | Remove-Item; $files = Get-ChildItem -Path $Downloads -Filter "DIAD__*.csv" }
Write-Host "Found $($files.Count) DIAD files, total $([math]::Round(($files | Measure-Object Length -Sum).Sum / 1MB)) MB"
if ($files.Count -eq 0) { Write-Host "Nothing to pack - run get_diad.js in the browser first."; exit 1 }

if (Test-Path $Dest) { Remove-Item $Dest }
Compress-Archive -Path $files.FullName -DestinationPath $Dest -CompressionLevel Optimal
Write-Host "Created $Dest ($([math]::Round((Get-Item $Dest).Length / 1MB)) MB)"
$files | Remove-Item
Write-Host "Loose CSV files removed from Downloads."
