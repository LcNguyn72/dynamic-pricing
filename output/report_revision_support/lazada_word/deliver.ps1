$ErrorActionPreference = 'Stop'
$taskRoot = 'D:\sendhelp\BI\baocao\code\dynamic-pricing'
$taskEvidence = Get-Content -Raw -LiteralPath "$taskRoot\output\report_revision_support\lazada_word\verification.json" | ConvertFrom-Json
if (-not $taskEvidence.verified) { throw 'Document verification has not passed.' }
$taskSource = "$taskRoot\output\documents\CT25502-02_final-them-doi-sanh-lazada.docx"
$taskTarget = 'D:\sendhelp\BI\baocao\word\CT25502-02_final.docx'
$taskCurrentHash = (Get-FileHash -LiteralPath $taskTarget -Algorithm SHA256).Hash.ToLowerInvariant()
if ($taskCurrentHash -ne $taskEvidence.source_sha256) { throw 'Main Word changed; merge user changes before replacing.' }
if ((Get-FileHash -LiteralPath $taskSource -Algorithm SHA256).Hash.ToLowerInvariant() -ne $taskEvidence.output_sha256) { throw 'Working copy changed after verification.' }
$taskBackup = 'D:\sendhelp\BI\baocao\word\CT25502-02_final_truoc-them-lazada-ngay-20261128.docx'
if (Test-Path -LiteralPath $taskBackup) { throw 'Backup already exists; select another name.' }
Copy-Item -LiteralPath $taskTarget -Destination $taskBackup
if ((Get-FileHash -LiteralPath $taskBackup -Algorithm SHA256).Hash.ToLowerInvariant() -ne $taskEvidence.source_sha256) { throw 'Backup hash mismatch.' }
Copy-Item -LiteralPath $taskSource -Destination $taskTarget -Force
$taskFinalHash = (Get-FileHash -LiteralPath $taskTarget -Algorithm SHA256).Hash.ToLowerInvariant()
if ($taskFinalHash -ne $taskEvidence.output_sha256) { throw 'Delivered hash mismatch.' }
@{target=$taskTarget;backup=$taskBackup;sha256=$taskFinalHash;verified=$true} | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath "$taskRoot\output\report_revision_support\lazada_word\delivery.json"
Write-Output "Updated: $taskTarget"
Write-Output "Backup: $taskBackup"
Write-Output "SHA256: $taskFinalHash"
