param(
    [string]$InputDoc = 'D:\sendhelp\BI\baocao\code\dynamic-pricing\output\documents\CT25502-02_final-bo-sung-du-lieu-va-tham-so.docx',
    [string]$PdfPath = 'D:\sendhelp\BI\baocao\code\dynamic-pricing\output\report_revision_support\raw_eda\final_render\report.pdf'
)
$ErrorActionPreference = 'Stop'
$taskWord = $null
$taskDoc = $null
try {
    $taskWord = New-Object -ComObject Word.Application
    $taskWord.Visible = $false
    $taskWord.DisplayAlerts = 0
    $taskWord.AutomationSecurity = 3
    $taskDoc = $taskWord.Documents.Open($InputDoc, $false, $false)
    for ($taskPass = 0; $taskPass -lt 2; $taskPass++) {
        $taskDoc.Fields.Update() | Out-Null
        foreach ($taskToc in $taskDoc.TablesOfContents) { $taskToc.Update() }
        foreach ($taskTof in $taskDoc.TablesOfFigures) { $taskTof.Update() }
        $taskDoc.Repaginate()
    }
    $taskDoc.Save()
    $taskDoc.ExportAsFixedFormat($PdfPath, 17)
    Write-Output ('Rendered pages: ' + $taskDoc.ComputeStatistics(2))
}
finally {
    if ($null -ne $taskDoc) { $taskDoc.Close(0) }
    if ($null -ne $taskWord) { $taskWord.Quit() }
}
