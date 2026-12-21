# Word fills in the table of contents and page numbers, saves the .docx and exports a PDF.
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open("$dir\Документация.docx")
$doc.Convert()                                  # not "Compatibility Mode"
$doc.TablesOfContents.Item(1).Update()
$doc.Fields.Update() | Out-Null
$doc.Save()
$doc.SaveAs2("$dir\Документация.pdf", 17)
"pages: " + $doc.ComputeStatistics(2) + ", words: " + $doc.ComputeStatistics(0)
$doc.Close()
$word.Quit()
