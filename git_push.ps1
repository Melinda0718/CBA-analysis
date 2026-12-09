<#
  CBA · 上传到 GitHub
  双击 上传到GitHub.cmd 就会跑这个。使用者只需要：看清单 → 回车 → 回车。

  设计约束：
    1) 说明文字必须在 PowerShell 里 Read-Host 获取，不能经 cmd 传参（中文会乱码）
    2) 任何一步失败立刻停，窗口停住等人按键（双击的窗口一闪而过等于没报错）
    3) git 的 stderr 是正常输出（push 进度就写在 stderr），不能被当成异常
    4) 推送前守门：单文件 >100MB 直接拦，>50MB 警告
    5) -DryRun 只演练、不改任何东西
#>
[CmdletBinding()]
param([switch]$DryRun)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSCommandPath
Set-Location -LiteralPath $Root
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

$RepoUrl = 'https://github.com/Melinda0718/CBA-analysis'

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }
function Rule { Write-Host ('-' * 60) -ForegroundColor DarkGray }
function Pause-Exit([int]$Code = 0) { Write-Host ''; Read-Host '按回车关闭窗口' | Out-Null; exit $Code }
function Fail([string]$Text, [string]$Hint) {
    Write-Host ''
    Say "  ✗ $Text" 'Red'
    if ($Hint) { Say "    下一步：$Hint" 'Yellow' }
    Say '    完整说明见同目录 GitHub助手.md' 'DarkGray'
    Pause-Exit 1
}

# git 的进度、警告都走 stderr，必须当成普通文字收下来，不能当异常
function Invoke-Git {
    param([string[]]$GitArgs)
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $raw = & git @GitArgs 2>&1
        $code = $LASTEXITCODE
    }
    finally { $ErrorActionPreference = $old }
    $lines = @()
    foreach ($x in @($raw)) {
        if ($null -eq $x) { continue }
        if ($x -is [System.Management.Automation.ErrorRecord]) {
            $s = ''
            if ($x.Exception) { $s = [string]$x.Exception.Message }
            if ([string]::IsNullOrWhiteSpace($s)) { $s = [string]$x }
            $lines += $s
        }
        elseif ($x -is [System.Exception]) { $lines += [string]$x.Message }
        else { $lines += [string]$x }
    }
    # PowerShell 5.1 会把 git 的 stderr 额外包一层错误对象，顺带塞进
    # "CategoryInfo :" "+ FullyQualifiedErrorId :" "At C:\... char:" 这类装饰行。
    # 对使用者来说是噪音，统一滤掉，只留 git 自己说的话。
    $noise = '^(\s*\+|\s*At [A-Za-z]:|\s*CategoryInfo|\s*FullyQualifiedErrorId|\s*System\.Management\.Automation|\s*$|\s*\* )'
    $lines = @($lines | Where-Object { $_ -notmatch $noise })
    [pscustomobject]@{ Code = $code; Out = $lines }
}

# ---------- 0. 环境 ----------
Rule
Say '  CBA · 综合分析 → GitHub 备份' 'Cyan'
Rule

if (-not (Test-Path -LiteralPath (Join-Path $Root '.git'))) {
    Fail '这个文件夹还不是 git 仓库，没法上传' '把 上传到GitHub.cmd 和 git_push.ps1 放回 综合分析 目录，再双击'
}

$r = Invoke-Git @('rev-parse', '--abbrev-ref', 'HEAD')
if ($r.Code -ne 0 -or -not $r.Out) { Fail '读不出当前分支' '在 综合分析 目录手动跑一次 git status 看报错' }
$branch = ($r.Out -join '').Trim()

$r = Invoke-Git @('remote', 'get-url', 'origin')
if ($r.Code -ne 0 -or -not $r.Out) {
    Fail '还没配远端仓库（origin）' '先跑一次：git remote add origin git@github.com:Melinda0718/CBA-analysis.git'
}
$remote = ($r.Out -join '').Trim()
$remoteShort = ($remote -replace '^.*[:/]', '') -replace '\.git$', ''

# ---------- 1. 现状 ----------
$r = Invoke-Git @('-c', 'core.quotepath=false', 'status', '--porcelain')
$statusLines = @($r.Out | Where-Object { -not [string]::IsNullOrWhiteSpace($_) -and $_.Length -ge 4 })

$changed = @()
foreach ($l in $statusLines) {
    $p = $l.Substring(3).Trim()
    if ($p -match ' -> ') { $p = ($p -split ' -> ', 2)[1] }
    if ($p.StartsWith('"') -and $p.EndsWith('"')) { $p = $p.Trim('"') }
    $changed += $p
}

$ahead = 0
$r = Invoke-Git @('rev-list', '--count', "origin/$branch..HEAD")
if ($r.Code -eq 0 -and $r.Out) { $ahead = [int](($r.Out -join '').Trim()) }
else {
    $r = Invoke-Git @('rev-list', '--count', 'HEAD')
    if ($r.Code -eq 0 -and $r.Out) { $ahead = [int](($r.Out -join '').Trim()) }
}

Say "  分支 $branch   远端 $remoteShort" 'DarkGray'

if ($changed.Count -eq 0 -and $ahead -eq 0) {
    Write-Host ''
    Say '  已是最新，没有需要上传的改动。' 'Green'
    Start-Sleep -Seconds 2
    exit 0
}

# ---------- 2. 改动清单 ----------
if ($changed.Count -gt 0) {
    Write-Host ''
    Say "  待上传改动：$($changed.Count) 个文件" 'White'
    foreach ($p in ($changed | Select-Object -First 15)) { Say "    · $p" 'Gray' }
    if ($changed.Count -gt 15) { Say "    …另有 $($changed.Count - 15) 个" 'DarkGray' }
}
if ($ahead -gt 0) {
    Write-Host ''
    Say "  本机已有 $ahead 个存档还没寄出（上次推到一半？）" 'Yellow'
}

# ---------- 3. 大文件守门 ----------
$huge = @(); $big = @()
foreach ($p in $changed) {
    $full = Join-Path $Root $p
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { continue }
    $size = (Get-Item -LiteralPath $full).Length
    if ($size -gt 100MB) { $huge += "$p —— $([math]::Round($size/1MB)) MB" }
    elseif ($size -gt 50MB) { $big += "$p —— $([math]::Round($size/1MB)) MB" }
}
if ($huge.Count -gt 0) {
    Write-Host ''
    Say '  有文件超过 GitHub 单个 100 MB 上限，一定推不上去：' 'Red'
    foreach ($h in $huge) { Say "    ✗ $h" 'Red' }
    Fail '先处理掉上面的大文件再双击' '把它移出 综合分析，或在 .gitignore 里加一行挡住它'
}
if ($big.Count -gt 0) {
    Write-Host ''
    Say '  注意：下面文件超过 50 MB，GitHub 会警告（能推，但很慢）' 'Yellow'
    foreach ($b in $big) { Say "    ! $b" 'Yellow' }
}

# ---------- 4. 确认 ----------
Write-Host ''
Say '  回车 = 现在上传；输入 n 回车 = 什么都不做直接退出' 'Cyan'
$ans = Read-Host '  继续？'
if ($ans -match '^\s*(n|no|N|NO)\s*$') { Write-Host ''; Say '  已取消，文件一个没动。' 'DarkGray'; Pause-Exit 0 }

$defaultMsg = '更新 ' + (Get-Date -Format 'yyyy-MM-dd HH:mm')
Write-Host ''
$msg = Read-Host "  这一版改了什么（直接回车 = 自动写「$defaultMsg」）"
if ([string]::IsNullOrWhiteSpace($msg)) { $msg = $defaultMsg }
else { $msg = $msg.Trim() }

if ($DryRun) {
    Write-Host ''
    Say '  [演练模式] 以下是会执行的步骤，实际什么都没改：' 'Magenta'
    Say '    git add -A' 'Gray'
    Say "    git commit -m `"$msg`"" 'Gray'
    Say "    git push   → $branch" 'Gray'
    Pause-Exit 0
}

# ---------- 5. 三步 ----------
Write-Host ''
Say '  [1/3] 暂存改动 …' 'White'
$r = Invoke-Git @('add', '-A')
if ($r.Code -ne 0) { Fail ("git add 失败：`n      " + ($r.Out -join "`n      ")) '手动跑一次 git add -A 看它说什么' }

$r = Invoke-Git @('diff', '--cached', '--name-only')
$staged = @($r.Out | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })

if ($staged.Count -gt 0) {
    Say "        已收进来 $($staged.Count) 个文件" 'DarkGray'
    Say '  [2/3] 存档 …' 'White'
    $r = Invoke-Git @('commit', '-m', $msg)
    if ($r.Code -ne 0) {
        Fail ("git commit 失败：`n      " + (($r.Out | Select-Object -Last 3) -join "`n      ")) '把上面几行发我'
    }
}
else {
    Say '        没有新内容可存（改动被 .gitignore 挡掉了，或本来就存过）' 'DarkGray'
    Say '  [2/3] 跳过存档' 'White'
}

Say '  [3/3] 上传到 GitHub …' 'White'
$r = Invoke-Git @('push')
if ($r.Code -ne 0) {
    $tail = (($r.Out | Select-Object -Last 4) -join "`n      ")
    Fail ("上传没成功：`n      " + $tail) '① 先跑 git pull --rebase 再双击一次；② 看到 Permission denied 就检查 SSH 钥匙'
}

# ---------- 6. 结果 ----------
$r = Invoke-Git @('rev-parse', '--short', 'HEAD')
$hash = ($r.Out -join '').Trim()
Rule
Say '  ✓ 上传完成' 'Green'
Say "  版本 $hash   分支 $branch" 'Gray'
Say "  网页 $RepoUrl/commits/$branch" 'Cyan'
Say "  说明 $msg" 'DarkGray'
Rule
Pause-Exit 0
