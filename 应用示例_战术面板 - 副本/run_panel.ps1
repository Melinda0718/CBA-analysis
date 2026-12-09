# 应用示例：战术面板 · 一键启动（Windows PowerShell）
#
# 双击同目录的「启动面板.cmd」即可；也可以手动跑：
#   .\run_panel.ps1                 # 起 Streamlit 并自动开浏览器
#   .\run_panel.ps1 -Check          # 只体检，不启动
#   .\run_panel.ps1 -Preview        # 直接打开免安装的静态预览
#   .\run_panel.ps1 -Port 8600      # 换端口
#
# 首次运行会自动建 .venv 并装依赖；之后直接复用。
[CmdletBinding()]
param(
    [int]$Port = 8501,
    [switch]$NoBrowser,
    [switch]$Check,
    [switch]$Preview
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Venv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$Data = Join-Path $PSScriptRoot "panel_data.json"
$PreviewHtml = Join-Path $PSScriptRoot "panel_preview.html"

function Info([string]$m) { Write-Host "[面板] $m" -ForegroundColor Cyan }
function Warn([string]$m) { Write-Host "[面板] $m" -ForegroundColor Yellow }
function Die([string]$m) {
    Write-Host ""
    Write-Host "[面板] $m" -ForegroundColor Red
    exit 1
}

if ($Preview) {
    if (-not (Test-Path $PreviewHtml)) { Die "找不到 panel_preview.html，先跑一次 .\run_panel.ps1 -Check" }
    Start-Process $PreviewHtml
    Info "已用默认浏览器打开静态预览（免安装，固定示例场）。"
    exit 0
}

# ---- 1) 虚拟环境 ----
if (-not (Test-Path $Venv)) {
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        Info "首次运行：用 uv 创建 Python 3.12 环境 .venv …"
        & uv venv --python 3.12 .venv
    }
    elseif (Get-Command python -ErrorAction SilentlyContinue) {
        Info "首次运行：创建虚拟环境 .venv …"
        & python -m venv .venv
    }
    else {
        Die "没找到 Python。请先安装 Python 3.12（勾选 Add to PATH），或安装 uv 后重试。"
    }
    if (-not (Test-Path $Venv)) { Die "虚拟环境创建失败，请手动执行 python -m venv .venv" }
}

# ---- 2) 依赖（只检查，缺了才装） ----
& $Venv -c "import streamlit, pandas" 2>$null
if ($LASTEXITCODE -ne 0) {
    Info "安装依赖（首次约 1 分钟）…"
    & $Venv -m pip install --disable-pip-version-check -q -r requirements.txt
    & $Venv -c "import streamlit, pandas" 2>$null
    if ($LASTEXITCODE -ne 0) { Die "依赖安装失败，请手动执行 .venv\Scripts\python -m pip install -r requirements.txt" }
}

# ---- 3) 数据快照 ----
if (-not (Test-Path $Data)) {
    Warn "panel_data.json 缺失，尝试从 RQ1 / RQ3 产物重建 …"
    & $Venv (Join-Path $PSScriptRoot "build_panel_data.py")
    if (-not (Test-Path $Data)) { Die "数据重建失败，请检查上级目录的 RQ1_无监督聚类 / RQ3_队内比较 是否存在。" }
}

if ($Check) {
    $pyv = & $Venv -c "import sys; print(sys.version.split()[0])"
    $stv = & $Venv -c "import streamlit; print(streamlit.__version__)"
    Info "Python $pyv · Streamlit $stv"
    Info "数据快照 panel_data.json 就绪；静态预览 $(if (Test-Path $PreviewHtml) { '已生成' } else { '未生成（可跑 make_preview.py）' })"
    Info "体检通过。双击「启动面板.cmd」即可打开面板。"
    exit 0
}

# ---- 4) 找一个空闲端口 ----
function Test-PortBusy([int]$p) {
    try {
        $c = New-Object Net.Sockets.TcpClient
        $c.Connect("127.0.0.1", $p)
        $c.Close()
        return $true
    }
    catch { return $false }
}

$base = $Port
while ((Test-PortBusy $Port) -and ($Port -lt $base + 20)) { $Port++ }
if (Test-PortBusy $Port) { Die "端口 $base 起连续 20 个都被占用，请用 -Port 指定一个空闲端口。" }

$url = "http://127.0.0.1:$Port"
Info "启动面板：$url"
if (-not $NoBrowser) {
    Start-Process -WindowStyle Hidden powershell -ArgumentList @(
        "-NoProfile", "-Command", "Start-Sleep -Seconds 4; Start-Process '$url'"
    ) | Out-Null
}
Info "关闭本窗口或按 Ctrl+C 即可停止。"

& $Venv -m streamlit run app.py `
    --server.port $Port `
    --server.address 127.0.0.1 `
    --server.headless true `
    --browser.gatherUsageStats false
