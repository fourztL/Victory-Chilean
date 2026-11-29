# Starts the title with the settings this fork is played with (README.md, "Cómo jugar").
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, somewhat slower
# -Fsr4K        PC FidelityFX at 3840x2160 (quality, balanced or performance): FSR 4.1.2 where AMD's SDK offers it for the card, FSR 3.1 otherwise
# -Build        target\diag (the default, the build all measurements are of) or target\release
#               Light DRED is requested by default for diag and requires --features diagnostics.
# -More         other settings, applied last: -More @{VICTORY_LAND_SPLIT='1'}
# -SinMenu      without what the F1 menu saved
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$SeriesS,
    [switch]$RayTracing,
    [ValidateSet('quality', 'balanced', 'performance')][string]$Fsr4K,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [hashtable]$More = @{},
    [switch]$SinMenu
)
$settings = @{
    # TEXTURE_NO_WAIT=1 hung the AMD driver after 3-6 minutes; 0 ran 39 minutes clean.
    VICTORY_TEXTURE_NO_WAIT = '0'; VICTORY_RELAY = '2'; VICTORY_WIDE_BACK = '1'; VICTORY_CARD_REHASH_RUNS = '1'
    VICTORY_JOIN_COPIES = '1'; VICTORY_INDIRECT_WINDOW = '1'; VICTORY_RELAY_COPY = '1'; VICTORY_CARD_STEPS = '2'
    VICTORY_INDIRECT_BATCH = '2'; VICTORY_MAP_THREADS = '1'; VICTORY_TITLE_PRIORITIES = '0'; VICTORY_CARD_AWAKE = '1'
    VICTORY_SHOW_AFTER = '1'; VICTORY_AMBIENT = '0.8'
    # Buffer copies of 1 MB and more on the card; pipelines noted for `victory warm`.
    VICTORY_CARD_BUFFERS_MIN_MB = '1'; VICTORY_PIPELINE_BOOK = '1'
    # The console's DSP effects are not done: their input passes through instead of silence.
    VICTORY_DSP_PASS = '1'
    # Keyboard and mouse in the GTA V way (F2 or ` for mouse-look).
    VICTORY_KBM_GTA = '1'
    # Less PC memory for command lists.
    VICTORY_PRELUDE_POOL = '1'; VICTORY_ALLOCATOR_TRIM = '1'; VICTORY_LIST_LAZY_FRESH = '1'
    # Renderer patches: without them faces come out black.
    VICTORY_PORT_CONSTANTS = '1'; VICTORY_PORT_DESCRIPTORS = '1'; VICTORY_PORT_CBV = '1'
    VICTORY_PORT_GUARD = '1'; VICTORY_PORT_JOURNAL = '1'
}
if ($Build -eq 'diag') { $settings.VICTORY_D3D12_DRED = 'light' }
if ($Safe) {
    $settings.VICTORY_UNDER_WIDE = '0'; $settings.VICTORY_LAND_ECHO = '0'
} else {
    $settings.VICTORY_THIN = '1'; $settings.VICTORY_JOIN_PARTS = '8'; $settings.VICTORY_UPLOAD_AHEAD = '1'
}
if ($RayTracing) {
    $settings.VICTORY_BVH_BUILDER = '1'; $settings.VICTORY_TEXTURE_MAX = '0'
    $settings.VICTORY_BVH_FAULTS = '1024'; $settings.VICTORY_BVH_FAULTS_ALL = '1048576'
}
if ($Fsr4K) { $settings.VICTORY_FSR_4K = $Fsr4K.ToLowerInvariant() }

# What the F1 menu saved goes over the above; -SeriesS, -Fsr4K and -More go over it.
$menu = Join-Path $env:LOCALAPPDATA 'victory\ajustes.txt'
$settings.VICTORY_MENU_FILE = $menu
if (-not $SinMenu -and (Test-Path $menu)) {
    foreach ($line in Get-Content $menu) {
        if ($line -cnotmatch '^\s*(VICTORY_[A-Z0-9_]+)\s*=\s*(.*?)\s*$') { continue }
        $k, $v = $Matches[1], $Matches[2]
        if ($k -eq 'VICTORY_MENU_CONSOLE') {
            if (-not $PSBoundParameters.ContainsKey('SeriesS') -and $v -eq 'series-s') { $SeriesS = $true }
        } elseif ($k -eq 'VICTORY_FSR_4K' -and $Fsr4K) {
            continue
        } elseif ($v) { $settings[$k] = $v } else { $settings.Remove($k) }
        Write-Host "F1 menu: $k=$v"
    }
}
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$victory = Join-Path $PSScriptRoot "..\target\$Build\victory.exe"
if (-not (Test-Path $victory)) { Write-Host "No $victory. Build it first (README.md)."; exit 1 }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; exit 1 }
# (Other settings left over in this window go; where your files are stays.)
$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR', 'VICTORY_FIDELITYFX_DIR'
$inherited = @(Get-ChildItem Env:VICTORY_* | Where-Object { $_.Name -notin $paths })
foreach ($entry in $inherited) { Remove-Item "Env:$($entry.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
$discarded = $inherited | Where-Object {
    $_.Name -notin $More.Keys -and -not $_.Value.Equals([Environment]::GetEnvironmentVariable($_.Name))
} | Sort-Object Name
if ($discarded) {
    Write-Host "Discarded inherited values for $($discarded.Name -join ', '). Use -More to pass them explicitly."
}
$Exe = (Resolve-Path $Exe).Path
Push-Location (Join-Path $PSScriptRoot '..')   # victory.toml is looked for here
$console = if ($SeriesS) { 'series-s' } else { 'series-x' }
try { & $victory run $Exe --execute --console $console } finally { Pop-Location }
