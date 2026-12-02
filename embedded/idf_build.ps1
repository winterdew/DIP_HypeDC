# Build (and optionally flash) an ESP-IDF project from this repo.
# ESP-IDF cannot build in a path with spaces, so the project is mirrored to a space-free folder first.
#
#   . C:\Espressif\tools\Microsoft.v6.1.1.PowerShell_profile.ps1     (activate ESP-IDF once per shell)
#   .\idf_build.ps1 ccsds                 # build embedded\ccsds
#   .\idf_build.ps1 ccsds -Flash COM11    # build and flash
param(
    [Parameter(Mandatory = $true)][string]$Project,
    [string]$Flash = "",
    [string]$BuildRoot = "$env:TEMP\idf_build"
)
$src = Join-Path $PSScriptRoot $Project
$dst = Join-Path $BuildRoot $Project
New-Item -ItemType Directory -Force $dst | Out-Null
# mirror sources, keep the build folder and sdkconfig in the destination
robocopy $src $dst /MIR /XD build managed_components host_test tools /XF sdkconfig /NFL /NDL /NJH /NJS /NP | Out-Null
Push-Location $dst
try {
    idf.py build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if ($Flash) {
        Push-Location build      # paths inside flash_args are relative to the build folder
        try { python -m esptool --chip esp32s3 -p $Flash -b 921600 write-flash "@flash_args" } finally { Pop-Location }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}
