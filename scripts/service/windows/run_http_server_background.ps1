#Requires -Version 5.1
<#
.SYNOPSIS
    Wrapper script to run MCP Memory HTTP Server in background with logging and restart logic.

.DESCRIPTION
    This script is designed to be executed by Windows Task Scheduler.
    It runs the HTTP server with proper environment setup, logging, and automatic restart on failure.

.NOTES
    File Name      : run_http_server_background.ps1
    Prerequisite   : Python, uv package manager
    Location       : scripts/service/windows/
#>

# Configuration
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = (Get-Item "$ScriptDir\..\..\..").FullName

# Load shared server-config helper (reads host/port/https from .env)
. "$ScriptDir\lib\server-config.ps1"
$ServerConfig = Get-McpServerConfig -ProjectRoot $ProjectRoot
Enable-McpSelfSignedCertBypass
$McpWebExtras = Get-McpWebRequestExtraParams -HttpsEnabled $ServerConfig.HttpsEnabled

$LogDir = Join-Path $env:LOCALAPPDATA "mcp-memory\logs"
$LogFile = Join-Path $LogDir "http-server.log"
# Separate file for the Python subprocess output (stdout+stderr). The wrapper
# log ($LogFile) holds wrapper meta info only; the Python process logs land in
# $PythonLogFile so you can tail them live and they don't get lost through
# broken .NET event handlers (the previous implementation silently dropped
# all [SERVER] lines because `$script:LogFile` isn't captured in the event
# handler runspace).
$PythonLogFile = Join-Path $LogDir "http-server-python.log"
$PidFile = Join-Path $env:LOCALAPPDATA "mcp-memory\http-server.pid"
$MaxRestarts = 3
$RestartDelaySeconds = 60
# Exit code the server uses to ask for an immediate relaunch (dashboard restart/update).
# Keep in sync with SUPERVISED_RESTART_EXIT_CODE in src/mcp_memory_service/web/api/server.py.
$RestartExitCode = 75

# Ensure log directory exists
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

# Logging function
function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $LogMessage = "[$Timestamp] [$Level] $Message"
    Add-Content -Path $LogFile -Value $LogMessage

    # Keep log file under 10MB
    if ((Get-Item $LogFile -ErrorAction SilentlyContinue).Length -gt 10MB) {
        $OldLog = "$LogFile.old"
        if (Test-Path $OldLog) { Remove-Item $OldLog -Force }
        Rename-Item $LogFile $OldLog
    }
}

# Load .env file
function Load-EnvFile {
    $EnvFile = Join-Path $ProjectRoot ".env"
    if (Test-Path $EnvFile) {
        Write-Log "Loading environment from $EnvFile"
        Get-Content $EnvFile | ForEach-Object {
            if ($_ -match '^\s*([^#][^=]+)=(.*)$') {
                $Name = $matches[1].Trim()
                $Value = $matches[2].Trim().Trim('"').Trim("'")
                [Environment]::SetEnvironmentVariable($Name, $Value, "Process")
            }
        }
    } else {
        Write-Log "No .env file found at $EnvFile" "WARN"
    }
}

# Find uv executable (Task Scheduler has a minimal PATH)
function Find-Executable {
    # Common install locations for uv on Windows
    $Candidates = @(
        (Join-Path $env:USERPROFILE ".local\bin\uv.exe"),
        (Join-Path $env:LOCALAPPDATA "uv\uv.exe"),
        (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe"),
        (Join-Path $env:ProgramData "uv\uv.exe")
    )

    foreach ($Path in $Candidates) {
        if (Test-Path $Path) {
            Write-Log "Found uv at: $Path"
            return $Path
        }
    }

    # Try PATH resolution (works in interactive shells, may fail in Task Scheduler)
    $PathResolved = Get-Command uv -ErrorAction SilentlyContinue
    if ($PathResolved) {
        Write-Log "Found uv on PATH: $($PathResolved.Source)"
        return $PathResolved.Source
    }

    Write-Log "uv not found, will fall back to python directly" "WARN"
    return $null
}

# Check if server is already running
function Test-ServerRunning {
    if (Test-Path $PidFile) {
        $StoredPid = Get-Content $PidFile -ErrorAction SilentlyContinue
        if ($StoredPid) {
            $Process = Get-Process -Id $StoredPid -ErrorAction SilentlyContinue
            if ($Process -and $Process.ProcessName -like "*python*") {
                return $true
            }
        }
    }

    # Also check via HTTP health endpoint (URL derived from .env)
    try {
        $healthParams = @{
            Uri = $ServerConfig.HealthUrl
            TimeoutSec = 2
            UseBasicParsing = $true
            ErrorAction = 'SilentlyContinue'
        } + $McpWebExtras
        $Response = Invoke-WebRequest @healthParams
        if ($Response.StatusCode -eq 200) {
            return $true
        }
    } catch {
        # Server not responding
    }

    return $false
}

# Main execution
Write-Log "========== MCP Memory HTTP Server Starting =========="
Write-Log "Project Root: $ProjectRoot"
Write-Log "Log File: $LogFile"

# Check if already running
if (Test-ServerRunning) {
    Write-Log "Server is already running. Exiting." "WARN"
    exit 0
}

# Change to project directory
Set-Location $ProjectRoot
Write-Log "Working directory: $(Get-Location)"

# Load environment variables
Load-EnvFile

# Restart loop
$RestartCount = 0
while ($RestartCount -lt $MaxRestarts) {
    Write-Log "Starting HTTP server (attempt $($RestartCount + 1)/$MaxRestarts)..."

    try {
        # Resolve executable (uv or python fallback)
        $UvPath = Find-Executable
        $ExePath = $null
        $ExeArgs = $null

        if ($UvPath) {
            $ExePath = $UvPath
            # --no-sync once the venv exists: a stdio MCP server started from the same
            # .venv holds its .pyd files open, so the implicit sync of `uv run` fails
            # with "os error 5" and the server exits 2 on every attempt. A fresh
            # checkout (no .venv yet) still gets the sync. After dependency changes
            # run `uv sync` yourself.
            # @() around the if: a one-element result would otherwise unroll to a string
            $UvRunArgs = @(if (Test-Path (Join-Path $ProjectRoot ".venv")) { "run", "--no-sync" } else { "run" })
            $ExeArgs = $UvRunArgs + @("python", "scripts/server/run_http_server.py")
        } else {
            # Fallback: run python directly (same PATH issue applies)
            $PythonPath = $null

            # Try py.exe launcher first (installed in SystemRoot, reliably on PATH)
            $PyLauncher = Join-Path $env:SystemRoot "py.exe"
            if (Test-Path $PyLauncher) {
                $PythonPath = $PyLauncher
            }

            # Try common Python install locations
            if (-not $PythonPath) {
                $PythonCandidates = @(
                    (Join-Path $env:LOCALAPPDATA "Programs\Python\Python3*\python.exe"),
                    (Join-Path $env:ProgramFiles "Python3*\python.exe"),
                    "C:\Python3*\python.exe"
                )
                foreach ($Pattern in $PythonCandidates) {
                    $PyMatches = Get-Item $Pattern -ErrorAction SilentlyContinue
                    if ($PyMatches) { $PythonPath = ($PyMatches | Sort-Object DirectoryName -Descending | Select-Object -First 1).FullName; break }
                }
            }

            # Last resort: PATH resolution
            if (-not $PythonPath) {
                $PythonPath = (Get-Command python -ErrorAction SilentlyContinue).Source
            }

            if (-not $PythonPath) {
                Write-Log "Neither uv nor python found. Cannot start server." "ERROR"
                throw "No Python executable found"
            }

            $ExePath = $PythonPath
            $ExeArgs = @("scripts/server/run_http_server.py")
        }

        Write-Log "Executable: $ExePath $($ExeArgs -join ' ')"
        Write-Log "Python output will be written to: $PythonLogFile"

        # Rotate Python log unconditionally before each start so that the
        # previous attempt's output is preserved when the server crashes and
        # restarts. Start-Process overwrites the target file, so without this
        # the crash log from iteration N would be silently deleted by iteration N+1.
        if (Test-Path $PythonLogFile) {
            $OldPythonLog = "$PythonLogFile.old"
            if (Test-Path $OldPythonLog) { Remove-Item $OldPythonLog -Force }
            Rename-Item $PythonLogFile $OldPythonLog
        }

        # Separate file for stderr — Start-Process can't merge streams
        $PythonErrFile = "$PythonLogFile.err"

        # Start-Process is the PowerShell-idiomatic way to redirect output to a
        # file. It avoids the .NET event handler runspace bug where
        # `$script:LogFile` was not captured, which silently dropped every
        # line of server output in the previous implementation.
        #
        # MCP_WRAPPER_SUPERVISED tells the server it runs under this wrapper, so a
        # dashboard restart exits with $RestartExitCode and the loop below
        # relaunches it instead of a replacement nobody supervises. It is set only
        # around Start-Process (the child copies its environment at creation) and
        # removed again, so it cannot outlive this script in a console that ran
        # it in-process and then starts a server by hand.
        $env:MCP_WRAPPER_SUPERVISED = "1"
        try {
            $Process = Start-Process -FilePath $ExePath `
                -ArgumentList $ExeArgs `
                -WorkingDirectory $ProjectRoot `
                -NoNewWindow `
                -PassThru `
                -RedirectStandardOutput $PythonLogFile `
                -RedirectStandardError $PythonErrFile
        } finally {
            Remove-Item Env:\MCP_WRAPPER_SUPERVISED -ErrorAction SilentlyContinue
        }

        # Windows PowerShell 5.1 leaves ExitCode $null for a -PassThru process
        # unless its Handle was read while it was running. Touch it right away.
        $null = $Process.Handle

        # Save PID
        Set-Content -Path $PidFile -Value $Process.Id
        Write-Log "Server started with PID $($Process.Id)"

        # Wait for process to exit
        $Process.WaitForExit()
        $ExitCode = $Process.ExitCode

        # If stderr file has content, append it to the python log with a marker
        # so errors surface in a single place.
        if ((Test-Path $PythonErrFile) -and (Get-Item $PythonErrFile).Length -gt 0) {
            Add-Content -Path $PythonLogFile -Value ""
            Add-Content -Path $PythonLogFile -Value "===== STDERR ====="
            Get-Content $PythonErrFile | Add-Content -Path $PythonLogFile
            Remove-Item $PythonErrFile -Force -ErrorAction SilentlyContinue
        }

        Write-Log "Server exited with code $ExitCode" $(if (($ExitCode -eq 0) -or ($ExitCode -eq $RestartExitCode)) { "INFO" } else { "ERROR" })

        # Clean up PID file
        if (Test-Path $PidFile) {
            Remove-Item $PidFile -Force
        }

        # If clean exit (0), don't restart
        if ($ExitCode -eq 0) {
            Write-Log "Server stopped gracefully. Not restarting."
            break
        }

        # Restart requested by the server: relaunch now. This is not a crash, so
        # it neither uses up a restart attempt nor waits $RestartDelaySeconds.
        if ($ExitCode -eq $RestartExitCode) {
            Write-Log "Server requested a restart (exit code $RestartExitCode). Restarting immediately."
            continue
        }

    } catch {
        Write-Log "Error starting server: $_" "ERROR"
    }

    $RestartCount++

    if ($RestartCount -lt $MaxRestarts) {
        Write-Log "Waiting $RestartDelaySeconds seconds before restart..."
        Start-Sleep -Seconds $RestartDelaySeconds
    }
}

if ($RestartCount -ge $MaxRestarts) {
    Write-Log "Max restart attempts ($MaxRestarts) reached. Giving up." "ERROR"
}

Write-Log "========== MCP Memory HTTP Server Stopped =========="
