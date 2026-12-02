"""System information and control.

Volume, brightness, power, Wi-Fi, Bluetooth, and general system queries.
All implemented through standard Windows commands and PowerShell, so no
extra dependencies are needed.
"""

from __future__ import annotations

import logging
import subprocess
from typing import Any, Final

from lara.core.protocols import ToolResult
from lara.tools.registry import Tool

logger = logging.getLogger(__name__)

TIMEOUT: Final = 8


def _ps(script: str) -> str:
    """Run a PowerShell snippet and return its output."""
    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=TIMEOUT,
    )
    return (result.stdout or "").strip()


def _run_system_control(arguments: dict[str, Any]) -> ToolResult:
    """Execute various system control actions."""
    action = str(arguments.get("action", "")).strip().lower()
    value = str(arguments.get("value", "")).strip()

    try:
        if action == "volume_set":
            level = max(0, min(100, int(value))) if value else 50
            script = (
                f"$vol = (New-Object -ComObject WScript.Shell); "
                f"1..50 | ForEach-Object {{ $vol.SendKeys([char]174) }}; "
                f"1..{level // 2} | ForEach-Object {{ $vol.SendKeys([char]175) }}"
            )
            _ps(script)
            return ToolResult(f"Volume set to approximately {level}%.")

        if action == "volume_mute":
            _ps("(New-Object -ComObject WScript.Shell).SendKeys([char]173)")
            return ToolResult("Toggled mute.")

        if action == "brightness":
            level = max(0, min(100, int(value))) if value else 50
            _ps(
                f"(Get-WmiObject -Namespace root/WMI -Class "
                f"WmiMonitorBrightnessMethods).WmiSetBrightness(1,{level})"
            )
            return ToolResult(f"Brightness set to {level}%.")

        if action == "lock":
            subprocess.run(["rundll32", "user32.dll,LockWorkStation"], timeout=TIMEOUT)
            return ToolResult("Computer locked.")

        if action == "sleep":
            _ps("Add-Type -Assembly System.Windows.Forms; "
                "[System.Windows.Forms.Application]::SetSuspendState('Suspend',$false,$false)")
            return ToolResult("Computer going to sleep.")

        if action == "shutdown":
            subprocess.run(["shutdown", "/s", "/t", "30"], timeout=TIMEOUT)
            return ToolResult("Computer will shut down in 30 seconds. Run 'shutdown /a' to cancel.")

        if action == "restart":
            subprocess.run(["shutdown", "/r", "/t", "30"], timeout=TIMEOUT)
            return ToolResult("Computer will restart in 30 seconds. Run 'shutdown /a' to cancel.")

        if action == "cancel_shutdown":
            subprocess.run(["shutdown", "/a"], timeout=TIMEOUT)
            return ToolResult("Shutdown cancelled.")

        if action == "wifi_on":
            _ps("netsh interface set interface 'Wi-Fi' enable")
            return ToolResult("Wi-Fi enabled.")

        if action == "wifi_off":
            _ps("netsh interface set interface 'Wi-Fi' disable")
            return ToolResult("Wi-Fi disabled.")

        if action == "bluetooth_on":
            _ps(
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "$radio = [Windows.Devices.Radios.Radio,Windows.System.Devices,ContentType=WindowsRuntime]::GetRadiosAsync().GetResults() | "
                "Where-Object { $_.Kind -eq 'Bluetooth' }; "
                "if ($radio) { $radio.SetStateAsync('On') }"
            )
            return ToolResult("Bluetooth enabled.")

        if action == "bluetooth_off":
            _ps(
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "$radio = [Windows.Devices.Radios.Radio,Windows.System.Devices,ContentType=WindowsRuntime]::GetRadiosAsync().GetResults() | "
                "Where-Object { $_.Kind -eq 'Bluetooth' }; "
                "if ($radio) { $radio.SetStateAsync('Off') }"
            )
            return ToolResult("Bluetooth disabled.")

        if action == "screenshot_to_file":
            import time
            filename = value or f"screenshot_{int(time.time())}.png"
            path = f"%USERPROFILE%\\Desktop\\{filename}"
            _ps(
                f"Add-Type -AssemblyName System.Windows.Forms; "
                f"$screen = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds; "
                f"$bitmap = New-Object System.Drawing.Bitmap($screen.Width, $screen.Height); "
                f"$g = [System.Drawing.Graphics]::FromImage($bitmap); "
                f"$g.CopyFromScreen($screen.Location, [System.Drawing.Point]::Empty, $screen.Size); "
                f"$bitmap.Save('{path}')"
            )
            return ToolResult(f"Screenshot saved to Desktop as {filename}.")

        if action == "system_info":
            info = _ps(
                "$os = Get-CimInstance Win32_OperatingSystem; "
                "$cpu = Get-CimInstance Win32_Processor; "
                "$mem = [math]::Round($os.TotalVisibleMemorySize/1MB,1); "
                "$free = [math]::Round($os.FreePhysicalMemory/1MB,1); "
                "$bat = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue; "
                "$batStr = if($bat){\"$($bat.EstimatedChargeRemaining)%\"}else{'No battery'}; "
                "\"OS: $($os.Caption) | CPU: $($cpu.Name) | "
                "RAM: ${free}GB free of ${mem}GB | Battery: $batStr\""
            )
            return ToolResult(info or "Could not retrieve system information.")

        if action == "disk_space":
            info = _ps(
                "Get-PSDrive -PSProvider FileSystem | "
                "Select-Object Name, "
                "@{N='Used(GB)';E={[math]::Round($_.Used/1GB,1)}}, "
                "@{N='Free(GB)';E={[math]::Round($_.Free/1GB,1)}} | "
                "Format-Table -AutoSize | Out-String"
            )
            return ToolResult(info or "Could not retrieve disk information.")

        if action == "running_apps":
            info = _ps(
                "Get-Process | Where-Object {$_.MainWindowTitle} | "
                "Select-Object ProcessName, MainWindowTitle, "
                "@{N='MemMB';E={[math]::Round($_.WorkingSet64/1MB,1)}} | "
                "Sort-Object MemMB -Descending | "
                "Format-Table -AutoSize | Out-String"
            )
            return ToolResult(info or "No visible applications running.")

        if action == "kill_app":
            if not value:
                return ToolResult("Specify the application name to close.")
            _ps(f"Stop-Process -Name '{value}' -Force -ErrorAction SilentlyContinue")
            return ToolResult(f"Closed {value}.")

        if action == "empty_recycle_bin":
            _ps("Clear-RecycleBin -Force -ErrorAction SilentlyContinue")
            return ToolResult("Recycle bin emptied.")

        known = (
            "volume_set, volume_mute, brightness, lock, sleep, shutdown, restart, "
            "cancel_shutdown, wifi_on, wifi_off, bluetooth_on, bluetooth_off, "
            "screenshot_to_file, system_info, disk_space, running_apps, kill_app, "
            "empty_recycle_bin"
        )
        return ToolResult(f"Unknown action {action!r}. Available: {known}")

    except subprocess.TimeoutExpired:
        return ToolResult(f"The {action} action took too long.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("System control failed: %s", action)
        return ToolResult(f"Could not perform {action}: {exc}")


def system_control_tool() -> Tool:
    return Tool(
        name="system_control",
        description=(
            "Control the computer's system settings and get system information. "
            "Actions: volume_set (value 0-100), volume_mute, brightness (value 0-100), "
            "lock, sleep, shutdown, restart, cancel_shutdown, wifi_on, wifi_off, "
            "bluetooth_on, bluetooth_off, screenshot_to_file, system_info, "
            "disk_space, running_apps, kill_app (value=app name), empty_recycle_bin. "
            "Use whenever the user asks about volume, brightness, battery, "
            "Wi-Fi, Bluetooth, system info, or wants to lock, sleep, shutdown, "
            "or restart their computer."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "The system action to perform.",
                },
                "value": {
                    "type": "string",
                    "description": "Optional value for the action (e.g. volume level).",
                },
            },
            "required": ["action"],
        },
        run=_run_system_control,
    )
