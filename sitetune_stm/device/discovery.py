from __future__ import annotations

from ipaddress import ip_address
import os
import re
import subprocess

import psutil

from sitetune_stm.domain.values import integer_at_least


def _loopback_endpoint(endpoint: str) -> tuple[str, int] | None:
    address, separator, port_text = endpoint.rpartition(":")
    if not separator or not port_text.isdecimal():
        return None
    if address.startswith("[") and address.endswith("]"):
        address = address[1:-1]
    try:
        parsed_address = ip_address(address)
        port = int(port_text)
    except ValueError:
        return None
    mapped_address = getattr(parsed_address, "ipv4_mapped", None)
    if mapped_address is not None:
        parsed_address = mapped_address
    if not parsed_address.is_loopback:
        return None
    return (str(parsed_address), port) if 1 <= port <= 65535 else None


def parse_local_connection_owners(
    output: str, port: int, *, current_pid: int | None = None,
    target_host: str | None = None,
) -> tuple[int, ...]:
    """Read client PIDs from a Windows netstat snapshot without probing a port."""
    try:
        port = integer_at_least(port, "TCP port", 1)
    except ValueError:
        return ()
    if port > 65535 or not isinstance(output, str):
        return ()
    target_address = None
    if target_host is not None:
        try:
            parsed_target = ip_address(target_host)
        except ValueError:
            return ()
        parsed_target = getattr(parsed_target, "ipv4_mapped", None) or parsed_target
        if not parsed_target.is_loopback:
            return ()
        target_address = str(parsed_target)
    current_pid = os.getpid() if current_pid is None else current_pid
    owners: set[int] = set()
    for line in output.splitlines():
        fields = line.split()
        if (len(fields) != 5 or fields[0].upper() != "TCP"
                or fields[3].upper() != "ESTABLISHED"):
            continue
        local_endpoint = _loopback_endpoint(fields[1])
        remote_endpoint = _loopback_endpoint(fields[2])
        if (local_endpoint is None or remote_endpoint is None
                or remote_endpoint[1] != port
                or (target_address is not None and remote_endpoint[0] != target_address)):
            continue
        if not fields[4].isdecimal():
            continue
        try:
            pid = int(fields[4])
        except ValueError:
            continue
        if pid > 0 and pid != current_pid:
            owners.add(pid)
    return tuple(sorted(owners))


def local_connection_owners(host: str, port: int) -> tuple[int, ...]:
    """Find other local clients using a loopback endpoint; never connect or stop."""
    if (os.name != "nt" or not isinstance(host, str)
            or host.strip().lower() not in {"127.0.0.1", "localhost", "::1"}):
        return ()
    try:
        port = integer_at_least(port, "TCP port", 1)
    except ValueError:
        return ()
    if port > 65535:
        return ()
    executable = os.path.join(
        os.environ.get("SystemRoot", r"C:\Windows"), "System32", "netstat.exe",
    )
    try:
        result = subprocess.run(
            [executable, "-ano", "-p", "TCP"],
            capture_output=True, text=True, errors="replace", timeout=2, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    if result.returncode != 0:
        return ()
    # The transport uses AF_INET and normalizes ::1 to 127.0.0.1.
    return parse_local_connection_owners(result.stdout, port, target_host="127.0.0.1")


def ni_service_locator_state() -> str | None:
    """Read the local Windows service state; never start or reconfigure it."""
    if os.name != "nt":
        return None
    executable = os.path.join(
        os.environ.get("SystemRoot", r"C:\Windows"), "System32", "sc.exe",
    )
    try:
        result = subprocess.run(
            [executable, "query", "NiSvcLoc"],
            capture_output=True, text=True, errors="replace", timeout=2, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    match = re.search(
        r"\b[1-7]\s+(STOPPED|START_PENDING|STOP_PENDING|RUNNING|"
        r"CONTINUE_PENDING|PAUSE_PENDING|PAUSED)\b", result.stdout,
    )
    return match.group(1) if match else None


def local_simulator_owns_port(host: str, port: int) -> bool:
    """Reject a known simulator listener before opening the configured local port."""
    if os.name != "nt" or host.lower() not in {"127.0.0.1", "localhost", "::1"}:
        return False
    # Only inspect listeners if the simulator process is present.
    try:
        pids = {process.pid for process in psutil.process_iter(["name"])
                if (process.info["name"] or "").casefold() == "nanonis stm simulator.exe"}
        return bool(pids) and any(
            connection.pid in pids and connection.status == psutil.CONN_LISTEN
            and connection.laddr.ip in {"127.0.0.1", "0.0.0.0"} and connection.laddr.port == port
            for connection in psutil.net_connections(kind="tcp4")
        )
    except (OSError, psutil.Error):
        return False
