# Windows Sandbox Testing (`local-skydive.wsb`)

Run autonomous `--execute` tests inside a disposable Windows 11 Pro VM before ever letting the agent click autonomously on your main desktop.

## What Is Isolated
- Maps **only** `d:\Documents\Projects\MySystem\local-skydive` as **Read-Only** (`C:\Users\WDAGUtilityAccount\Desktop\local-skydive`).
- Zero access to your host user profile, browser logins, Documents, or `.ssh`.
- Audio input, clipboard redirection, and printer redirection are **disabled** (`ProtectedClient` enabled).
- RAM capped at `4096 MB` to leave headroom on a 16 GB host.

> **Secret Hygiene Note:** If a real `.env` file exists inside `d:\Documents\Projects\MySystem\local-skydive`, Windows Sandbox can read it through the mapped folder. Use a restricted/free test API key (or move `.env` out before launching) when testing untrusted tasks.

## 1. Enable Windows Sandbox (One-Time, Elevated PowerShell)
Your machine is **Windows 11 Pro** with hardware virtualization enabled, so Sandbox is supported — just turn the feature on and reboot:

```powershell
Enable-WindowsOptionalFeature -Online -FeatureName "Containers-DisposableClientVM" -All
```
Reboot when prompted.

## 2. Launch the Sandbox
Double-click [local-skydive.wsb](local-skydive.wsb) in File Explorer (or run `WindowsSandbox.exe d:\Documents\Projects\MySystem\local-skydive\sandbox\local-skydive.wsb`).

## 3. Run Safely Inside the Sandbox
Because the mapped folder is **read-only** (and host `.venv` paths point to your host user folder), copy the source into a writable temp folder inside the VM and create a quick VM-local venv:

```powershell
Copy-Item -Recurse "C:\Users\WDAGUtilityAccount\Desktop\local-skydive" C:\Work\local-skydive -Exclude .venv,logs
Set-Location C:\Work\local-skydive

# Install Python 3.11 + deps inside the disposable Sandbox (everything resets when closed)
winget install -e --id Python.Python.3.11 --silent
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# Verify display, UI tree, overlay, then test dry-run / guide / execute
.\.venv\Scripts\python.exe main.py --info
.\.venv\Scripts\python.exe main.py --test-overlay --seconds 5
.\.venv\Scripts\python.exe main.py --task "Open Notepad and type hello" --guide
.\.venv\Scripts\python.exe main.py --task "Open Notepad and type hello" --execute --max-steps 5
```

For strictly offline testing (no API traffic), change `<Networking>Enable</Networking>` to `<Networking>Disable</Networking>` in `local-skydive.wsb`.
