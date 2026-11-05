# Digital Twin Demo

`digital-twin-demo` opens the current Digital Twin deliverables on the shared team card with one command: the Solar System Observatory on Demo Day, the JWST and Roman digital twins, the VERITAS H inspector, and JWST or Roman side by side across every published rebuild. It resolves the current published version of each asset at launch, sizes its GPU slices from a measured ladder, uses the shared caches so a session opens warm, and ends cleanly when you press Ctrl-C. This guide shows every way to launch it, from inside the workstation and from a macOS, Linux, or Windows laptop.

## Contents

- [1. What It Opens](#1-what-it-opens)
- [2. One-Time Setup](#2-one-time-setup)
- [3. Pick Your Channel](#3-pick-your-channel)
- [4. From a Laptop Over SSH](#4-from-a-laptop-over-ssh)
- [5. From a Browser Only](#5-from-a-browser-only)
- [6. From VS Code or Cursor](#6-from-vs-code-or-cursor)
- [7. From the Remote Desktop](#7-from-the-remote-desktop)
- [8. At the Workstation Console](#8-at-the-workstation-console)
- [9. Connect the Viewer](#9-connect-the-viewer)
- [10. During the Demo](#10-during-the-demo)
- [11. End the Demo](#11-end-the-demo)
- [12. Commands and Options](#12-commands-and-options)
- [13. Logs and Records](#13-logs-and-records)
- [14. Troubleshooting](#14-troubleshooting)

## 1. What It Opens

Run `digital-twin-demo` with no argument for a numbered menu, or name the option to skip it.

| Option | What opens |
| --- | --- |
| `observatory` | Solar System Observatory on Demo Day with JWST, Roman and VERITAS H on the map |
| `jwst` | the current published JWST inspection scene |
| `roman` | the current published Roman inspection scene |
| `veritas` | the current published inspector microsat, lit by the JWST scene's environment |
| `jwst-compare` | the NASA JWST model beside every published rebuild in one viewport |
| `roman-compare` | the NASA Roman model beside every published rebuild in one viewport |

The preflight prints the exact version it resolved for each option from `/data/shared/assets`, so the demo always shows what is published now and never a retired version.

Every option runs as a Slurm job on the shared team card with its own slices, so it counts toward your 6-slice member ceiling alongside any JupyterHub server or other job you hold. The launcher prints the slices it chose, the VRAM they buy, and who else is on the card before it asks the scheduler.

## 2. One-Time Setup

- **Tailscale:** install it and sign in with the account the admin invited to the tailnet. Everything below goes over Tailscale; nothing is reachable from the public internet.
- **Workstation account:** your username, the SSH private key the admin gave you in `~/.ssh/` (Windows: `C:\Users\<you>\.ssh\`), and your workstation password for JupyterHub and the remote desktop (student README section 2; reset it yourself with `sudo jwst-passwd`).
- **WebRTC Streaming Client 2.0:** every channel except a native window at the workstation console shows the demo through the Isaac Sim WebRTC Streaming Client. Install it on the laptop you present from, as below.
- **Caches:** the admin warms every account's caches ahead of Demo Day, so your first launch opens warm. `digital-twin-demo --prepare` warms them again for your own account at any time and is safe to repeat.

### 2.1 Install the Client on macOS

Download the build for your Mac from the workstation (Apple silicon is `aarch64`, Intel is `x86_64`), then open the `.dmg` and drag the app to Applications:

```bash
# Apple silicon
scp -i ~/.ssh/<your-key> <username>@jwst-ws:/data/shared/tools/isaacsim-webrtc-streaming-client-2.0.0-macos-aarch64.dmg ~/Downloads/
# Intel
scp -i ~/.ssh/<your-key> <username>@jwst-ws:/data/shared/tools/isaacsim-webrtc-streaming-client-2.0.0-macos-x86_64.dmg ~/Downloads/
open ~/Downloads/isaacsim-webrtc-streaming-client-2.0.0-macos-*.dmg
```

If macOS refuses to open the app the first time, Control-click it in Applications and choose Open.

### 2.2 Install the Client on Linux

Ubuntu and Debian install the `.deb`; it lands in the application menu and as the command `isaacsim-webrtc-streaming-client`:

```bash
scp -i ~/.ssh/<your-key> <username>@jwst-ws:/data/shared/tools/isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb ~/Downloads/
sudo apt install ~/Downloads/isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb
isaacsim-webrtc-streaming-client
```

Other distributions take the Linux build from the NVIDIA download page: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html

### 2.3 Install the Client on Windows

In PowerShell, copy the installer down and run it:

```powershell
scp -i $env:USERPROFILE\.ssh\<your-key> <username>@jwst-ws:/data/shared/tools/isaacsim-webrtc-streaming-client-2.0.0-windows-x86_64.exe $env:USERPROFILE\Downloads\
& "$env:USERPROFILE\Downloads\isaacsim-webrtc-streaming-client-2.0.0-windows-x86_64.exe"
```

The same installers for every OS are on the NVIDIA download page above. No SSH client yet? Download from that page instead and use the browser channel in section 5.

## 3. Pick Your Channel

All channels run the same command and produce the same session; they differ only in where you type and where the picture appears.

- **Laptop with an SSH client (macOS Terminal, Linux terminal, Windows PowerShell):** section 4, picture in the WebRTC client on the laptop.
- **Laptop with only a browser:** section 5, a JupyterHub terminal, picture in the WebRTC client on the laptop.
- **VS Code or Cursor on the laptop:** section 6, the editor's integrated terminal, picture in the WebRTC client on the laptop.
- **Remote desktop on the laptop:** section 7, the Digital Twin Demo icon on your workstation desktop, picture in the viewer inside that desktop or in the client on the laptop.
- **Sitting at the workstation:** section 8, the icon or a terminal, picture in a native window on the console when the card can present there.

For a screen-shared presentation, the WebRTC client on your own laptop gives the smoothest frames: the remote desktop encodes the picture twice (WebRTC into the desktop, then RDP to the laptop).

## 4. From a Laptop Over SSH

### 4.1 macOS

1. Connect Tailscale from its menu-bar icon.
2. Open Terminal and log in:

   ```bash
   ssh -i ~/.ssh/<your-key> <username>@jwst-ws
   ```

3. Start the demo and choose an option from the menu, or name it directly:

   ```bash
   digital-twin-demo
   digital-twin-demo observatory
   ```

4. Watch the preflight and launch steps. When the **Where to look** block appears, connect the WebRTC client exactly as section 9 describes.
5. Present. Leave the terminal open; it shows live FPS, session VRAM, and the console error count.
6. Press Ctrl-C in the terminal, confirm, and only then close the client (section 11).

### 4.2 Linux

1. Bring Tailscale up (`tailscale up`, or its tray icon).
2. Open a terminal and log in:

   ```bash
   ssh -i ~/.ssh/<your-key> <username>@jwst-ws
   ```

3. Run `digital-twin-demo` and choose an option, or name it, for example `digital-twin-demo jwst-compare`.
4. When **Where to look** appears, start `isaacsim-webrtc-streaming-client` and connect as section 9 describes.
5. End with Ctrl-C in the terminal before closing the client.

### 4.3 Windows

1. Connect Tailscale from its tray icon.
2. Open PowerShell or Windows Terminal and log in with the built-in OpenSSH client:

   ```powershell
   ssh -i $env:USERPROFILE\.ssh\<your-key> <username>@jwst-ws
   ```

3. Run `digital-twin-demo` and choose an option, or name it, for example `digital-twin-demo roman`.
4. When **Where to look** appears, open the Isaac Sim WebRTC Streaming Client and connect as section 9 describes. Type the numeric Server address it prints, never the name `jwst-ws`: the client's own resolver on Windows does not see Tailscale names, and a name connects to a black window.
5. End with Ctrl-C in PowerShell before closing the client.

With the `Host jwst-ws` block from student README section 6.1 in your SSH config, `ssh jwst-ws` alone is enough on every OS.

## 5. From a Browser Only

No SSH client is needed; you still need Tailscale and the WebRTC client (section 2).

1. Open http://jwst-ws:8000 in the browser. If the short name fails in a browser tab, use the full name http://jwst-ws.tail95855c.ts.net:8000.
2. Log in with your workstation username and password.
3. Pick the **CPU-only** profile on the spawn form: this server is only the terminal you launch from, and the demo asks the scheduler for its own GPU slices. A GPU profile would hold slices that count against the same 6-slice ceiling as the demo.
4. Choose New > Terminal.
5. Run `digital-twin-demo` and choose an option, or name it.
6. When **Where to look** appears, connect the WebRTC client on your laptop as section 9 describes.
7. End with Ctrl-C in the browser terminal before closing the client, then Stop My Server or Log out to release the JupyterHub job.

Launch from a terminal, not from a notebook cell: the launcher stays in the foreground for the whole session and ends it on Ctrl-C, which a cell cannot deliver. Temu Colab notebooks have no terminal, so use JupyterHub for this channel.

## 6. From VS Code or Cursor

The integrated terminal of a Remote-SSH window is a workstation shell, so the demo runs there exactly as in section 4.

1. Connect Tailscale.
2. Add the `Host jwst-ws` and `Host jwst-ws-code` blocks from student README section 6.1 to your laptop's SSH config once (`~/.ssh/config`, or `C:\Users\<you>\.ssh\config` on Windows).
3. Command Palette > Remote-SSH: Connect to Host, then pick `jwst-ws`. Use `jwst-ws-code` instead if you already work inside an editor job; the demo starts its own job from either host.
4. Open a terminal (Terminal > New Terminal, or Ctrl+backtick; Control+backtick on macOS).
5. Run `digital-twin-demo` and choose an option, or name it.
6. When **Where to look** appears, connect the WebRTC client on your laptop as section 9 describes. No port forwarding is involved: the client reaches the workstation over Tailscale directly.
7. End with Ctrl-C in the editor terminal before closing the client.

A running demo is a Slurm job on your account, so a Remote-SSH window on `jwst-ws` is not treated as leftover host use while it runs.

## 7. From the Remote Desktop

The xrdp desktop is your own GNOME session on the workstation, with the **Digital Twin Demo** icon on its desktop and in the application menu.

1. Connect Tailscale.
2. Open the remote desktop to `100.99.81.84`:
   - **Windows:** Remote Desktop Connection (built in), Computer = `100.99.81.84`.
   - **macOS:** the free Windows App from the App Store, Add PC = `100.99.81.84`.
   - **Linux:** Remmina with its RDP plugin, or `xfreerdp /v:100.99.81.84 /u:<username>`.
3. Log in with your workstation username and password, and accept the self-signed certificate once.
4. Double-click **Digital Twin Demo** (GNOME asks Allow Launching the first time; accept once). A terminal opens with the menu. A terminal running `digital-twin-demo` does the same.
5. Choose an option. The desktop renders on CPU, so the demo streams; when **Where to look** appears, double-click **Isaac Sim Stream Viewer** (or run `jwst-gui viewer`) and connect it to Server `127.0.0.1` with the printed ports. For smoother frames, connect the client on your laptop to the numeric Server address instead, as section 9 describes.
6. End with Ctrl-C in the demo terminal before closing the viewer. The icon's terminal stays open after the session ends so you can read the session record; close it when done.

## 8. At the Workstation Console

At the workstation's own monitors, double-click **Digital Twin Demo** or run `digital-twin-demo` in a terminal. When the shared team card can present on that display, the demo opens as a native window on it; otherwise it streams, and the **Where to look** block names the viewer to connect. Add `--native` to insist on a window (it stops with the reason when the card cannot present) or `--stream` to stream anyway.

## 9. Connect the Viewer

When the session is ready the launcher prints a block like this:

```text
== Where to look
     Open the Isaac Sim WebRTC Streaming Client 2.0 and enter exactly:
     Server                 100.99.81.84
     Signal port            <signal port>
     Stream port            <stream port>
     Resolution             1920 x 1080 in the client's Resolution menu (it sets the streamed window's size)
       On a workstation desktop instead: jwst-gui viewer, Server 127.0.0.1, same ports.
```

1. Open the Isaac Sim WebRTC Streaming Client.
2. Enter Server, Signal port, and Stream port exactly as printed. Every session gets its own port pair, so read them from your own terminal each time.
3. Set the Resolution menu to the printed size; it sets the streamed window's size and keeps the layout tuned for screen sharing.
4. Click Connect. Connect only after **Where to look** appears; before that the application is still loading.

## 10. During the Demo

- **Observatory:** it opens on Demo Day with JWST, Roman and VERITAS H on the map and VERITAS H already live at the Roman station. Every Director control is ready from the first frame, with no need to press Play or move time forward. A control that needs an earlier step performs that step itself and logs a one-line note in the activity panel.
- **Scenes:** the JWST, Roman, VERITAS H and side-by-side options open framed for presentation with the performance HUD on.
- **Terminal:** it keeps a live status line (FPS, session VRAM against the slices' budget, console errors). Leave it open for the whole session.
- **Connection drops:** if your terminal closes or the network drops, the session keeps running so a live demo is not lost. Reconnect the client with the same ports, and end it later from any shell with `digital-twin-demo --stop`.

## 11. End the Demo

1. Press Ctrl-C in the terminal that launched it and answer Y.
2. Wait for the **Session record** block: the application drains, the job ends, and the slices return to the card.
3. Close the WebRTC client.

End from the terminal first: a client that disconnects from a live stream makes Isaac Sim's WebRTC plugin log errors. Lost the terminal? From any workstation shell:

```bash
digital-twin-demo --status    # your demo sessions and their jobs
digital-twin-demo --stop      # end them and free the slices
```

## 12. Commands and Options

```bash
digital-twin-demo                   # menu
digital-twin-demo observatory       # or jwst, roman, veritas, jwst-compare, roman-compare
digital-twin-demo jwst --stream     # stream even where a native window is possible
digital-twin-demo jwst --native     # require a native window on this display
digital-twin-demo --check           # preflight only: scheduler, versions, card, display
digital-twin-demo roman --dry-run   # resolve, compose and size, then print what would run
digital-twin-demo --status          # your demo sessions
digital-twin-demo --stop            # end your demo sessions
digital-twin-demo --prepare         # warm your caches ahead of a demo
digital-twin-demo --knobs           # every tunable with its value and default
digital-twin-demo --help            # the full list
```

`--yes` answers every question with its default and `--plain` drops colour, for scripted or recorded runs.

## 13. Logs and Records

Every session writes to `/data/shared/ov-cache/logs/<username>/<timestamp>_<option>/`, printed in the terminal:

- **`launcher.log`:** everything the terminal showed.
- **`kit.log`:** the application's own log, which the launcher reads for console errors and frame rate.
- **`session.json`:** the record: resolved versions, slices, job id, transport, readiness, outcome, scheduler state, and console error count.

## 14. Troubleshooting

- **`jwst-ws` does not resolve:** Tailscale is off, or your login is not in the tailnet yet. Connect Tailscale; ask the admin if it persists.
- **The client stays black:** use the numeric Server address the launcher printed, not a name; check that both ports match this session's block; connect only after **Where to look**.
- **The launcher waits for slices:** the card is busy. It prints who holds what and either uses a smaller measured slice count down to its floor or waits for the scheduler; `jwst-gui status` shows the card's live budget.
- **"already running" warning:** you hold another demo session; a new one takes its own slices beside it. End the old one with `digital-twin-demo --stop`.
- **"no option given and no terminal to ask":** the command ran without a terminal; name the option, for example `digital-twin-demo observatory --yes`.
- **Anything else:** run `jwst-gui doctor` for one PASS or ERROR line per dependency, and keep the session folder from section 13 when you report it.
