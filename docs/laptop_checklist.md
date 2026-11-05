# Laptop checklist: verify your access in 5 minutes

Run these once from your own laptop on Tailscale. Every step should succeed;
if one fails, send the admin the step number and the exact error text.

1. Tailscale is up and the workstation resolves:

```bash
tailscale ip -4 jwst-ws        # prints the workstation IP (100.99.81.84)
```

2. SSH with your key:

```bash
ssh <you>@jwst-ws 'id -nG'     # prints your groups, includes jwst
```

2b. Everything on the workstation side in one shot:

```bash
ssh <you>@jwst-ws 'jwst-gui doctor'   # one PASS/ERROR line per dependency
```

If doctor prints all PASS, any remaining problem is on your laptop
(Tailscale, the streaming client install, or typing the wrong IP/ports).

3. JupyterHub in the browser: http://jwst-ws:8000 (login = username + your
   JupyterHub password).

4. Remote desktop (RDP over Tailscale):
   - Windows: Remote Desktop Connection (built in), Computer = 100.99.81.84
   - macOS: the free Windows App (App Store); Linux: Remmina or xfreerdp
   - Log in with your username + JupyterHub password and accept the
     certificate warning once. Closing the window only disconnects; your
     session keeps running until you log out.

5. Streamed GUI end-to-end (needs a free GPU):
   - On the workstation (SSH, JupyterHub terminal, or remote desktop
     terminal): `jwst-gui isaac`
   - The launcher prints the connect block (Server IP + Signal/Stream ports)
     and a `READY - connect the viewer now` line when the app is up; full kit
     logs go to `/data/scratch/<you>/logs/`, not your terminal.
   - In the Isaac Sim WebRTC Streaming Client 2.0 on your laptop, fill the
     three fields exactly as printed (IP, not `jwst-ws`) and Connect. You
     should see the viewport.
   - File > Open > `/data/shared/assets/nasa-jwst-model-a.usdc` - the NASA
     JWST model loads from the local asset store.
   - File > Exit when done (frees the GPU).

Client 2.0 downloads for every OS: on the box at
`/data/shared/tools/`, or
https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html
