"""One-step and open-loop replay of truth1462 PhysX steps through oa.plant.RigidPlant."""
import json, sys, itertools
import numpy as np
from oa.plant import RigidPlant, rotation

path = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
rows = []
for i, line in enumerate(open(path)):
    if i >= n: break
    rows.append(json.loads(line))
reset = dict(t_s=0., actual_position_m=[4.211832523345947,-16.239835739135742,13.25127124786377],
             actual_quaternion_wxyz=[0.9831075072288513,-0.14190268516540527,-0.013498048298060894,0.1148092970252037],
             velocity_m_s=[0,0,0], omega_world_rad_s=[0,0,0])
bodies = [reset] + [r['body'] for r in rows]

def set_state(pl, b):
    pl.q = np.asarray(b['actual_quaternion_wxyz'], float); R = rotation(pl.q)
    pl.omega = np.asarray(b['omega_world_rad_s'], float)
    pl.x_com = np.asarray(b['actual_position_m']) + R @ pl.com
    pl.v_com = np.asarray(b['velocity_m_s']) + np.cross(pl.omega, R @ pl.com)
    pl.time = b['t_s']

for damp, gyro in itertools.product([0., .05], [True, False]):
    pl = RigidPlant('/root/o2', reset['actual_position_m'], reset['actual_quaternion_wxyz'], angular_damping=damp, gyroscopic=gyro)
    ep, ev, ew, eq = [], [], [], []
    for k in range(1, len(bodies)):
        set_state(pl, bodies[k-1]); b = bodies[k]
        s = pl.step(b['applied_force_world_n'], b['torque_world_nm'])
        ep.append(np.linalg.norm(np.subtract(s['actual_position_m'], b['actual_position_m'])))
        ev.append(np.linalg.norm(np.subtract(s['velocity_m_s'], b['velocity_m_s'])))
        ew.append(np.linalg.norm(np.subtract(s['omega_world_rad_s'], b['omega_world_rad_s'])))
        dq = abs(np.dot(s['actual_quaternion_wxyz'], b['actual_quaternion_wxyz'])); eq.append(2*np.arccos(min(1, dq)))
    # open loop over the whole window from reset
    pl2 = RigidPlant('/root/o2', reset['actual_position_m'], reset['actual_quaternion_wxyz'], angular_damping=damp, gyroscopic=gyro)
    for k in range(1, len(bodies)):
        s = pl2.step(bodies[k]['applied_force_world_n'], bodies[k]['torque_world_nm'])
    b = bodies[-1]
    ol = (np.linalg.norm(np.subtract(s['actual_position_m'], b['actual_position_m'])),
          2*np.arccos(min(1, abs(np.dot(s['actual_quaternion_wxyz'], b['actual_quaternion_wxyz'])))))
    print(f"damp={damp} gyro={gyro} 1step med/max: pos {np.median(ep):.2e}/{max(ep):.2e} m vel {np.median(ev):.2e}/{max(ev):.2e} "
          f"omega {np.median(ew):.2e}/{max(ew):.2e} att {np.median(eq):.2e}/{max(eq):.2e} rad | open-loop {len(bodies)-1} steps: pos {ol[0]:.3f} m att {ol[1]:.4f} rad")
