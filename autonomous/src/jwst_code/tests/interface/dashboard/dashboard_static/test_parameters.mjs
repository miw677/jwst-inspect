import assert from 'node:assert/strict';
import {motionParameters,maneuverRewardFields} from '../../../../interface/dashboard/dashboard_static/parameters.js';

assert.equal(maneuverRewardFields.length,8);
assert.equal(new Set(maneuverRewardFields.map(field=>field.path)).size,8);
for(const field of maneuverRewardFields) {
  const failure=field.path.endsWith('_failure');
  assert.deepEqual([field.min,field.max,field.base,field.step],failure?[-50,0,-10,1]:[0,50,10,1]);
}

for(const [force,speed,torque,distance] of [
  [.5,1,.05,12.1],[1,1,.1,6.1],[.5,.5,.05,3.1],[1,.5,.1,1.6],[.75,.75,.075,4.6]
]) {
  const value=motionParameters(force,speed);
  assert.equal(value.torque_nm,torque);
  assert.ok(Math.abs(value.braking_distance_m-distance)<1e-12);
}
for(const force of [.5,.75,1])for(const degrees of [5,15,20]) {
  const omega=degrees*Math.PI/180,value=motionParameters(force,1,omega);
  assert.ok(Math.abs(value.braking_angle_rad-(.8*omega**2/(2*force*.1)+2*Math.PI/180))<1e-12);
  assert.ok(!('angular_max_degps' in value));
}
assert.ok(Math.abs(motionParameters(.5,.8).braking_angle_rad*180/Math.PI-15.962634015954638)<1e-12);
// Emit every slider combination for comparison with backend-derived run settings.
const grid=[];
for(let f=50;f<=100;f+=5)for(let v=50;v<=100;v+=5)for(const omega of [.25,5*Math.PI/180,10*Math.PI/180,20*Math.PI/180])
  grid.push({force:f/100,speed:v/100,omega,...motionParameters(f/100,v/100,omega)});
process.stdout.write(JSON.stringify(grid)+'\n');
