"""Physical invariants: fixed-world lights and rigidly transported robot floodlights."""
import ast
import numpy as np
def body_matrix(pose):
 q=np.asarray(pose['body_state']['actual_quaternion_wxyz'],dtype=np.float64);q=q/np.linalg.norm(q);w,x,y,z=q
 r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
 b=np.eye(4);b[:3,:3]=r.T;b[3,:3]=pose['body_state']['actual_position_m'];return b
def verify(anchor,anchor_pose,current,pose):
 assert current['effective_mesh_material_bindings']==anchor['effective_mesh_material_bindings'];a={x['path']:x for x in anchor['effective_lights']};assert {x['path'] for x in current['effective_lights']}==set(a);mounted=0;fixed=0;errors=[];old=body_matrix(anchor_pose);new=body_matrix(pose)
 for light in current['effective_lights']:
  first=a[light['path']];assert {k:v for k,v in light.items() if k!='world_transform'}=={k:v for k,v in first.items() if k!='world_transform'}
  if light['path'].startswith('/World/Inspector/'):
   mounted+=1;expected=np.array(ast.literal_eval(first['world_transform']))@np.linalg.inv(old)@new;error=float(np.max(np.abs(expected-np.array(ast.literal_eval(light['world_transform'])))));assert error<1e-5;errors.append(error)
  else:fixed+=1;assert light['world_transform']==first['world_transform']
 assert fixed==5 and mounted==4
 return dict(fixed_world_lights_exact=5,mounted_lights_attributes_exact=4,mounted_lights_rigid_transform_pass=True,max_matrix_entry_error=max(errors),material_bindings_exact=True)
