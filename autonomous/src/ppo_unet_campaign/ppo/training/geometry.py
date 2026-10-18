"""Portable real-mesh ray tests. No convex proxy is used for coverage.

The CPU BVH is useful for local development; a native CUDA geometry object's
``rays`` method can instead be supplied to visibility_mask on a GPU host.
"""
import numpy as np
from pathlib import Path
import sys


class EmbreeGeometry:
    def __init__(self, triangles):
        vendor=Path(__file__).with_name('vendor')
        if vendor.exists():sys.path.insert(0,str(vendor))
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh
        self.scene=rtcore_scene.EmbreeScene()
        self.mesh=TriangleMesh(self.scene,np.asarray(triangles,dtype=np.float32))

    def rays(self,origins,directions,max_range=10000.):
        o=np.ascontiguousarray(origins,dtype=np.float32)
        d=np.ascontiguousarray(unit(np.asarray(directions)),dtype=np.float32)
        if not len(o):return np.empty(0),np.empty(0,dtype=int)
        hit=self.scene.run(o,d,output=1)
        valid=(hit['primID']>=0)&(hit['tfar']<max_range)
        return np.where(valid,hit['tfar'],-1.),np.where(valid,hit['primID'],-1)


def make_raycaster(triangles):
    try:return EmbreeGeometry(triangles)
    except ImportError:return TriangleBVH(triangles)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class TriangleBVH:
    def __init__(self, triangles, leaf_size=24):
        self.triangles = np.asarray(triangles, dtype=np.float64)
        self.nodes = []
        self.lo = self.triangles.min(1)
        self.hi = self.triangles.max(1)
        self.centers = (self.lo + self.hi) / 2
        def build(ids):
            index = len(self.nodes)
            lo, hi = self.lo[ids].min(0), self.hi[ids].max(0)
            self.nodes.append(None)
            if len(ids) <= leaf_size:
                self.nodes[index] = (lo, hi, ids, -1, -1)
            else:
                axis = int(np.argmax(np.ptp(self.centers[ids], axis=0)))
                order = ids[np.argsort(self.centers[ids, axis], kind='stable')]
                left, right = build(order[:len(ids)//2]), build(order[len(ids)//2:])
                self.nodes[index] = (lo, hi, None, left, right)
            return index
        build(np.arange(len(self.triangles)))

    def rays(self, origins, directions, max_range=10000.):
        origins = np.asarray(origins, dtype=np.float64)
        directions = unit(np.asarray(directions, dtype=np.float64))
        distances = np.full(len(origins), float(max_range))
        faces = np.full(len(origins), -1, dtype=np.int64)
        # Exact zero components are handled by separate parallel slab tests.
        parallel = np.abs(directions) < 1e-14
        inverse = np.divide(1., directions, out=np.zeros_like(directions), where=~parallel)
        stack = [(0, np.arange(len(origins)))]
        while stack:
            node, ri = stack.pop()
            lo, hi, ids, left, right = self.nodes[node]
            p = parallel[ri]
            invalid = (p & ((origins[ri] < lo) | (origins[ri] > hi))).any(1)
            a, b = (lo-origins[ri])*inverse[ri], (hi-origins[ri])*inverse[ri]
            near = np.where(p, -np.inf, np.minimum(a,b)).max(1)
            far = np.where(p, np.inf, np.maximum(a,b)).min(1)
            ri = ri[(~invalid) & (far >= np.maximum(near, 1e-7)) & (near < distances[ri])]
            if not len(ri):
                continue
            if ids is None:
                stack.append((left,ri)); stack.append((right,ri)); continue
            tri = self.triangles[ids]
            e1, e2 = tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
            # Bound temporary allocations even for large batches.
            for r in np.array_split(ri, max(1, (len(ri)+511)//512)):
                h = np.cross(directions[r,None,:],e2)
                det = (e1*h).sum(-1)
                inv = np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-12)
                s = origins[r,None,:]-tri[:,0]
                u = inv*(s*h).sum(-1)
                q = np.cross(s,e1)
                v = inv*(directions[r,None,:]*q).sum(-1)
                t = inv*(e2*q).sum(-1)
                good = (np.abs(det)>1e-12)&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>1e-6)
                candidate = np.where(good,t,np.inf)
                ix = candidate.argmin(1); distance = candidate[np.arange(len(r)),ix]
                update = distance < distances[r]
                distances[r[update]] = distance[update]
                faces[r[update]] = ids[ix[update]]
        return np.where(faces>=0,distances,-1.),faces


def look_rotation(position, aim):
    """Camera basis columns right/up/back; optical forward is local -Z."""
    forward = unit(np.asarray(aim)-np.asarray(position))
    up = np.array([0.,0.,1.]) if abs(forward[2]) < .98 else np.array([0.,1.,0.])
    right = unit(np.cross(forward,up))
    return np.stack([right,np.cross(right,forward),-forward],axis=1)


def visibility_mask(points, normals, position, camera_rotation, camera, quality, raycast):
    """Actual camera pose, all target triangles as occluders, bounded view quality."""
    delta = np.asarray(points)-np.asarray(position)
    distance = np.linalg.norm(delta,axis=1)
    direction = unit(delta)
    coords = delta @ np.asarray(camera_rotation)
    z = -coords[:,2]
    incidence = np.abs((normals*direction).sum(1))
    safe_z = np.maximum(z,1e-10)
    u = camera['fx']*coords[:,0]/safe_z+camera['width']/2
    v = -camera['fy']*coords[:,1]/safe_z+camera['height']/2
    m = quality['edge_margin_fraction']
    eligible = (z>0)&(u>=m*camera['width'])&(u<(1-m)*camera['width'])&(v>=m*camera['height'])&(v<(1-m)*camera['height'])
    eligible &= (incidence>=quality['min_incidence_cos'])&(distance/(min(camera['fx'],camera['fy'])*np.maximum(incidence,1e-10))<=quality['max_ground_sample_distance_m'])
    selected = np.flatnonzero(eligible)
    if len(selected):
        hit,_ = raycast(np.broadcast_to(position,(len(selected),3)),direction[selected])[:2]
        eligible[selected] &= (hit>0)&(np.abs(hit-distance[selected])<=quality['ray_tolerance_m'])
    return eligible


def sample_triangles(triangles, face_groups, count, seed):
    rng = np.random.default_rng(seed)
    cross = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    areas = np.linalg.norm(cross,axis=1)/2
    points=[];normals=[];groups=[];weights=[];faces=[]
    for g in range(int(face_groups.max())+1):
        ids = np.flatnonzero((face_groups==g)&(areas>1e-12))
        if not len(ids):
            raise ValueError(f'Component {g} has no nondegenerate triangles')
        cum = areas[ids].cumsum();total=cum[-1]
        selected=ids[np.searchsorted(cum,(np.arange(count)+rng.random(count))*total/count)]
        uv=rng.random((count,2));root=np.sqrt(uv[:,0])
        bary=np.stack([1-root,root*(1-uv[:,1]),root*uv[:,1]],1)
        points.append((bary[:,:,None]*triangles[selected]).sum(1))
        normals.append(unit(cross[selected]));groups.extend([g]*count)
        weights.extend([total/count]*count);faces.extend(selected)
    return np.concatenate(points),np.concatenate(normals),np.array(groups),np.array(weights),np.array(faces)
