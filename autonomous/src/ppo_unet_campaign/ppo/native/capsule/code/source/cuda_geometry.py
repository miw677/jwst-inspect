"""Read published USD buffers, then build/transform/query geometry on CUDA.

The nominal CAD is a declared prior. Scoring geometry/semantic checks remain
separate from RGB predictions. No current truth state is accepted here.
"""
import torch
import warp as wp


@wp.kernel
def cast_kernel(mesh_id: wp.uint64, origins: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3),
                distances: wp.array(dtype=float), faces: wp.array(dtype=int), normals: wp.array(dtype=wp.vec3), max_range: float):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh_id, origins[i], directions[i], max_range)
    if hit.result:
        distances[i] = hit.t
        faces[i] = hit.face
        normals[i] = hit.normal
    else:
        distances[i] = -1.0
        faces[i] = -1
        normals[i] = wp.vec3(0.0)


EXCLUDED = {"Inspector", "Environment", "Zones", "MassByGroup", "MassByClass", "Looks", "SemanticClasses", "Target", "PhysicsScene"}


class CudaTargetGeometry:
    def __init__(self, stage, include_inspector=False):
        from pxr import Usd, UsdGeom
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Allocated CUDA device required")
        cache = UsdGeom.XformCache()
        triangles, path_ids, self.paths, self.semantics = [], [], [], []
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World"), Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            root_name=path.removeprefix("/World/").split("/")[0]
            if (root_name in EXCLUDED and not (include_inspector and root_name=="Inspector")) or not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            # USD/Python only copies authored buffers. Transform, topology,
            # area, sampling and intersections below execute on CUDA.
            vertices = torch.tensor([list(v) for v in mesh.GetPointsAttr().Get()], device="cuda", dtype=torch.float64)
            counts = torch.tensor(list(mesh.GetFaceVertexCountsAttr().Get()), device="cuda", dtype=torch.long)
            indices = torch.tensor(list(mesh.GetFaceVertexIndicesAttr().Get()), device="cuda", dtype=torch.long)
            if not len(vertices) or int(counts.sum()) != len(indices) or counts.min() < 3 or indices.min() < 0 or indices.max() >= len(vertices):
                raise ValueError("Invalid published topology: "+path)
            matrix = torch.tensor([[float(v) for v in row] for row in cache.GetLocalToWorldTransform(prim)], device="cuda", dtype=torch.float64)
            vertices = vertices @ matrix[:3,:3] + matrix[3,:3]
            offsets = torch.cat((torch.zeros(1,device="cuda",dtype=torch.long),counts.cumsum(0)[:-1]))
            triangles_per_face = counts-2
            face_id = torch.arange(len(counts),device="cuda").repeat_interleave(triangles_per_face)
            starts = triangles_per_face.cumsum(0)-triangles_per_face
            local = torch.arange(len(face_id),device="cuda")-starts[face_id]+1
            triplets = torch.stack((indices[offsets[face_id]],indices[offsets[face_id]+local],indices[offsets[face_id]+local+1]),dim=1)
            holes = torch.tensor(list(mesh.GetHoleIndicesAttr().Get() or []),device="cuda",dtype=torch.long)
            if len(holes):
                triplets = triplets[~torch.isin(face_id,holes)]
            tri = vertices[triplets]
            reverse = (mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (float(torch.linalg.det(matrix[:3,:3])) < 0)
            if reverse:
                tri = tri[:,[0,2,1]]
            semantic = None
            ancestor = prim
            while ancestor and ancestor.GetPath() != "/World":
                semantic = ancestor.GetAttribute("semantic:class").Get()
                if semantic:
                    break
                ancestor = ancestor.GetParent()
            path_id = len(self.paths)
            self.paths.append(path); self.semantics.append(semantic)
            triangles.append(tri.float())
            path_ids.append(torch.full((len(tri),),path_id,device="cuda",dtype=torch.int32))
        if not triangles:
            raise ValueError("No active current-scene target geometry")
        self.triangles = torch.cat(triangles).contiguous()
        self.path_ids = torch.cat(path_ids)
        self.vertices = self.triangles.reshape(-1,3).contiguous()
        self.indices = torch.arange(len(self.vertices),device="cuda",dtype=torch.int32)
        cross = torch.cross(self.triangles[:,1]-self.triangles[:,0],self.triangles[:,2]-self.triangles[:,0],dim=1)
        self.area_m2 = .5*torch.linalg.vector_norm(cross,dim=1)
        self.normals = cross/(2*self.area_m2[:,None]).clamp_min(1e-12)
        self.inspector_faces=None
        if include_inspector:
            paths=torch.tensor([path.startswith('/World/Inspector/') for path in self.paths],device='cuda')
            self.inspector_faces=paths[self.path_ids.long()]
            body=stage.GetPrimAtPath('/World/Inspector')
            matrix=torch.tensor([[float(v) for v in row] for row in cache.GetLocalToWorldTransform(body)],device='cuda',dtype=torch.float32)
            self.inspector_local=(self.triangles[self.inspector_faces]-matrix[3,:3])@torch.linalg.inv(matrix[:3,:3])
        wp.init()
        self.mesh = wp.Mesh(points=wp.from_torch(self.vertices,dtype=wp.vec3),indices=wp.from_torch(self.indices,dtype=wp.int32))

    def update_inspector(self,position,quaternion):
        if self.inspector_faces is None:raise ValueError('No Inspector geometry in this scoring mesh')
        from mission_core import rotation
        self.triangles[self.inspector_faces]=self.inspector_local@rotation(quaternion).T+position
        self.mesh.refit()
        torch.cuda.synchronize()

    def rays(self, origins, directions, max_range=1000.):
        origins = origins.float().contiguous()
        directions = (directions/torch.linalg.vector_norm(directions,dim=1,keepdim=True).clamp_min(1e-12)).float().contiguous()
        distances = torch.empty(len(origins),device="cuda",dtype=torch.float32)
        faces = torch.empty(len(origins),device="cuda",dtype=torch.int32)
        normals = torch.empty_like(origins)
        wp.launch(cast_kernel,dim=len(origins),inputs=[self.mesh.id,wp.from_torch(origins,dtype=wp.vec3),
            wp.from_torch(directions,dtype=wp.vec3),wp.from_torch(distances),wp.from_torch(faces,dtype=wp.int32),
            wp.from_torch(normals,dtype=wp.vec3),float(max_range)],device="cuda:0")
        torch.cuda.synchronize()
        return distances,faces,normals

    def area_samples(self, path, count, seed):
        path_id = self.paths.index(path)
        selected = (self.path_ids == path_id).nonzero(as_tuple=True)[0]
        weights = self.area_m2[selected]
        cumulative = weights.cumsum(0)
        quantiles = (torch.arange(count,device="cuda")+.5)*cumulative[-1]/count
        faces = selected[torch.searchsorted(cumulative,quantiles)]
        generator = torch.Generator(device="cuda").manual_seed(seed)
        uv = torch.rand((count,2),generator=generator,device="cuda")
        root = uv[:,0].sqrt()
        bary = torch.stack((1-root,root*(1-uv[:,1]),root*uv[:,1]),dim=1)
        points = (bary[:,:,None]*self.triangles[faces]).sum(1)
        return points,self.normals[faces],faces,float(cumulative[-1])
