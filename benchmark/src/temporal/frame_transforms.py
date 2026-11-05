"""Convert native camera and target poses on the granted GPU, retaining truth-only semantics."""
import torch


def require_batch(value, tail):
    if not value.is_cuda or value.dtype != torch.float64 or value.ndim != len(tail) + 1 or tuple(value.shape[1:]) != tail or not torch.isfinite(value).all():
        raise ValueError('Frame conversion requires finite batched CUDA float64 inputs')


def camera_in_target(camera_rotation, camera_eye, target_rotation, target_origin):
    for value in (camera_rotation, target_rotation):
        require_batch(value, (3, 3))
    for value in (camera_eye, target_origin):
        require_batch(value, (3,))
    if len({len(value) for value in (camera_rotation, camera_eye, target_rotation, target_origin)}) != 1:
        raise ValueError('Frame batches must describe the same acquisitions')
    optical = torch.diag(camera_rotation.new_tensor([1, -1, -1]))
    rotation = optical @ camera_rotation.transpose(-1, -2) @ target_rotation
    position = (target_rotation.transpose(-1, -2) @ (camera_eye - target_origin).unsqueeze(-1)).squeeze(-1)
    return rotation, position


def quaternion_xyzw(rotation):
    """Recover a normalized quaternion using the largest stable squared component."""
    require_batch(rotation, (3, 3))
    r = rotation
    candidates = torch.stack((
        torch.stack((1+r[:,0,0]-r[:,1,1]-r[:,2,2], r[:,0,1]+r[:,1,0], r[:,0,2]+r[:,2,0], r[:,2,1]-r[:,1,2]), -1),
        torch.stack((r[:,0,1]+r[:,1,0], 1-r[:,0,0]+r[:,1,1]-r[:,2,2], r[:,1,2]+r[:,2,1], r[:,0,2]-r[:,2,0]), -1),
        torch.stack((r[:,0,2]+r[:,2,0], r[:,1,2]+r[:,2,1], 1-r[:,0,0]-r[:,1,1]+r[:,2,2], r[:,1,0]-r[:,0,1]), -1),
        torch.stack((r[:,2,1]-r[:,1,2], r[:,0,2]-r[:,2,0], r[:,1,0]-r[:,0,1], 1+r[:,0,0]+r[:,1,1]+r[:,2,2]), -1)), 1)
    index = candidates.diagonal(dim1=-2, dim2=-1).argmax(-1)
    selected = candidates[torch.arange(len(r), device=r.device), index]
    q = selected / torch.linalg.vector_norm(selected, dim=-1, keepdim=True)
    return torch.where(q[:,3:] < 0, -q, q)


def quaternion_rotation(quaternion):
    require_batch(quaternion, (4,))
    x, y, z, w = quaternion.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(-1, 3, 3)
