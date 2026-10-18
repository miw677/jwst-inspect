"""Actual GPU PhysX contact points, sampled at every native physics substep.

DirectGPU suppresses the CPU event stream. This scorer reads native per-target
contact-count tensors, including zero-impulse contacts; it never substitutes
distance or a bounding-volume test. Missing/overflowed buffers fail closed.
"""
import torch

class NativeTensorContacts:
    def __init__(self,rigid,target_paths,max_contact_count=128):
        self.rigid=rigid;self.targets=tuple(target_paths);self.maximum=max_contact_count
        self.available=False;self.reason='Not sampled';self._step_contact=False
        self.substeps=0;self.point_count=0;self.last_counts=None

    def sample_substep(self):
        try:
            data=self.rigid.get_contact_force_data(dt=1.)
            if data is None or len(data)!=6:raise RuntimeError('Native detailed contact buffers unavailable')
            forces,points,normals,separations,counts,starts=data
            if not all(isinstance(t,torch.Tensor) and t.device.type=='cuda' for t in data):raise RuntimeError('Contact data are not native CUDA tensors')
            if counts.ndim!=2 or counts.shape[1]!=len(self.targets) or counts.shape!=starts.shape:raise RuntimeError('Native target contact filter membership differs')
            if bool((counts<0).any()) or bool((starts<0).any()):raise RuntimeError('Invalid native contact index/count')
            total=int(counts.sum())
            if total>=self.maximum:raise RuntimeError('Native contact buffer capacity reached; absence cannot be certified')
            if total:
                ids=torch.arange(self.maximum,device='cuda')
                active=((ids[:,None]>=starts.flatten()[None,:])&(ids[:,None]<(starts+counts).flatten()[None,:])).any(1)
                if int(active.sum())!=total:raise RuntimeError('Native contact range overlaps or escapes capacity')
                for value in (forces,points,normals,separations):
                    if len(value)!=self.maximum or not bool(torch.isfinite(value[active]).all()):raise RuntimeError('Invalid active native contact data')
                self._step_contact=True
            self.point_count+=total;self.substeps+=1;self.last_counts=counts.clone();self.available=True;self.reason=''
        except BaseException as exc:
            self.available=False;self.reason=str(exc);raise

    def snapshot(self):
        value=self._step_contact if self.available else None
        self._step_contact=False
        return value,self.available

    def metadata(self):
        return {'available':self.available,'reason':self.reason,'source':'native_PhysX_GPU_per-target_contact_points',
            'target_filter_count':len(self.targets),'sampled_physics_substeps':self.substeps,'contact_points_observed':self.point_count,
            'max_contact_count':self.maximum,'sampling':'every native physics substep; zero-impulse contacts retained'}

    def close(self):
        self.available=False
