"""GPU-built Morton hierarchy with exact float64 bounds and stackless queries.

Morton coordinates choose layout only, never geometric precision. Four faces
share a leaf; padding is empty. Queries have no stack or candidate-count limit.
"""
import numpy as np


SOURCE = r'''
// This source follows kernels.SOURCE and uses its shared geometric predicates.
__device__ unsigned long long spread(unsigned long long x) {
    x &= 0x1fffffULL;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8) & 0x100f00f00f00f00fULL;
    x = (x | x << 4) & 0x10c30c30c30c30c3ULL;
    return (x | x << 2) & 0x1249249249249249ULL;
}
extern "C" __global__ void bvh_keys(const double* triangles,int n,const double* lower,
    const double* upper,unsigned long long* keys,double* boxes) {
    int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=n)return;
    unsigned long long key=0;
    for(int axis=0;axis<3;axis++) {
        const double* t=triangles+9*face;
        double lo=fmin(t[axis],fmin(t[3+axis],t[6+axis]));
        double hi=fmax(t[axis],fmax(t[3+axis],t[6+axis]));
        boxes[6*face+axis]=lo;boxes[6*face+3+axis]=hi;
        double range=upper[axis]-lower[axis];
        double fraction=range>0.?((lo*.5+hi*.5)-lower[axis])/range:0.;
        key |= spread((unsigned long long)(clamp(fraction)*2097151.)) << axis;
    }
    keys[face]=key;
}
extern "C" __global__ void bvh_bounds_keys(const double* boxes,int n,const double* lower,
    const double* upper,unsigned long long* keys) {
    int box=blockIdx.x*blockDim.x+threadIdx.x;if(box>=n)return;
    unsigned long long key=0;
    for(int axis=0;axis<3;axis++) {
        double lo=boxes[6*box+axis],hi=boxes[6*box+3+axis];
        double range=upper[axis]-lower[axis];
        double fraction=range>0.?((lo*.5+hi*.5)-lower[axis])/range:0.;
        key |= spread((unsigned long long)(clamp(fraction)*2097151.)) << axis;
    }
    keys[box]=key;
}
extern "C" __global__ void bvh_leaves(const double* boxes,const long long* order,
    int n,int leaves,double* bounds) {
    int leaf=blockIdx.x*blockDim.x+threadIdx.x;if(leaf>=leaves)return;
    double* out=bounds+6*(leaves-1+leaf);
    for(int axis=0;axis<3;axis++) {
        double lo=INFINITY,hi=-INFINITY;
        for(int j=4*leaf;j<4*leaf+4 && j<n;j++) {
            lo=fmin(lo,boxes[6*order[j]+axis]);hi=fmax(hi,boxes[6*order[j]+3+axis]);
        }
        out[axis]=lo;out[3+axis]=hi;
    }
}
extern "C" __global__ void bvh_level(double* bounds,int first,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int node=first+i;double* out=bounds+6*node;
    for(int axis=0;axis<3;axis++) {
        out[axis]=fmin(bounds[6*(2*node+1)+axis],bounds[6*(2*node+2)+axis]);
        out[3+axis]=fmax(bounds[6*(2*node+1)+3+axis],bounds[6*(2*node+2)+3+axis]);
    }
}
__device__ bool box_overlap(const double* box,V lower,V upper) {
    return upper.x>=box[0] && upper.y>=box[1] && upper.z>=box[2] &&
           lower.x<=box[3] && lower.y<=box[4] && lower.z<=box[5];
}
// A finite ray accepted by ray() can extend 1e-8 beyond either endpoint
// and 1e-9 in barycentric coordinates. Enlarge node/face bounds for both,
// plus a float64 roundoff guard. This is only a conservative broad phase;
// the original ray predicate still decides every retained face.
__device__ bool ray_box(const double* box,V start,V end) {
    double a[3]={start.x,start.y,start.z},b[3]={end.x,end.y,end.z};
    double lower=0.,upper=1.;
    for(int axis=0;axis<3;axis++) {
        double scale=fmax(1.,fmax(fmax(fabs(a[axis]),fabs(b[axis])),
                                 fmax(fabs(box[axis]),fabs(box[axis+3]))));
        double pad=2e-9*(box[axis+3]-box[axis])+1e-8+128.*2.220446049250313e-16*scale;
        double lo=box[axis]-pad,hi=box[axis+3]+pad,delta=b[axis]-a[axis];
        if(delta==0.) {if(a[axis]<lo || a[axis]>hi)return false;continue;}
        double x=(lo-a[axis])/delta,y=(hi-a[axis])/delta;
        lower=fmax(lower,fmin(x,y));upper=fmin(upper,fmax(x,y));
        if(lower>upper)return false;
    }
    return true;
}
// Heap order: ascend past right children, then take the next right sibling.
__device__ int following(int node) {
    while(node && !(node&1))node=(node-1)/2;
    return node?node+1:-1;
}
template<bool PAIRS,bool RAYS=false> __device__ long long box_faces(const double* bounds,const double* boxes,
    const long long* order,int faces,int leaves,V lo,V hi,long long offset,
    long long* output,long long* owners,long long owner,bool write,V start=v(0,0,0),V end=v(0,0,0)) {
    long long count=0;
    // The existing query AABB is already tight for an axis-aligned ray.
    bool pruning=RAYS && ((start.x!=end.x)+(start.y!=end.y)+(start.z!=end.z)>1);
    for(int node=0;node>=0;) {
        if(!box_overlap(bounds+6*node,lo,hi)){node=following(node);continue;}
        if(pruning && !ray_box(bounds+6*node,start,end)){node=following(node);continue;}
        if(node<leaves-1){node=2*node+1;continue;}
        int first=4*(node-(leaves-1));
        for(int j=first;j<first+4 && j<faces;j++) {
            long long face=order[j];if(!box_overlap(boxes+6*face,lo,hi))continue;
            if(pruning && !ray_box(boxes+6*face,start,end))continue;
            if(write){output[offset+count]=face;if(PAIRS)owners[offset+count]=owner;}
            count++;
        }
        node=following(node);
    }
    return count;
}
extern "C" __global__ void bvh_boxes(const double* bounds,const double* boxes,
    const long long* order,int faces,int leaves,const double* lower,const double* upper,
    int n,const long long* offsets,long long* output,long long* counts,int write) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;
    long long count=box_faces<false>(bounds,boxes,order,faces,leaves,load(lower+3*row),load(upper+3*row),
        write?offsets[row]:0,output,nullptr,row,write);
    if(!write)counts[row]=count;
}
extern "C" __global__ void bvh_pairs(const double* bounds,const double* boxes,
    const long long* order,int faces,int leaves,const double* lower,const double* upper,
    const long long* selected,int n,const long long* offsets,long long* output,
    long long* owners,long long* counts,int write) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;
    long long owner=selected[row];
    long long count=box_faces<true>(bounds,boxes,order,faces,leaves,load(lower+3*owner),load(upper+3*owner),
        write?offsets[row]:0,output,owners,owner,write);
    if(!write)counts[row]=count;
}
extern "C" __global__ void bvh_rays(const double* bounds,const double* boxes,
    const long long* order,int faces,int leaves,const double* lower,const double* upper,
    const long long* selected,int n,const long long* offsets,long long* output,
    long long* owners,long long* counts,int write,const double* starts,const double* ends) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;
    long long owner=selected[row];
    long long count=box_faces<true,true>(bounds,boxes,order,faces,leaves,load(lower+3*owner),load(upper+3*owner),
        write?offsets[row]:0,output,owners,owner,write,load(starts+3*owner),load(ends+3*owner));
    if(!write)counts[row]=count;
}
'''

NAMES = ('bvh_keys', 'bvh_bounds_keys', 'bvh_leaves', 'bvh_level', 'bvh_boxes', 'bvh_pairs', 'bvh_rays')


class BoundsBVH:
    """Device-resident exact source boxes, with unmodified source indices."""
    def __init__(self, cp, boxes, launch):
        self.size=len(boxes);self.boxes=boxes.reshape(-1,6)
        keys=cp.empty(self.size,cp.uint64)
        if self.size:
            lower=self.boxes[:,:3].min(axis=0);upper=self.boxes[:,3:].max(axis=0)
            launch('bvh_bounds_keys',self.size,(self.boxes,np.int32(self.size),lower,upper,keys))
        self._finish(cp,keys,launch)

    def _finish(self,cp,keys,launch):
        self.leaves = 1 << (max(1, (self.size+3)//4)-1).bit_length()
        self.bounds = cp.empty((2*self.leaves-1, 6), cp.float64)
        self.order = cp.argsort(keys).astype(cp.int64)
        launch('bvh_leaves', self.leaves, (self.boxes, self.order, np.int32(self.size),
                                         np.int32(self.leaves), self.bounds))
        width = self.leaves//2
        while width:
            launch('bvh_level', width, (self.bounds, np.int32(width-1), np.int32(width)))
            width //= 2

    def arguments(self):
        return (self.bounds, self.boxes, self.order, np.int32(self.size), np.int32(self.leaves))


class TriangleBVH(BoundsBVH):
    """Triangle bounds share the same hierarchy and traversal as source boxes."""
    def __init__(self,cp,triangles,launch):
        self.triangles=triangles;self.size=len(triangles)
        self.boxes=cp.empty((self.size,6),cp.float64);keys=cp.empty(self.size,cp.uint64)
        if self.size:
            lower,upper=triangles.min(axis=(0,1)),triangles.max(axis=(0,1))
            launch('bvh_keys',self.size,(triangles,np.int32(self.size),lower,upper,keys,self.boxes))
        self._finish(cp,keys,launch)
