"""Float64 CUDA predicates matching world.geometry/world.sweep tolerances.

No fast math: the CPU's contact rules and candidate coverage are preserved.
Predicates are shared by the resident spatial traversal and support queries.
"""

SOURCE = r'''
#define INFINITY (__longlong_as_double(0x7ff0000000000000LL))
#define NAN (__longlong_as_double(0x7ff8000000000000LL))
struct V { double x,y,z; };
__device__ V v(double x,double y,double z) { return {x,y,z}; }
__device__ V load(const double* p) { return v(p[0],p[1],p[2]); }
__device__ V add(V a,V b) { return v(a.x+b.x,a.y+b.y,a.z+b.z); }
__device__ V sub(V a,V b) { return v(a.x-b.x,a.y-b.y,a.z-b.z); }
__device__ V mul(V a,double s) { return v(a.x*s,a.y*s,a.z*s); }
__device__ double dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ V cross(V a,V b) { return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x); }
__device__ double norm(V a) { return sqrt(dot(a,a)); }
__device__ double clamp(double a) { return fmax(0.,fmin(1.,a)); }

// Same RTCD regions (including tolerance and collapsed AB) as Trimesh.
__device__ V closest(V p,const V* t,double zero) {
    V a=t[0],b=t[1],c=t[2],ab=sub(b,a),ac=sub(c,a),ap=sub(p,a);
    double d1=dot(ab,ap),d2=dot(ac,ap);
    if (ab.x==0. && ab.y==0. && ab.z==0.) {
        double l=dot(ac,ac);return add(a,mul(ac,l>0.?clamp(dot(ap,ac)/l):0.));
    }
    if(d1<zero && d2<zero)return a;
    V bp=sub(p,b);double d3=dot(ab,bp),d4=dot(ac,bp);
    if(d3>-zero && d4<=d3)return b;
    double vc=d1*d4-d3*d2;
    if(vc<zero && d1>-zero && d3<zero)return add(a,mul(ab,d1/(d1-d3)));
    V cp=sub(p,c);double d5=dot(ab,cp),d6=dot(ac,cp);
    if(d6>-zero && d5<=d6)return c;
    double vb=d5*d2-d1*d6;
    if(vb<zero && d2>-zero && d6<zero)return add(a,mul(ac,d2/(d2-d6)));
    double va=d3*d6-d5*d4;
    if(va<zero && d4-d3>-zero && d5-d6>-zero)
        return add(b,mul(sub(c,b),(d4-d3)/((d4-d3)+(d5-d6))));
    double denominator=1./(va+vb+vc);
    return add(add(a,mul(ab,vb*denominator)),mul(ac,vc*denominator));
}

__device__ double ray(V start,V end,const V* t) {
    V delta=sub(end,start);double length=norm(delta);
    V dir=mul(delta,1./length),e1=sub(t[1],t[0]),e2=sub(t[2],t[0]);
    V cr=cross(dir,e2);double determinant=dot(e1,cr);
    if(fabs(determinant)<=1e-12)return NAN;
    double inv=1./determinant;V off=sub(start,t[0]);
    double u=dot(off,cr)*inv;V q=cross(off,e1);
    double vv=dot(q,dir)*inv,distance=dot(e2,q)*inv;
    if(u < -1e-9 || vv < -1e-9 || u+vv>1.+1e-9 || distance < -1e-8 || distance>length+1e-8)return NAN;
    return distance;
}

__device__ double tri_distance(const V* a,const V* b,double zero) {
    double distance=INFINITY;
    for(int side=0;side<2;side++) {
        const V* source=side?b:a;const V* target=side?a:b;
        V normal=cross(sub(target[1],target[0]),sub(target[2],target[0]));
        for(int i=0;i<3;i++) {
            V p=source[i],near=closest(p,target,zero),d=sub(p,near);
            distance=fmin(distance,dot(d,d));
            V delta=sub(source[(i+1)%3],p);double denominator=dot(normal,delta);
            double at=fabs(denominator)>1e-14?dot(normal,sub(target[0],p))/denominator:-1.;
            V hit=add(p,mul(delta,at));bool inside=true;
            for(int edge=0;edge<3;edge++) {
                V cr=cross(sub(target[(edge+1)%3],target[edge]),sub(hit,target[edge]));
                inside=inside && dot(cr,normal)>=-1e-10*dot(normal,normal);
            }
            if(at>=0. && at<=1. && inside)distance=0.;
        }
    }
    for(int i=0;i<3;i++)for(int j=0;j<3;j++) {
        V p=a[i],u=sub(a[(i+1)%3],p),q=b[j],vv=sub(b[(j+1)%3],q),w=sub(p,q);
        double aa=dot(u,u),bb=dot(u,vv),cc=dot(vv,vv),dd=dot(u,w),ee=dot(vv,w);
        double denominator=aa*cc-bb*bb;
        if(denominator>1e-20) {
            double s=(bb*ee-cc*dd)/denominator,t=(aa*ee-bb*dd)/denominator;
            if(s>=0. && s<=1. && t>=0. && t<=1.) {
                V d=sub(add(w,mul(u,s)),mul(vv,t));distance=fmin(distance,dot(d,d));
            }
        }
    }
    return distance;
}

__device__ bool capsule_overlap(V start,V end,const V* t,double radius,double tolerance,double zero) {
    bool bad=!isnan(ray(start,end,t));double limit=radius-tolerance;
    bad=bad || norm(sub(start,closest(start,t,zero)))<limit || norm(sub(end,closest(end,t,zero)))<limit;
    V u=sub(end,start);double aa=dot(u,u);
    for(int k=0;k<3;k++) {
        V a=t[k],b=t[(k+1)%3],vv=sub(b,a),w=sub(start,a);
        double bb=dot(vv,u),cc=dot(vv,vv),dd=dot(w,u),ee=dot(vv,w),denominator=aa*cc-bb*bb;
        if(denominator>1e-12) {
            double s=(bb*ee-cc*dd)/denominator,tau=(aa*ee-bb*dd)/denominator;
            if(s>=0. && s<=1. && tau>=0. && tau<=1.)
                bad=bad || norm(sub(add(w,mul(u,s)),mul(vv,tau)))<limit;
        }
        V points[2]={a,b};
        for(int p=0;p<2;p++) {
            double along=clamp(dot(sub(points[p],start),u)/aa);
            bad=bad || norm(sub(sub(points[p],start),mul(u,along)))<limit;
        }
    }
    return bad;
}

__device__ bool sweep_overlap(V start,V end,const V* t,double radius,double height,double tolerance,double zero) {
    V a=add(start,v(0,radius,0)),b=add(end,v(0,radius,0));
    V c=add(end,v(0,height-radius,0)),d=add(start,v(0,height-radius,0));
    V s1[3]={a,b,c},s2[3]={a,c,d};double limit=(radius-tolerance)*(radius-tolerance);
    return tri_distance(s1,t,zero)<limit || tri_distance(s2,t,zero)<limit;
}

extern "C" __global__ void segment_hits(const double* triangles,const double* starts,const double* ends,
    const long long* owners,const long long* faces,int n,double* distances) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    V t[3];for(int k=0;k<3;k++)t[k]=load(triangles+9*faces[i]+3*k);
    distances[i]=ray(load(starts+3*owners[i]),load(ends+3*owners[i]),t);
}
extern "C" __global__ void capsule_clear(const double* triangles,const double* starts,const double* ends,
    const long long* owners,const long long* faces,int n,double radius,double tolerance,double zero,int* clear) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    long long owner=owners[i];if(!clear[owner])return;
    V t[3];for(int k=0;k<3;k++)t[k]=load(triangles+9*faces[i]+3*k);
    if(capsule_overlap(load(starts+3*owner),load(ends+3*owner),t,radius,tolerance,zero))atomicExch(clear+owner,0);
}
extern "C" __global__ void sweep_clear(const double* triangles,const double* starts,const double* ends,
    const long long* owners,const long long* faces,int n,double radius,double height,double tolerance,double zero,int* clear) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    long long owner=owners[i];if(!clear[owner])return;
    V t[3];for(int k=0;k<3;k++)t[k]=load(triangles+9*faces[i]+3*k);
    if(sweep_overlap(load(starts+3*owner),load(ends+3*owner),t,radius,height,tolerance,zero))atomicExch(clear+owner,0);
}

__device__ void sift(double* a,long long n,long long i) {
    while(2*i+1<n) {
        long long child=2*i+1;if(child+1<n && a[child+1]>a[child])child++;
        if(a[i]>=a[child])break;
        double swap=a[i];a[i]=a[child];a[child]=swap;i=child;
    }
}
__device__ void sort_events(double* a,long long n) {
    for(long long i=n/2;i>0;i--)sift(a,n,i-1);
    for(long long end=n-1;end>0;end--) {
        double swap=a[0];a[0]=a[end];a[end]=swap;sift(a,end,0);
    }
}

extern "C" __global__ void support_clear(const double* triangles,const double* starts,const double* ends,
    const long long* offsets,const long long* faces,double* bands,const long long* event_offsets,
    double* all_events,int n,double extent,double minimum,int* good) {
    int owner=blockIdx.x*blockDim.x+threadIdx.x;if(owner>=n)return;
    V start=load(starts+3*owner),end=load(ends+3*owner),delta=sub(end,start);
    long long first=offsets[owner],last=offsets[owner+1],count=0;
    double* local=bands+5*first;
    for(long long f=first;f<last;f++) {
        const double* tri=triangles+9*faces[f];
        V a=load(tri),e1=sub(load(tri+3),a),e2=sub(load(tri+6),a);
        double determinant=e1.x*e2.z-e1.z*e2.x;
        if(determinant==0.)continue;
        V off=sub(start,a);
        double alpha=(off.x*e2.z-off.z*e2.x)/determinant;
        double beta=(e1.x*off.z-e1.z*off.x)/determinant;
        double da=(delta.x*e2.z-delta.z*e2.x)/determinant;
        double db=(e1.x*delta.z-e1.z*delta.x)/determinant;
        double h=(a.y-start.y)+alpha*e1.y+beta*e2.y;
        double change=da*e1.y+db*e2.y,lo=0.,hi=1.;
        double intercepts[5]={alpha,beta,1.-alpha-beta,extent+h,extent-h};
        double slopes[5]={da,db,-da-db,change-delta.y,delta.y-change};
        for(int i=0;i<5;i++) {
            double slope=slopes[i],intercept=intercepts[i];
            if(slope>0.)lo=fmax(lo,-intercept/slope);
            if(slope<0.)hi=fmin(hi,-intercept/slope);
            if(slope==0. && intercept<0.)hi=-1.;
        }
        if(!(hi>lo))continue;
        V normal=cross(e1,e2);
        double* b=local+5*count++;b[0]=lo;b[1]=hi;b[2]=h;b[3]=change;b[4]=normal.y/norm(normal);
    }
    good[owner]=0;if(!count)return;
    double scale=fmax(1.,fmax(fmax(fabs(start.x),fabs(start.y)),fabs(start.z)));
    scale=fmax(scale,fmax(fmax(fabs(end.x),fabs(end.y)),fabs(end.z)));
    double equality=128.*2.220446049250313e-16*scale,length=norm(delta);
    if(length==0.) {
        double top=-INFINITY;for(long long i=0;i<count;i++)top=fmax(top,local[5*i+2]);
        for(long long i=0;i<count;i++)if(fabs(local[5*i+2]-top)<=equality && local[5*i+4]>=minimum)good[owner]=1;
        return;
    }
    double* events=all_events+event_offsets[owner];long long event_count=0;
    events[event_count++]=0.;events[event_count++]=1.;
    for(long long i=0;i<count;i++) {
        double* a=local+5*i;events[event_count++]=a[0];events[event_count++]=a[1];
        for(long long j=i+1;j<count;j++) {
            double* b=local+5*j;double difference=a[3]-b[3];
            if(difference==0.)continue;
            double crossing=(b[2]-a[2])/difference;
            if(crossing>fmax(a[0],b[0]) && crossing<fmin(a[1],b[1]))events[event_count++]=crossing;
        }
    }
    sort_events(events,event_count);
    for(long long event=0;event+1<event_count;event++) {
        double lower=events[event],upper=events[event+1];
        if((upper-lower)*length<=equality)continue;
        double at=(lower+upper)/2.,top=-INFINITY;bool active=false,walkable=false;
        for(long long i=0;i<count;i++) {
            double* b=local+5*i;
            if(b[0]<=at && b[1]>=at) {active=true;top=fmax(top,b[2]+b[3]*at);}
        }
        if(!active)return;
        for(long long i=0;i<count;i++) {
            double* b=local+5*i;
            if(b[0]<=at && b[1]>=at && fabs(b[2]+b[3]*at-top)<=equality && b[4]>=minimum)walkable=true;
        }
        if(!walkable)return;
    }
    good[owner]=1;
}
'''

NAMES = ('segment_hits', 'capsule_clear', 'sweep_clear', 'support_clear')
