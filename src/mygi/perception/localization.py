"""Planar surface-map matching; source assets and world transform are BetterGI's."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from mygi.perception.position import Position, pixel_to_world


def center_stability(src, dst, transform, size):
    """Local similarity support, in world units; not absolute position accuracy.

    Collinear rivers can constrain four-parameter similarity even when their
    convex hull is thin. Check prediction leverage at the minimap centre and
    refit while leaving out each occupied 4x4 image region. A one-atlas-pixel
    noise floor prevents an exact/duplicated fit from claiming zero sensitivity.
    """
    src,dst=np.asarray(src,dtype=np.float64),np.asarray(dst,dtype=np.float64)
    _,unique=np.unique(np.round(src),axis=0,return_index=True)
    src,dst=src[unique],dst[unique]
    if len(src)<8:
        return float('inf'),float('inf')
    center=np.array([size/2,size/2])
    spread=float(np.sum((src-src.mean(axis=0))**2))
    if spread<=1e-6:
        return float('inf'),float('inf')
    residual=src@transform[:,:2].T+transform[:,2]-dst
    noise=max(1.,float(np.sqrt(np.mean(residual**2))))
    leverage=1/len(src)+float(np.sum((center-src.mean(axis=0))**2))/spread
    sensitivity=3*noise*np.sqrt(leverage)/2  # Atlas pixels / 2 = world units.
    reference=transform[:,:2]@center+transform[:,2]
    cells=np.minimum(3,np.maximum(0,np.floor(src/(size/4)).astype(int)))
    regions=cells[:,0]+4*cells[:,1]
    occupied=np.unique(regions)
    if len(occupied)<2:
        return sensitivity,float('inf')
    deviations=[]
    for region in occupied:
        keep=regions!=region
        # Four unique points leave eight scalar equations for four similarity
        # parameters. The full RANSAC fit still requires at least eight points.
        if keep.sum()<4:
            return sensitivity,float('inf')
        points=src[keep]-center
        design=np.zeros((2*len(points),4))
        design[0::2]=np.column_stack((points[:,0],-points[:,1],np.ones(len(points)),np.zeros(len(points))))
        design[1::2]=np.column_stack((points[:,1],points[:,0],np.zeros(len(points)),np.ones(len(points))))
        offset=dst[keep].mean(axis=0)
        parameters,_,rank,_=np.linalg.lstsq(design,(dst[keep]-offset).ravel(),rcond=None)
        if rank<4:
            return sensitivity,float('inf')
        deviations.append(float(np.linalg.norm(parameters[2:]+offset-reference))/2)
    return sensitivity,max(deviations)


class SurfacePosition:
    """A minimap has a similarity transform, not free perspective distortion.

    Search context belongs to this session. Rejected observations retain the
    hint but never return a cached position. Teleports explicitly replace prior.
    This session owns the feature search context and rejects stale measurements.
    """
    def __init__(self, assets: Path, vision):
        self.vision = vision
        self.xy = np.fromfile(assets/'Teyvat_0_2048_SIFT.kp.bin', dtype='<f4').reshape(-1,7)[:,:2].copy()
        descriptors = cv2.imdecode(np.fromfile(assets/'Teyvat_0_2048_SIFT.mat.png',np.uint8),0)
        if descriptors is None or descriptors.shape != (len(self.xy),128):
            raise ValueError('BetterGI SIFT asset dimensions do not agree')
        self.descriptors = descriptors.astype(np.float32)
        self.rows = np.floor(self.xy[:,1]/1024).astype(np.int32)
        self.cols = np.floor(self.xy[:,0]/1024).astype(np.int32)
        self.sift = cv2.SIFT_create()
        self.contrast = cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8))
        self.prior = None
        self.local_cell = self.local_xy = self.local_descriptors = None

    def _features(self, local):
        if not local:
            return self.xy, self.descriptors
        x,z = self.prior
        cell = round((24576-x*2)/1024), round((32768-z*2)/1024)
        if self.local_cell != cell:
            indices = np.flatnonzero((abs(self.rows-cell[0])<=1)&(abs(self.cols-cell[1])<=1))
            self.local_xy,self.local_descriptors = self.xy[indices],self.descriptors[indices]
            self.local_cell = cell
        return self.local_xy,self.local_descriptors

    def _match(self, points, descriptors, size, local):
        started = perf_counter()
        xy,train = self._features(local)
        good,inliers,ratio,error,coverage = [],0,0.,None,0.
        candidate,reason = (None,None),'insufficient_features'
        if descriptors is not None and len(descriptors)>=9 and len(train)>=2:
            matcher = (cv2.BFMatcher() if local else
                       cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48)))
            pairs = matcher.knnMatch(descriptors,train,k=2)
            good = [p[0] for p in pairs if len(p)==2 and p[0].distance<.75*p[1].distance]
            reason = 'insufficient_distinct_matches'
            if len(good)>=9:
                src = np.float32([points[m.queryIdx].pt for m in good])
                dst = np.float32([xy[m.trainIdx] for m in good])
                transform,mask = cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,
                    ransacReprojThreshold=3.)
                reason = 'geometric_evidence_rejected'
                if transform is not None and mask is not None and np.isfinite(transform).all():
                    selected = mask.ravel().astype(bool)
                    inliers,ratio = int(selected.sum()),float(selected.mean())
                    predicted = cv2.transform(src[None],transform)[0]
                    error = float(np.median(np.linalg.norm(predicted[selected]-dst[selected],axis=1)))
                    coverage = float(cv2.contourArea(cv2.convexHull(src[selected]))/size**2)
                    area = abs(np.linalg.det(transform[:,:2]))
                    sensitivity,held_out=center_stability(src[selected],dst[selected],transform,size)
                    stable=sensitivity<=1. and held_out<=1.
                    # Area was a perspective-model degeneracy gate. Similarity
                    # instead checks its actual centre prediction geometry.
                    # Cold global search retains area support against aliases.
                    if inliers>=8 and ratio>=.5 and error<=3 and stable and (local or coverage>=.06) and .2<=area<=12:
                        pixel = cv2.transform(np.float32([[[size/2,size/2]]]),transform)[0,0]
                        candidate,reason = pixel_to_world(pixel),None
                    elif not stable:
                        reason=f'similarity_center_unstable:sensitivity={sensitivity:.3f};held_out={held_out:.3f}'
        return Position(*candidate,'local_3x3_similarity' if local else 'global_similarity',
                        len(good),inliers,ratio,error,coverage,(perf_counter()-started)*1000,reason)

    def measure(self, frame):
        self.vision.require_main(frame)
        started = perf_counter()
        scale = frame.shape[0]/1080
        left,top,size = (round(v*scale) for v in (62,19,212))
        mini = cv2.resize(frame[top:top+size,left:left+size],(283,283),interpolation=cv2.INTER_CUBIC)
        mini = self.contrast.apply(cv2.cvtColor(mini,cv2.COLOR_BGR2GRAY))
        points,descriptors = self.sift.detectAndCompute(mini,None)
        result = self._match(points,descriptors,283,self.prior is not None)
        if result.x is None and self.prior is not None:
            result = self._match(points,descriptors,283,False)
        if result.x is not None:
            self.prior = result.x,result.z
        return Position(result.x,result.z,result.mode,result.good_matches,result.inliers,result.inlier_ratio,
            result.reprojection_error_pixels,result.query_coverage,(perf_counter()-started)*1000,result.reason)
