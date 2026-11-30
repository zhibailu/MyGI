"""Local image identity; coarse box-derived world positions are not evidence."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from mygi.perception.flowers import FlowerTracker, FlowerBox, PlantTrack, association_cost
from mygi.world.heading import angle_delta


class LocalFlowerTracker(FlowerTracker):
    """Retain the tracker API, but associate in both image dimensions.

    Optical flow corroborates a turn. Short detection gaps retain the last
    measured box/yaw, not a guessed world coordinate that can join distant
    plants or HUD rectangles. No permanent physical-plant identity is claimed.
    """
    def __init__(self):
        super().__init__()
        self.observed_heading = {}
        self.detected_at = {}
        self.flow_only = set()

    def reset_view(self):
        super().reset_view()
        self.observed_heading.clear()
        self.detected_at.clear()
        self.flow_only.clear()

    def update(self, boxes, pose, frame=None, *, heading=None):
        self.frame += 1
        gray = None if frame is None else cv2.cvtColor(cv2.resize(frame,(1920,1080)),cv2.COLOR_BGR2GRAY)
        recent = [t for t in self.tracks.values() if t.seen>=0 and self.frame-t.seen<=8]
        flows = {}
        if gray is not None and self.previous_gray is not None:
            for track in recent:
                if track.seen != self.frame-1:
                    continue
                b=track.box
                mask=np.zeros_like(gray)
                cv2.rectangle(mask,(max(0,round(b.x0)),max(0,round(b.y0))),
                              (min(1919,round(b.x1)),min(1079,round(b.y1))),255,-1)
                points=cv2.goodFeaturesToTrack(self.previous_gray,24,.03,4,mask=mask)
                if points is None or len(points)<4:
                    continue
                moved,valid,error=cv2.calcOpticalFlowPyrLK(self.previous_gray,gray,points,None,
                    winSize=(41,41),maxLevel=4)
                if moved is None or valid is None or error is None:
                    continue
                back,back_valid,_=cv2.calcOpticalFlowPyrLK(gray,self.previous_gray,moved,None,
                    winSize=(41,41),maxLevel=4)
                if back is None or back_valid is None:
                    continue
                valid=(valid.ravel()>0)&(back_valid.ravel()>0)&(error.ravel()<18)&(
                    np.linalg.norm((back-points).reshape(-1,2),axis=1)<1.5)
                if valid.sum()>=4:
                    flows[track.id]=np.array([b.cx,(b.y0+b.y1)/2])+np.median(
                        (moved-points).reshape(-1,2)[valid],axis=0)
        pairs=[]
        for i,box in enumerate(boxes):
            center=np.array([box.cx,(box.y0+box.y1)/2])
            for track in recent:
                b=track.box
                if not .4<=box.height/max(b.height,1.)<=2.5:
                    continue
                vertical=abs(center[1]-(b.y0+b.y1)/2)/max(40.,.5*max(box.height,b.height))
                if track.id in flows:
                    cost=float(np.linalg.norm(center-flows[track.id]))/max(40.,.5*max(box.height,b.height))
                    if cost<1.:
                        pairs.append((cost-1.,i,track.id))
                    # A stem/background flow can disagree with the detected
                    # flower. It is corroboration, not a veto of box geometry.
                # Approaching a plant can move its box vertically by more
                # than half its height. A verified image flow is evidence for
                # that motion; the static-box gate applies only to fallback.
                if vertical>=1.:
                    continue
                before=self.observed_heading.get(track.id)
                turn=angle_delta(heading,before) if heading is not None and before is not None else 0.
                angular=association_cost(b,box,turn)
                if angular<4.:
                    pairs.append((vertical+angular/4.,i,track.id))
        # Match the whole flower set. A greedy low-cost pair can steal the
        # only viable continuation of another plant in a tightly packed row.
        assigned = {}
        if boxes and recent:
            columns = {t.id:i for i,t in enumerate(recent)}
            unmatched = 3*(len(boxes)+len(recent))+1.
            costs = np.full((len(boxes),len(recent)+len(boxes)), unmatched)
            costs[:,:len(recent)] = unmatched*3
            for cost,i,track_id in pairs:
                column = columns[track_id]
                costs[i,column] = min(costs[i,column],cost)
            rows,cols = linear_sum_assignment(costs)
            assigned = {int(i):recent[j].id for i,j in zip(rows,cols)
                        if j<len(recent) and costs[i,j]<unmatched}
        visible=[]
        self.flow_only.clear()
        for i,box in enumerate(boxes):
            partial=False
            if i in assigned:
                track=self.tracks[assigned[i]]
                track.hits+=1
                old=track.box
                # A head-only detection retains identity but cannot move the
                # estimated root upward. Use verified full-box flow until the
                # detector supplies the stem again.
                overlap=max(0.,min(old.x1,box.x1)-max(old.x0,box.x0))*max(0.,min(old.y1,box.y1)-max(old.y0,box.y0))
                area=(box.x1-box.x0)*box.height
                partial=(box.height<.7*old.height and overlap/max(1.,area)>.8 and
                         abs(box.y0-old.y0)<.3*old.height)
                if partial:
                    delta=flows.get(track.id,np.array([old.cx,(old.y0+old.y1)/2]))-[old.cx,(old.y0+old.y1)/2]
                    box=FlowerBox(old.x0+delta[0],old.y0+delta[1],old.x1+delta[0],old.y1+delta[1],old.confidence)
                    self.flow_only.add(track.id)
            else:
                track=PlantTrack(len(self.tracks)+1,None,box)
                self.tracks[track.id]=track
            track.box,track.seen=box,self.frame
            if not partial:
                self.detected_at[track.id]=self.frame
            self.observed_heading[track.id]=heading
            visible.append(track)
        # A missed YOLO box is not a missed image. Continue only previously
        # detected tracks with verified bidirectional flow, for at most eight
        # frames since the last actual detection. Flow never creates a plant.
        assigned_ids={t.id for t in visible}
        for track in recent:
            if (track.id in assigned_ids or track.id not in flows or
                    self.frame-self.detected_at[track.id]>8):
                continue
            b=track.box
            dx,dy=flows[track.id]-[b.cx,(b.y0+b.y1)/2]
            track.box=FlowerBox(b.x0+dx,b.y0+dy,b.x1+dx,b.y1+dy,b.confidence)
            track.seen=self.frame
            self.observed_heading[track.id]=heading
            self.flow_only.add(track.id)
            visible.append(track)
        self.previous_gray,self.previous_heading=gray,heading
        return visible
