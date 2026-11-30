"""Goal-directed discovery, then improvement with independent lower bounds."""
from heapq import heappop,heappush
from itertools import count
from collections import deque


class SearchWork:
    def __init__(self):
        self.serial=count();self.active={};self.bounds=[];self.estimates={};self.lanes=deque()
        self.optimizing=False;self.bound_turn=True

    def prioritize_bounds(self):
        """After finding an itinerary, spend remaining work on shorter ones."""
        self.optimizing=True

    def push(self,bound,kind,payload,backward,*,estimate=None,refinement=0,preferred=False,lane='default'):
        identity=next(self.serial)
        self.active[identity]=(float(bound),identity,kind,payload,backward)
        estimate=float(bound if estimate is None else estimate)
        heappush(self.bounds,(float(bound),estimate,identity))
        if lane not in self.estimates:
            self.estimates[lane]=[];self.lanes.append(lane)
        heappush(self.estimates[lane],(not preferred,estimate,refinement,identity))

    @property
    def minimum(self):
        while self.bounds and self.bounds[0][2] not in self.active:heappop(self.bounds)
        return self.bounds[0][0] if self.bounds else float('inf')

    def peek(self):
        if self.optimizing and self.bound_turn:
            self.minimum
            if self.bounds:return self.active[self.bounds[0][2]]
            raise IndexError('Empty search work')
        while self.lanes:
            heap=self.estimates[self.lanes[0]]
            while heap and heap[0][3] not in self.active:heappop(heap)
            if heap:return self.active[heap[0][3]]
            del self.estimates[self.lanes.popleft()]
        raise IndexError('Empty search work')

    def pop(self):
        row=self.peek()
        if self.optimizing and self.bound_turn:heappop(self.bounds)
        else:
            heappop(self.estimates[self.lanes[0]])
            self.lanes.rotate(-1)
        del self.active[row[1]]
        if self.optimizing:self.bound_turn=not self.bound_turn
        return row

    def __bool__(self):return bool(self.active)
    def __iter__(self):return iter(self.active.values())
