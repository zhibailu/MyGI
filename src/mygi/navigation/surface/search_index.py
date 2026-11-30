"""Numeric indexes shared by offline assembly and optional action filtering."""
import numpy as np
from scipy.sparse import csr_matrix


def search_arrays(edges,seconds,states):
    order=np.lexsort((seconds,edges[:,1],edges[:,0]));pairs=edges[order]
    first=np.r_[True,np.any(pairs[1:]!=pairs[:-1],axis=1)] if len(order) else np.empty(0,bool)
    winners=order[first]
    matrix=csr_matrix((seconds[winners],(edges[winners,0],edges[winners,1])),shape=(states,states))
    outgoing=np.argsort(edges[:,0],kind='stable')
    return dict(matrix_data=matrix.data,matrix_indices=matrix.indices,matrix_indptr=matrix.indptr,
                winner_edges=winners,out_order=outgoing,
                out_offsets=np.r_[0,np.cumsum(np.bincount(edges[:,0],minlength=states))])
