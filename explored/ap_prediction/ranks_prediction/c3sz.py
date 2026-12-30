from com import *
Z=zstandard.ZstdCompressor(level=1)
def zz(R): R=np.rint(R).astype(np.int32); return ((R<<1)^(R>>31)).astype(np.uint16)
def size(z,order,ng,B=2000):
    """bits per sample of the byte planes with columns in `order`, cut in ng groups; the high plane is not grouped"""
    n=0; T,C=z.shape; o=z[:,order]
    for t in range(0,T,B):
        w=o[t:t+B]; n+=len(Z.compress((w>>8).astype(np.uint8).tobytes()))
        for g in range(ng): n+=len(Z.compress(np.ascontiguousarray(w[:,C*g//ng:C*(g+1)//ng]).astype(np.uint8).tobytes()))
    return 8*n/z.size
