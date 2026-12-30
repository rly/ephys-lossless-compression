#include "rp6.c"
// residuals of a stream, in channel order, before the split
int residuals(const uint8_t*in,int16_t*R){ uint32_t q[2]; memcpy(q,in,8); uint8_t*bl=calloc(q[0]+8,1); ZSTD_DCtx*cx=ZSTD_createDCtx(); ZSTD_decompressDCtx(cx,bl,q[0],in+8,q[1]); in+=8+q[1]; Ctx c; if(setup(&c,bl,q[0])) return 1; int T=c.h.T,C=c.h.C,B=c.h.B,NS=c.h.NS,nb=c.nb,ng=c.ng; uint8_t*pl=malloc(2*(size_t)B*C+64);
 for(int t=0;t<T;t+=B){ int n=T-t<B?T-t:B; size_t N=(size_t)n*C,m=N/ng,gs=(size_t)n*NS*4; uint8_t*hi=pl+N; int s=*in++; const uint8_t*low=in; in+=lowlen(N,s); for(int g=0;g<=ng;g++){ uint32_t z; memcpy(&z,in,4); ZSTD_decompressDCtx(cx,g<ng?pl+g*m:hi,g<ng?m:N,in+4,z); in+=4+z; } if(s) split_off(pl,hi,N,s,low);
  for(int i=0;i<n;i++) for(int r=0;r<NS;r++) for(int b=0;b<nb;b++){ int k=c.rk[16*r+b]; size_t o=c.h.grp?(size_t)(k>>2)*gs+((size_t)i*NS+r)*4+(k&3):(size_t)i*C+r*nb+b; unsigned z=pl[o]|hi[o]<<8; R[(size_t)(t+i)*C+b*NS+r]=(int16_t)((z>>1)^-(z&1)); } } return 0; }
