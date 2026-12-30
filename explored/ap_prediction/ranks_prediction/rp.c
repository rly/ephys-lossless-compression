// Ranks + prediction prototype ("rp"): exploratory, not a format proposal.
// Decoder and encoder kernels for AVX2 and NEON. Rows of a chunk are predicted in converter-slot order from K taps per channel.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>
#define FB 10          // fractional bits of the weights
#define VS 96          // site rows kept per time step: one copy of the block shifted down, itself, one shifted up
#define INL __attribute__((always_inline)) static inline
#if defined(__AVX2__)
#include <immintrin.h>
typedef __m256i V; typedef struct { __m256i a,b; } A32;
INL V ld(const int16_t*p){return _mm256_loadu_si256((const void*)p);} INL void st(int16_t*p,V v){_mm256_storeu_si256((void*)p,v);}
INL V vand(V a,V b){return _mm256_and_si256(a,b);} INL V vadd(V a,V b){return _mm256_add_epi16(a,b);} INL V vsub(V a,V b){return _mm256_sub_epi16(a,b);} INL V dup(int16_t x){return _mm256_set1_epi16(x);}
INL V up(V v){return _mm256_alignr_epi8(v,_mm256_permute2x128_si256(v,v,0x08),14);} INL V dn(V v){return _mm256_alignr_epi8(_mm256_permute2x128_si256(v,v,0x81),v,2);}
INL A32 ldo(const int32_t*p){A32 r={_mm256_loadu_si256((const void*)p),_mm256_loadu_si256((const void*)(p+8))};return r;}
INL A32 mac(A32 s,V f0,V f1,const int16_t*w){ s.a=_mm256_add_epi32(s.a,_mm256_madd_epi16(_mm256_unpacklo_epi16(f0,f1),ld(w))); s.b=_mm256_add_epi32(s.b,_mm256_madd_epi16(_mm256_unpackhi_epi16(f0,f1),ld(w+16))); return s;}
INL void zzsplit(V r,uint8_t*l,uint8_t*u){
  V z=_mm256_xor_si256(_mm256_slli_epi16(r,1),_mm256_srai_epi16(r,15)); __m128i a=_mm256_castsi256_si128(z),b=_mm256_extracti128_si256(z,1),m=_mm_set1_epi16(255);
  _mm_storeu_si128((void*)l,_mm_packus_epi16(_mm_and_si128(a,m),_mm_and_si128(b,m))); _mm_storeu_si128((void*)u,_mm_packus_epi16(_mm_srli_epi16(a,8),_mm_srli_epi16(b,8)));
}
INL V fin(A32 s){return _mm256_packs_epi32(_mm256_srai_epi32(s.a,FB),_mm256_srai_epi32(s.b,FB));}
INL int32_t hsum(V v){ v=_mm256_madd_epi16(v,_mm256_set1_epi16(1)); __m128i x=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1)); x=_mm_add_epi32(x,_mm_shuffle_epi32(x,0x4e)); x=_mm_add_epi32(x,_mm_shuffle_epi32(x,0xb1)); return _mm_cvtsi128_si32(x);}
INL V unzz(const uint8_t*l,const uint8_t*u){ V z=_mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const void*)l)),_mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const void*)u)),8)); return _mm256_xor_si256(_mm256_srli_epi16(z,1),_mm256_sub_epi16(_mm256_setzero_si256(),_mm256_and_si256(z,_mm256_set1_epi16(1))));}
static void prepw(const int16_t*w,int16_t*o){ V a=ld(w),b=ld(w+16); st(o,_mm256_unpacklo_epi16(a,b)); st(o+16,_mm256_unpackhi_epi16(a,b)); }
static const int OO[16]={0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15};
typedef __m128i V8; 
#define L8(p) _mm_loadu_si128((const void*)(p))
#define S8(p,v) _mm_storeu_si128((void*)(p),v)
#define Z1_16 _mm_unpacklo_epi16
#define Z2_16 _mm_unpackhi_epi16
#define Z1_32 _mm_unpacklo_epi32
#define Z2_32 _mm_unpackhi_epi32
#define Z1_64 _mm_unpacklo_epi64
#define Z2_64 _mm_unpackhi_epi64
#elif defined(__aarch64__)
#include <arm_neon.h>
typedef int16x8x2_t V; typedef int32x4x4_t A32;
INL V ld(const int16_t*p){V r={{vld1q_s16(p),vld1q_s16(p+8)}};return r;} INL void st(int16_t*p,V v){vst1q_s16(p,v.val[0]);vst1q_s16(p+8,v.val[1]);}
#define OP2(n,f) INL V n(V a,V b){V r={{f(a.val[0],b.val[0]),f(a.val[1],b.val[1])}};return r;}
OP2(vand,vandq_s16) OP2(vadd,vaddq_s16) OP2(vsub,vsubq_s16)
INL V dup(int16_t x){V r={{vdupq_n_s16(x),vdupq_n_s16(x)}};return r;}
INL V up(V v){int16x8_t z=vdupq_n_s16(0);V r={{vextq_s16(z,v.val[0],7),vextq_s16(v.val[0],v.val[1],7)}};return r;} INL V dn(V v){int16x8_t z=vdupq_n_s16(0);V r={{vextq_s16(v.val[0],v.val[1],1),vextq_s16(v.val[1],z,1)}};return r;}
INL A32 ldo(const int32_t*p){A32 r={{vld1q_s32(p),vld1q_s32(p+4),vld1q_s32(p+8),vld1q_s32(p+12)}};return r;}
INL A32 mac1(A32 s,V f,V w){ s.val[0]=vmlal_s16(s.val[0],vget_low_s16(f.val[0]),vget_low_s16(w.val[0])); s.val[1]=vmlal_high_s16(s.val[1],f.val[0],w.val[0]); s.val[2]=vmlal_s16(s.val[2],vget_low_s16(f.val[1]),vget_low_s16(w.val[1])); s.val[3]=vmlal_high_s16(s.val[3],f.val[1],w.val[1]); return s;}
INL A32 mac(A32 s,V f0,V f1,const int16_t*w){return mac1(mac1(s,f0,ld(w)),f1,ld(w+16));}
INL void zzsplit(V r,uint8_t*l,uint8_t*u){
  int8x16_t z0=vreinterpretq_s8_s16(veorq_s16(vshlq_n_s16(r.val[0],1),vshrq_n_s16(r.val[0],15))),z1=vreinterpretq_s8_s16(veorq_s16(vshlq_n_s16(r.val[1],1),vshrq_n_s16(r.val[1],15)));
  vst1q_u8(l,vreinterpretq_u8_s8(vuzp1q_s8(z0,z1))); vst1q_u8(u,vreinterpretq_u8_s8(vuzp2q_s8(z0,z1)));
}
INL V fin(A32 s){V r={{vqmovn_high_s32(vqmovn_s32(vshrq_n_s32(s.val[0],FB)),vshrq_n_s32(s.val[1],FB)),vqmovn_high_s32(vqmovn_s32(vshrq_n_s32(s.val[2],FB)),vshrq_n_s32(s.val[3],FB))}};return r;}
INL int32_t hsum(V v){return vaddlvq_s16(v.val[0])+vaddlvq_s16(v.val[1]);}
INL V unzz(const uint8_t*l,const uint8_t*u){ uint8x16_t a=vld1q_u8(l),b=vld1q_u8(u); uint8x16x2_t z=vzipq_u8(a,b); V r; for(int i=0;i<2;i++){ uint16x8_t q=vreinterpretq_u16_u8(z.val[i]); r.val[i]=veorq_s16(vreinterpretq_s16_u16(vshrq_n_u16(q,1)),vnegq_s16(vreinterpretq_s16_u16(vandq_u16(q,vdupq_n_u16(1)))));} return r;}
static void prepw(const int16_t*w,int16_t*o){memcpy(o,w,64);}
static const int OO[16]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
typedef int16x8_t V8;
#define L8(p) vld1q_s16(p)
#define S8(p,v) vst1q_s16(p,v)
#define Z1_16 vzip1q_s16
#define Z2_16 vzip2q_s16
#define Z32(f,a,b) vreinterpretq_s16_s32(f(vreinterpretq_s32_s16(a),vreinterpretq_s32_s16(b)))
#define Z1_32(a,b) Z32(vzip1q_s32,a,b)
#define Z2_32(a,b) Z32(vzip2q_s32,a,b)
#define Z64(f,a,b) vreinterpretq_s16_s64(f(vreinterpretq_s64_s16(a),vreinterpretq_s64_s16(b)))
#define Z1_64(a,b) Z64(vzip1q_s64,a,b)
#define Z2_64(a,b) Z64(vzip2q_s64,a,b)
#else
#error "AVX2 or NEON only"
#endif
typedef struct { int32_t T,C,NS,P,K,G,B,tab; } Hd;         // tab: 0 values as they are, 1 ranks, 2 a step and an offset for each channel
typedef struct { int32_t off; int16_t lag,cm; } Tap;
typedef struct { Hd h; int nb,ncm; Tap tp[32*16]; uint8_t need[32]; int16_t*w; int32_t off[32*16]; int16_t perm[512]; int32_t gb[65];
  int32_t ib[512]; int16_t mean[512],g[512]; int32_t d[512],o[512],e[512]; uint32_t nx; const uint8_t*xp; uint8_t*c8; uint16_t*c16; int16_t*H; int32_t S[8*32]; } Ctx;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
// blob: taps (P*K pairs of int8), weights as two byte planes (NS*K*nb), offsets (C int32 planes), perm (G>1), ranks: v0 (C int16), length (C uint16-1), bitmaps
static int setup(Ctx*c,const uint8_t*p,size_t len){ const uint8_t*e=p+len; Hd*h=&c->h; if(len<sizeof*h) return 1; memcpy(h,p,sizeof*h); p+=sizeof*h;
  if(h->NS<1||h->NS>32||h->K<2||h->K>16||(h->K&1)||h->P<1||h->P>16||h->NS%h->P||h->C<1||h->C%h->NS||h->C/h->NS>16||h->G<1||h->G>64||h->B<1||h->T<1) return 1;
  int NS=h->NS,K=h->K,P=h->P,C=h->C,per=NS/P,nb=c->nb=C/NS; size_t nw=(size_t)NS*K*nb; if((size_t)(e-p)<2*(size_t)P*K+2*nw+6*(size_t)C+(h->G>1?2*(size_t)C:0)+(h->tab?4*(size_t)C:0)||h->tab<0||h->tab>2||(h->tab==2&&(size_t)(e-p)<2*(size_t)P*K+2*nw+6*(size_t)C+(h->G>1?2*(size_t)C:0)+14*(size_t)C)) return 1;
  memset(c->need,0,32); c->ncm=0; memset(c->S,0,sizeof c->S);
  for(int s=0;s<NS;s++) for(int k=0;k<K;k++){ int j=(s/per)*K+k; int d=(int8_t)p[2*j],l=(int8_t)p[2*j+1]; Tap z={0,0,0}; if(l<0){ if(d<1||d>4||((d<3)&&s/per==0)) return 1; z.cm=(int16_t)d; c->ncm=1; } else { int q=s+d; if(l>4||q< -NS||q>=2*NS) return 1; z.lag=(int16_t)l; z.off=q*16; if(q<0) c->need[q+NS]|=2; if(q>=NS) c->need[q-NS]|=1; } c->tp[s*K+k]=z; }
  p+=2*P*K; int16_t raw[32]; c->w=aligned_alloc(64,((size_t)NS*K*32+63)/64*64);
  for(int s=0;s<NS;s++) for(int k=0;k<K;k+=2){ memset(raw,0,64); for(int u=0;u<2;u++) for(int b=0;b<nb;b++){ size_t i=((size_t)s*K+k+u)*nb+b; raw[u*16+b]=(int16_t)(p[i]|p[nw+i]<<8); } prepw(raw,c->w+(s*K+k)*16); }
  p+=2*nw; for(int s=0;s<NS;s++) for(int i=0;i<16;i++){ int b=OO[i]; int32_t v=0; if(b<nb){ int ch=b*NS+s; for(int z=0;z<4;z++) v|=(int32_t)((uint32_t)p[z*C+ch]<<(8*z)); } c->off[s*16+i]=v; } p+=4*C; for(int i=0;i<C;i++) c->mean[i]=(int16_t)(p[i]|p[C+i]<<8); p+=2*C;
  if(h->G>1){ memcpy(c->perm,p,2*C); p+=2*C; for(int i=0;i<C;i++) if(c->perm[i]<0||c->perm[i]>=NS*16) return 1; } for(int g=0;g<=h->G;g++) c->gb[g]=(int32_t)((int64_t)C*g/h->G);
  c->c8=0;c->c16=0; if(h->tab==2) for(int i=0;i<C;i++){ uint32_t d=0,o=0,r=0; c->g[i]=(int16_t)(p[i]|p[C+i]<<8); for(int z=0;z<4;z++){ d|=(uint32_t)p[(2+z)*C+i]<<(8*z); o|=(uint32_t)p[(6+z)*C+i]<<(8*z); r|=(uint32_t)p[(10+z)*C+i]<<(8*z); } c->d[i]=(int32_t)d; c->o[i]=(int32_t)o; c->e[i]=(int32_t)r; }
  c->nx=0; if(h->tab==2){ p+=14*(size_t)C; if((size_t)(e-p)<4) return 1; memcpy(&c->nx,p,4); p+=4; if(c->nx>(size_t)(e-p)/5) return 1; c->xp=p; }
  if(h->tab==1){ const uint8_t*v0=p,*ln=p+2*C; p+=4*C; size_t tot=0,big=0; for(int i=0;i<C;i++) tot+=(size_t)(ln[i]|ln[C+i]<<8)+1; if((size_t)(e-p)<(tot+7)/8) return 1;
    c->c16=malloc(2*tot+16); size_t bit=0,o=0; for(int i=0;i<C;i++){ int L=(ln[i]|ln[C+i]<<8)+1; int v=(int16_t)(v0[i]|v0[C+i]<<8); c->ib[i]=(int32_t)o-v; size_t o0=o;
      // 56 bits of the bitmap at a time, so that long runs of unused codes cost almost nothing; the caller leaves 8 readable bytes after the blob
      for(int j=0;j<L;j+=56,bit+=56){ uint64_t x; memcpy(&x,p+(bit>>3),8); x>>=bit&7; int m=L-j<56?L-j:56; x&=~0ull>>(64-m); while(x){ c->c16[o]=(uint16_t)(j+__builtin_ctzll(x)-(int)(o-o0)); o++; x&=x-1; } }
      bit=bit-(size_t)((L+55)/56*56)+(size_t)L; if((size_t)L-(o-o0)>big) big=(size_t)L-(o-o0); }
    if(big<256){ c->c8=malloc(o+16); for(size_t i=0;i<o;i++) c->c8[i]=(uint8_t)c->c16[i]; free(c->c16); c->c16=0; } }
  c->H=aligned_alloc(64,8*VS*16*2); return 0; }
// every tile starts from a history that holds each channel's mean, so that it decodes on its own
static void start(Ctx*c){ int NS=c->h.NS,C=c->h.C,per=NS/c->h.P; memset(c->H,0,8*VS*16*2); memset(c->S,0,sizeof c->S);
  for(int l=0;l<8;l++) for(int i=0;i<C;i++){ int s=i%NS,b=i/NS; int16_t*h=c->H+(size_t)l*VS*16+NS*16+s*16,m=c->mean[i]; h[b]=m; if(b) h[NS*16+b-1]=m; if(b+1<16) h[b+1-NS*16]=m; c->S[l*32+s/per]+=m; c->S[l*32+16]+=m; } }
// value = floor((step*k+offset+-e)/2^SH) for grid index k, with step = g*2^SH+d, where d*k has to fit in 32 bits. The sign of e is that of k: with e > 0,
// halves round away from zero, as in Open Ephys, although the step is only known to 2^-SH.
#define SH 20
INL void step16(int16_t*restrict y,const Ctx*c,int C){ int j=0;
#if defined(__AVX2__)
  for(;j+16<=C;j+=16){ __m256i k=_mm256_loadu_si256((const void*)(y+j)),a=_mm256_cvtepi16_epi32(_mm256_castsi256_si128(k)),b=_mm256_cvtepi16_epi32(_mm256_extracti128_si256(k,1));
    a=_mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(a,ldo(c->d+j).a),ldo(c->o+j).a),_mm256_xor_si256(ldo(c->e+j).a,_mm256_srai_epi32(a,31))),SH); b=_mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(b,ldo(c->d+j).b),ldo(c->o+j).b),_mm256_xor_si256(ldo(c->e+j).b,_mm256_srai_epi32(b,31))),SH);
    _mm256_storeu_si256((void*)(y+j),_mm256_add_epi16(_mm256_mullo_epi16(k,ld(c->g+j)),_mm256_permute4x64_epi64(_mm256_packs_epi32(a,b),0xd8))); }
#else
  for(;j+8<=C;j+=8){ int16x8_t k=vld1q_s16(y+j); int32x4_t kl=vmovl_s16(vget_low_s16(k)),kh=vmovl_high_s16(k),a=vmlaq_s32(vld1q_s32(c->o+j),kl,vld1q_s32(c->d+j)),b=vmlaq_s32(vld1q_s32(c->o+j+4),kh,vld1q_s32(c->d+j+4));
    a=vaddq_s32(a,veorq_s32(vld1q_s32(c->e+j),vshrq_n_s32(kl,31))); b=vaddq_s32(b,veorq_s32(vld1q_s32(c->e+j+4),vshrq_n_s32(kh,31)));
    vst1q_s16(y+j,vmlaq_s16(vqmovn_high_s32(vqmovn_s32(vshrq_n_s32(a,SH)),vshrq_n_s32(b,SH)),k,vld1q_s16(c->g+j))); }
#endif
  for(;j<C;j++) y[j]=(int16_t)(y[j]*c->g[j]+((int32_t)((uint32_t)y[j]*(uint32_t)c->d[j]+(uint32_t)c->o[j]+(uint32_t)(c->e[j]^(y[j]>>15)))>>SH)); }
// value = rank + number of unused codes below it, from a 16-bit table
INL void look16(int16_t*restrict y,const uint16_t*restrict cr,const int32_t*restrict ib,int C){ for(int j=0;j<C;j++) y[j]=(int16_t)(y[j]+cr[ib[j]+y[j]]); }
static void done(Ctx*c){ free(c->w);free(c->c8);free(c->c16);free(c->H); }
INL void kern(Ctx*c,int enc,int n,int t0,const int16_t*X,int16_t*Y,uint8_t*lo,uint8_t*hi,const int K,const int NS){
  const int C=c->h.C,P=c->h.P,per=NS/P,N=C/P,nb=c->nb,G=c->h.G,ncm=c->ncm; int16_t mk[16]; for(int i=0;i<16;i++) mk[i]=i<nb?-1:0; const V mask=ld(mk);
  int16_t R[512+16],tmp[512+32]; memset(R,0,sizeof R);
  for(int i=0;i<n;i++){ int t=t0+i; int16_t*hs[5]; for(int l=0;l<5;l++) hs[l]=c->H+(size_t)((t-l)&7)*VS*16+NS*16; int32_t*s0=c->S+(t&7)*32,*s1=c->S+((t-1)&7)*32,tot=0;
    const uint8_t*l1=lo+(size_t)i*C,*u1=hi+(size_t)i*C;
    if(!enc&&G>1){ for(int g=0;g<G;g++){ int w=c->gb[g+1]-c->gb[g]; const uint8_t*l=lo+(size_t)c->gb[g]*n+(size_t)i*w,*u=hi+(size_t)c->gb[g]*n+(size_t)i*w; for(int j=0;j<w;j+=16) st(tmp+c->gb[g]+j,unzz(l+j,u+j)); } for(int j=0;j<C;j++) R[c->perm[j]]=tmp[j]; }
    const int16_t*x=enc?X+(size_t)i*C:0;
    for(int s=0;s<NS;s++){ int p=s/per; const Tap*q=c->tp+s*K; const int16_t*w=c->w+s*K*16; A32 a=ldo(c->off+16*s); V f[2];
      for(int k=0;k<K;k+=2){ for(int u=0;u<2;u++){ Tap z=q[k+u]; if(__builtin_expect(!z.cm,1)) f[u]=ld(hs[z.lag]+z.off); else { int64_t v; if(z.cm==1) v=(int64_t)s0[p-1]*(65536/N); else if(z.cm==2){ int32_t y=0; for(int o=0;o<p;o++) y+=s0[o]; v=(int64_t)y*(65536/(N*p)); } else if(z.cm==3) v=(int64_t)s1[p]*(65536/N); else v=(int64_t)s1[16]*(65536/C); f[u]=dup((int16_t)((v+32768)>>16)); } }
        a=mac(a,f[0],f[1],w+k*16); }
      V pr=fin(a),v; if(enc){ int16_t col[16]={0}; for(int b=0;b<nb;b++) col[b]=x[b*NS+s]; v=ld(col); V d=vsub(v,pr); if(G==1&&!Y&&(nb==16||i+1<n)) zzsplit(d,lo+(size_t)i*C+s*nb,hi+(size_t)i*C+s*nb); else st(R+16*s,d); } else v=vadd(pr,G>1?ld(R+16*s):unzz(l1+s*nb,u1+s*nb));
      v=vand(v,mask); int16_t*h=hs[0]+s*16; st(h,v); if(c->need[s]&1) st(h+NS*16,vand(dn(v),mask)); if(c->need[s]&2) st(h-NS*16,up(v));
      if(ncm){ if(s%per==0) s0[p]=0; int32_t z=hsum(v); s0[p]+=z; tot+=z; } }
    s0[16]=tot;
    if(enc){ if(G==1&&!Y&&(nb==16||i+1<n)) continue; if(G>1){ for(int g=0;g<G;g++){ int w=c->gb[g+1]-c->gb[g]; uint8_t*l=lo+(size_t)c->gb[g]*n+(size_t)i*w,*u=hi+(size_t)c->gb[g]*n+(size_t)i*w; for(int j=0;j<w;j++){ int16_t r=R[c->perm[c->gb[g]+j]]; uint16_t z=(uint16_t)((uint16_t)(r*2)^(uint16_t)(r>>15)); l[j]=(uint8_t)z; u[j]=(uint8_t)(z>>8); } } }
      else for(int s=0;s<NS;s++) for(int b=0;b<nb;b++){ int16_t r=R[16*s+b]; uint16_t z=(uint16_t)((uint16_t)(r*2)^(uint16_t)(r>>15)); lo[(size_t)i*C+s*nb+b]=(uint8_t)z; hi[(size_t)i*C+s*nb+b]=(uint8_t)(z>>8); } if(Y) for(int s=0;s<NS;s++) for(int b=0;b<nb;b++) Y[(size_t)i*C+b*NS+s]=R[16*s+b]; continue; }
    int16_t*y=Y+(size_t)i*C,*h=hs[0];
    if((NS&7)==0) for(int s=0;s<NS;s+=8) for(int half=0;half<(nb+7)/8;half++){ V8 a[8],b[8]; for(int k=0;k<8;k++) a[k]=L8(h+(s+k)*16+8*half);
        for(int k=0;k<4;k++){ b[2*k]=Z1_16(a[2*k],a[2*k+1]); b[2*k+1]=Z2_16(a[2*k],a[2*k+1]); }
        a[0]=Z1_32(b[0],b[2]);a[1]=Z2_32(b[0],b[2]);a[2]=Z1_32(b[1],b[3]);a[3]=Z2_32(b[1],b[3]);a[4]=Z1_32(b[4],b[6]);a[5]=Z2_32(b[4],b[6]);a[6]=Z1_32(b[5],b[7]);a[7]=Z2_32(b[5],b[7]);
        for(int k=0;k<4;k++){ int m=half*8+2*k; if(m<nb) S8(y+m*NS+s,Z1_64(a[k],a[k+4])); if(m+1<nb) S8(y+(m+1)*NS+s,Z2_64(a[k],a[k+4])); } }
    else for(int b=0;b<nb;b++) for(int s=0;s<NS;s++) y[b*NS+s]=h[s*16+b];
    if(c->c8){ const uint8_t*cr=c->c8; const int32_t*ib=c->ib; for(int j=0;j<C;j++) y[j]=(int16_t)(y[j]+cr[ib[j]+y[j]]); }
    else if(c->c16) look16(y,c->c16,c->ib,C);
    else if(c->h.tab==2) step16(y,c,C);
  } }
static void go(Ctx*c,int enc,int n,int t0,const int16_t*X,int16_t*Y,uint8_t*lo,uint8_t*hi){ int K=c->h.K,NS=c->h.NS;
  if(!enc&&NS==24&&K==6) kern(c,0,n,t0,X,Y,lo,hi,6,24); else if(!enc&&NS==24&&K==8) kern(c,0,n,t0,X,Y,lo,hi,8,24); else if(!enc&&NS==32&&K==6) kern(c,0,n,t0,X,Y,lo,hi,6,32); else if(!enc&&NS==32&&K==8) kern(c,0,n,t0,X,Y,lo,hi,8,32); else if(enc&&NS==24&&K==6) kern(c,1,n,t0,X,Y,lo,hi,6,24); else if(enc&&NS==24&&K==8) kern(c,1,n,t0,X,Y,lo,hi,8,24); else if(enc&&NS==32&&K==6) kern(c,1,n,t0,X,Y,lo,hi,6,32); else if(enc&&NS==32&&K==8) kern(c,1,n,t0,X,Y,lo,hi,8,32); else if(!enc&&NS==8&&K==6) kern(c,0,n,t0,X,Y,lo,hi,6,8); else if(!enc&&NS==8&&K==8) kern(c,0,n,t0,X,Y,lo,hi,8,8); else if(!enc&&NS==16&&K==6) kern(c,0,n,t0,X,Y,lo,hi,6,16); else if(!enc&&NS==16&&K==8) kern(c,0,n,t0,X,Y,lo,hi,8,16); else if(enc&&NS==8&&K==6) kern(c,1,n,t0,X,Y,lo,hi,6,8); else if(enc&&NS==8&&K==8) kern(c,1,n,t0,X,Y,lo,hi,8,8); else if(enc&&NS==16&&K==6) kern(c,1,n,t0,X,Y,lo,hi,6,16); else if(enc&&NS==16&&K==8) kern(c,1,n,t0,X,Y,lo,hi,8,16); else if(enc) kern(c,1,n,t0,X,Y,lo,hi,K,NS); else kern(c,0,n,t0,X,Y,lo,hi,K,NS); }
// residuals only, for choosing the groups
int rp_resid(const uint8_t*blob,size_t len,const int16_t*Xr,int16_t*Y){ Ctx c; if(setup(&c,blob,len)) return 1; int T=c.h.T,C=c.h.C; uint8_t*a=malloc((size_t)C*2); for(int t=0;t<T;t++){ if(t%c.h.B==0) start(&c); go(&c,1,1,t%c.h.B,Xr+(size_t)t*C,Y+(size_t)t*C,a,a+C); } free(a); done(&c); return 0; }
// The split of deltazig (its SPEC.md, sections 5 and 8): the s lowest bits of each value are stored as they are, and the rest goes to the byte planes
static int split_rule(const uint8_t*lo,const uint8_t*hi,size_t n){ uint32_t h[256]={0},l[256]={0}; for(size_t i=0;i<n;i++){ h[hi[i]]++; l[lo[i]]++; } int s=0; for(;s<7;s++){ uint64_t a=0; for(int v=1<<s;v<256;v++) a+=h[v]; if(100*a<=n) break; }
  for(;s>0;s--){ double q=0; for(int u=0;u<(1<<s);u++){ double c=0; for(int v=u;v<256;v+=1<<s) c+=l[v]; q+=c*c; } if(q*(1<<s)<=1.125*(double)n*(double)n) break; } return s; }
static size_t lowlen(size_t n,int s){ return (n*(size_t)s+7)/8; }
static void split_on(uint8_t*restrict lo,uint8_t*restrict hi,size_t n,int s,uint8_t*restrict out){ size_t i=0; for(;i+8<=n;i+=8){ uint64_t b=0; for(int j=0;j<8;j++) b|=(uint64_t)(lo[i+j]&((1u<<s)-1))<<(j*s); memcpy(out,&b,s); out+=s; } if(i<n){ uint64_t b=0; for(int j=0;i+j<n;j++) b|=(uint64_t)(lo[i+j]&((1u<<s)-1))<<(j*s); memcpy(out,&b,((n-i)*s+7)/8); }
  for(i=0;i<n;i++){ unsigned z=(unsigned)lo[i]|(unsigned)hi[i]<<8; z>>=s; lo[i]=(uint8_t)z; hi[i]=(uint8_t)(z>>8); } }
#if defined(__AVX2__)
#define DEP(x,m) _pdep_u64(x,m)
#else
static inline uint64_t DEP(uint64_t x,uint64_t m){ int s=__builtin_popcountll(m&255); // spreads 8 fields of s bits to 8 bytes
  uint64_t k=(1ull<<s)-1; x=(x&((1ull<<(4*s))-1))|((x>>(4*s))<<32); x=(x&(((1ull<<(2*s))-1)*0x100000001ull))|((x&((((1ull<<(2*s))-1)<<(2*s))*0x100000001ull))<<(16-2*s)); return (x&(k*0x0001000100010001ull))|((x&((k<<s)*0x0001000100010001ull))<<(8-s)); }
#endif
static void split_off(uint8_t*restrict lo,uint8_t*restrict hi,size_t n,int s,const uint8_t*restrict in){ size_t i; for(i=0;i<n;i++) hi[i]=(uint8_t)((hi[i]<<s)|(lo[i]>>(8-s)));
  const uint64_t m=((1ull<<s)-1)*0x0101010101010101ull,k=(uint8_t)(0xff<<s)*0x0101010101010101ull; for(i=0;i+8<=n;i+=8){ uint64_t b=0,x; memcpy(&b,in,s); in+=s; memcpy(&x,lo+i,8); x=((x<<s)&k)|DEP(b,m); memcpy(lo+i,&x,8); }
  if(i<n){ uint64_t b=0; memcpy(&b,in,((n-i)*s+7)/8); for(int j=0;i+j<n;j++) lo[i+j]=(uint8_t)((lo[i+j]<<s)|((b>>(j*s))&((1u<<s)-1))); } }
#ifndef SPLIT
#define SPLIT 1
#endif
long rp_encode2(const uint8_t*blob,size_t len,const int16_t*Xr,int level,int hlevel,uint8_t*out,size_t cap);
// Xr: values already replaced by their ranks when tab=1. Output: u32 blob size, zstd(blob), then for each tile and group: low plane, high plane (u32 size + zstd)
long rp_encode(const uint8_t*blob,size_t len,const int16_t*Xr,int level,uint8_t*out,size_t cap){ return rp_encode2(blob,len,Xr,level,19,out,cap); }
long rp_encode2(const uint8_t*blob,size_t len,const int16_t*Xr,int level,int hlevel,uint8_t*out,size_t cap){ Ctx c; if(setup(&c,blob,len)) return -1; int T=c.h.T,C=c.h.C,B=c.h.B,G=c.h.G; uint8_t*o=out,*end=out+cap; uint8_t*pl=malloc(2*(size_t)B*C+64);
  ZSTD_CCtx*cx=ZSTD_createCCtx(); size_t z=ZSTD_compressCCtx(cx,o+8,end-o-8,blob,len,hlevel); if(ZSTD_isError(z)) return -2; uint32_t q[2]={(uint32_t)len,(uint32_t)z}; memcpy(o,q,8); o+=8+z; int rule=1;
  for(int t=0;t<T;t+=B){ int n=T-t<B?T-t:B; uint8_t*hi=pl+(size_t)n*C; start(&c); go(&c,1,n,0,Xr+(size_t)t*C,0,pl,hi); int s=SPLIT&&G==1&&rule?split_rule(pl,hi,(size_t)n*C):0;
    // as in deltazig, the first tile is also coded with the split of the rule, which is then used only if it does not make that tile longer
    if(t==0&&s){ size_t N=(size_t)n*C,bd=ZSTD_compressBound(N); uint8_t*sv=malloc(2*N),*tmp=malloc(bd+N); memcpy(sv,pl,2*N); size_t a=ZSTD_compressCCtx(cx,tmp,bd,pl,N,level)+ZSTD_compressCCtx(cx,tmp,bd,hi,N,level); split_on(pl,hi,N,s,tmp); size_t b=lowlen(N,s)+ZSTD_compressCCtx(cx,tmp,bd,pl,N,level)+ZSTD_compressCCtx(cx,tmp,bd,hi,N,level); memcpy(pl,sv,2*N); free(sv); free(tmp); if(b>a){ rule=0; s=0; } }
    *o++=(uint8_t)s; if(s){ size_t ll=lowlen((size_t)n*C,s); if((size_t)(end-o)<ll+16) return -4; split_on(pl,hi,(size_t)n*C,s,o); o+=ll; }
    for(int g=0;g<G;g++) for(int k=0;k<2;k++){ size_t m=(size_t)n*(c.gb[g+1]-c.gb[g]); z=ZSTD_compressCCtx(cx,o+4,end-o-4,(k?hi:pl)+(size_t)c.gb[g]*n,m,level); if(ZSTD_isError(z)) return -3; uint32_t s=(uint32_t)z; memcpy(o,&s,4); o+=4+z; } }
  ZSTD_freeCCtx(cx); free(pl); done(&c); return o-out; }
int rp_decode(const uint8_t*in,size_t len,int16_t*Y,double*tm){ const uint8_t*e=in+len; uint32_t q[2]; if(len<8) return 1; memcpy(q,in,8); if(q[1]>len-8||q[0]>(1u<<28)) return 1; uint8_t*bl=malloc(q[0]+8); ZSTD_DCtx*cx=ZSTD_createDCtx(); double t0=now(),t1;
  if(ZSTD_decompressDCtx(cx,bl,q[0],in+8,q[1])!=q[0]) return 2; in+=8+q[1]; Ctx c; if(setup(&c,bl,q[0])) return 3; int T=c.h.T,C=c.h.C,B=c.h.B,G=c.h.G; if(B>T) B=T; uint8_t*pl=malloc(2*(size_t)B*C+64);
  t1=now(); if(tm) tm[0]+=t1-t0;
  for(int t=0;t<T;t+=B){ int n=T-t<B?T-t:B; uint8_t*hi=pl+(size_t)n*C; t0=now(); if(e-in<1) return 4; int s=*in++; const uint8_t*low=in; if(s>7||(s&&G>1)||lowlen((size_t)n*C,s)>(size_t)(e-in)) return 4; in+=lowlen((size_t)n*C,s);
    for(int g=0;g<G;g++) for(int k=0;k<2;k++){ size_t m=(size_t)n*(c.gb[g+1]-c.gb[g]); uint32_t s; if(e-in<4) return 4; memcpy(&s,in,4); if(s>(size_t)(e-in-4)) return 4; if(ZSTD_decompressDCtx(cx,(k?hi:pl)+(size_t)c.gb[g]*n,m,in+4,s)!=m) return 5; in+=4+s; }
    if(s) split_off(pl,hi,(size_t)n*C,s,low); t1=now(); start(&c); go(&c,0,n,0,0,Y+(size_t)t*C,pl,hi); if(tm){ tm[1]+=t1-t0; tm[2]+=now()-t1; } }
  for(uint32_t i=0;i<c.nx;i++){ uint32_t w=0; for(int z=0;z<4;z++) w|=(uint32_t)c.xp[(size_t)z*c.nx+i]<<(8*z); if(w>=(uint64_t)T*C) return 6; Y[w]=(int16_t)(Y[w]+(int8_t)c.xp[(size_t)4*c.nx+i]); }
  ZSTD_freeDCtx(cx); free(pl); free(bl); done(&c); return 0; }

#include <math.h>
// The whole encoder in C: ranks, covariances on a quarter of the rows, greedy choice of taps for each slot, weights, tiles. No common features.
#define LG 4            // largest lag of a tap
static void put(uint8_t**p,const void*a,size_t n,int w){ const uint8_t*b=a; for(int k=0;k<w;k++) for(size_t i=0;i<n;i++) *(*p)++=b[i*w+k]; }
// Checks that every used code v equals the formula of step16 for an integer k near (v-c0)/a, and finds the offset.
static int feasible1(int maxbad,const int16_t*v,int n,double a,double c0,int32_t e,int32_t*g,int32_t*d,int32_t*O,int16_t*k){ const int64_t U=1ll<<SH; int64_t k0=llrint(c0/a),l=INT64_MIN,h=INT64_MAX,q=llrint(a*(double)U);
  int m=0,bad=0; while(m<n-1&&abs(v[m+1])<=abs(v[m])) m++; // codes from the middle outward; a few far ones that do not fit, because the software computed in single precision, are left to the list of exceptions
  for(int x=0,y=m,w=m+1;x<n;x++){ int i=w>=n||(y>=0&&-(int)v[y]<=v[w])?y--:w++; int64_t z=llrint((v[i]-c0)/a)+k0; if(z<-32768||z>32767) return 0; k[i]=(int16_t)z; int64_t b=(int64_t)v[i]*U-q*z-(z<0?~e:e),l2=b>l?b:l,h2=b+U-1<h?b+U-1:h; if(l2>h2){ if(++bad>maxbad||x<n/4) return 0; } else { l=l2; h=h2; } }
  int64_t o=l+(h-l)/2,G=(q+U/2)>>SH,D=q-G*U; if(o>INT32_MAX||o<INT32_MIN) return 0; for(int i=0;i<n;i++){ int64_t z=D*k[i],y=z+o,x=y+(k[i]<0?~e:e); if(z>INT32_MAX||z<INT32_MIN||y>INT32_MAX||y<INT32_MIN||x>INT32_MAX||x<INT32_MIN) return 0; } *g=(int32_t)G; *d=(int32_t)D; *O=(int32_t)o; return 1; }
static int feasible(const int16_t*v,int n,double a,double c0,int32_t*g,int32_t*d,int32_t*O,int32_t*E,int16_t*k){ *E=0; if(feasible1(0,v,n,a,c0,0,g,d,O,k)) return 1; *E=1<<(SH-8); if(feasible1(0,v,n,a,c0,*E,g,d,O,k)) return 1;
  *E=(1<<SH)/160; return feasible1(0,v,n,a,c0,*E,g,d,O,k); }
static int findstep(const int16_t*v,int n,double*a0,int32_t*g_,int32_t*d_,int32_t*O,int32_t*E,int16_t*k){ if(n<16) return 0; int best=0,bs=0; int cnt[64]={0}; for(int i=1;i<n;i++){ int g=v[i]-v[i-1]; if(g<64) cnt[g]++; } int m=1; for(int g=2;g<64;g++) if(cnt[g]>cnt[m]) m=g; if(m<2) return 0;
  for(int i=1,s=0;i<=n;i++) if(i==n||abs(v[i]-v[i-1]-m)>1){ if(i-s>best){ best=i-s; bs=s; } s=i; }
  if(best<12) return 0; double c0=v[bs+best/2],a=*a0; if(a>0&&feasible(v,n,a,c0,g_,d_,O,E,k)) return 1;
  int s=bs,e=bs+best; a=(double)(v[e-1]-v[s])/(best-1);
  for(int it=0;it<24;it++){ double sk=0,sv=0,kk=0,kv=0; int N=e-s; for(int i=s;i<e;i++){ double z=rint((v[i]-c0)/a),y=v[i]-c0; sk+=z; sv+=y; kk+=z*z; kv+=z*y; } double b; a=(N*kv-sk*sv)/(N*kk-sk*sk); b=(sv-a*sk)/N; if(!(a>1.5)) return 0; c0+=b; if(s==0&&e==n) break; double w=2*fmax(v[e-1]-c0,c0-v[s]); while(s>0&&v[s-1]>=c0-w) s--; while(e<n&&v[e]<=c0+w) e++; }
  // the least squares step is close, but the rounding of long recordings pins it down further: take the step for which the codes scatter least around the line
  int64_t k0=llrint(c0/a); double mx=1; for(int i=0;i<n;i++){ k[i]=(int16_t)(llrint((v[i]-c0)/a)+k0); mx=fmax(mx,abs(k[i])); } double lo=a-0.5/mx,hi=a+0.5/mx;
  for(int it=0;it<36;it++){ double q[2]={lo+(hi-lo)*0.4,lo+(hi-lo)*0.6},f[2]; for(int u=0;u<2;u++){ double l=1e9,h=-1e9; for(int i=0;i<n;i++){ double z=v[i]-q[u]*k[i]; l=z<l?z:l; h=z>h?z:h; } f[u]=h-l; } if(f[0]<=f[1]) hi=q[1]; else lo=q[0]; if(it>4&&fmin(f[0],f[1])>1.05) return 0; if(hi-lo<1e-7) break; }
  a=(lo+hi)/2; if(feasible(v,n,a,k0*a,g_,d_,O,E,k)){ *a0=a; return 1; } *E=0; return (*a0>0&&feasible1(n/50,v,n,*a0,k0**a0,0,g_,d_,O,k))||feasible1(n/50,v,n,a,k0*a,0,g_,d_,O,k); }
#ifndef MINGAIN
#define MINGAIN 0.015   // the share of the output that ranks must save: undoing them costs about a third of the decode speed
#endif
static long compress(const int16_t*X,int T,int C,int NS,int K,int B,int W,int level,uint8_t*out,size_t cap,double*tm,int plain){
  if(C%NS||C/NS>16||C>512||W<1||W>8) return -9; double t0=now(); int P=NS/2,nb=C/NS,per=2; int16_t lo[512],hi[512];
  // ranks: which codes each channel uses, then value -> value minus the number of unused codes below it
  for(int c=0;c<C;c++) lo[c]=hi[c]=X[c]; for(int t=1;t<T;t++){ const int16_t*x=X+(size_t)t*C; for(int c=0;c<C;c++){ lo[c]=x[c]<lo[c]?x[c]:lo[c]; hi[c]=x[c]>hi[c]?x[c]:hi[c]; } }
  int32_t bs[513]; size_t tot=0; for(int c=0;c<C;c++){ bs[c]=(int32_t)tot-lo[c]; tot+=(size_t)(hi[c]-lo[c])+1; }
  uint8_t*us=calloc(tot,1); for(int t=0;t<T;t++){ const int16_t*x=X+(size_t)t*C; for(int c=0;c<C;c++) us[bs[c]+x[c]]=1; }
  int16_t*mp=malloc(tot*2); int32_t sg[512],sd[512],sO[512],sE[512]; int tab=plain?0:2; if(tab){ int16_t*v=malloc(65536*2),*k=malloc(65536*2); double a0=0; for(int c=0;c<C&&tab==2;c++){ const uint8_t*u=us+bs[c]; int n=0,z=lo[c]; for(;z+7<=hi[c];z+=8){ uint64_t x; memcpy(&x,u+z,8); for(;x;x&=x-1) v[n++]=(int16_t)(z+(__builtin_ctzll(x)>>3)); } for(;z<=hi[c];z++) if(u[z]) v[n++]=(int16_t)z; if(!findstep(v,n,&a0,sg+c,sd+c,sO+c,sE+c,k)) tab=1; else for(int i=0;i<n;i++) mp[bs[c]+v[i]]=k[i]; } free(v); free(k); }
  if(tab==1){ double g=0; for(int c=0;c<C;c++){ double s=0,q=0; int n=0; for(int t=0;t<T;t+=61,n++){ double x=X[(size_t)t*C+c]; s+=x; q+=x*x; } s/=n; q=sqrt(fmax(q/n-s*s,0)); int a=(int)fmax(lo[c],s-q),b=(int)fmin(hi[c],s+q),z=0; for(int v=a;v<=b;v++) z+=!us[bs[c]+v]; if(b>=a&&z<=b-a) g+=log2((b-a+1.0)/(b-a+1-z)); else g+=1; }
    // expected saving relative to the bits of the time difference. Between the two bounds, a part of the chunk is encoded both ways
    double e=0; for(int c=0;c<C;c++){ double q=0; int n=1; for(int t=1;t<T;t+=61,n++){ double x=(double)X[(size_t)t*C+c]-X[(size_t)(t-1)*C+c]; q+=x*x; } e+=0.5*log2(17.08*q/n+1); }
    double sv=e>g?g/(e-g):1; const int N=T<12000?T:6000; if(sv<0.003) tab=0; else if(sv<0.03||T<12000||(double)tot>0.02*(double)T*e){ // short chunks and wide ranges leave codes unused by chance, and their bitmaps are long
      for(int c=0;c<C;c++){ int r=lo[c]; for(int v=lo[c];v<=hi[c];v++){ mp[bs[c]+v]=(int16_t)r; r+=us[bs[c]+v]; } }
      const int16_t*x=X+(size_t)((T-N)/2)*C; size_t m=(size_t)N*C,cp=m*3+(size_t)1000000,nb8=(tot+7)/8; int16_t*r=malloc(m*2); uint8_t*bm=calloc(nb8,1),*o=malloc(cp>ZSTD_compressBound(nb8)?cp:ZSTD_compressBound(nb8)); for(int t=0;t<N;t++) for(int c=0;c<C;c++) r[(size_t)t*C+c]=mp[bs[c]+x[(size_t)t*C+c]];
      for(size_t i=0;i<tot;i++) bm[i>>3]|=(uint8_t)(us[i]<<(i&7)); double h=(double)ZSTD_compress(o,cp,bm,nb8,3)+C*2,a=(double)compress(r,N,C,NS,K,B,W,level,o,cp,0,1)*T/N+h,b=(double)compress(x,N,C,NS,K,B,W,level,o,cp,0,1)*T/N; free(r); free(bm); free(o); tab=b/a-1>=MINGAIN; } }
  if(tab==0) for(int c=0;c<C;c++) for(int v=lo[c];v<=hi[c];v++) mp[bs[c]+v]=(int16_t)v;
  if(tab==1) for(int c=0;c<C;c++){ int r=lo[c]; for(int v=lo[c];v<=hi[c];v++){ mp[bs[c]+v]=(int16_t)r; r+=us[bs[c]+v]; } }
  int16_t*Y=malloc((size_t)T*C*2+64); int64_t sum[512]={0}; for(int t=0;t<T;t++){ const int16_t*x=X+(size_t)t*C; int16_t*y=Y+(size_t)t*C; for(int c=0;c<C;c++) y[c]=mp[bs[c]+x[c]]; }
  uint32_t nx=0,*xw=0; int8_t*xd=0; if(tab==2){ Ctx*z=malloc(sizeof*z); for(int c=0;c<C;c++){ z->g[c]=(int16_t)sg[c]; z->d[c]=sd[c]; z->o[c]=sO[c]; z->e[c]=sE[c]; } int16_t r[512]; const uint32_t mx=(uint32_t)((size_t)T*C/2000+16); xw=malloc(4*(size_t)mx); xd=malloc(mx);
    for(int t=0;t<T&&tab==2;t++){ const int16_t*x=X+(size_t)t*C; memcpy(r,Y+(size_t)t*C,2*(size_t)C); step16(r,z,C); if(memcmp(r,x,2*(size_t)C)) for(int c=0;c<C;c++) if(r[c]!=x[c]){ int e=x[c]-r[c]; if(nx==mx||abs(e)>127){ tab=1; break; } xw[nx]=(uint32_t)((size_t)t*C+c); xd[nx++]=(int8_t)e; } } free(z);
    if(tab==1){ for(int c=0;c<C;c++){ int r=lo[c]; for(int v=lo[c];v<=hi[c];v++){ mp[bs[c]+v]=(int16_t)r; r+=us[bs[c]+v]; } } for(int t=0;t<T;t++) for(int c=0;c<C;c++) Y[(size_t)t*C+c]=mp[bs[c]+X[(size_t)t*C+c]]; } }
  for(int t=0;t<T;t+=4096){ int32_t q[512]={0}; int e=t+4096<T?t+4096:T; for(int u=t;u<e;u++) for(int c=0;c<C;c++) q[c]+=Y[(size_t)u*C+c]; for(int c=0;c<C;c++) sum[c]+=q[c]; }
  float mu[512]; int16_t mean[512]; for(int c=0;c<C;c++){ mu[c]=(float)((double)sum[c]/T); mean[c]=(int16_t)lrintf(mu[c]); }
  double t1=now(); if(tm) tm[0]=t1-t0;
  // G[k][l][d][c] = sum of y(t-k,c)*y(t-k-l,c+d) for |d|<=D and k+l<=LG. Only k=0 is summed over all rows of a block; the others differ by a few rows at its ends.
  int D=2*W,ND=2*D+1,PW=C+2*D+16,L1=LG+1; const size_t GL=(size_t)ND*C; float*G=calloc((size_t)L1*L1*GL,4),*Z=calloc((size_t)L1*PW,4),*Gb=malloc(L1*GL*4);
  #define ROWZ(t) (Z+(size_t)((t)%L1)*PW+D)
  #define ADD(g0,ta,tb,op) { const float*za=ROWZ(ta),*zb=ROWZ(tb); for(int d=-D;d<=D;d++){ float*g_=(g0)+(size_t)(d+D)*C; const float*qd=zb+d; for(int c=0;c<C;c++) g_[c] op za[c]*qd[c]; } }
  for(int a=0;a+LG<T;a+=2000){ int e=a+LG+500<T?a+LG+500:T,s0=a+LG; memset(Gb,0,L1*GL*4);
    for(int t=a;t<e;t++){ float*z=ROWZ(t); const int16_t*y=Y+(size_t)t*C; for(int c=0;c<C;c++) z[c]=(float)y[c]-mu[c]; if(t<s0) continue;
      if(t==s0) for(int k=1;k<=LG;k++) for(int l=0;l+k<=LG;l++) for(int u=s0-k;u<s0;u++) ADD(G+((size_t)k*L1+l)*GL,u,u-l,+=)
      for(int l=0;l<=LG;l++) ADD(Gb+l*GL,t,t-l,+=) }
    for(int k=0;k<=LG;k++) for(int l=0;l+k<=LG;l++){ float*g=G+((size_t)k*L1+l)*GL,*b=Gb+l*GL; for(size_t i=0;i<GL;i++) g[i]+=b[i]; for(int u=e-k;u<e;u++) if(u-l>=a) ADD(g,u,u-l,-=) } }
  { long cnt=0; for(int a=0;a+LG<T;a+=2000) cnt+=(a+LG+500<T?500:T-a-LG); if(!cnt) cnt=1; for(size_t i=0;i<(size_t)L1*L1*GL;i++) G[i]/=(float)cnt; } free(Gb);
  double t2=now(); if(tm) tm[1]=t2-t1;
  // greedy choice for each slot, by partial correlations; matrices are [feature][feature][channel of the slot]
  int8_t tp[16*16*2]; int16_t*w=calloc((size_t)NS*K*nb,2); int32_t*off=malloc(4*(size_t)C); const int FM=(2*W+1)*(LG+1); float*A=malloc((size_t)(FM+1)*(FM+1)*32*4),*A0=malloc((size_t)(FM+1)*(FM+1)*32*4);
  for(int p=0;p<P;p++){ int nc=2*nb,ch[32],fd[256],fl[256],n=1; for(int i=0;i<nc;i++) ch[i]=(i/2)*NS+2*p+(i&1); fd[0]=fl[0]=0;
    for(int l=0;l<=LG;l++) for(int d=-W;d<=W;d++){ if(l==0){ int ok=0; for(int i=0;i<nc;i++){ int q=ch[i]+d; if(q>=0&&q<C&&(q%NS)/per<p) ok++; } if(d==0||ok*5<nc*4) continue; int bad=0; for(int i=0;i<nc;i++){ int q=ch[i]+d; if(q>=0&&q<C&&(q%NS)/per>=p) bad=1; } if(bad) continue; } fd[n]=d; fl[n]=l; n++; }
    for(int a=0;a<n;a++) for(int b=a;b<n;b++){ int l=fl[b]-fl[a],d=fd[b]-fd[a]; float*o=A+((size_t)a*n+b)*32; for(int i=0;i<nc;i++){ int qa=ch[i]+fd[a],qb=ch[i]+fd[b]; float v=0; if(qa>=0&&qa<C&&qb>=0&&qb<C) v=l>=0?G[(((size_t)fl[a]*L1+l)*ND+d+D)*C+qa]:G[(((size_t)fl[b]*L1-l)*ND-d+D)*C+qb]; o[i]=v; } memcpy(A+((size_t)b*n+a)*32,o,nc*4); }
    memcpy(A0,A,(size_t)n*n*32*4); int sel[16];
    for(int k=0;k<K;k++){ double best=1e300; int j=1; for(int f=1;f<n;f++){ int used=0; for(int u=0;u<k;u++) used|=sel[u]==f; if(used) continue; const float*g=A+(size_t)f*32,*dd=A+((size_t)f*n+f)*32,*d0=A0+((size_t)f*n+f)*32; float pr=1; double s=0; for(int i=0;i<nc;i++){ float r=A[i]; if(dd[i]>1e-4f*d0[i]+1e-6f) r-=g[i]*g[i]/dd[i]; pr*=(r<1e-3f?1e-3f:r)+.0833f; if((i&7)==7){ s+=log(pr); pr=1; } } s+=log(pr); if(s<best){best=s;j=f;} }
      sel[k]=j; float iv[32],*dj=A+((size_t)j*n+j)*32; for(int i=0;i<nc;i++) iv[i]=dj[i]>1e-4f*A0[((size_t)j*n+j)*32+i]+1e-6f?1.f/dj[i]:0; float col[FM+1][32]; for(int a=0;a<n;a++) memcpy(col[a],A+((size_t)a*n+j)*32,nc*4);
      for(int a=0;a<n;a++){ float m[32]; for(int i=0;i<32;i++) m[i]=i<nc?col[a][i]*iv[i]:0; for(int b=0;b<n;b++){ float*o=A+((size_t)a*n+b)*32; const float*cb=col[b]; for(int i=0;i<32;i++) o[i]-=i<nc?m[i]*cb[i]:0; } } }
    for(int k=0;k<K;k++){ tp[2*(p*K+k)]=(int8_t)fd[sel[k]]; tp[2*(p*K+k)+1]=(int8_t)fl[sel[k]]; }
    for(int i=0;i<nc;i++){ double M[16][17]; double tr=0; for(int a=0;a<K;a++) tr+=A0[((size_t)sel[a]*n+sel[a])*32+i]; for(int a=0;a<K;a++){ for(int b=0;b<K;b++) M[a][b]=A0[((size_t)sel[a]*n+sel[b])*32+i]+(a==b?1e-5*tr/K+1e-4:0); M[a][K]=A0[(size_t)sel[a]*32+i]; }
      for(int a=0;a<K;a++) for(int b=a+1;b<K;b++){ double f=M[b][a]/M[a][a]; for(int c=a;c<=K;c++) M[b][c]-=f*M[a][c]; } double r[16]; for(int a=K-1;a>=0;a--){ double v=M[a][K]; for(int b=a+1;b<K;b++) v-=M[a][b]*r[b]; r[a]=v/M[a][a]; }
      int c=ch[i]; double o=mu[c]; for(int k=0;k<K;k++){ double v=r[k]*(1<<FB); if(!(v>-32000)) v=-32000; if(v>32000) v=32000; int16_t q=(int16_t)lrint(v); w[((size_t)(c%NS)*K+k)*nb+c/NS]=q; int u=c+fd[sel[k]]; if(u>=0&&u<C) o-=q*(double)mu[u]/(1<<FB); } o=o*(1<<FB)+(1<<(FB-1)); off[c]=(int32_t)(o>1e9?1e9:o<-1e9?-1e9:lrint(o)); } }
  double t3=now(); if(tm) tm[2]=t3-t2;
  size_t bl=32+2*(size_t)P*K+2*(size_t)NS*K*nb+(tab==0?6:tab==1?10:20)*(size_t)C+(tab==2?4+5*(size_t)nx:0)+(tab==1?(tot+7)/8:0); uint8_t*blob=calloc(bl+8,1),*q=blob; Hd h={T,C,NS,P,K,1,B,tab}; memcpy(q,&h,32); q+=32; memcpy(q,tp,2*P*K); q+=2*P*K; put(&q,w,(size_t)NS*K*nb,2); put(&q,off,C,4); put(&q,mean,C,2); if(tab==2){ int16_t g[512]; for(int c=0;c<C;c++) g[c]=(int16_t)sg[c]; put(&q,g,C,2); put(&q,sd,C,4); put(&q,sO,C,4); put(&q,sE,C,4); memcpy(q,&nx,4); q+=4; put(&q,xw,nx,4); memcpy(q,xd,nx); q+=nx; }
  if(tab==1){ put(&q,lo,C,2); uint16_t ln[512]; for(int c=0;c<C;c++) ln[c]=(uint16_t)(hi[c]-lo[c]); put(&q,ln,C,2);
  { size_t i=0; for(;i+8<=tot;i+=8){ uint64_t v; memcpy(&v,us+i,8); q[i>>3]=(uint8_t)((v*0x0102040810204080ull)>>56); } for(;i<tot;i++) q[i>>3]|=(uint8_t)(us[i]<<(i&7)); } 
  }
  long r=rp_encode2(blob,bl,Y,level,3,out,cap); if(tm) tm[3]=now()-t3; free(xw);free(xd);free(us);free(mp);free(Y);free(G);free(Z);free(A);free(A0);free(w);free(off);free(blob); return r; }
long rp_compress(const int16_t*X,int T,int C,int NS,int K,int B,int W,int level,uint8_t*out,size_t cap,double*tm){ return compress(X,T,C,NS,K,B,W,level,out,cap,tm,0); }
// For probes where the caller knows that ranks are not worth their decode time, such as 14-bit Neuropixels 2.0
long rp_compress_plain(const int16_t*X,int T,int C,int NS,int K,int B,int W,int level,uint8_t*out,size_t cap,double*tm){ return compress(X,T,C,NS,K,B,W,level,out,cap,tm,1); }
