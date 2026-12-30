/* Offline prototype (not a format): time difference, then a per-channel integer prediction from the channel's own past
   differences, neighboring channels and the previous sampling slot, then deltazig's zigzag, byte planes and zstd.
   384 int16 channels; 24 positions x 16 blocks. Channels of slot s = k/2 are decoded together, slot by slot.
   pred = clamp16((sum w*feature + 128) >> 8), sums modulo 2^32. Tiles are independent; weights are per chunk. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "zstd.h"
#define NK 24
#define NB 16
#define NC 384
#define ST 32
#define ROW (NK*ST)
#define RING 8
#define MAXT 40
#define BMAX 2000
typedef struct {int n; int mean; int lag[MAXT], off[MAXT]; } Taps;   /* n includes the mean (last) */
typedef struct {int own, r0, r1, r2, mean;} Cfg;

#ifdef __AVX2__
typedef __m256i V;
#define LD(p) _mm256_loadu_si256((const __m256i*)(p))
#define SV(p,v) _mm256_storeu_si256((__m256i*)(p),v)
#define UL _mm256_unpacklo_epi16
#define UH _mm256_unpackhi_epi16
#define MADD _mm256_madd_epi16
#define ADD32 _mm256_add_epi32
#define SET32 _mm256_set1_epi32
#define SET16 _mm256_set1_epi16
#define SRAI8(v) _mm256_srai_epi32(v,8)
#define PACK _mm256_packs_epi32
#define ADD16 _mm256_add_epi16
#define SUB16 _mm256_sub_epi16
static inline int32_t hsum(V v){__m128i a=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
  a=_mm_add_epi32(a,_mm_shuffle_epi32(a,0x4e));a=_mm_add_epi32(a,_mm_shuffle_epi32(a,0xb1));return _mm_cvtsi128_si32(a);}
static inline V unz(const uint8_t*lo,const uint8_t*hi){
  V z=_mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)lo)),_mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)hi)),8));
  return _mm256_xor_si256(_mm256_srli_epi16(z,1),_mm256_sub_epi16(_mm256_setzero_si256(),_mm256_and_si256(z,_mm256_set1_epi16(1))));}
#else
typedef struct {__m128i a,b;} V;
#define B2(op,x,y) ((V){op((x).a,(y).a),op((x).b,(y).b)})
static inline V LD(const void*p){return (V){_mm_loadu_si128((const __m128i*)p),_mm_loadu_si128((const __m128i*)p+1)};}
static inline void SV(void*p,V v){_mm_storeu_si128((__m128i*)p,v.a);_mm_storeu_si128((__m128i*)p+1,v.b);}
static inline V UL(V x,V y){return B2(_mm_unpacklo_epi16,x,y);}
static inline V UH(V x,V y){return B2(_mm_unpackhi_epi16,x,y);}
static inline V MADD(V x,V y){return B2(_mm_madd_epi16,x,y);}
static inline V ADD32(V x,V y){return B2(_mm_add_epi32,x,y);}
static inline V PACK(V x,V y){return B2(_mm_packs_epi32,x,y);}
static inline V ADD16(V x,V y){return B2(_mm_add_epi16,x,y);}
static inline V SUB16(V x,V y){return B2(_mm_sub_epi16,x,y);}
static inline V SRAI8(V x){return (V){_mm_srai_epi32(x.a,8),_mm_srai_epi32(x.b,8)};}
static inline V SET32(int v){__m128i q=_mm_set1_epi32(v);return (V){q,q};}
static inline V SET16(int v){__m128i q=_mm_set1_epi16((short)v);return (V){q,q};}
static inline int32_t hsum(V v){__m128i a=_mm_add_epi32(v.a,v.b);
  a=_mm_add_epi32(a,_mm_shuffle_epi32(a,0x4e));a=_mm_add_epi32(a,_mm_shuffle_epi32(a,0xb1));return _mm_cvtsi128_si32(a);}
static inline V unz(const uint8_t*lo,const uint8_t*hi){__m128i l=_mm_loadu_si128((const __m128i*)lo),h=_mm_loadu_si128((const __m128i*)hi);
  V z={_mm_unpacklo_epi8(l,h),_mm_unpackhi_epi8(l,h)};__m128i o=_mm_set1_epi16(1),n=_mm_setzero_si128();
  return (V){_mm_xor_si128(_mm_srli_epi16(z.a,1),_mm_sub_epi16(n,_mm_and_si128(z.a,o))),_mm_xor_si128(_mm_srli_epi16(z.b,1),_mm_sub_epi16(n,_mm_and_si128(z.b,o)))};}
#endif

static void add(Taps*t,int lag,int kk){int db=0;if(kk<0){kk+=NK;db=-1;}if(kk>=NK){kk-=NK;db=1;}t->lag[t->n]=lag;t->off[t->n++]=kk*ST+8+db;}
static void make_taps(const Cfg*c,Taps*T){
  for(int k=0;k<NK;k++){Taps*t=T+k;t->n=0;
    for(int l=1;l<=c->own;l++)add(t,l,k);
    for(int o=-c->r0;o<=c->r0;o++){int kk=((k+o)%NK+NK)%NK;if(kk/2<k/2)add(t,0,k+o);}
    for(int o=-c->r1;o<=c->r1;o++)if(o)add(t,1,k+o);
    for(int o=-c->r2;o<=c->r2;o++)if(o)add(t,2,k+o);
    t->mean=c->mean;if(c->mean){t->lag[t->n]=-1;t->off[t->n++]=0;}
  }}
int xc_nweights(const Cfg*c){Taps T[NK];make_taps(c,T);int n=0;for(int k=0;k<NK;k++)n+=T[k].n*NB;return n;}
static inline int slotmean(int16_t*const*rw,int s){ /* rw[l] = row t-l */
  const int16_t*r=s?rw[0]:rw[1];int k0=s?2*s-2:22;V one=SET16(1);
  return (hsum(ADD32(MADD(LD(r+k0*ST+8),one),MADD(LD(r+(k0+1)*ST+8),one)))+16)>>5;}
/* prediction for position k; W: pairs of 16-lane weights already interleaved (lo, hi) */
static inline __attribute__((always_inline)) V predict(const Taps*t,int16_t*const*rw,const int16_t*W,V est){
  V lo=SET32(128),hi=lo;int j=0,n=t->n-t->mean;
  for(;j+1<n;j+=2,W+=32){V a=LD(rw[t->lag[j]]+t->off[j]),b=LD(rw[t->lag[j+1]]+t->off[j+1]);
    lo=ADD32(lo,MADD(UL(a,b),LD(W)));hi=ADD32(hi,MADD(UH(a,b),LD(W+16)));}
  if(j<n||t->mean){V a=j<n?LD(rw[t->lag[j]]+t->off[j]):est,b=(j<n&&t->mean)?est:SET16(0);
    lo=ADD32(lo,MADD(UL(a,b),LD(W)));hi=ADD32(hi,MADD(UH(a,b),LD(W+16)));}
  return PACK(SRAI8(lo),SRAI8(hi));}
/* weights w[k][j][16] -> interleaved pairs; Wo[k] offset */
static int16_t*interleave(const Taps*T,const int16_t*w,int*Wo){
  int16_t*W=aligned_alloc(64,NK*(MAXT+2)*16*2);int o=0,p=0;
  for(int k=0;k<NK;k++){Wo[k]=o;for(int j=0;j<T[k].n;j+=2){
      V a=LD(w+p+j*16),b=j+1<T[k].n?LD(w+p+(j+1)*16):SET16(0);SV(W+o,UL(a,b));SV(W+o+16,UH(a,b));o+=32;}
    p+=T[k].n*16;}
  return W;}

/* least squares, on bursts of 250 rows, one burst of every sub */
int xc_fit(const int16_t*x,int T,const Cfg*c,int sub,int16_t*w){
  Taps tp[NK];make_taps(c,tp);enum{BR=250};
  int16_t*D=aligned_alloc(64,(size_t)(BR+4)*ROW*2);int16_t est[NK/2][16]__attribute__((aligned(64)));
  double*G=calloc((size_t)NK*(MAXT+1)*(MAXT+1)*16,8);float*g=malloc((MAXT+1)*(MAXT+1)*16*4);
  float f[MAXT+1][16]__attribute__((aligned(64)));
  int16_t*E=malloc((BR)*12*2);
  for(int t0=4;t0+BR<=T;t0+=BR*sub){
    memset(D,0,(size_t)(BR+4)*ROW*2);
    for(int t=(t0==4?1:0);t<BR+4;t++){int tt=t0-4+t;if(tt==0)continue;const int16_t*a=x+(size_t)tt*NC,*b=a-NC;
      for(int bl=0;bl<NB;bl++)for(int k=0;k<NK;k++)D[(size_t)t*ROW+k*ST+8+bl]=(int16_t)(a[bl*NK+k]-b[bl*NK+k]);}
    if(c->mean)for(int t=0;t<BR;t++){int16_t*rw[2]={D+(size_t)(t+4)*ROW,D+(size_t)(t+3)*ROW};for(int s=0;s<12;s++)E[t*12+s]=(int16_t)slotmean(rw,s);}
    for(int k=0;k<NK;k++){int n=tp[k].n;memset(g,0,(size_t)(MAXT+1)*(MAXT+1)*64);
      for(int t=0;t<BR;t++){int16_t*r=D+(size_t)(t+4)*ROW;
        for(int j=0;j<n;j++){if(tp[k].lag[j]<0){for(int i=0;i<16;i++)f[j][i]=E[t*12+k/2];}
          else{const int16_t*p=r-tp[k].lag[j]*ROW+tp[k].off[j];for(int i=0;i<16;i++)f[j][i]=p[i];}}
        for(int i=0;i<16;i++)f[n][i]=r[k*ST+8+i];
        for(int a=0;a<=n;a++)for(int b=0;b<=a;b++){float*q=g+(a*(MAXT+1)+b)*16;const float*fa=f[a],*fb=f[b];for(int i=0;i<16;i++)q[i]+=fa[i]*fb[i];}}
      double*Gk=G+(size_t)k*(MAXT+1)*(MAXT+1)*16;
      for(int a=0;a<=n;a++)for(int b=0;b<=a;b++)for(int i=0;i<16;i++)Gk[(a*(MAXT+1)+b)*16+i]+=g[(a*(MAXT+1)+b)*16+i];}
  }
  int p=0;
  for(int k=0;k<NK;k++){int n=tp[k].n;double*Gk=G+(size_t)k*(MAXT+1)*(MAXT+1)*16;
    for(int i=0;i<16;i++){double L[MAXT][MAXT],y[MAXT],tr=0;
      for(int a=0;a<n;a++)tr+=Gk[(a*(MAXT+1)+a)*16+i];
      double rid=1e-6*tr+1e-3;
      for(int a=0;a<n;a++){for(int b=0;b<=a;b++){double v=Gk[(a*(MAXT+1)+b)*16+i]+(a==b?rid:0);for(int m=0;m<b;m++)v-=L[a][m]*L[b][m];
          L[a][b]=a==b?sqrt(v>0?v:1e-9):v/L[b][b];}
        double v=Gk[(n*(MAXT+1)+a)*16+i];for(int m=0;m<a;m++)v-=L[a][m]*y[m];y[a]=v/L[a][a];}
      for(int a=n-1;a>=0;a--){double v=y[a];for(int m=a+1;m<n;m++)v-=L[m][a]*y[m];y[a]=v/L[a][a];
        double q=nearbyint(y[a]*256);w[p+a*16+i]=(int16_t)(q>32767?32767:q<-32768?-32768:q);}}
    p+=n*16;}
  free(D);free(G);free(g);free(E);return p;}

static void load_row(int16_t*r,const int16_t*a,const int16_t*b){
  for(int bl=0;bl<NB;bl++)for(int k=0;k<NK;k++)r[k*ST+8+bl]=(int16_t)(a[bl*NK+k]-(b?b[bl*NK+k]:0));}
/* residual planes of one tile, lanes in [k][b] order: lo, hi of R*384 bytes */
static void tile_forward(const int16_t*x,int R,const Taps*T,const int16_t*W,const int*Wo,uint8_t*lo,uint8_t*hi){
  int16_t ring[RING*ROW]__attribute__((aligned(64)));memset(ring,0,sizeof ring);int16_t row0[ROW];
  for(int t=0;t<R;t++){int16_t*rw[RING];for(int l=0;l<RING;l++)rw[l]=ring+((t-l)&(RING-1))*ROW;
    const int16_t*a=x+(size_t)t*NC;int16_t e[16];
    if(t==0)load_row(row0,a,NULL);else load_row(rw[0],a,a-NC);
    for(int k=0;k<NK;k++){
      if(t==0)memcpy(e,row0+k*ST+8,32);
      else{V est=SET16(T[k].mean?slotmean(rw,k/2):0);SV(e,SUB16(LD(rw[0]+k*ST+8),predict(T+k,rw,W+Wo[k],est)));}
      for(int i=0;i<16;i++){uint16_t z=(uint16_t)(((uint16_t)e[i]<<1)^(uint16_t)-(uint16_t)((uint16_t)e[i]>>15));
        lo[(size_t)t*NC+k*16+i]=(uint8_t)z;hi[(size_t)t*NC+k*16+i]=(uint8_t)(z>>8);}}}}
static inline void tr8(const int16_t*X,int16_t*out){ /* X[k][b] 24x16 -> out[b*24+k] */
  for(int bb=0;bb<16;bb+=8)for(int kk=0;kk<24;kk+=8){__m128i r[8],s[8];
    for(int i=0;i<8;i++)r[i]=_mm_load_si128((const __m128i*)(X+(kk+i)*16+bb));
    for(int i=0;i<4;i++){s[2*i]=_mm_unpacklo_epi16(r[i],r[i+4]);s[2*i+1]=_mm_unpackhi_epi16(r[i],r[i+4]);}
    for(int i=0;i<4;i++){r[2*i]=_mm_unpacklo_epi16(s[i],s[i+4]);r[2*i+1]=_mm_unpackhi_epi16(s[i],s[i+4]);}
    for(int i=0;i<4;i++){s[2*i]=_mm_unpacklo_epi16(r[i],r[i+4]);s[2*i+1]=_mm_unpackhi_epi16(r[i],r[i+4]);}
    for(int i=0;i<8;i++)_mm_storeu_si128((__m128i*)(out+(bb+i)*24+kk),s[i]);}}
/* lanes: position in the class-ordered row of each [k][b] lane; ident when lanes are in plain order */
static void tile_inverse(const uint8_t*const*lo,const uint8_t*const*hi,const int*cn,int nc,const uint16_t*perm,int ident,
                         int R,const Taps*T,const int16_t*W,const int*Wo,int16_t*out){
  int16_t ring[RING*ROW]__attribute__((aligned(64)));memset(ring,0,sizeof ring);int16_t X[NC]__attribute__((aligned(64)));
  uint8_t cl[NC+32],ch[NC+32],pl[NC+32],ph[NC+32];memset(ch,0,sizeof ch);memset(ph,0,sizeof ph);
  int mean=T[0].mean;
  for(int t=0;t<R;t++){int16_t*rw[RING];for(int l=0;l<RING;l++)rw[l]=ring+((t-l)&(RING-1))*ROW;
    const uint8_t*L,*H;
    if(ident){L=lo[0]+(size_t)t*NC;H=hi[0]?hi[0]+(size_t)t*NC:ph;}
    else{int q=0,any=0;for(int g=0;g<nc;g++){memcpy(cl+q,lo[g]+(size_t)t*cn[g],cn[g]);
        if(hi[g]){memcpy(ch+q,hi[g]+(size_t)t*cn[g],cn[g]);any=1;}else memset(ch+q,0,cn[g]);q+=cn[g];}
      for(int i=0;i<NC;i++)pl[i]=cl[perm[i]];
      if(any){uint64_t o=0,v;for(int i=0;i<NC;i+=8){memcpy(&v,ch+i,8);o|=v;}
        if(o)for(int i=0;i<NC;i++)ph[i]=ch[perm[i]];else memset(ph,0,NC);}
      L=pl;H=ph;}
    if(t==0){for(int k=0;k<NK;k++)SV(X+k*16,unz(L+k*16,H+k*16));}
    else for(int s=0;s<12;s++){V est=SET16(mean?slotmean(rw,s):0);
      for(int k=2*s;k<2*s+2;k++){V d=ADD16(unz(L+k*16,H+k*16),predict(T+k,rw,W+Wo[k],est));
        SV(rw[0]+k*ST+8,d);SV(X+k*16,ADD16(LD(X+k*16),d));}}
    tr8(X,out+(size_t)t*NC);}}

/* stream: T i32, Cfg 5 bytes, nc u8, zstd'd-weight length u32, class of each lane (384 bytes, if nc>1), weights, tiles:
   per class, 2 x (u32 length | coding<<30), then the planes. */
static size_t put(uint8_t*o,const uint8_t*p,size_t n,uint32_t*len,ZSTD_CCtx*cc,int level){
  size_t i=0;while(i<n&&!p[i])i++;if(i==n){*len=1u<<30;return 0;}
  size_t c=ZSTD_compressCCtx(cc,o,ZSTD_compressBound(n),p,n,level);if(ZSTD_isError(c)||c>=n){memcpy(o,p,n);*len=2u<<30|(uint32_t)n;return n;}
  *len=(uint32_t)c;return c;}
int64_t xc_encode(const int16_t*x,int T,const Cfg*c,const int16_t*w,int nw,const uint8_t*cls,int nc,uint8_t*out){
  Taps tp[NK];make_taps(c,tp);int Wo[NK];int16_t*W=interleave(tp,w,Wo);ZSTD_CCtx*cc=ZSTD_createCCtx();uint8_t*o=out;
  memcpy(o,&T,4);o[4]=c->own;o[5]=c->r0;o[6]=c->r1;o[7]=c->r2;o[8]=c->mean;o[9]=nc;o+=10;
  uint8_t*wb=malloc(2*nw);for(int i=0;i<nw;i++){wb[i]=(uint8_t)w[i];wb[nw+i]=(uint8_t)((uint16_t)w[i]>>8);}
  for(int h=0;h<2;h++){uint32_t l;size_t n=put(o+4,wb+h*nw,nw,&l,cc,3);memcpy(o,&l,4);o+=4+n;}free(wb);
  if(nc>1){memcpy(o,cls,NC);o+=NC;}
  uint8_t*lo=malloc(2*(size_t)BMAX*NC),*hi=lo+(size_t)BMAX*NC,*tmp=malloc((size_t)BMAX*NC);
  int cn[NC]={0};for(int i=0;i<NC;i++)cn[nc>1?cls[i]:0]++;
  int nt=(T+BMAX-1)/BMAX,B=(T+nt-1)/nt;
  for(int t0=0;t0<T;t0+=B){int R=T-t0<B?T-t0:B;tile_forward(x+(size_t)t0*NC,R,tp,W,Wo,lo,hi);
    uint8_t*dir=o;o+=8*nc;
    for(int g=0;g<nc;g++)for(int h=0;h<2;h++){const uint8_t*s=h?hi:lo;
      if(nc>1){size_t q=0;for(int t=0;t<R;t++)for(int i=0;i<NC;i++){tmp[q]=s[(size_t)t*NC+i];q+=cls[i]==g;}s=tmp;}
      uint32_t l;o+=put(o,s,(size_t)R*cn[g],&l,cc,1);memcpy(dir+8*g+4*h,&l,4);}}
  free(lo);free(tmp);free(W);ZSTD_freeCCtx(cc);return o-out;}
int xc_decode(const uint8_t*in,int64_t n,int16_t*x){
  static __thread ZSTD_DCtx*dc;static __thread uint8_t*buf;if(!dc)dc=ZSTD_createDCtx();if(!buf)buf=aligned_alloc(64,2*(size_t)BMAX*NC);
  const uint8_t*p=in;int T;memcpy(&T,p,4);Cfg c={p[4],p[5],p[6],p[7],p[8]};int nc=p[9];p+=10;
  int nw=xc_nweights(&c);uint8_t*wb=malloc(2*nw);int16_t*w=malloc(2*nw);
  for(int h=0;h<2;h++){uint32_t l;memcpy(&l,p,4);p+=4;uint32_t m=l&0x3fffffff;
    if(l>>30==1)memset(wb+h*nw,0,nw);else if(l>>30==2)memcpy(wb+h*nw,p,nw);else if(ZSTD_decompressDCtx(dc,wb+h*nw,nw,p,m)!=(size_t)nw)return -1;p+=m;}
  for(int i=0;i<nw;i++)w[i]=(int16_t)(wb[i]|wb[nw+i]<<8);free(wb);
  Taps tp[NK];make_taps(&c,tp);int Wo[NK];int16_t*W=interleave(tp,w,Wo);free(w);
  uint16_t perm[NC];int cn[NC]={0},st[NC];
  if(nc>1){for(int i=0;i<NC;i++)cn[p[i]]++;st[0]=0;for(int g=1;g<nc;g++)st[g]=st[g-1]+cn[g-1];for(int i=0;i<NC;i++)perm[i]=st[p[i]]++;p+=NC;}else cn[0]=NC;
  int nt=(T+BMAX-1)/BMAX,B=(T+nt-1)/nt,rc=0;
  for(int t0=0;t0<T&&!rc;t0+=B){int R=T-t0<B?T-t0:B;const uint8_t*dir=p;p+=8*nc;const uint8_t*q[2][NC];uint8_t*bp=buf;
    for(int g=0;g<nc;g++)for(int h=0;h<2;h++){uint32_t l;memcpy(&l,dir+8*g+4*h,4);uint32_t m=l&0x3fffffff;size_t z=(size_t)R*cn[g];
      if(l>>30==1){if(h)q[h][g]=NULL;else{memset(bp,0,z);q[h][g]=bp;bp+=z;}}
      else if(l>>30==2)q[h][g]=p;
      else{if(ZSTD_decompressDCtx(dc,bp,z,p,m)!=z)rc=-2;q[h][g]=bp;bp+=z;}p+=m;}
    if(!rc)tile_inverse(q[0],q[1],cn,nc,perm,nc==1,R,tp,W,Wo,x+(size_t)t0*NC);}
  free(W);return rc?rc:(p-in==n?0:-3);}
/* time of the zstd part alone can be had by profiling */
void xc_width(const int16_t*x,int R,const Cfg*c,const int16_t*w,uint8_t*lo){Taps tp[NK];make_taps(c,tp);int Wo[NK];int16_t*W=interleave(tp,w,Wo);
  uint8_t*hi=malloc((size_t)R*NC);tile_forward(x,R,tp,W,Wo,lo,hi);for(size_t i=0;i<(size_t)R*NC;i++)if(hi[i])lo[i]=255;free(hi);free(W);}
