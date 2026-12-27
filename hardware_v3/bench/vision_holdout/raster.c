/* Small deterministic CPU-only triangle rasterizer. Perspective inverse depth.
   stdin: W H Nv Nf N AA, int32 faces then float32 [u,v,depth] and BGR faces.
   stdout: for each oversampled image: BGR uint8 then float32 inverse depth. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
static void read_raw(void *p,size_t n) {
    if (fread(p,1,n,stdin)!=n) exit(3);
}
static int clamp(int x,int a,int b){return x<a?a:(x>b?b:x);}
int main(void) {
#ifdef _WIN32
    _setmode(0,_O_BINARY);
    _setmode(1,_O_BINARY);
#endif
    int32_t m[6]; read_raw(m,sizeof m);
    int w=m[0]*m[5],h=m[1]*m[5],nv=m[2],nf=m[3],count=m[4],s=m[5];
    int32_t *ix=malloc(nf*3*4);
    float *v=malloc(nv*3*4),*z=malloc(w*h*4);
    uint8_t *rgb=malloc(nf*3),*im=malloc(w*h*3);
    if(!ix||!v||!z||!rgb||!im) return 2;
    read_raw(ix,nf*3*4);
    for(int frame=0;frame<count;frame++){
        memset(z,0,w*h*4);memset(im,0,w*h*3);
        read_raw(v,nv*3*4);read_raw(rgb,nf*3);
        for(int j=0;j<nv;j++){v[3*j]=(v[3*j]+.5f)*s-.5f;v[3*j+1]=(v[3*j+1]+.5f)*s-.5f;v[3*j+2]=1.0f/v[3*j+2];}
        for(int j=0;j<nf;j++){
            float *a=v+3*ix[3*j],*b=v+3*ix[3*j+1],*c=v+3*ix[3*j+2];
            int x0=clamp((int)ceilf(fminf(a[0],fminf(b[0],c[0]))),0,w);
            int x1=clamp((int)floorf(fmaxf(a[0],fmaxf(b[0],c[0]))),-1,w-1);
            if(x0>x1)continue;
            int y0=clamp((int)ceilf(fminf(a[1],fminf(b[1],c[1]))),0,h);
            int y1=clamp((int)floorf(fmaxf(a[1],fmaxf(b[1],c[1]))),-1,h-1);
            if(y0>y1)continue;
            float bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1],d=bx*cy-by*cx;
            if(fabsf(d)<1e-7f)continue;
            float inv=1.0f/d;
            for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
                float u=((x-a[0])*cy-(y-a[1])*cx)*inv;
                float t=(bx*(y-a[1])-by*(x-a[0]))*inv;
                if(u<-.00001f||t<-.00001f||u+t>1.00001f)continue;
                float dd=a[2]+u*(b[2]-a[2])+t*(c[2]-a[2]);
                int k=y*w+x;
                if(dd>z[k]){z[k]=dd;memcpy(im+3*k,rgb+3*j,3);}
            }
        }
        if(fwrite(im,1,w*h*3,stdout)!=(size_t)w*h*3)return 4;
        if(fwrite(z,1,w*h*4,stdout)!=(size_t)w*h*4)return 5;
        fflush(stdout);
    }
    return 0;
}
