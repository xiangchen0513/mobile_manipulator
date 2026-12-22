// Return exact projected intervals of each triangle clipped to an infinite Y prism.
// For a watertight mesh also test containment of a witness by an oblique ray.
#include <algorithm>
#include <cmath>
struct P {double a[3];};
extern "C" int strip(const P *v,const int *tri,int n,double x,double X,double z,double Z,double *out){
 int count=0;
 for(int i=0;i<n;i++,tri+=3){
    P p[12]={v[tri[0]],v[tri[1]],v[tri[2]]},q[12];
    int m=3;
    for(int j=0;j<4 && m;j++){
       int d=(j<2?0:2),s=(j%2?-1:1),k=0;
       double u=(j==0?x:j==1?X:j==2?z:Z);
       P a=p[m-1];
       for(int b=0;b<m;b++){
          P h=p[b];
          double da=s*(a.a[d]-u),db=s*(h.a[d]-u);
          if((da<0)!=(db<0)){
             for(int t=0;t<3;t++) q[k].a[t]=a.a[t]+(h.a[t]-a.a[t])*da/(da-db);
             k++;
          }
          if(db>=0) q[k++]=h;
          a=h;
       }
       m=k; std::copy(q,q+m,p);
    }
    if(m){
       double a=p[0].a[1],b=a;
       for(int j=1;j<m;j++){a=std::min(a,p[j].a[1]); b=std::max(b,p[j].a[1]);}
       *out++=a;*out++=b;count++;
    }
 }
 return count;
}
extern "C" int inside(const P *v,const int *tri,int n,double x,double y,double z){
 int hits=0;
 for(int i=0;i<n;i++,tri+=3){
    double a[3],b[3],c[3];
    for(int j=0;j<3;j++){
       const auto p=v[tri[j]].a; c[j]=p[1]-y;
       a[j]=p[0]-x-0.08371245*c[j]; b[j]=p[2]-z+0.1379152*c[j];
    }
    double u=a[1]*b[2]-a[2]*b[1],w=a[2]*b[0]-a[0]*b[2],t=a[0]*b[1]-a[1]*b[0];
    if(((u>=0&&w>=0&&t>=0)||(u<=0&&w<=0&&t<=0)) && (u*c[0]+w*c[1]+t*c[2])*(u+w+t)>0) hits++;
 }
 return hits%2;
}
