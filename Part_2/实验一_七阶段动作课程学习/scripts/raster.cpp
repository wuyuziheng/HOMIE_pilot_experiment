#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void draw(int count,const float* v,const int* idx,const uint8_t* rgb,uint8_t* image,float* depth,int w,int h){
 for(int i=0;i<count;i++){
  auto a=v+idx[3*i]*3,b=v+idx[3*i+1]*3,c=v+idx[3*i+2]*3;
  float d=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);if(std::abs(d)<.0001f)continue;
  int x0=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]}))),x1=std::min(w-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
  int y0=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]}))),y1=std::min(h-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
    float u=((b[1]-c[1])*(x+.5f-c[0])+(c[0]-b[0])*(y+.5f-c[1]))/d;
    float t=((c[1]-a[1])*(x+.5f-c[0])+(a[0]-c[0])*(y+.5f-c[1]))/d;
    if(u<0||t<0||u+t>1)continue;
    float z=u*a[2]+t*b[2]+(1-u-t)*c[2];int j=y*w+x;
    if(z<=depth[j])continue;depth[j]=z;
    for(int k=0;k<3;k++)image[j*3+k]=rgb[i*3+k];
  }
 }
}
